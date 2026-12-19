"""Muse Glimmer DFlash2 proposals. Only the target samples output tokens."""

import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from linear import Linear, bf


def norm(x, w):
    return F.rms_norm(x, (x.shape[-1],), w, 1e-5)


def rotate(x, w, rot):
    a, b = norm(x, w).float().chunk(2, -1)
    c, s = rot
    return torch.cat((a * c - b * s, b * c + a * s), -1).to(bf)


def conv(x, coeff):
    a, b = coeff.unbind(1)
    return x * a + F.pad(x[:-1], (0, 0, 1, 0)) * b


class Draft:
    def __init__(self, path, model):
        with safe_open(Path(path) / "model.safetensors", framework="pt") as file:

            def get(k):
                return file.get_tensor(k).cuda()

            keys = file.keys()
            self.w = {
                k: get(k)
                for k in keys
                if not k.endswith(("weight_scale", "weight_scale_2"))
                and file.get_slice(k).get_dtype() != "U8"
            }
            # The context projection sees long prefills and short verification
            # blocks. Attention reuses the target's W4A16 microkernel.
            self.fc = Linear(get, ["fc"], "attention")
            for i in range(5):
                p = f"layers.{i}."

                def layer(names, mode, p=p):
                    return Linear(get, [p + name for name in names], mode)

                q, k, v, o = [f"self_attn.{key}_proj" for key in "qkvo"]
                self.w[p + "qkv"] = layer([q, k, v], "packed")
                self.w[p + "kv"] = layer([k, v], "attention")
                self.w[p + "o"] = layer([o], "packed")
                self.w[p + "gu"] = layer(
                    ["mlp.gate_proj", "mlp.up_proj"], "draft"
                ).enable_fp4(1 / 32)
                self.w[p + "down"] = layer(["mlp.down_proj"], "draft").enable_fp4(
                    1 / 32
                )
        self.emb = model.emb
        self.noise = model.noise
        self.tree = model.tree
        self.offset = torch.zeros(1, device="cuda", dtype=torch.long)
        self.jitter = torch.zeros(1, device="cuda")
        self.head = copy.copy(model.head).enable_fp4(1 / 32)
        self.freq = model.freq
        self.kv = torch.zeros((5, 2, 4096, 8, 128), device="cuda", dtype=bf)
        self.tags = torch.full((4096,), -1, device="cuda")
        self.ids = torch.full((16,), 201818, device="cuda")
        self.start = torch.zeros(1, dtype=torch.long, device="cuda")
        self.graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.stream(torch.cuda.Stream()):
            self.forward()
        with torch.cuda.graph(self.graph):
            self.forward()
        torch.cuda.synchronize()

    def update(self, features, pos, rot):
        # Keep extra slots for uncommitted positions beyond the attention window.
        x = norm(
            self.fc(torch.cat(features, -1), len(pos) <= 16),
            self.w["hidden_norm.weight"],
        )
        slots = pos % 4096
        self.tags.index_copy_(0, slots, pos)
        for i in range(5):
            p = f"layers.{i}."
            k, v = self.w[p + "kv"](x, len(pos) <= 16).view(-1, 2, 8, 128).unbind(1)
            k = rotate(k, self.w[p + "self_attn.k_norm.weight"], rot)
            self.kv[i, 0].index_copy_(0, slots, k)
            self.kv[i, 1].index_copy_(0, slots, v)

    def forward(self):
        positions = self.start + torch.arange(16, device="cuda")
        angles = positions[:, None, None].float() * self.freq
        rot = angles.cos(), angles.sin()
        prev = self.start + torch.arange(-2048, 0, device="cuda")
        slots = prev % 4096
        # A deep rollback can evict old draft entries while target KV
        # remains valid. Ignore the evicted positions in the proposal.
        valid = (prev >= 0) & (self.tags.index_select(0, slots) == prev)
        mask = F.pad(valid, (0, 16), value=True)
        x = self.emb.index_select(0, self.ids)
        for i in range(5):
            prefix = f"layers.{i}."

            def w(name, prefix=prefix):
                return self.w[prefix + name]

            def prepare(x, name):
                delta = (x @ w(name + ".kernel_projection.weight").T).view(
                    16, 2, 2, 416, 1
                )
                coeff = (delta + w(name + ".base_kernel").view(2, 2, 416, 16)).flatten(
                    -2
                )
                return conv(x, coeff[:, 0]), coeff[:, 1]

            z, c = prepare(norm(x, w("input_layernorm.weight")), "attention_conv")

            q, k, v = w("qkv")(z, True).view(16, 48, 128).split((32, 8, 8), 1)
            q = rotate(q, w("self_attn.q_norm.weight"), rot)
            k = rotate(k, w("self_attn.k_norm.weight"), rot)
            ck, cv = self.kv[i].index_select(1, slots).unbind()
            k = torch.cat((ck, k)).transpose(0, 1)
            v = torch.cat((cv, v)).transpose(0, 1)
            scores = q.transpose(0, 1).reshape(8, 64, 128) @ k.transpose(1, 2)
            scores.masked_fill_(~mask, -torch.inf)
            y = ((scores * 128**-0.5).softmax(-1) @ v).view(32, 16, 128).transpose(0, 1)
            x = x + conv(w("o")(y.reshape(16, -1), True), c)
            z, c = prepare(norm(x, w("post_attention_layernorm.weight")), "mlp_conv")
            g, u = w("gu")(z).chunk(2, -1)
            x = x + conv(w("down")(F.silu(g) * u), c)
        h = norm(x[1:], self.w["norm.weight"])
        val, idx = self.head(h).topk(16)
        hidden = h @ self.w["candidate_selector.hidden_projection.weight"].T
        pred_ids = torch.cat((self.ids[:1].expand(1, 16), idx[:-1]))
        pred = self.w["candidate_selector.predecessor_codebook"][pred_ids]
        succ = self.w["candidate_selector.successor_codebook"][idx]
        transitions = (pred * hidden[:, None, :]) @ succ.transpose(1, 2)
        # Condition the proposal on the same position/token randomness used
        # by the target. These heuristics only affect the order of proposals.
        slots = (self.offset + torch.arange(15, device="cuda")) % 32
        unary = val.float() - self.jitter * self.noise[slots[:, None], idx].log()
        scores = 0.9 * unary[:, None] + 0.765 * transitions.float()
        edges = scores.log_softmax(-1) - 0.1
        self.tree.rank(edges, idx, self.ids)

    def propose(self, start, token, offset):
        self.ids[0].fill_(token)
        self.start.fill_(start)
        self.offset.fill_(offset)
        self.graph.replay()
