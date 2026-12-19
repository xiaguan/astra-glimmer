import json
import os
from array import array
from pathlib import Path

import torch
from safetensors import safe_open

from attention import decode
from draft import Draft
from fused import activate, heads, rms
from linear import Linear, bf
from sampling import Sampler
from tree import Tree


def norm(x, w=None, eps=1e-5):
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), w, eps)


class Layer:
    def __init__(self, get, i, capacity):
        def load(key):
            return get(f"model.language_model.layers.{i}." + key)

        self.local = i % 4 != 3
        self.weights = [
            load(n + "_layernorm.weight") + 1
            for n in ("input", "post_attention", "pre_feedforward", "post_feedforward")
        ]
        self.qkvg = Linear(
            load,
            ["self_attn." + n + "_proj" for n in ["q", "k", "v", "gate"]],
            "attention",
        )
        self.o = Linear(load, ["self_attn.o_proj"], "attention")
        self.gu = Linear(load, ["mlp.gate_proj", "mlp.up_proj"], "mlp")
        self.down = Linear(load, ["mlp.down_proj"], "mlp")
        if self.local:
            capacity = min(131072, capacity)
        self.k, self.v = torch.empty(
            (2, capacity, 2, 128), dtype=bf, device="cuda"
        ).unbind()

    def __call__(self, x, pos, rot, end, tree=None):
        a, b, c, d = self.weights
        m = len(x)
        z = self.qkvg(rms(x, a), end is None).view(m, 68, 128)
        q = heads(z, pos, rot, self.k, self.v, self.local)
        if end is None:
            y = decode(q, self.k, self.v, pos, self.local, tree)
        else:
            start = max(0, end - m - 2047) if self.local else 0
            y = torch.ops.aten._flash_attention_forward(
                q[None],
                self.k[None, start:end],
                self.v[None, start:end],
                None,
                None,
                m,
                end - start,
                0.0,
                True,
                False,
                scale=3.87 / 128**0.5,
                window_size_left=2047 if self.local else -1,
                window_size_right=0,
            )[0][0]
        y = activate(y.reshape(m, -1), z[:, 36:].reshape(m, -1), False)
        x = rms(self.o(y, end is None), b, 1e-8, x)
        gate, up = self.gu(rms(x, c)).chunk(2, -1)
        h = activate(gate, up, True)
        return rms(self.down(h), d, 1e-8, x)


class Engine:
    @torch.inference_mode()
    def __init__(self, path, capacity=1048576):
        self.capacity = capacity
        path = Path(path)
        index = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        files = {f: safe_open(path / f, framework="pt") for f in set(index.values())}

        def get(key):
            return files[index[key]].get_tensor(key).cuda()

        self.emb = Linear(get, ["model.language_model.embed_tokens"], "embed").unpack()
        self.final = get("model.language_model.norm.weight")
        self.head = Linear(get, ["lm_head"], "head")
        self.layers = [Layer(get, i, capacity) for i in range(52)]
        self.freq = 500000.0 ** (-torch.arange(64, device="cuda").float() / 64)
        path = os.getenv("DRAFT_MODEL_DIR")
        self.tree = Tree()
        self.noise = torch.ones((32, self.head.n), device="cuda")
        self.draft = Draft(path, self) if path else None
        if self.draft:
            self.tree.bind_cache(self.layers, self.draft)
            self.tree.reset()
        self.history = []
        self.last_prompt = None
        self.local_base = 0
        self.base = torch.zeros(1, dtype=torch.long, device="cuda")
        self.ids = torch.zeros(1, dtype=torch.long, device="cuda")
        self.pos = torch.zeros_like(self.ids)
        self.graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.stream(torch.cuda.Stream()):
            for _ in range(2):
                self.forward(self.ids, self.pos, None)
            self.forward(self.ids.expand(16), torch.arange(16, device="cuda"), 16)
        with torch.cuda.graph(self.graph):
            self.logits = self.forward(self.ids, self.pos, None)
        torch.cuda.synchronize()

        self.blocks = {}
        for width in (4, 8, 16):
            ids = torch.zeros(width, dtype=torch.long, device="cuda")
            pos = torch.arange(width, device="cuda")
            offsets = pos.clone()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(torch.cuda.Stream()):
                self.forward(ids, pos, None)
            with torch.cuda.graph(graph):
                logits = self.forward(ids, pos, None)
            torch.cuda.synchronize()
            self.blocks[width] = ids, pos, offsets, graph, logits

    def forward(self, ids, pos, end, outputs=1):
        x = norm(self.emb.index_select(0, ids))
        tree = self.tree if self.draft and end is None and len(ids) > 1 else None
        # Consecutive physical slots may represent alternative continuations
        # at the same logical position. Only RoPE and attention see depths.
        logical = pos if tree is None else pos[:1] + tree.depths[: len(ids)]
        angle = logical[:, None, None].float() * self.freq
        rot = angle.cos(), angle.sin()
        local_pos = pos - self.base
        local_end = None if end is None else end - self.local_base
        features = []
        tail = 2048 + max(outputs - 1, 0)
        for index, layer in enumerate(self.layers):
            if layer.local:
                x = layer(x, local_pos, rot, local_end, tree)
            else:
                x = layer(x, pos, rot, end, tree)
            if self.draft and outputs and index in (1, 13, 25, 37, 49):
                features.append(x[-tail:])
        # Intermediate prompt chunks need no vocabulary projection.
        if self.draft and outputs:
            self.draft.update(features, pos[-tail:], tuple(t[-tail:] for t in rot))
        if not outputs:
            return
        take = len(x) if end is None else outputs
        y = self.head(norm(x[-take:], self.final), True).float()
        if take == 1:
            y = y[0]
        return (y * (0.19611613513818404 / 20)).tanh() * 20

    def make_room(self, end):
        # Local attention only needs the last 2047 entries. Keep a longer
        # tail so that template edits can still roll back across many turns.
        if end - self.local_base <= len(self.layers[0].k):
            return
        keep = 49152
        old = len(self.history) - self.local_base
        for layer in self.layers:
            if layer.local:
                for cache in (layer.k, layer.v):
                    cache[:keep].copy_(cache[old - keep : old])
        self.local_base = len(self.history) - keep
        self.base.fill_(self.local_base)

    def prefill(self, prompt, guess, cancel):
        # Cache only an exact token prefix. Preserve the final projection for
        # repeated prompts (including a retry immediately after cancellation).
        i = 0
        n = len(prompt)
        bound = min(n, len(self.history))
        while i + 4096 <= bound:
            if prompt[i : i + 4096] != self.history[i : i + 4096]:
                break
            i += 4096
        while i < bound and prompt[i] == self.history[i]:
            i += 1
        if self.local_base and i <= self.local_base + 2047:
            i = self.local_base = 0
            self.base.zero_()
        if i == n:
            if self.last_prompt is not None and self.last_prompt[0] == n:
                _, rows, candidates = self.last_prompt
                matched = 0
                for a, b, c in zip(self.history[n : n + len(guess)], candidates, guess):
                    if a != b or b != c:
                        break
                    matched += 1
                del self.history[n + matched :]
                return rows[: matched + 1], candidates[:matched]
            i -= 1
        self.last_prompt = None
        del self.history[i:]
        # A possible assistant header is a proposal, just like a linear draft.
        # Causal attention scores it together with the last prompt chunk.
        # All positions (including the header) are sampled from the target.
        candidates = guess[: self.capacity - n]
        while i < n:
            if cancel.is_set():
                return
            # Retain a full draft window for the last chunk even when
            # the remaining prompt is just over a chunk boundary.
            end = min(i + 4096, n - 2048) if n - i > 4096 else n
            suffix = candidates if end == n else []
            physical_end = end + len(suffix)
            self.make_room(physical_end)
            ids = torch.tensor(prompt[i:end] + suffix, device="cuda")
            # The blocking H2D copy waits for the preceding chunk. Check
            # again here to avoid launching another chunk after disconnect.
            if cancel.is_set():
                return
            pos = torch.arange(i, physical_end, device="cuda")
            outputs = len(suffix) + 1 if end == n else 0
            rows = self.forward(ids, pos, physical_end, outputs)
            self.history.extend(prompt[i:end])
            self.history.extend(suffix)
            i = end
        rows = rows.view(-1, self.head.n)
        self.last_prompt = (n, rows, candidates)
        return rows, candidates

    def generate(self, prompt, limit, params, cancel):
        first = self.prefill(prompt, params.get("header", []), cancel)
        if first is None or cancel.is_set():
            return
        logits, header = first
        i = len(prompt)
        remaining = min(limit, self.capacity - i + 1)
        eos = params["eos_token_id"]
        sampler = Sampler(params, self.noise, prompt)
        sampler.prepare()
        if self.draft:
            jitter = 0 if sampler.greedy else min(sampler.temperature, 1.5) * 0.65
            self.draft.jitter.fill_(jitter)
        offsets = torch.arange(len(logits), device="cuda")
        paths = torch.where(offsets[:, None] >= offsets, offsets, -1).int()
        inputs = None
        if sampler.counts is not None and header:
            inputs = torch.tensor([0, *header], device="cuda")
        initial = sampler.draw(logits, offsets, inputs, paths).tolist()
        committed = []
        for j, token in enumerate(initial):
            if cancel.is_set():
                return
            committed.append(token)
            remaining -= 1
            yield token
            if token in eos or not remaining:
                return
            if j < len(header) and token != header[j]:
                break
        # Everything in the cache was causally scored. Leaving the
        # prospective suffix available on early return lets a retry reuse
        # it, but ongoing decode can only append to the matching prefix.
        del self.history[i + len(committed) - 1 :]
        sampler.advance(committed)
        recent = None if self.draft else bytearray(array("I", self.history[-65536:]))
        if recent is not None:
            recent.extend(token.to_bytes(4, "little"))
        while not cancel.is_set():
            sampler.prepare()
            start = len(self.history)
            room = self.capacity - start
            width = 1
            if not sampler.required and self.draft and remaining > 1 and room >= 4:
                width = (
                    16
                    if remaining > 8 and room >= 16
                    else (8 if remaining > 4 and room >= 8 else 4)
                )
                self.draft.propose(start, token, sampler.position)
            elif not sampler.required and recent is not None and remaining >= 4:
                draft = propose(recent, self.history, remaining)
                width = 1 + len(draft)
            self.make_room(start + width)
            if width > 1:
                ids, pos, offsets, graph, rows = self.blocks[width]
                if self.draft:
                    ids.copy_(self.tree.ids[:width])
                else:
                    ids.copy_(torch.tensor([token, *draft]))
                torch.add(offsets, start, out=pos)
                graph.replay()
                sampled = sampler.draw(rows, self.tree.depths, ids, self.tree.paths)
                if self.draft:
                    accepted = self.tree.follow(
                        sampled, start, self.local_base, remaining, eos
                    )
                else:
                    accepted = []
                    for j, output in enumerate(sampled.tolist()):
                        accepted.append(output)
                        if output in eos or j == len(draft) or output != draft[j]:
                            break
            else:
                self.ids.fill_(token)
                self.pos.fill_(start)
                self.graph.replay()
                accepted = sampler.draw(self.logits[None], self.tree.depths).tolist()
            sampler.advance(accepted)
            for output in accepted:
                if cancel.is_set():
                    return
                self.history.append(token)
                token = output
                remaining -= 1
                yield token
                if token in eos or not remaining:
                    return
                if recent is not None:
                    recent.extend(token.to_bytes(4, "little"))


def propose(recent, history, remaining):
    """Spend more verification work on longer, more reliable matches."""
    # recent ends with the sampled token, one ahead of the committed KV.
    # Search for a three-token key with room for three known successors.
    width = 4  # bytes per uint32 token on the target platform
    key = recent[-3 * width :]
    end = len(recent) - 4 * width
    begin = max(0, len(recent) - 65536 * width)
    best = 0
    result = []
    for _ in range(8):
        pos = recent.rfind(key, begin, end)
        if pos < 0:
            break
        end = pos + len(key) - 1
        if pos % width:
            continue
        i = len(history) + 1 - (len(recent) - pos) // width
        size = 3
        while size < 16 and i > 0 and history[i - 1] == history[-size]:
            size += 1
            i -= 1
        if size > best:
            best = size
            next_idx = i + size
            available = min(remaining - 1, len(history) - next_idx)
            if size >= 6 and available >= 15:
                length = 15
            elif size >= 4 and available >= 7:
                length = 7
            else:
                length = 3
            result = history[next_idx : next_idx + length]
            if size == 16:
                break
    return result
