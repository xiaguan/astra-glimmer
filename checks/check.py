import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

import fused
import quality
from attention import decode
from linear import Linear, bf, lib, ptrs


def compare(actual, expected):
    err = (actual.float() - expected.float()).norm() / expected.float().norm()
    print(tuple(actual.shape), "relative error", err.item())
    assert err < 0.01


def check_fusions():
    for m in (1, 16, 37, 2048):

        def random(*shape):
            return torch.randn(*shape, device="cuda", dtype=bf)

        x, w, skip = random(m, 6656), random(6656), random(m, 6656)
        for eps, residual in [(1e-5, None), (1e-8, skip)]:
            actual = fused.rms(x, w, eps, residual)
            assert torch.equal(actual, quality.rms(x, w, eps, residual))
        z = random(m, 68, 128)
        y, gate = random(m, 4096), z[:, 36:].reshape(m, -1)
        a, b = random(m, 39936).chunk(2, -1)
        for u, v, ffn in ((y, gate, False), (a, b, True)):
            compare(fused.activate(u, v, ffn), quality.activate(u, v, ffn))
        pos = torch.arange(3, m + 3, device="cuda")
        angle = torch.randn(m, 1, 64, device="cuda")
        rot = angle.cos(), angle.sin()
        for local in (True, False):
            cache = random(2, m + 4, 2, 128)
            ref = cache.clone()
            q = fused.heads(z, pos, rot, *cache, local)
            assert torch.equal(q, quality.heads(z, pos, rot, *ref, local))
            assert torch.equal(cache[0], ref[0])
            assert torch.equal(cache[1], ref[1])


def check():
    torch.manual_seed(42)
    check_fusions()
    path = Path(os.environ["MODEL_DIR"])
    index = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def get(k):
        key = "model.language_model.layers.0." + k
        return safe_open(path / index[key], framework="pt").get_tensor(key).cuda()

    for name, mode in [("mlp.gate_proj", "mlp"), ("self_attn.q_proj", "attention")]:
        op = Linear(get, [name], mode)
        x = torch.randn(1, 6656, device="cuda", dtype=bf)
        one = op(x)
        many = op(x.repeat(19, 1))
        print(name, one[0, :5], many[0, :5])
        compare(one, many[:1])
        # Independent BF16 GEMM after reconstructing quantized inputs and weights.
        if op.mlp:
            fake = torch.empty_like(x)
            lib.pack(*ptrs(x, None, None, fake), op.gs, 1, op.k)
            x = fake
        compare(one, x.float() @ op.unpack().float().T)
    for n in [1, 2048, 2051, 16385]:
        q = torch.randn(1, 32, 128, device="cuda", dtype=bf)
        k, v = torch.randn(2, n, 2, 128, device="cuda", dtype=bf)
        for local in [False, True]:
            out = decode(q, k, v, torch.tensor([n - 1], device="cuda"), local)
            start = max(0, n - 2048) if local else 0
            scores = torch.einsum(
                "hgd,thd->hgt", q.float().view(2, 16, 128), k[start:].float()
            )
            p = (scores * (3.87 / 128**0.5)).softmax(-1)
            compare(
                out, torch.einsum("hgt,thd->hgd", p, v[start:].float()).reshape_as(q)
            )


if __name__ == "__main__":
    check()
