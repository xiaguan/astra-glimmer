"""Teacher-forced comparison of fused and unfused layers on a session excerpt."""

import json
import lzma
import os
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

import engine
from chat import Chat
from linear import bf


def rms(x, w, eps=1e-5, skip=None):
    y = F.rms_norm(x, (x.size(-1),), w, eps)
    return y if skip is None else skip + y


def heads(z, pos, rot, k, v, local):
    qk = engine.norm(z[:, :34])
    if local:
        c, s = rot
        a, b = qk.chunk(2, -1)
        qk = torch.cat((a * c - b * s, b * c + a * s), -1).to(bf)
    k.index_copy_(0, pos, qk[:, 32:])
    v.index_copy_(0, pos, z[:, 34:36])
    return qk[:, :32]


def activate(x, z, ffn):
    a, b = x.float(), z.float()
    return (F.silu(a) * b if ffn else a * b.sigmoid()).to(bf)


@torch.inference_mode()
def main():
    path = Path(os.environ["MODEL_DIR"])
    with lzma.open("kaze/bench/data/sessions.jsonl.xz") as data:
        prompt = Chat(path).prepare(json.loads(next(data)))[0]
    n = 8192
    ids = torch.tensor(prompt[-n - 1 :], device="cuda")
    model = engine.Engine(path, capacity=n)
    # Use one common dense scoring head to evaluate all positions efficiently.
    weight = model.head.unpack()

    def score(block):
        losses, correct = [], []
        for start in range(0, n, block):
            end = start + block
            pos = torch.arange(start, end, device="cuda")
            angles = pos[:, None, None].float() * model.freq
            rot = angles.cos(), angles.sin()
            x = engine.norm(model.emb.index_select(0, ids[start:end]))
            for layer in model.layers:
                x = layer(x, pos, rot, end)
            y = engine.norm(x, model.final)
            for offset in range(0, block, 128):
                i = start + offset
                target = ids[i + 1 : i + 129]
                logits = (y[offset : offset + 128] @ weight.T).float()
                logits = (logits * (0.19611613513818404 / 20)).tanh() * 20
                losses.append(F.cross_entropy(logits, target, reduction="none"))
                correct.append(logits.argmax(1) == target)
        return torch.cat(losses).mean().item(), torch.cat(correct).float().mean().item()

    def continuation():
        # Compare the production packed output projection on identical prefixes.
        seq = torch.tensor(prompt[:2112], device="cuda")
        pos = torch.arange(len(seq), device="cuda")
        outputs = []
        for i in range(0, 2048, 128):
            end = i + 128
            outputs.append(model.forward(seq[i:end], pos[i:end], end))
        for i in range(2048, len(seq)):
            outputs.append(model.forward(seq[i : i + 1], pos[i : i + 1], None))
        return torch.stack(outputs)

    with patch.multiple(engine, heads=heads, activate=activate, rms=rms):
        reference = continuation()
        print("unfused NLL, accuracy", score(1024))
        print("unfused alternate chunk NLL, accuracy", score(512))
    actual = continuation()
    print("logit RMS difference", (actual - reference).square().mean().sqrt().item())
    print("fused NLL, accuracy", score(1024))
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)


if __name__ == "__main__":
    main()
