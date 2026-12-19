"""Score old and new vocabulary projections on identical decoder states."""

import json
import lzma
import os
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from chat import Chat
from engine import Engine
from linear import lib, ptrs


@torch.inference_mode()
def main():
    path = Path(os.environ["MODEL_DIR"])
    with lzma.open("kaze/bench/data/sessions.jsonl.xz") as data:
        prompt = Chat(path).prepare(json.loads(next(data)))[0]
    n = 2048
    ids = torch.tensor(prompt[-2 * n - 1 :], device="cuda")
    e = Engine(path, capacity=2 * n + 1)
    head = e.head
    batch, pos, offsets, _, _ = e.blocks[8]
    previous = torch.empty((8, head.n), dtype=e.emb.dtype, device="cuda")

    def both(x, verify):
        lib.verify8(*ptrs(previous, x, head.w, head.s, head.g), head.n, head.k)
        return head(x, verify)

    graph = torch.cuda.CUDAGraph()
    with patch.object(e, "head", both), torch.cuda.graph(graph):
        logits = e.forward(batch, pos, None)
        old = (previous.float() * (0.19611613513818404 / 20)).tanh() * 20

    e.forward(ids[:n], torch.arange(n, device="cuda"), n)
    losses, best = [], []
    for i in range(n, 2 * n, 8):
        batch.copy_(ids[i : i + 8])
        torch.add(offsets, i, out=pos)
        graph.replay()
        target = ids[i + 1 : i + 9]
        losses.append(
            torch.stack(
                [F.cross_entropy(x, target, reduction="none") for x in (old, logits)]
            )
        )
        best.append(torch.stack([x.argmax(1) for x in (old, logits)]))
    loss = torch.cat(losses, 1)
    pred = torch.cat(best, 1)
    print("old/new NLL", loss.mean(1).tolist())
    print("old/new accuracy", (pred == ids[n + 1 :]).float().mean(1).tolist())
    print("top-1 agreement", (pred[0] == pred[1]).float().mean().item())


if __name__ == "__main__":
    main()
