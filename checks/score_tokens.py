"""Compare teacher-forced decoding on natural multi-turn histories.

Use the same excerpt lengths, block width and session count for both runs.
The optional .npz file holds token losses/accuracies, not request bodies.
"""

import argparse
import json
import lzma
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from chat import Chat
from engine import Engine


def excerpts(path, sessions, length):
    chat = Chat(path)
    last = None
    count = 0
    with lzma.open("kaze/bench/data/sessions.jsonl.xz") as f:
        for line in f:
            record = json.loads(line)
            if last is not None and record["session"] != last["session"]:
                yield chat.prepare(last)[0][-length:]
                count += 1
                if count == sessions:
                    return
            last = record
        if last is not None:
            yield chat.prepare(last)[0][-length:]


@torch.inference_mode()
def score(args):
    path = Path(os.environ["MODEL_DIR"])
    torch.set_num_threads(1)
    n = args.warmup + args.tokens
    assert args.warmup > 0 and args.tokens % 8 == 0
    model = Engine(path, capacity=max(4096, n))
    batch, pos, offsets, graph, logits = model.blocks[8]
    losses, hits = [], []
    for i, excerpt in enumerate(excerpts(path, args.sessions, n + 1)):
        if len(excerpt) != n + 1:
            raise ValueError(f"Session {i} is shorter than {n + 1}")
        ids = torch.tensor(excerpt, device="cuda")
        for j in range(0, args.warmup, 2048):
            end = min(args.warmup, j + 2048)
            model.forward(ids[j:end], torch.arange(j, end, device="cuda"), end)
        ce, correct = [], []
        for j in range(args.warmup, n, 8):
            batch.copy_(ids[j : j + 8])
            torch.add(offsets, j, out=pos)
            graph.replay()
            labels = ids[j + 1 : j + 9]
            ce.append(F.cross_entropy(logits, labels, reduction="none"))
            correct.append((logits.argmax(1) == labels).float())
        losses.append(torch.cat(ce).cpu().numpy())
        hits.append(torch.cat(correct).cpu().numpy())
        print(
            f"{i} NLL {losses[-1].mean():.6f}  accuracy {hits[-1].mean():.4%}",
            flush=True,
        )
    losses, hits = np.stack(losses), np.stack(hits)
    print(f"{losses.size} tokens  NLL {losses.mean():.6f}  accuracy {hits.mean():.4%}")
    if args.save:
        np.savez(args.save, loss=losses, hits=hits)
    if args.compare:
        reference = np.load(args.compare)
        for key, current in (("loss", losses), ("hits", hits)):
            # Pair contiguous 256-token blocks to account for local correlation.
            if current.shape != reference[key].shape:
                raise ValueError("Incompatible number of sessions or token count")
            delta = current.astype(np.float64) - reference[key]
            block_sums = np.add.reduceat(
                delta - delta.mean(), np.arange(0, args.tokens, 256), axis=1
            ).ravel()
            count = len(block_sums)
            se = (
                (count / (count - 1) * (block_sums**2).sum()) ** 0.5 / delta.size
                if count > 1
                else np.nan
            )
            print(f"{key} change {delta.mean():.6f}  paired block SE {se:.6f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warmup", type=int, default=2048)
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--sessions", type=int, default=4)
    p.add_argument("--save", type=Path)
    p.add_argument("--compare", type=Path)
    score(p.parse_args())
