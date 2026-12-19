"""GPU latency per decode step, and prefill latency with an existing prefix."""

import os
import time

import torch

from engine import Engine


@torch.inference_mode()
def run():
    e = Engine(os.environ["MODEL_DIR"], capacity=70000)
    e.ids.fill_(456)
    for n in (2048, 16384, 65536):
        e.pos.fill_(n)
        for _ in range(10):
            e.graph.replay()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(50):
            e.graph.replay()
        torch.cuda.synchronize()
        print("decode", n, round((time.perf_counter() - t) * 20, 3))
        for m in (64, 256, 1024):
            pos = torch.arange(n, n + m, device="cuda")
            ids = torch.full_like(pos, 456)
            e.forward(ids, pos, n + m)
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(3):
                e.forward(ids, pos, n + m)
            torch.cuda.synchronize()
            print("prefill", n, m, round((time.perf_counter() - t) * 1000 / 3, 3))


if __name__ == "__main__":
    run()
