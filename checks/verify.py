"""Check speculative logits against single-token graph replay."""

import os
import time

import torch

from engine import Engine


@torch.inference_mode()
def main():
    e = Engine(os.environ["MODEL_DIR"], capacity=70000)
    torch.manual_seed(123)
    ids = torch.randint(190000, (65536,), device="cuda")
    for i in range(0, len(ids), 4096):
        e.forward(ids[i : i + 4096], torch.arange(i, i + 4096, device="cuda"), i + 4096)
    for start in (31, 2046, 16385, 65000):
        for width, (batch, pos, offsets, graph, logits) in e.blocks.items():
            for i in range(start, start + 16, width):
                batch.copy_(ids[i : i + width])
                torch.add(offsets, i, out=pos)
                graph.replay()
                for j in range(width):
                    e.ids.copy_(ids[i + j : i + j + 1])
                    e.pos.fill_(i + j)
                    e.graph.replay()
                    torch.testing.assert_close(e.logits, logits[j], rtol=0, atol=0)
        print("Verified 16 positions for every block width at", start)
        graphs = {1: e.graph, **{w: b[3] for w, b in e.blocks.items()}}
        for width, graph in graphs.items():
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(30):
                graph.replay()
            torch.cuda.synchronize()
            print(
                f"  width {width:2d}   {(time.perf_counter() - t) * 1000 / 30:.3f} ms"
            )


if __name__ == "__main__":
    main()
