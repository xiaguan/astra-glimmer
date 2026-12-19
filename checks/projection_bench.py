"""Measure the vocabulary projection on the checkpoint's actual weight matrix."""

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from linear import Linear, bf, lib, ptrs


def measure(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(20):
            fn()
    graph.replay()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(10):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 200


@torch.inference_mode()
def main():
    path = Path(os.environ["MODEL_DIR"])
    index = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def get(key):
        with safe_open(path / index[key], framework="pt") as f:
            return f.get_tensor(key).cuda()

    op = Linear(get, ["lm_head"], "head")
    torch.manual_seed(28)
    for width, project in [(1, lib.linear), (4, lib.verify4), (8, lib.verify8)]:
        x = torch.randn(width, op.k, device="cuda", dtype=bf)
        ref = x.new_empty(width, op.n)
        args = (*ptrs(ref, x, op.w, op.s, op.g), op.n, op.k)

        # Capture using the active capture stream rather than the default stream.
        def old(project=project, args=args):
            project(torch.cuda.current_stream().cuda_stream, *args[1:])

        def new(x=x):
            return op(x, True)

        old()
        error = (new().float() - ref.float()).norm() / ref.float().norm()
        assert error.item() < 0.001
        print(
            width,
            "relative error",
            error.item(),
            "old/new ms",
            measure(old),
            measure(new),
        )


if __name__ == "__main__":
    main()
