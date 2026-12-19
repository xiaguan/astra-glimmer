"""Compare two decode paths on identical prompts, RNG streams and cache states."""

import json
import lzma
import os
import threading
import time
from pathlib import Path
from unittest.mock import patch

import torch

import engine
from chat import Chat


@torch.inference_mode()
def main():
    path = Path(os.environ["MODEL_DIR"])
    chat = Chat(path)
    model = engine.Engine(path, capacity=70000)
    cancel = threading.Event()
    prompts = []
    with lzma.open("kaze/bench/data/sessions.jsonl.xz") as data:
        for i, line in enumerate(data):
            if i == 8:
                break
            req = json.loads(line)
            if i % 2:
                req.update(temperature=0)
            if i == 4:
                req.update(presence_penalty=0.1, frequency_penalty=0.05)
            ids, _, params = chat.prepare(req)
            prompts.append((ids, params))

    def run():
        model.history.clear()
        outputs = []
        elapsed = 0
        for i, (ids, params) in enumerate(prompts):
            torch.manual_seed(1234 + i)
            start = time.perf_counter()
            tokens = list(model.generate(ids, 192, params, cancel))
            duration = time.perf_counter() - start
            elapsed += duration
            print(i, len(ids), len(tokens), round(duration, 3))
            outputs.append(tokens)
        print("total", sum(map(len, outputs)), round(elapsed, 3))
        return outputs

    # Warm the prefill path before timing both runs.
    next(model.generate(prompts[0][0], 1, prompts[0][1], cancel))
    with (
        patch.object(engine, "propose", return_value=[]),
        patch.object(model, "draft", None),
    ):
        # Graphs captured during initialization still include draft cache
        # updates. Recapture one step with only the target for fair timing.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits = model.forward(model.ids, model.pos, None)
        with patch.object(model, "graph", graph), patch.object(model, "logits", logits):
            reference = run()
    actual = run()
    assert actual == reference
    print("Identical token sequences")


if __name__ == "__main__":
    main()
