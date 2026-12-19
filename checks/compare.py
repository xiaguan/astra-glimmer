"""Replay selected turns with deterministic sampling and print token digests."""

import hashlib
import json
import lzma
import os
import threading
import time
from pathlib import Path

import torch

from chat import Chat
from engine import Engine


@torch.inference_mode()
def run():
    path = Path(os.environ["MODEL_DIR"])
    chat = Chat(path)
    engine = Engine(path, capacity=70000)
    with lzma.open("kaze/bench/data/sessions.jsonl.xz") as f:
        for i, line in enumerate(f):
            if i > 45:
                break
            if i not in (0, 1, 2, 3, 30, 31, 32, 45):
                continue
            req = json.loads(line)
            req["temperature"] = 0
            prompt, _, p = chat.prepare(req)
            t = time.perf_counter()
            ids = []
            for token in engine.generate(prompt, 192, p, threading.Event()):
                if not ids:
                    first = time.perf_counter()
                ids.append(token)
            end = time.perf_counter()
            print(
                i,
                len(prompt),
                len(ids),
                hashlib.sha256(str(ids).encode()).hexdigest()[:12],
                round(first - t, 3),
                round((end - first) * 1000 / max(1, len(ids) - 1), 2),
                round(end - t, 3),
                flush=True,
            )


if __name__ == "__main__":
    run()
