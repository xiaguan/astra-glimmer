"""Exercise the real sliding-cache boundary, prefix rollback and context limit."""

import os
import threading
from pathlib import Path

import torch

from chat import Chat
from engine import Engine


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    path = Path(os.environ["MODEL_DIR"])
    chat = Chat(path)
    cancel = threading.Event()
    boundary = 131072
    model = Engine(path, capacity=boundary + 48)
    # The numeric sequence is for cache invariants. Disable early EOS here
    # so the test always crosses the boundary and fills the last slot.
    prompt, _, params = chat.prepare(
        {"messages": [{"role": "user", "content": "Write a test."}], "temperature": 0}
    )
    params["eos_token_id"] = []
    short = prompt + torch.randint(100, 80000, (3333,)).tolist()
    first = list(model.generate(short, 33, params, cancel))
    retry = list(model.generate(short, 1, params, cancel))
    assert retry == first[:1]
    assert list(model.generate(short, 33, params, cancel)) == first
    print("Seed-independent repeated prompts passed")

    long = short + torch.randint(100, 80000, (boundary - 2 - len(short),)).tolist()
    logits, _ = model.prefill(long, [], cancel)
    assert logits.isfinite().all() and model.local_base == 0
    assert model.history == long
    print("Prefilled", len(long), "tokens", flush=True)
    # Observe exactly the same target step on both sides of local KV relocation.
    n = len(long)
    model.ids.fill_(1300)
    model.pos.fill_(n)
    model.graph.replay()
    original = model.logits.clone()
    model.make_room(n + 16)
    assert model.local_base > 0
    model.graph.replay()
    assert torch.equal(model.logits, original)
    print("All target logits match after local cache relocation")
    params.pop("header", None)
    result = list(model.generate(long, 96, params, cancel))
    assert len(result) == model.capacity - n + 1
    assert len(model.history) == model.capacity
    assert model.history[n:] == result[:-1]
    # Short rewind within the tail reuses global and local KV.
    assert list(model.generate(long, 23, params, cancel)) == result[:23]
    print("Context limit and in-window retry passed")
    # A disconnected request may leave a valid prefix of the input, but no
    # later turn may use positions that were discarded by the rewind.
    cancel.set()
    assert list(model.generate(short, 18, params, cancel)) == []
    cancel.clear()
    params["header"] = chat.headers[False]
    assert list(model.generate(short, 33, params, cancel)) == first
    assert model.local_base == 0
    print("Rollback beyond the retained window and cancellation passed")


if __name__ == "__main__":
    check()
