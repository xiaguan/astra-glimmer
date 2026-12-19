"""Compare incremental rendering with the original full template on every turn."""

import argparse
import copy
import json
import lzma
import os
from pathlib import Path

from chat import Chat


def verify(chat, req):
    # Render from fresh messages so this reference also performs the
    # template's original tool_call_id lookup.
    args = dict(req.get("chat_template_kwargs") or {})
    args.setdefault("current_date", "2026-01-07")
    req["chat_template_kwargs"] = args
    opts = args.copy()
    for key in ("tools", "reasoning_effort", "response_format"):
        if key in req:
            opts[key] = req[key]
    if req.get("tool_choice") == "none":
        opts.pop("tools", None)
    ids = chat.prepare(copy.deepcopy(req))[0]
    for msg in req["messages"]:
        for tc in msg.get("tool_calls") or []:
            fn = tc["function"]
            if isinstance(fn["arguments"], str):
                fn["arguments"] = json.loads(fn["arguments"] or "{}")
    prompt = chat.template.render(
        messages=req["messages"], add_generation_prompt=True, **opts
    )
    reference = chat.tok.encode(prompt, add_special_tokens=False).ids
    assert ids == reference, (len(ids), len(reference))
    return len(ids)


def edge_cases(chat):
    msgs = [
        {"role": "system", "content": "你好 🙂 <|start|>"},
        {"role": "user", "content": "a\n\nb"},
    ]
    call = {
        "id": "abc",
        "type": "function",
        "function": {"name": "ask", "arguments": '{"raw": "42", "n": 1}'},
    }
    for msg in [
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "review",
            "tool_calls": [call],
        },
        {"role": "assistant", "tool_calls": [{**call, "id": "xyz"}]},
        {"role": "tool", "tool_call_id": "abc", "content": "200"},
        {"role": "tool", "tool_call_id": "xyz", "content": "<|end|>"},
        {"role": "developer", "content": "update"},
        {"role": "user", "content": [{"type": "text", "text": "请继续"}]},
    ]:
        obj = {"messages": msgs.copy()}
        verify(chat, obj)
        verify(chat, obj)
        msgs.append(msg)
    for args in [
        {"n": 1, "raw": "42"},
        {"n": True, "raw": "42"},
        {"raw": "42", "n": True},
    ]:
        call["function"]["arguments"] = args
        verify(chat, {"messages": msgs})
    for effort in ("low", "high"):
        for date in ("2026-03-14", "2026-06-08"):
            verify(
                chat,
                {
                    "messages": msgs,
                    "reasoning_effort": effort,
                    "chat_template_kwargs": {"current_date": date},
                },
            )
    verify(chat, {"messages": msgs[:3]})
    verify(chat, {"messages": msgs})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="Use every turn in the bundled sample."
    )
    args = parser.parse_args()
    chat = Chat(Path(os.environ["MODEL_DIR"]))
    edge_cases(chat)
    seen = tokens = 0
    with lzma.open("kaze/bench/data/sessions.jsonl.xz") as data:
        for line in data:
            req = json.loads(line)
            if not args.all and req["session"] != 0:
                break
            tokens += verify(chat, req)
            seen += 1
            if seen % 250 == 0:
                print("Verified", seen, flush=True)
    print(
        f"Full-template encodings match for {seen} requests and {tokens} input tokens"
    )
