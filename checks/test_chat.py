"""CPU checks for the model's template and fragmented OpenAI tool deltas."""

import json
import os
from pathlib import Path

from chat import Chat, Parser, merge_delta
from tool_calls import CallStream, schemas


def test_args():
    tools = [
        {
            "type": "namespace",
            "name": "files",
            "tools": [
                {
                    "name": "write",
                    "parameters": {
                        "properties": {
                            'a"b': {"type": "string"},
                            "command": {"type": "string"},
                            "nested": {"type": "object"},
                            "count": {"type": "integer"},
                            "raw": {"type": "string"},
                            "list": {"type": "array"},
                        }
                    },
                }
            ],
        }
    ]
    args = {
        'a"b': "001",
        "command": '  <tag> &amp; < 🙂 你\n "x"\\test</atem:par>   ',
        "nested": {"x": [13, False, None]},
        "count": 77,
        "raw": "false",
        "list": [1, "二"],
    }
    src = '<atem:function_calls>\n<atem:invoke name="files.write">\n'
    for k, value in args.items():
        name = k.replace('"', "&quot;")
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False)
        src += f'<atem:parameter name="{name}">{value}</atem:parameter>\n'
    src += (
        '</atem:invoke>\n<atem:invoke name="noop"></atem:invoke></atem:function_calls>'
    )
    for step in (1, 2, 3, 5, 13, 32, len(src)):
        ctx = CallStream(schemas(tools), 0)
        message = {}
        first = ctx.start("files.write")
        merge_delta(message, first)
        pieces = 0
        for i in range(0, len(src), step):
            if part := ctx.feed(src[i : i + step]):
                merge_delta(message, part)
                pieces += 1
        assert pieces > 2 or step == len(src)
        assert ctx.index == 2
        a, b = message["tool_calls"]
        assert a["id"] != b["id"]
        assert a["function"]["name"] == "files.write"
        assert json.loads(a["function"]["arguments"]) == args, a
        assert b["function"] == {"name": "noop", "arguments": "{}"}
    return tools


def test_parser(chat, tools):
    source = (
        " to=self<|message|>α<|eom|>"
        "<|start|>assistant to=commentary<|message|>Hi 🙂<|eom|>"
        "<|start|>assistant to=files.write<|message|>"
        '<atem:function_calls><atem:invoke name="files.write">'
        '<atem:parameter name="raw">false</atem:parameter>'
        "</atem:invoke></atem:function_calls><|eom|>"
        "<|start|>assistant to=tool<|message|>"
        '<atem:invoke name="noop"></atem:invoke>'
    )
    for stream in (False, True):
        parser = Parser(chat.tok, {"tools": tools, "stream": stream})
        message = {"role": "assistant"}
        for token in chat.tok.encode(source, add_special_tokens=False).ids:
            if part := parser.feed(token):
                merge_delta(message, part)
        if part := parser.flush():
            merge_delta(message, part)
        assert parser.count == 2
        assert message["content"] == "Hi 🙂" and message["reasoning_content"] == "α"
        a, b = message["tool_calls"]
        assert json.loads(a["function"]["arguments"]) == {"raw": "false"}
        assert b["function"]["name"] == "noop"
        turn = {
            "messages": [
                {"role": "user", "content": "Hi"},
                message,
                {"role": "tool", "tool_call_id": a["id"], "content": "ok"},
                {"role": "tool", "tool_call_id": b["id"], "content": "ok"},
            ],
            "tools": tools,
        }
        text = chat.tok.decode(chat.prepare(turn)[0], skip_special_tokens=False)
        assert "tool files.write<|message|>" in text and "tool noop<|message|>" in text
    parser = Parser(chat.tok, {"stop": ["..END..", "STOP"]})
    message = {}
    for token in chat.tok.encode(
        " to=user<|message|>Hello..END..discard", add_special_tokens=False
    ).ids:
        if part := parser.feed(token):
            merge_delta(message, part)
        if parser.stopped:
            break
    assert parser.stopped and message == {"content": "Hello"}


def test_options(chat, tools):
    body = {"tools": tools, "messages": [{"role": "user", "content": "Write a note."}]}
    ids, _, params = chat.prepare(body)
    assert ids[0] == 200000
    for k, v in chat.defaults.items():
        assert params[k] == v
    for choice in (
        "required",
        {"type": "function", "function": {"name": "files.write"}},
    ):
        prompt, _, options = chat.prepare({**body, "tool_choice": choice})
        assert ids == prompt and len(options["required"]) == 1
    for key, value in [
        ("tool_choice", "unknown"),
        ("top_p", 2),
        ("temperature", -1),
        ("min_p", 1.5),
        ("max_tokens", False),
        ("seed", 1.2),
        ("repetition_penalty", 0),
        ("logit_bias", {"-1": 12.0}),
    ]:
        try:
            chat.prepare({**body, key: value})
        except ValueError:
            continue
        raise AssertionError(f"unexpected success for {key}={value}")


if __name__ == "__main__":
    chat = Chat(Path(os.environ["MODEL_DIR"]))
    tools = test_args()
    test_parser(chat, tools)
    test_options(chat, tools)
    print("ATEM parsing, fragmented arguments, history and overrides passed")
