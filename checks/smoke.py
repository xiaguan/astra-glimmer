"""End-to-end tests against a running Glimmer service, including disconnects."""

import asyncio
import json
import os
from pathlib import Path

import aiohttp

URL = "/v1/chat/completions"


async def stream(client, payload, usage=True):
    # Assemble tool deltas like an OpenAI client, independently of the server.
    message = {}
    stats = finish = None
    pieces = 0
    body = {**payload, "stream": True, "stream_options": {"include_usage": usage}}
    async with client.post(URL, json=body) as resp:
        assert resp.content_type == "text/event-stream"
        async for line in resp.content:
            if not line.startswith(b"data:"):
                continue
            if line.strip() == b"data: [DONE]":
                break
            event = json.loads(line[5:])
            assert "error" not in event, event
            assert event["model"] == payload["model"]
            if event.get("usage"):
                stats = event["usage"]
                assert not event["choices"]
            for choice in event["choices"]:
                delta = choice["delta"]
                if "role" in delta:
                    assert not message
                    message["role"] = delta["role"]
                for key in ("content", "reasoning_content"):
                    if key in delta:
                        message[key] = message.get(key, "") + delta[key]
                for tc in delta.get("tool_calls", []):
                    pieces += 1
                    calls = message.setdefault("tool_calls", [])
                    i = tc.pop("index")
                    if i == len(calls):
                        assert tc["type"] == "function" and tc["id"]
                        calls.append(tc)
                    else:
                        calls[i]["function"]["arguments"] += tc["function"]["arguments"]
                finish = choice.get("finish_reason") or finish
        else:
            raise AssertionError("Missing DONE")
    assert message["role"] == "assistant" and finish
    assert bool(stats) == usage
    if stats:
        assert stats["prompt_tokens"] > 0
        assert 0 < stats["completion_tokens"] <= body["max_tokens"]
        assert (
            stats["total_tokens"] == stats["prompt_tokens"] + stats["completion_tokens"]
        )
    return message, finish, stats, pieces


async def check():
    payload = {
        "model": Path(os.environ["MODEL_DIR"]).name,
        "temperature": 0,
        "reasoning_effort": "low",
        "max_tokens": 256,
        "messages": [
            {
                "role": "user",
                "content": "Call get_weather for Tokyo now, then tell me the temperature.",
            }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
    }
    port = os.environ.get("PORT", "8000")
    async with aiohttp.ClientSession(
        f"http://127.0.0.1:{port}", raise_for_status=True
    ) as client:

        async def post(req):
            async with client.post(URL, json=req) as resp:
                result = await resp.json()
                assert result["model"] == payload["model"]
                choice = result["choices"][0]
                usage = result["usage"]
                assert (
                    usage["total_tokens"]
                    == usage["prompt_tokens"] + usage["completion_tokens"]
                )
                return choice["message"], choice["finish_reason"], usage

        async with client.get("/health") as resp:
            assert resp.status == 200
        for fields, code in [
            ({"model": "wrong"}, 404),
            ({"top_p": -1.0}, 400),
            ({"messages": []}, 400),
            ({"max_tokens": 0}, 400),
            ({"stream": "false"}, 400),
            ({"seed": "bad"}, 400),
            ({"stop": [None]}, 400),
            ({"tool_choice": "required", "tools": []}, 400),
            ({"logit_bias": {"202048": -50}}, 400),
        ]:
            async with client.post(
                URL, json={**payload, **fields}, raise_for_status=False
            ) as resp:
                assert resp.status == code and "error" in await resp.json()
        print("Health and request validation passed")

        async with client.post(URL, json={**payload, "stream": True}) as resp:
            async for line in resp.content:
                if (
                    b"reasoning_content" in line
                    or b"tool_calls" in line
                    or b'"content"' in line
                ):
                    break
        message, finish, _, pieces = await stream(client, payload)
        assert finish == "tool_calls" and pieces > 1, (finish, pieces)
        tc = message["tool_calls"][0]
        assert tc["function"]["name"] == "get_weather"
        assert "Tokyo" in json.loads(tc["function"]["arguments"])["city"]
        for choice in (
            "required",
            {"type": "function", "function": {"name": "get_weather"}},
        ):
            forced, finish, _ = await post({**payload, "tool_choice": choice})
            assert finish == "tool_calls", finish
            result = forced["tool_calls"][0]
            assert result["function"]["name"] == "get_weather"
            assert "Tokyo" in json.loads(result["function"]["arguments"])["city"]

        payload["messages"] += [
            message,
            {"role": "tool", "tool_call_id": tc["id"], "content": "25 C sunny"},
        ]
        answer, finish, _ = await post(payload)
        assert finish == "stop" and "25" in answer["content"]
        print(
            f"Cancelled stream, {pieces} tool deltas, forced calls and response by id passed"
        )

        for params, expected in [
            ({"max_tokens": 1}, 1),
            ({"max_tokens": 1, "max_completion_tokens": 3}, 3),
        ]:
            _, finish, stats = await post({**payload, **params})
            assert stats["completion_tokens"] == expected and finish == "length"
        for eos in (200001, 200008):
            response, finish, stats = await post(
                {**payload, "logit_bias": {str(eos): 100}}
            )
            assert (
                finish == "stop"
                and stats["completion_tokens"] == 1
                and response["content"] == ""
            )
        print("Length precedence and both EOS tokens passed")

        other = {
            "model": payload["model"],
            "seed": 35412,
            "max_tokens": 280,
            "messages": [
                {"role": "user", "content": "Reply with one sentence about mountains."}
            ],
            "reasoning_effort": "low",
            "temperature": 0.7,
            "top_p": 0.83,
            "top_k": 37,
            "frequency_penalty": 0.15,
            "presence_penalty": 0.08,
            "min_p": 0.02,
            "repetition_penalty": 1.05,
        }
        # A one-token attempt must not invalidate a seeded retry.
        await post({**other, "max_tokens": 1})
        answer, finish, stats = await post(other)
        assert answer["content"] and finish == "stop", finish
        msg, finish2, stats2, _ = await stream(client, other)
        assert (msg, finish2, stats2) == (answer, finish, stats)
        text = answer["content"]
        assert len(text) >= 8
        stopped, reason, _, _ = await stream(
            client, {**other, "stop": [text[2:8]]}, usage=False
        )
        assert reason == "stop" and stopped["content"] == text[:2]
        print(
            "Seeded retry, sampling overrides, stream parity, stop and usage options passed"
        )

        # Abort a long prefill right after the headers. The next job must
        # not queue behind the entire abandoned request.
        long = {
            **other,
            "messages": [{"role": "user", "content": "Chunk " * 35000}],
            "stream": True,
        }
        async with client.post(URL, json=long) as resp:
            line = await resp.content.readline()
            assert b'"assistant"' in line
        async with asyncio.timeout(12):
            _, finish, stats = await post({**other, "max_tokens": 1})
            assert finish == "length" and stats["completion_tokens"] == 1
        print("Aborted prefill and subsequent request passed")


if __name__ == "__main__":
    asyncio.run(check())
