"""Run a local, zero-shot GSM8K regression through the chat endpoint."""

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path

import aiohttp


def answer(text):
    # Ignore thousands separators and a trailing decimal point.
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(numbers[-1]) if numbers else None


async def main(args):
    data = [json.loads(line) for line in args.data.read_text().splitlines()]
    path = Path(os.environ["MODEL_DIR"])
    url = f"http://127.0.0.1:{args.port}"
    correct = total = tokens = 0
    start = time.monotonic()
    async with aiohttp.ClientSession(url, raise_for_status=True) as client:
        for index, item in enumerate(data[: args.count]):
            prompt = (
                item["question"]
                + "\nEnd your answer with #### followed by the numeric answer."
            )
            req = {
                "model": path.name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 2048,
                "temperature": 0,
                "reasoning_effort": "medium",
                "chat_template_kwargs": {"current_date": "2026-12-19"},
            }
            async with client.post("/v1/chat/completions", json=req) as response:
                result = await response.json()
            choice = result["choices"][0]
            expected = answer(item["answer"].rsplit("####", 1)[-1])
            predicted = answer(choice["message"]["content"])
            count = result["usage"]["completion_tokens"]
            total += 1
            tokens += count
            correct += predicted == expected and choice["finish_reason"] == "stop"
            print(
                index,
                choice["finish_reason"],
                count,
                predicted,
                expected,
                f"{correct}/{total}",
                round(time.monotonic() - start, 2),
                flush=True,
            )
    print(f"Accuracy {correct}/{total} ({correct / total:.2%}), {tokens} output tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="GSM8K test.jsonl")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--port", type=int, default=8000)
    asyncio.run(main(parser.parse_args()))
