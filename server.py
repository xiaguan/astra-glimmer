import argparse
import asyncio
import json
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from aiohttp import web

from chat import Chat, Parser, merge_delta
from engine import Engine


class Service:
    def __init__(self, path):
        self.chat = Chat(path)
        self.name = path.name
        self.pool = ThreadPoolExecutor(1)
        self.engine = self.pool.submit(Engine, path).result()

    @torch.inference_mode()
    def worker(self, send, cancel, prompt, limit, params, seed):
        try:
            if seed is not None:
                torch.manual_seed(seed)
            for token in self.engine.generate(prompt, limit, params, cancel):
                send(token)
        except Exception as exc:  # noqa: BLE001 - forward worker failures
            traceback.print_exc()
            send(exc)
        finally:
            send(None)

    async def complete(self, request):
        try:
            req = await request.json(loads=json.loads)
            if req.get("model") != self.name:
                return web.json_response(
                    {"error": {"message": "Unknown model"}}, status=404
                )
            prompt, limit, params = await asyncio.to_thread(self.chat.prepare, req)
            if len(prompt) > self.engine.capacity:
                raise ValueError("Context exceeds cache capacity")
            parser = Parser(self.chat.tok, req)
        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            OverflowError,
            IndexError,
            RecursionError,
        ) as exc:
            return web.json_response({"error": {"message": str(exc)}}, status=400)
        stream = req.get("stream", False)
        base = {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "model": self.name,
            "created": int(time.time()),
            "object": "chat.completion.chunk" if stream else "chat.completion",
        }

        async def emit(**fields):
            event = json.dumps(dict(base, **fields), ensure_ascii=False)
            await response.write(f"data: {event}\n\n".encode())

        message = {"role": "assistant", "content": ""}

        async def delta(part, finish=None):
            if part is None:
                return
            if stream:
                await emit(
                    choices=[{"index": 0, "delta": part, "finish_reason": finish}]
                )
            else:
                merge_delta(message, part)

        if stream:
            response = web.StreamResponse(
                headers={
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                }
            )
            await response.prepare(request)
            await delta({"role": "assistant"})
        queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        cancel = threading.Event()
        job = self.pool.submit(
            self.worker,
            lambda t: loop.call_soon_threadsafe(queue.put_nowait, t),
            cancel,
            prompt,
            limit,
            params,
            req.get("seed"),
        )
        n = 0
        finish = "length"
        try:
            while (token := await queue.get()) is not None:
                if isinstance(token, Exception):
                    err = {"message": str(token)}
                    if not stream:
                        return web.json_response({"error": err}, status=500)
                    await emit(error=err)
                    return response
                n += 1
                if token in params["eos_token_id"]:
                    finish = "stop"
                    break
                await delta(parser.feed(token))
                if parser.stopped:
                    finish = "stop"
                    cancel.set()
                    break
            await delta(parser.flush())
            if parser.count and finish == "stop":
                finish = "tool_calls"
            usage = {
                "prompt_tokens": len(prompt),
                "completion_tokens": n,
                "total_tokens": len(prompt) + n,
            }
            if stream:
                await delta({}, finish)
                if (req.get("stream_options") or {}).get("include_usage", True):
                    await emit(choices=[], usage=usage)
                await response.write(b"data: [DONE]\n\n")
                return response
            return web.json_response(
                dict(
                    base,
                    usage=usage,
                    choices=[{"index": 0, "message": message, "finish_reason": finish}],
                )
            )
        finally:
            cancel.set()
            job.cancel()


async def health(request):
    return web.json_response({"status": "ok"})


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--model", type=Path, required=True)
    arg.add_argument("--port", type=int, default=8000)
    args = arg.parse_args()
    torch.set_num_threads(1)
    service = Service(args.model)
    app = web.Application(client_max_size=64 << 20)
    app.router.add_get("/health", health)
    app.router.add_post("/v1/chat/completions", service.complete)
    web.run_app(app, host="127.0.0.1", port=args.port, handler_cancellation=True)
