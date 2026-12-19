import json
import math
import re
import time

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from tool_calls import CallStream, schemas


def fail(message):
    raise ValueError(message)


class Chat:
    def __init__(self, path):
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json")).compile()
        self.segments = {}
        # Candidates for prefill verification, never forced assistant output.
        self.headers = {
            tools: self.tok.encode(
                f" to={recipient}<|message|>", add_special_tokens=False
            ).ids
            for tools, recipient in ((False, "self"), (True, "commentary"))
        }
        self.defaults = json.loads((path / "generation_config.json").read_text())
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )
        env.globals.update(
            strftime_now=time.strftime,
            raise_exception=fail,
            bos_token=self.tok.id_to_token(self.defaults["bos_token_id"]),
        )
        env.filters["tojson"] = lambda obj, **kw: json.dumps(
            obj, ensure_ascii=False, **kw
        )
        src = (path / "chat_template.jinja").read_text()
        src = re.sub(r"{%-? (?:end)?generation -?%}", "", src)
        self.template = env.from_string(src)
        # Glimmer's message loop uses the same macros for each turn. Reuse
        # that exact loop when the caller appends to an unchanged history.
        self.previous = self.extension = None
        macros, bos, rest = src.partition("{{- bos_token -}}")
        _, loop, body = rest.partition("{%- for message in ns.rest -%}")
        if (
            bos
            and loop
            and body.rstrip().endswith("{{- '<|start|>assistant' -}}\n{%- endif -%}")
        ):
            self.extension = env.from_string(
                macros + "{%- set ns = namespace(rest=messages) -%}" + loop + body
            )
            self.generation_prompt = self.tok.encode(
                "<|start|>assistant", add_special_tokens=False
            ).ids

    def render(self, messages, opts):
        if self.extension is None:
            return self.encode(
                self.template.render(
                    messages=messages, add_generation_prompt=True, **opts
                )
            )
        opts.setdefault("current_date", time.strftime("%Y-%m-%d"))
        # Inputs are JSON. Compare the serialized structures, including
        # object order and scalar types which dict equality can miss.
        settings = repr(opts)
        keys = [repr(m) for m in messages]
        previous = self.previous
        ids = None
        if previous is not None:
            old_settings, old_keys, old_ids = previous
            n = len(old_keys)
            if settings == old_settings and keys[:n] == old_keys:
                if n == len(keys):
                    return old_ids
                # Only an assistant message can change its terminator from
                # EOT to EOM depending on the role of the next message.
                if (
                    messages[n - 1]["role"] != "assistant"
                    or messages[n]["role"] != "assistant"
                ):
                    text = self.extension.render(
                        messages=messages[n:], add_generation_prompt=True, **opts
                    )
                    ids = old_ids[: -len(self.generation_prompt)]
                    ids.extend(self.encode(text))
        if ids is None:
            ids = self.encode(
                self.template.render(
                    messages=messages, add_generation_prompt=True, **opts
                )
            )
        if ids[-len(self.generation_prompt) :] == self.generation_prompt:
            self.previous = (settings, keys, ids)
        return ids

    def prepare(self, req):
        if not isinstance(req, dict):
            fail("Expected a JSON object")
        if req.get("n") is not None and (type(req["n"]) is not int or req["n"] != 1):
            fail("Only a single completion is supported")
        if not isinstance(req.get("stream", False), bool):
            fail("stream must be a boolean")
        options = req.get("stream_options")
        if options is not None and (
            not isinstance(options, dict)
            or not isinstance(options.get("include_usage", True), bool)
        ):
            fail("Invalid stream_options")
        if req.get("seed") is not None and (
            type(req["seed"]) is not int or not -(2**63) <= req["seed"] < 2**64
        ):
            fail("Invalid seed")
        messages = req["messages"]
        if not isinstance(messages, list) or not messages:
            fail("Expected a nonempty messages array")
        by_id = {}
        for message in messages:
            if message.get("role") not in (
                "system",
                "developer",
                "user",
                "assistant",
                "tool",
            ):
                fail("Invalid message role")
            for call in message.get("tool_calls") or []:
                f = call["function"]
                if call.get("id"):
                    by_id[call["id"]] = f["name"]
                if isinstance(f.get("arguments"), str):
                    f["arguments"] = json.loads(f["arguments"] or "{}")
                if f.get("arguments") is None:
                    f["arguments"] = {}
        # Resolve ids once, avoiding a quadratic search in the template.
        for message in messages:
            if message.get("role") == "tool" and not message.get("name"):
                name = by_id.get(message.get("tool_call_id"))
                if name:
                    message["name"] = name
        opts = dict(req.get("chat_template_kwargs") or {})
        if any(
            key in opts for key in ("messages", "add_generation_prompt", "bos_token")
        ):
            fail("Invalid chat_template_kwargs")
        for name in ["reasoning_effort", "response_format", "tools"]:
            if req.get(name) is not None:
                opts[name] = req[name]
        choice = req.get("tool_choice")
        required = []
        if choice == "none":
            opts.pop("tools", None)
        elif choice not in ("auto", None):
            available = schemas(opts.get("tools"))
            if choice == "required":
                required = list(available)
            elif isinstance(choice, dict) and choice.get("type") == "function":
                name = choice["function"]["name"]
                if name not in available:
                    fail("Unknown required tool")
                required = [name]
            if not required:
                fail("Invalid tool_choice or no tools available")
        params = self.defaults.copy()
        for name in (
            "temperature",
            "top_k",
            "top_p",
            "do_sample",
            "min_p",
            "repetition_penalty",
        ):
            if req.get(name) is not None:
                params[name] = req[name]
        if not (
            all(
                type(params.get(key, 0)) in (float, int)
                for key in ("temperature", "top_p", "min_p", "repetition_penalty")
            )
            and 0 <= params["temperature"] < float("inf")
            and 0 <= params["top_p"] <= 1
            and 0 <= params.get("min_p", 0) <= 1
            and 0 < params.get("repetition_penalty", 1) < float("inf")
            and type(params["top_k"]) is int
            and type(params["do_sample"]) is bool
        ):
            fail("Invalid sampling parameters")
        for key in ("frequency_penalty", "presence_penalty"):
            if req.get(key) is not None:
                if type(req[key]) not in (int, float) or not -2 <= req[key] <= 2:
                    fail("Penalty outside [-2,2]")
                params[key] = req[key]
        if req.get("logit_bias") is not None:
            bias = {}
            for token, value in req["logit_bias"].items():
                if (
                    not 0 <= int(token) < 202048
                    or not math.isfinite(value)
                    or not -100 <= value <= 100
                ):
                    fail("Invalid logit_bias")
                bias[int(token)] = float(value)
            params["logit_bias"] = bias
        extra_stop = req.get("stop_token_ids")
        if extra_stop is not None:
            if not isinstance(extra_stop, list) or any(
                type(t) is not int or not 0 <= t < 202048 for t in extra_stop
            ):
                fail("Invalid stop_token_ids")
            params["eos_token_id"] = set(params["eos_token_id"]).union(extra_stop)
        limit = req.get("max_completion_tokens")
        if limit is None:
            limit = req.get("max_tokens")
        if limit is None:
            limit = 16384
        if type(limit) is not int or limit < 1:
            fail("Expected a positive output limit")
        if required:
            params["required"] = [
                self.tok.encode(f" to={name}<|message|>", add_special_tokens=False).ids
                for name in required
            ]
        else:
            params["header"] = self.headers[bool(opts.get("tools"))]
        return self.render(messages, opts), limit, params

    def encode(self, prompt):
        # The model's added token is an unconditional BPE boundary. Keep
        # only the last request's segments and compare rendered text exactly.
        previous = self.segments
        current = {}
        ids = []
        for i, part in enumerate(prompt.split("<|start|>")):
            if i:
                ids.append(200022)
            tokens = previous.get(part)
            if tokens is None:
                tokens = self.tok.encode(part, add_special_tokens=False).ids
            current[part] = tokens
            ids.extend(tokens)
        self.segments = current
        return ids


def merge_delta(message, part):
    """Join OpenAI deltas, keeping each parallel invocation independent."""
    for key, value in part.items():
        if key == "tool_calls":
            calls = message.setdefault(key, [])
            for update in value:
                i = update["index"]
                if i == len(calls):
                    calls.append(
                        {
                            "id": update["id"],
                            "type": "function",
                            "function": dict(update["function"]),
                        }
                    )
                else:
                    calls[i]["function"]["arguments"] += update["function"]["arguments"]
        else:
            message[key] = message.get(key, "") + value


class Parser:
    def __init__(self, tok, req):
        self.tok = tok
        self.decoder = tok.decode_stream(skip_special_tokens=False)
        self.header = "assistant"
        self.target = None
        self.tools = schemas(
            req.get("tools")
            if req.get("tools") is not None
            else (req.get("chat_template_kwargs") or {}).get("tools")
        )
        self.disabled = req.get("tool_choice") == "none"
        self.count = 0
        self.call = None
        stops = [] if req.get("stop") is None else req["stop"]
        self.stops = [stops] if isinstance(stops, str) else stops
        if not isinstance(self.stops, list) or any(
            not isinstance(s, str) or not s for s in self.stops
        ):
            fail("Invalid stop sequences")
        self.pending = ""
        self.stopped = False

    def feed(self, token):
        if token == 200022:
            self.header = ""
            self.target = None
        elif token == 200023:
            self.target = self.header.partition("to=")[2].strip() or "user"
            if self.target not in ("self", "user", "commentary"):
                if self.disabled:
                    self.target = "user"
                    return
                self.call = CallStream(self.tools, self.count)
                return self.call.start(self.target)
        elif token == 200007:
            return self.flush()
        else:
            chunk = self.decoder.step(token)
            if chunk:
                if self.target is None:
                    self.header += chunk
                elif self.target == "self":
                    return {"reasoning_content": chunk}
                elif self.target in ("user", "commentary"):
                    text = self.pending + chunk
                    self.pending = ""
                    if self.stops:
                        end = min(
                            (text.index(s) for s in self.stops if s in text),
                            default=None,
                        )
                        if end is not None:
                            self.stopped = True
                            text = text[:end]
                        else:
                            for n in range(
                                min(len(text), max(map(len, self.stops)) - 1), 0, -1
                            ):
                                if any(s.startswith(text[-n:]) for s in self.stops):
                                    self.pending = text[-n:]
                                    text = text[:-n]
                                    break
                    if text:
                        return {"content": text}
                else:
                    result = self.call.feed(chunk)
                    self.count = self.call.index
                    return result

    def flush(self):
        self.target = None
        if self.pending:
            text, self.pending = self.pending, ""
            return {"content": text}
        self.call = None
