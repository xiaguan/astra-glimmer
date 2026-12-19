"""Incremental ATEM tool arguments for the Glimmer text template."""

import html
import json
import re
import uuid

INVOKE = re.compile(r'<atem:invoke\b[^>]*?\bname="([^"]+)"[^>]*>')
PARAM = re.compile(r'<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*>')
END_PARAM = "</atem:parameter>"
END_CALL = "</atem:invoke>"


def schemas(tools):
    result = {}
    for entry in tools or ():
        namespace = entry.get("type") == "namespace"
        prefix = entry["name"] + "." if namespace else ""
        for member in entry["tools"] if namespace else [entry]:
            fn = member.get("function", member)
            name = fn.get("name")
            if (
                not isinstance(name, str)
                or not name
                or any(bad in name for bad in ("\r", "\n", "<|"))
            ):
                raise ValueError("Invalid tool name")
            params = fn.get("parameters") or {}
            result[prefix + name] = params.get("properties") or {}
    return result


def normalize(name, tools):
    if name not in tools and "." in name:
        short = name.rsplit(".", 1)[-1]
        matches = [n for n in tools if n.rsplit(".", 1)[-1] == short]
        if len(matches) == 1:
            return matches[0]
    return name


def encode_scalar(value):
    try:
        return json.dumps(json.loads(value), ensure_ascii=False, allow_nan=False)
    except (ValueError, RecursionError):
        return json.dumps(value, ensure_ascii=False)


def safe_end(text, marker):
    """Identify the suffix which could still be part of the closing marker."""
    start = text.rfind("<", max(0, len(text) - len(marker) + 1))
    return start if start >= 0 and marker.startswith(text[start:]) else len(text)


class CallStream:
    """Translate one recipient's body, including multiple ATEM invocations.

    Text parameter values are raw (including whitespace and ampersands).
    Attribute names are escaped by the template. Non-string parameters
    need the complete value to distinguish JSON numbers, objects and text.
    """

    def __init__(self, tools, index):
        self.tools = tools
        self.index = index
        self.buffer = ""
        self.name = None
        self.state = "invoke"
        self.first = True
        self.changes = []

    def _flush_delta(self):
        if self.changes:
            delta = {"tool_calls": self.changes}
            self.changes = []
            return delta

    def _announce(self, name):
        self.name = normalize(name, self.tools)
        self.changes.append(
            {
                "index": self.index,
                "id": "call_" + uuid.uuid4().hex,
                "type": "function",
                "function": {"name": self.name, "arguments": ""},
            }
        )

    def start(self, target):
        # Some models use a generic "tool" recipient. In that case the
        # invocation itself supplies the name.
        if target != "tool" and normalize(target, self.tools) in self.tools:
            self._announce(target)
        return self._flush_delta()

    def _write(self, text):
        if not text:
            return
        if not self.changes or self.changes[-1]["index"] != self.index:
            self.changes.append({"index": self.index, "function": {"arguments": ""}})
        self.changes[-1]["function"]["arguments"] += text

    def feed(self, text):
        self.buffer += text
        while self.buffer:
            if self.state == "invoke":
                match = INVOKE.search(self.buffer)
                if not match:
                    break
                if self.name is None:
                    self._announce(html.unescape(match[1]))
                self.first = True
                self.state = "key"
                self.buffer = self.buffer[match.end() :]
            elif self.state == "key":
                match = PARAM.search(self.buffer)
                stop = self.buffer.find(END_CALL)
                if stop >= 0 and (not match or stop < match.start()):
                    self._write("{}" if self.first else "}")
                    self.index += 1
                    self.name = None
                    self.state = "invoke"
                    self.buffer = self.buffer[stop + len(END_CALL) :]
                elif match:
                    key = html.unescape(match[1])
                    prefix = "{" if self.first else ", "
                    self.first = False
                    self._write(prefix + json.dumps(key, ensure_ascii=False) + ": ")
                    schema = self.tools.get(self.name, {}).get(key)
                    kind = schema.get("type") if isinstance(schema, dict) else None
                    if kind in ("string", ["string"]):
                        self.state = "string"
                        self._write('"')
                    else:
                        self.state = "scalar"
                    self.buffer = self.buffer[match.end() :]
                else:
                    break
            else:
                close = self.buffer.find(END_PARAM)
                if self.state == "string":
                    end = safe_end(self.buffer, END_PARAM) if close < 0 else close
                    self._write(json.dumps(self.buffer[:end], ensure_ascii=False)[1:-1])
                    if close < 0:
                        self.buffer = self.buffer[end:]
                        break
                    self._write('"')
                elif close < 0:
                    break
                else:
                    self._write(encode_scalar(self.buffer[:close]))
                self.buffer = self.buffer[close + len(END_PARAM) :]
                self.state = "key"
        return self._flush_delta()
