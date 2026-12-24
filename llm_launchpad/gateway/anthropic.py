"""Bidirectional Anthropic Messages API <-> OpenAI Chat Completions translator.

Allows Anthropic-native developer tools (notably Claude Code) to talk directly
to any OpenAI-compatible llama.cpp or vLLM deployment behind the local gateway,
including streaming SSE, structured tool calling, thinking blocks, and images.
"""

from __future__ import annotations

import json
import uuid
from typing import Any


def _extract_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
        return "\n".join(part for part in parts if part)
    return ""


def _convert_image_block(block: dict[str, Any]) -> dict[str, Any] | None:
    source = block.get("source")
    if not isinstance(source, dict):
        return None
    kind = source.get("type")
    if kind == "base64":
        media_type = str(source.get("media_type") or "image/png")
        data = str(source.get("data") or "")
        return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}}
    if kind == "url" and source.get("url"):
        return {"type": "image_url", "image_url": {"url": str(source["url"])}}
    return None


def extract_cached_tokens(payload: dict[str, Any]) -> int:
    """Extract KV prefix-cache hit tokens from OpenAI/vLLM/llama.cpp usage payloads."""
    usage = payload.get("usage")
    if isinstance(usage, dict):
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            raw = details.get("cached_tokens")
            if isinstance(raw, int) and raw > 0:
                return raw
        for key in ("cached_tokens", "cache_read_input_tokens"):
            raw = usage.get(key)
            if isinstance(raw, int) and raw > 0:
                return raw
    timings = payload.get("timings")
    if isinstance(timings, dict):
        cache_n = timings.get("cache_n")
        if isinstance(cache_n, int) and cache_n > 0:
            return cache_n
    return 0


def estimate_anthropic_input_tokens(payload: dict[str, Any]) -> int:
    """Fast local input-token estimate for ``POST /v1/messages/count_tokens``.

    Covers system prompts, multi-turn text/thinking/tool_use/tool_result blocks,
    image attachments, and tool JSON schemas without needing an upstream round trip.
    """
    char_count = 0
    image_count = 0
    framing_tokens = 3

    system_text = _extract_text_blocks(payload.get("system"))
    if system_text:
        char_count += len(system_text)
        framing_tokens += 4

    for msg in payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        framing_tokens += 4
        content = msg.get("content")
        if isinstance(content, str):
            char_count += len(content)
            continue
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, str):
                char_count += len(block)
                continue
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                char_count += len(str(block.get("text") or ""))
            elif btype == "thinking":
                char_count += len(str(block.get("thinking") or ""))
            elif btype == "image":
                image_count += 1
            elif btype == "tool_use":
                char_count += len(str(block.get("name") or ""))
                char_count += len(json.dumps(block.get("input", {}), separators=(",", ":")))
                framing_tokens += 6
            elif btype == "tool_result":
                inner = block.get("content")
                if isinstance(inner, str):
                    char_count += len(inner)
                elif isinstance(inner, list):
                    for part in inner:
                        if isinstance(part, dict) and part.get("type") == "image":
                            image_count += 1
                        elif isinstance(part, dict) and part.get("type") == "text":
                            char_count += len(str(part.get("text") or ""))
                        elif isinstance(part, str):
                            char_count += len(part)
                elif inner is not None:
                    char_count += len(json.dumps(inner, separators=(",", ":")))
                framing_tokens += 4

    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        char_count += len(json.dumps(tools, separators=(",", ":")))
        framing_tokens += 8 * len(tools)

    text_tokens = (char_count + 3) // 4
    return max(1, text_tokens + framing_tokens + image_count * 1024)


def _convert_message(message: dict[str, Any]) -> list[dict[str, Any]]:
    role = str(message.get("role") or "user")
    content = message.get("content")
    if isinstance(content, str):
        return [{"role": role, "content": content}]
    if not isinstance(content, list):
        return [{"role": role, "content": ""}]

    if role == "user":
        tool_results: list[dict[str, Any]] = []
        user_parts: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "tool_result":
                raw_tool_content = block.get("content")
                tool_text = _extract_text_blocks(raw_tool_content)
                if isinstance(raw_tool_content, list):
                    for part in raw_tool_content:
                        if isinstance(part, dict) and part.get("type") == "image":
                            converted_img = _convert_image_block(part)
                            if converted_img is not None:
                                user_parts.append(converted_img)
                if not tool_text and raw_tool_content is not None and not isinstance(raw_tool_content, (str, list)):
                    tool_text = json.dumps(raw_tool_content)
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(block.get("tool_use_id") or ""),
                        "content": tool_text,
                    }
                )
            elif btype == "text":
                user_parts.append({"type": "text", "text": str(block.get("text") or "")})
            elif btype == "image":
                converted = _convert_image_block(block)
                if converted is not None:
                    user_parts.append(converted)

        out: list[dict[str, Any]] = list(tool_results)
        if user_parts:
            if len(user_parts) == 1 and user_parts[0]["type"] == "text":
                out.append({"role": "user", "content": user_parts[0]["text"]})
            else:
                out.append({"role": "user", "content": user_parts})
        return out or [{"role": "user", "content": ""}]

    if role == "assistant":
        texts: list[str] = []
        thinkings: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                texts.append(str(block.get("text") or ""))
            elif btype == "thinking":
                thought = str(block.get("thinking") or "")
                if thought:
                    thinkings.append(thought)
            elif btype == "tool_use":
                args = block.get("input", {})
                args_str = args if isinstance(args, str) else json.dumps(args, separators=(",", ":"))
                tool_calls.append(
                    {
                        "id": str(block.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {
                            "name": str(block.get("name") or ""),
                            "arguments": args_str,
                        },
                    }
                )
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": "".join(texts) or None}
        if thinkings:
            assistant_msg["reasoning_content"] = "\n".join(thinkings)
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        if assistant_msg["content"] is None and not tool_calls:
            assistant_msg["content"] = ""
        return [assistant_msg]

    return [{"role": role, "content": _extract_text_blocks(content)}]


def _convert_tool_choice(choice: Any) -> Any:
    if not isinstance(choice, dict):
        return None
    ctype = choice.get("type")
    if ctype == "auto":
        return "auto"
    if ctype == "any":
        return "required"
    if ctype == "none":
        return "none"
    if ctype == "tool" and choice.get("name"):
        return {"type": "function", "function": {"name": str(choice["name"])}}
    return None


def anthropic_to_openai_request(payload: dict[str, Any], *, model_id: str) -> dict[str, Any]:
    """Translate an Anthropic ``/v1/messages`` JSON body into OpenAI chat completions."""
    messages: list[dict[str, Any]] = []
    system_text = _extract_text_blocks(payload.get("system"))
    if system_text:
        messages.append({"role": "system", "content": system_text})
    for raw_msg in payload.get("messages") or []:
        if isinstance(raw_msg, dict):
            messages.extend(_convert_message(raw_msg))

    openai_body: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
    }
    if "max_tokens" in payload and payload["max_tokens"] is not None:
        openai_body["max_tokens"] = int(payload["max_tokens"])
    if "temperature" in payload and payload["temperature"] is not None:
        openai_body["temperature"] = float(payload["temperature"])
    if "top_p" in payload and payload["top_p"] is not None:
        openai_body["top_p"] = float(payload["top_p"])
    if payload.get("stop_sequences"):
        openai_body["stop"] = list(payload["stop_sequences"])

    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        openai_tools: list[dict[str, Any]] = []
        for tool in tools:
            if not isinstance(tool, dict) or not tool.get("name"):
                continue
            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(tool["name"]),
                        "description": str(tool.get("description") or ""),
                        "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
                    },
                }
            )
        if openai_tools:
            openai_body["tools"] = openai_tools
            converted_choice = _convert_tool_choice(payload.get("tool_choice"))
            if converted_choice is not None:
                openai_body["tool_choice"] = converted_choice

    stream = bool(payload.get("stream"))
    if stream:
        openai_body["stream"] = True
        openai_body["stream_options"] = {"include_usage": True}
    return openai_body


def map_stop_reason(finish_reason: str | None) -> str:
    """Map OpenAI ``finish_reason`` values to Anthropic ``stop_reason``."""
    return {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
        "function_call": "tool_use",
        "content_filter": "refusal",
    }.get((finish_reason or "").strip().lower(), "end_turn")


def _parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return {}


def openai_to_anthropic_response(payload: dict[str, Any], *, requested_model: str) -> dict[str, Any]:
    """Translate a non-streaming OpenAI chat completion into an Anthropic Message."""
    choices = payload.get("choices") or []
    first: dict[str, Any] = choices[0] if choices and isinstance(choices[0], dict) else {}
    raw_message = first.get("message")
    message: dict[str, Any] = raw_message if isinstance(raw_message, dict) else {}
    content_blocks: list[dict[str, Any]] = []

    reasoning = message.get("reasoning_content")
    if not (isinstance(reasoning, str) and reasoning):
        reasoning = message.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        content_blocks.append({"type": "thinking", "thinking": reasoning})

    text = message.get("content")
    if isinstance(text, str) and text:
        content_blocks.append({"type": "text", "text": text})

    tool_calls = message.get("tool_calls") or []
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            content_blocks.append(
                {
                    "type": "tool_use",
                    "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                    "name": str(fn.get("name") or ""),
                    "input": _parse_tool_arguments(fn.get("arguments")),
                }
            )

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    raw_usage = payload.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    input_tokens = int(usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or 0)
    cached_tokens = extract_cached_tokens(payload)
    stop_reason = map_stop_reason(first.get("finish_reason"))
    if any(block["type"] == "tool_use" for block in content_blocks) and stop_reason == "end_turn":
        stop_reason = "tool_use"

    usage_block: dict[str, int] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
    if cached_tokens > 0:
        usage_block["cache_read_input_tokens"] = cached_tokens

    return {
        "id": str(payload.get("id") or f"msg_{uuid.uuid4().hex[:16]}"),
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage_block,
    }


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode("utf-8")


class AnthropicStreamTranslator:
    """Incrementally converts OpenAI chat completion SSE chunks into Anthropic SSE.

    Enforces Anthropic's strict single-active-content-block state machine:
    ``message_start -> (content_block_start(i) -> matching deltas(i) ->
    content_block_stop(i))* -> message_delta -> message_stop``.
    The first tool call streams live once its function name arrives; any
    interleaved parallel tool calls or late post-tool text/thinking deltas are
    buffered and emitted as clean sequential blocks on finish so no two blocks
    ever overlap.
    """

    def __init__(self, *, requested_model: str, message_id: str | None = None) -> None:
        self.requested_model = requested_model
        self.message_id = message_id or f"msg_{uuid.uuid4().hex[:16]}"
        self.started = False
        self.finished = False
        self._next_block_index = 0
        self._active_kind: str | None = None  # "thinking" | "text" | "tool_use" | None
        self._active_index: int | None = None
        self._active_tool_openai_idx: int | None = None
        self._emitted_tool_count = 0
        self._buffered_tools: dict[int, dict[str, Any]] = {}
        self._deferred_tail: list[tuple[str, str]] = []  # ("thinking" | "text", piece)
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_tokens = 0
        self._stop_reason = "end_turn"

    def start_events(self) -> list[bytes]:
        if self.started:
            return []
        self.started = True
        return [
            _sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": self.message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": self.requested_model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": self.input_tokens, "output_tokens": 0},
                    },
                },
            )
        ]

    def _close_active_block(self) -> list[bytes]:
        if self._active_index is None:
            return []
        idx = self._active_index
        self._active_index = None
        self._active_kind = None
        self._active_tool_openai_idx = None
        return [_sse("content_block_stop", {"type": "content_block_stop", "index": idx})]

    def _open_text_or_thinking(self, kind: str) -> list[bytes]:
        out = self._close_active_block()
        idx = self._next_block_index
        self._next_block_index += 1
        self._active_kind = kind
        self._active_index = idx
        block = {"type": "thinking", "thinking": ""} if kind == "thinking" else {"type": "text", "text": ""}
        out.append(_sse("content_block_start", {"type": "content_block_start", "index": idx, "content_block": block}))
        return out

    def _open_tool_block(self, tc_idx: int, tool_id: str, tool_name: str) -> list[bytes]:
        out = self._close_active_block()
        idx = self._next_block_index
        self._next_block_index += 1
        self._active_kind = "tool_use"
        self._active_index = idx
        self._active_tool_openai_idx = tc_idx
        self._emitted_tool_count += 1
        out.append(
            _sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": tool_id or f"toolu_{uuid.uuid4().hex[:12]}",
                        "name": tool_name,
                        "input": {},
                    },
                },
            )
        )
        return out

    def _emit_delta(self, kind: str, text: str) -> bytes:
        assert self._active_index is not None
        if kind == "thinking":
            delta: dict[str, Any] = {"type": "thinking_delta", "thinking": text}
        elif kind == "text":
            delta = {"type": "text_delta", "text": text}
        else:
            delta = {"type": "input_json_delta", "partial_json": text}
        return _sse("content_block_delta", {"type": "content_block_delta", "index": self._active_index, "delta": delta})

    def feed_openai_chunk(self, chunk: dict[str, Any]) -> list[bytes]:
        if self.finished:
            return []
        out = self.start_events()
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            if isinstance(usage.get("prompt_tokens"), int):
                self.input_tokens = int(usage["prompt_tokens"])
            if isinstance(usage.get("completion_tokens"), int):
                self.output_tokens = int(usage["completion_tokens"])
        cached = extract_cached_tokens(chunk)
        if cached > 0:
            self.cached_tokens = cached

        choices = chunk.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return out
        choice = choices[0]
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}

        reasoning = delta.get("reasoning_content")
        if not (isinstance(reasoning, str) and reasoning):
            reasoning = delta.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            if self._active_kind == "tool_use" or self._buffered_tools:
                self._deferred_tail.append(("thinking", reasoning))
            else:
                if self._active_kind != "thinking":
                    out.extend(self._open_text_or_thinking("thinking"))
                out.append(self._emit_delta("thinking", reasoning))

        text = delta.get("content")
        if isinstance(text, str) and text:
            if self._active_kind == "tool_use" or self._buffered_tools:
                self._deferred_tail.append(("text", text))
            else:
                if self._active_kind != "text":
                    out.extend(self._open_text_or_thinking("text"))
                out.append(self._emit_delta("text", text))

        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                tc_idx = int(tc.get("index", 0))
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                tc_id = str(tc.get("id") or "")
                tc_name = str(fn.get("name") or "")
                partial_args = fn.get("arguments")
                arg_piece = partial_args if isinstance(partial_args, str) else ""

                if self._active_kind == "tool_use" and self._active_tool_openai_idx == tc_idx:
                    if arg_piece:
                        out.append(self._emit_delta("tool_use", arg_piece))
                    continue

                if (
                    self._active_kind != "tool_use"
                    and tc_idx not in self._buffered_tools
                    and not self._buffered_tools
                    and tc_name
                ):
                    out.extend(self._open_tool_block(tc_idx, tc_id, tc_name))
                    if arg_piece:
                        out.append(self._emit_delta("tool_use", arg_piece))
                    continue

                entry = self._buffered_tools.setdefault(tc_idx, {"id": "", "name": "", "args": []})
                if tc_id and not entry["id"]:
                    entry["id"] = tc_id
                if tc_name and not entry["name"]:
                    entry["name"] = tc_name
                if arg_piece:
                    entry["args"].append(arg_piece)

        finish_reason = choice.get("finish_reason")
        if finish_reason:
            self._stop_reason = map_stop_reason(str(finish_reason))
        return out

    def finish_events(self) -> list[bytes]:
        if self.finished:
            return []
        self.finished = True
        out = self.start_events()
        out.extend(self._close_active_block())

        for tc_idx in sorted(self._buffered_tools):
            entry = self._buffered_tools[tc_idx]
            out.extend(self._open_tool_block(tc_idx, str(entry["id"]), str(entry["name"])))
            for piece in entry["args"]:
                if piece:
                    out.append(self._emit_delta("tool_use", piece))
            out.extend(self._close_active_block())
        self._buffered_tools.clear()

        for kind, piece in self._deferred_tail:
            if not piece:
                continue
            if self._active_kind != kind:
                out.extend(self._open_text_or_thinking(kind))
            out.append(self._emit_delta(kind, piece))
        self._deferred_tail.clear()
        out.extend(self._close_active_block())

        stop_reason = "tool_use" if self._emitted_tool_count > 0 and self._stop_reason == "end_turn" else self._stop_reason
        delta_usage: dict[str, int] = {"output_tokens": self.output_tokens}
        if self.cached_tokens > 0:
            delta_usage["cache_read_input_tokens"] = self.cached_tokens
        out.append(
            _sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": delta_usage,
                },
            )
        )
        out.append(_sse("message_stop", {"type": "message_stop"}))
        return out
