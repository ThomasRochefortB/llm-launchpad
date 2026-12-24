"""Bidirectional OpenAI Responses API (/v1/responses) <-> Chat Completions translator.

Allows Responses-native clients (Codex CLI, OpenAI Agents SDK, etc.) to talk
reliably to any llama.cpp, vLLM, or OpenAI-compatible upstream behind the local
gateway without requiring native ``/v1/responses`` support on the serving engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
import uuid
from typing import Any

from .anthropic import extract_cached_tokens


@dataclass
class _ToolStreamState:
    item_id: str
    output_index: int
    call_id: str
    name: str
    args: list[str] = field(default_factory=list)
    added: bool = False


def _convert_content_parts(content: Any) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[dict[str, Any]] = []
    for item in content:
        if isinstance(item, str):
            parts.append({"type": "text", "text": item})
            continue
        if not isinstance(item, dict):
            continue
        itype = str(item.get("type") or "")
        if itype in {"input_text", "output_text", "text"}:
            parts.append({"type": "text", "text": str(item.get("text") or "")})
        elif itype == "input_image":
            img_url = item.get("image_url")
            if isinstance(img_url, str) and img_url:
                parts.append({"type": "image_url", "image_url": {"url": img_url}})
            elif isinstance(img_url, dict) and img_url.get("url"):
                parts.append({"type": "image_url", "image_url": {"url": str(img_url["url"])}})
        elif itype == "image_url" and item.get("image_url"):
            parts.append({"type": "image_url", "image_url": item["image_url"]})
    if not parts:
        return ""
    if len(parts) == 1 and parts[0]["type"] == "text":
        return str(parts[0]["text"])
    return parts


def _convert_input_items(raw_input: Any) -> list[dict[str, Any]]:
    if isinstance(raw_input, str):
        return [{"role": "user", "content": raw_input}]
    if not isinstance(raw_input, list):
        return []
    messages: list[dict[str, Any]] = []
    for item in raw_input:
        if isinstance(item, str):
            messages.append({"role": "user", "content": item})
            continue
        if not isinstance(item, dict):
            continue
        itype = str(item.get("type") or "")
        if itype == "function_call":
            args = item.get("arguments", "{}")
            args_str = args if isinstance(args, str) else json.dumps(args, separators=(",", ":"))
            call_obj = {
                "id": str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                "type": "function",
                "function": {
                    "name": str(item.get("name") or ""),
                    "arguments": args_str,
                },
            }
            if messages and messages[-1].get("role") == "assistant" and isinstance(messages[-1].get("tool_calls"), list):
                messages[-1]["tool_calls"].append(call_obj)
            else:
                messages.append({"role": "assistant", "content": None, "tool_calls": [call_obj]})
            continue
        if itype == "function_call_output":
            out_val = item.get("output", "")
            out_text = out_val if isinstance(out_val, str) else json.dumps(out_val, separators=(",", ":"))
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(item.get("call_id") or ""),
                    "content": out_text,
                }
            )
            continue
        if itype == "reasoning":
            continue
        role = str(item.get("role") or "user")
        if role == "developer":
            role = "system"
        messages.append({"role": role, "content": _convert_content_parts(item.get("content"))})
    return messages


def _convert_responses_tools(tools: Any) -> list[dict[str, Any]]:
    if not isinstance(tools, list):
        return []
    out: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") != "function":
            continue
        fn = tool.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            out.append({"type": "function", "function": fn})
        elif tool.get("name"):
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(tool["name"]),
                        "description": str(tool.get("description") or ""),
                        "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
                    },
                }
            )
    return out


def responses_to_chat_request(payload: dict[str, Any], *, model_id: str) -> dict[str, Any]:
    """Translate an OpenAI ``/v1/responses`` body into ``/v1/chat/completions``."""
    messages: list[dict[str, Any]] = []
    instructions = payload.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions})
    messages.extend(_convert_input_items(payload.get("input")))

    chat_body: dict[str, Any] = {
        "model": model_id,
        "messages": messages or [{"role": "user", "content": ""}],
    }
    max_tokens = payload.get("max_output_tokens")
    if max_tokens is None:
        max_tokens = payload.get("max_tokens")
    if max_tokens is not None:
        chat_body["max_tokens"] = int(max_tokens)
    if payload.get("temperature") is not None:
        chat_body["temperature"] = float(payload["temperature"])
    if payload.get("top_p") is not None:
        chat_body["top_p"] = float(payload["top_p"])
    if payload.get("stop"):
        chat_body["stop"] = payload["stop"]

    tools = _convert_responses_tools(payload.get("tools"))
    if tools:
        chat_body["tools"] = tools
        tc = payload.get("tool_choice")
        if isinstance(tc, str):
            chat_body["tool_choice"] = tc
        elif isinstance(tc, dict) and tc.get("type") == "function" and tc.get("name"):
            chat_body["tool_choice"] = {"type": "function", "function": {"name": str(tc["name"])}}

    if payload.get("stream"):
        chat_body["stream"] = True
        chat_body["stream_options"] = {"include_usage": True}
    return chat_body


def _build_usage_block(input_tokens: int, output_tokens: int, cached_tokens: int) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    if cached_tokens > 0:
        usage["input_tokens_details"] = {"cached_tokens": cached_tokens}
    return usage


def chat_to_responses_response(payload: dict[str, Any], *, requested_model: str) -> dict[str, Any]:
    """Translate a non-streaming ``/v1/chat/completions`` payload into a Responses object."""
    choices = payload.get("choices") or []
    first: dict[str, Any] = choices[0] if choices and isinstance(choices[0], dict) else {}
    raw_msg = first.get("message")
    msg: dict[str, Any] = raw_msg if isinstance(raw_msg, dict) else {}

    output_items: list[dict[str, Any]] = []
    reasoning = msg.get("reasoning_content")
    if not (isinstance(reasoning, str) and reasoning):
        reasoning = msg.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        output_items.append(
            {
                "id": f"rs_{uuid.uuid4().hex[:16]}",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": reasoning}],
            }
        )

    text = msg.get("content")
    output_text = text if isinstance(text, str) else ""
    if output_text or not msg.get("tool_calls"):
        output_items.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:16]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": output_text, "annotations": []}],
            }
        )

    for tc in msg.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}")
        args = fn.get("arguments")
        args_str = args if isinstance(args, str) else json.dumps(args or {}, separators=(",", ":"))
        output_items.append(
            {
                "id": f"fc_{uuid.uuid4().hex[:16]}",
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": str(fn.get("name") or ""),
                "arguments": args_str,
            }
        )

    raw_usage = payload.get("usage")
    usage_in: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    input_tokens = int(usage_in.get("prompt_tokens") or 0)
    output_tokens = int(usage_in.get("completion_tokens") or 0)
    cached_tokens = extract_cached_tokens(payload)
    finish_reason = str(first.get("finish_reason") or "stop").lower()
    status = "incomplete" if finish_reason == "length" else "completed"

    return {
        "id": f"resp_{uuid.uuid4().hex[:16]}",
        "object": "response",
        "created_at": int(time.time()),
        "status": status,
        "model": requested_model,
        "output": output_items,
        "output_text": output_text,
        "usage": _build_usage_block(input_tokens, output_tokens, cached_tokens),
    }


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode("utf-8")


class ResponsesStreamTranslator:
    """Incrementally translates OpenAI Chat Completions SSE into Responses API SSE."""

    def __init__(self, *, requested_model: str, response_id: str | None = None) -> None:
        self.requested_model = requested_model
        self.response_id = response_id or f"resp_{uuid.uuid4().hex[:16]}"
        self.created_at = int(time.time())
        self.started = False
        self.finished = False
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_tokens = 0
        self._finish_reason = "stop"
        self._message_item_id: str | None = None
        self._message_output_index: int | None = None
        self._text_parts: list[str] = []
        self._reasoning_parts: list[str] = []
        self._tool_states: dict[int, _ToolStreamState] = {}
        self._next_output_index = 0

    def _base_response(self, *, status: str, output: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.response_id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "model": self.requested_model,
            "output": output,
            "output_text": "".join(self._text_parts),
        }
        if status != "in_progress":
            payload["usage"] = _build_usage_block(self.input_tokens, self.output_tokens, self.cached_tokens)
        return payload

    def start_events(self) -> list[bytes]:
        if self.started:
            return []
        self.started = True
        return [_sse("response.created", {"type": "response.created", "response": self._base_response(status="in_progress", output=[])})]

    def _ensure_message_item(self) -> list[bytes]:
        if self._message_item_id is not None:
            return []
        self._message_item_id = f"msg_{uuid.uuid4().hex[:16]}"
        self._message_output_index = self._next_output_index
        self._next_output_index += 1
        item = {
            "id": self._message_item_id,
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [],
        }
        return [
            _sse(
                "response.output_item.added",
                {"type": "response.output_item.added", "output_index": self._message_output_index, "item": item},
            ),
            _sse(
                "response.content_part.added",
                {
                    "type": "response.content_part.added",
                    "item_id": self._message_item_id,
                    "output_index": self._message_output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                },
            ),
        ]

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
            self._reasoning_parts.append(reasoning)

        text = delta.get("content")
        if isinstance(text, str) and text:
            out.extend(self._ensure_message_item())
            self._text_parts.append(text)
            out.append(
                _sse(
                    "response.output_text.delta",
                    {
                        "type": "response.output_text.delta",
                        "item_id": self._message_item_id,
                        "output_index": self._message_output_index,
                        "content_index": 0,
                        "delta": text,
                    },
                )
            )

        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                tc_idx = int(tc.get("index", 0))
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                tc_id = str(tc.get("id") or "")
                tc_name = str(fn.get("name") or "")
                arg_piece = fn.get("arguments")
                arg_str = arg_piece if isinstance(arg_piece, str) else ""

                state = self._tool_states.get(tc_idx)
                if state is None:
                    item_id = f"fc_{uuid.uuid4().hex[:16]}"
                    output_index = self._next_output_index
                    self._next_output_index += 1
                    state = _ToolStreamState(
                        item_id=item_id,
                        output_index=output_index,
                        call_id=tc_id or f"call_{uuid.uuid4().hex[:12]}",
                        name=tc_name,
                    )
                    self._tool_states[tc_idx] = state
                else:
                    if tc_id and not state.call_id:
                        state.call_id = tc_id
                    if tc_name and not state.name:
                        state.name = tc_name

                if not state.added and state.name:
                    state.added = True
                    out.append(
                        _sse(
                            "response.output_item.added",
                            {
                                "type": "response.output_item.added",
                                "output_index": state.output_index,
                                "item": {
                                    "id": state.item_id,
                                    "type": "function_call",
                                    "status": "in_progress",
                                    "call_id": state.call_id,
                                    "name": state.name,
                                    "arguments": "",
                                },
                            },
                        )
                    )
                if arg_str:
                    state.args.append(arg_str)
                    if state.added:
                        out.append(
                            _sse(
                                "response.function_call_arguments.delta",
                                {
                                    "type": "response.function_call_arguments.delta",
                                    "item_id": state.item_id,
                                    "output_index": state.output_index,
                                    "delta": arg_str,
                                },
                            )
                        )

        finish_reason = choice.get("finish_reason")
        if finish_reason:
            self._finish_reason = str(finish_reason)
        return out

    def finish_events(self) -> list[bytes]:
        if self.finished:
            return []
        self.finished = True
        out = self.start_events()
        final_output: list[dict[str, Any]] = []

        if self._reasoning_parts:
            final_output.append(
                {
                    "id": f"rs_{uuid.uuid4().hex[:16]}",
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "".join(self._reasoning_parts)}],
                }
            )

        if self._message_item_id is not None and self._message_output_index is not None:
            full_text = "".join(self._text_parts)
            msg_item = {
                "id": self._message_item_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": full_text, "annotations": []}],
            }
            out.append(
                _sse(
                    "response.output_text.done",
                    {
                        "type": "response.output_text.done",
                        "item_id": self._message_item_id,
                        "output_index": self._message_output_index,
                        "content_index": 0,
                        "text": full_text,
                    },
                )
            )
            out.append(
                _sse(
                    "response.output_item.done",
                    {
                        "type": "response.output_item.done",
                        "output_index": self._message_output_index,
                        "item": msg_item,
                    },
                )
            )
            final_output.append(msg_item)

        for tc_idx in sorted(self._tool_states):
            state = self._tool_states[tc_idx]
            full_args = "".join(state.args)
            if not state.added:
                state.added = True
                out.append(
                    _sse(
                        "response.output_item.added",
                        {
                            "type": "response.output_item.added",
                            "output_index": state.output_index,
                            "item": {
                                "id": state.item_id,
                                "type": "function_call",
                                "status": "in_progress",
                                "call_id": state.call_id,
                                "name": state.name,
                                "arguments": "",
                            },
                        },
                    )
                )
                if full_args:
                    out.append(
                        _sse(
                            "response.function_call_arguments.delta",
                            {
                                "type": "response.function_call_arguments.delta",
                                "item_id": state.item_id,
                                "output_index": state.output_index,
                                "delta": full_args,
                            },
                        )
                    )
            fc_item = {
                "id": state.item_id,
                "type": "function_call",
                "status": "completed",
                "call_id": state.call_id,
                "name": state.name,
                "arguments": full_args,
            }
            out.append(
                _sse(
                    "response.function_call_arguments.done",
                    {
                        "type": "response.function_call_arguments.done",
                        "item_id": state.item_id,
                        "output_index": state.output_index,
                        "arguments": full_args,
                    },
                )
            )
            out.append(
                _sse(
                    "response.output_item.done",
                    {
                        "type": "response.output_item.done",
                        "output_index": state.output_index,
                        "item": fc_item,
                    },
                )
            )
            final_output.append(fc_item)

        status = "incomplete" if self._finish_reason.lower() == "length" else "completed"
        out.append(
            _sse(
                "response.completed",
                {"type": "response.completed", "response": self._base_response(status=status, output=final_output)},
            )
        )
        return out
