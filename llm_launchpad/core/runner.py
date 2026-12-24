"""Subprocess execution, end-to-end gateway smoke verification, and side-by-side model comparison.

Lives in ``core/`` rather than ``cli/`` to honor the CLI architecture boundary
(keeping process execution and network probing reusable from Python callers).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import os
import signal
import subprocess
import time
from typing import Any

import requests

from .tool_call_probe import verify_tool_calling


def run_command_with_env(
    command: Sequence[str],
    *,
    extra_env: Mapping[str, str],
) -> int:
    """Run a child command with injected gateway environment variables and return its exit code."""
    if not command:
        raise ValueError("Command must not be empty.")
    env = dict(os.environ)
    env.update(extra_env)
    proc = subprocess.Popen(list(command), env=env)
    try:
        return int(proc.wait())
    except KeyboardInterrupt:
        try:
            proc.send_signal(signal.SIGINT)
        except OSError:
            pass
        try:
            return int(proc.wait(timeout=5))
        except subprocess.TimeoutExpired:
            proc.kill()
            return 130


@dataclass(frozen=True)
class SmokeCheckResult:
    """Outcome of one end-to-end gateway smoke check."""

    name: str
    passed: bool
    detail: str
    latency_ms: float | None = None


def run_gateway_smoke(
    *,
    base_url: str,
    api_key: str | None,
    model: str,
    via_gateway: bool = True,
    timeout: int = 60,
) -> list[SmokeCheckResult]:
    """Run end-to-end verification of OpenAI, Anthropic, Responses, and tool-calling paths."""
    root = base_url.rstrip("/").removesuffix("/v1")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    results: list[SmokeCheckResult] = []

    # 1. GET /v1/models
    t0 = time.perf_counter()
    try:
        r = requests.get(f"{root}/v1/models", headers=headers, timeout=timeout)
        elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
        if r.status_code == 200:
            data = r.json().get("data") or []
            ids = [str(item.get("id") or "") for item in data if isinstance(item, dict)]
            ok = bool(ids) and (model in ids or len(ids) == 1)
            results.append(SmokeCheckResult("GET /v1/models", ok, f"{len(ids)} model(s): {', '.join(ids[:4])}", elapsed))
        else:
            results.append(SmokeCheckResult("GET /v1/models", False, f"HTTP {r.status_code}: {r.text[:120]}", elapsed))
    except Exception as exc:
        results.append(SmokeCheckResult("GET /v1/models", False, str(exc)))

    # 2. OpenAI streaming chat
    t0 = time.perf_counter()
    try:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with the single word: OK"}],
            "max_tokens": 16,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        chunks = 0
        text_parts: list[str] = []
        first_at: float | None = None
        with requests.post(f"{root}/v1/chat/completions", headers=headers, json=payload, stream=True, timeout=timeout) as r:
            if r.status_code != 200:
                results.append(
                    SmokeCheckResult(
                        "OpenAI streaming chat",
                        False,
                        f"HTTP {r.status_code}: {r.text[:120]}",
                        round((time.perf_counter() - t0) * 1000.0, 1),
                    )
                )
            else:
                for raw_line in r.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    line = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, bytes) else str(raw_line).strip()
                    if not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        break
                    try:
                        evt = json.loads(body)
                    except ValueError:
                        continue
                    choices = evt.get("choices") if isinstance(evt, dict) else None
                    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content") or delta.get("reasoning_content")
                        if isinstance(piece, str) and piece:
                            if first_at is None:
                                first_at = time.perf_counter()
                            chunks += 1
                            text_parts.append(piece)
                elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
                ttft = round(((first_at or time.perf_counter()) - t0) * 1000.0, 1)
                reply = "".join(text_parts).strip().replace("\n", " ")[:40]
                results.append(
                    SmokeCheckResult(
                        "OpenAI streaming chat",
                        chunks > 0,
                        f"ttft={ttft}ms, chunks={chunks}, reply={reply!r}",
                        elapsed,
                    )
                )
    except Exception as exc:
        results.append(SmokeCheckResult("OpenAI streaming chat", False, str(exc)))

    if via_gateway:
        anth_headers = {"Content-Type": "application/json"}
        if api_key:
            anth_headers["x-api-key"] = api_key

        # 3. Anthropic count_tokens
        t0 = time.perf_counter()
        try:
            r = requests.post(
                f"{root}/v1/messages/count_tokens",
                headers=anth_headers,
                json={"model": model, "messages": [{"role": "user", "content": "Hello world"}]},
                timeout=timeout,
            )
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            ok = r.status_code == 200 and isinstance(r.json().get("input_tokens"), int)
            detail = f"input_tokens={r.json().get('input_tokens')}" if ok else f"HTTP {r.status_code}: {r.text[:120]}"
            results.append(SmokeCheckResult("Anthropic count_tokens", ok, detail, elapsed))
        except Exception as exc:
            results.append(SmokeCheckResult("Anthropic count_tokens", False, str(exc)))

        # 4. Anthropic streaming messages
        t0 = time.perf_counter()
        try:
            seen_start = False
            seen_stop = False
            with requests.post(
                f"{root}/v1/messages",
                headers=anth_headers,
                json={
                    "model": model,
                    "max_tokens": 16,
                    "stream": True,
                    "messages": [{"role": "user", "content": "Say hi"}],
                },
                stream=True,
                timeout=timeout,
            ) as r:
                elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
                if r.status_code != 200:
                    results.append(SmokeCheckResult("Anthropic streaming", False, f"HTTP {r.status_code}: {r.text[:120]}", elapsed))
                else:
                    for raw_line in r.iter_lines(decode_unicode=True):
                        line = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, bytes) else str(raw_line).strip()
                        if line == "event: message_start":
                            seen_start = True
                        elif line == "event: message_stop":
                            seen_stop = True
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
                    results.append(
                        SmokeCheckResult(
                            "Anthropic streaming",
                            seen_start and seen_stop,
                            "valid message_start -> message_stop SSE" if (seen_start and seen_stop) else "incomplete SSE framing",
                            elapsed,
                        )
                    )
        except Exception as exc:
            results.append(SmokeCheckResult("Anthropic streaming", False, str(exc)))

        # 5. OpenAI Responses API translation
        t0 = time.perf_counter()
        try:
            r = requests.post(
                f"{root}/v1/responses",
                headers=headers,
                json={"model": model, "input": "Reply OK", "max_output_tokens": 16},
                timeout=timeout,
            )
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            if r.status_code == 200:
                body = r.json()
                ok = body.get("object") == "response" and body.get("status") in {"completed", "incomplete"}
                results.append(SmokeCheckResult("OpenAI Responses API", ok, f"status={body.get('status')}", elapsed))
            else:
                results.append(SmokeCheckResult("OpenAI Responses API", False, f"HTTP {r.status_code}: {r.text[:120]}", elapsed))
        except Exception as exc:
            results.append(SmokeCheckResult("OpenAI Responses API", False, str(exc)))

    # 6. Tool calling probe
    t0 = time.perf_counter()
    try:
        probe = verify_tool_calling(f"{root}/v1", model, api_key)
        elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
        if probe is None:
            results.append(SmokeCheckResult("Tool calling", False, "no response", elapsed))
        else:
            results.append(
                SmokeCheckResult(
                    "Tool calling",
                    probe.status == "passed",
                    f"{probe.status}: {probe.detail}",
                    elapsed,
                )
            )
    except Exception as exc:
        results.append(SmokeCheckResult("Tool calling", False, str(exc)))

    return results


@dataclass(frozen=True)
class CompareEntry:
    """Measured side-by-side result for one model alias on a shared prompt."""

    alias: str
    ttft_ms: float | None
    latency_ms: float | None
    tok_per_sec: float | None
    output_tokens: int
    est_cost_per_million_usd: float | None
    reply: str
    error: str = ""


def compare_endpoints(
    targets: Sequence[tuple[str, str, str | None, str, float | None]],
    *,
    prompt: str,
    system: str | None = None,
    max_tokens: int = 256,
    timeout: int = 120,
) -> list[CompareEntry]:
    """Send the same streaming prompt to multiple ``(label, base_url, api_key, model, hourly_usd)`` targets."""
    messages: list[dict[str, Any]] = []
    if system and system.strip():
        messages.append({"role": "system", "content": system.strip()})
    messages.append({"role": "user", "content": prompt})

    results: list[CompareEntry] = []
    for label, base_url, api_key, model_id, hourly_usd in targets:
        root = base_url.rstrip("/")
        if not root.endswith("/v1"):
            root = f"{root}/v1"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        started = time.perf_counter()
        first_at: float | None = None
        parts: list[str] = []
        completion_tokens = 0
        try:
            with requests.post(f"{root}/chat/completions", headers=headers, json=payload, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    line = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, bytes) else str(raw_line).strip()
                    if not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        break
                    try:
                        chunk = json.loads(body)
                    except ValueError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    usage = chunk.get("usage")
                    if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                        completion_tokens = int(usage["completion_tokens"])
                    choices = chunk.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        delta = choices[0].get("delta") or {}
                        text = delta.get("content")
                        if isinstance(text, str) and text:
                            if first_at is None:
                                first_at = time.perf_counter()
                            parts.append(text)
            ended = time.perf_counter()
            reply = "".join(parts)
            out_tok = completion_tokens or max(1, len(reply) // 4) if reply else 0
            ttft_ms = round(((first_at or ended) - started) * 1000.0, 1)
            latency_ms = round((ended - started) * 1000.0, 1)
            decode_s = max(1e-6, ended - (first_at or started))
            tps = round(out_tok / decode_s, 1) if out_tok > 0 else None
            ppm: float | None = None
            if hourly_usd is not None and tps and tps > 0:
                ppm = round((hourly_usd * 1_000_000.0) / (tps * 3600.0), 4)
            results.append(
                CompareEntry(
                    alias=label,
                    ttft_ms=ttft_ms,
                    latency_ms=latency_ms,
                    tok_per_sec=tps,
                    output_tokens=out_tok,
                    est_cost_per_million_usd=ppm,
                    reply=reply.strip(),
                )
            )
        except Exception as exc:
            results.append(
                CompareEntry(
                    alias=label,
                    ttft_ms=None,
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 1),
                    tok_per_sec=None,
                    output_tokens=0,
                    est_cost_per_million_usd=None,
                    reply="",
                    error=str(exc),
                )
            )
    return results
