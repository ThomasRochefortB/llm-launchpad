"""CLI commands for connecting developer tools and chatting with served models."""

from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path
import time
from typing import Any

import requests
import typer

from ..clients.connectors import SUPPORTED_CLIENTS, connect_client, render_shell_env
from ..gateway.config import GatewayConfig, GatewayConfigError, ensure_gateway_config
from ..gateway.store import GatewayStore


def _ensure_gateway_config_or_exit() -> GatewayConfig:
    try:
        return ensure_gateway_config()
    except GatewayConfigError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None


def run_connect_command(
    client: str | None = None,
    *,
    model: str | None = None,
    apply: bool = False,
) -> None:
    """Connect a coding agent or developer tool to the permanent local gateway."""
    cfg = _ensure_gateway_config_or_exit()
    store = GatewayStore()
    store.sync_from_connection_store()
    routes = store.list_routes(active_only=True)

    if not client:
        typer.echo(f"Gateway URL (OpenAI):    {cfg.openai_base_url}")
        typer.echo(f"Gateway URL (Anthropic): {cfg.anthropic_base_url}")
        typer.echo("")
        typer.echo("Connect a tool permanently with `launchpad connect <client> [--apply]`:")
        for name in SUPPORTED_CLIENTS:
            typer.echo(f"  - {name}")
        return

    try:
        result = connect_client(client, cfg, routes, model=model, apply=apply)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from None
    typer.echo(result.instructions)


def run_env_command(*, model: str | None = None, fish: bool = False) -> None:
    """Print shell exports for OPENAI_* and ANTHROPIC_* pointing at the local gateway."""
    cfg = _ensure_gateway_config_or_exit()
    typer.echo(render_shell_env(cfg, model=model, fish=fish))


def _encode_image_part(image_path: Path) -> dict[str, Any]:
    if not image_path.exists() or not image_path.is_file():
        raise ValueError(f"Image file not found: {image_path}")
    mime, _ = mimetypes.guess_type(str(image_path))
    media_type = mime or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}"}}


def send_chat_turn(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    api_key: str | None = None,
    stream: bool = True,
    show_thinking: bool = False,
    max_tokens: int | None = None,
    timeout: int = 180,
) -> tuple[str, dict[str, Any]]:
    """Send one OpenAI chat turn and print tokens as they stream."""
    root = base_url.rstrip("/")
    if not root.endswith("/v1"):
        root = f"{root}/v1"
    url = f"{root}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if max_tokens is not None and max_tokens > 0:
        payload["max_tokens"] = max_tokens

    started = time.perf_counter()
    first_token_at: float | None = None
    content_parts: list[str] = []
    thinking_parts: list[str] = []
    completion_tokens = 0
    prompt_tokens = 0

    if not stream:
        response = requests.post(url, json=payload, headers=headers, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        msg = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
        reasoning = str(msg.get("reasoning_content") or "")
        text = str(msg.get("content") or "")
        if show_thinking and reasoning:
            typer.echo(f"[thinking]\n{reasoning}\n[/thinking]")
        typer.echo(text)
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return text, {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "ttft_ms": round(elapsed_ms, 1),
            "latency_ms": round(elapsed_ms, 1),
            "tok_per_sec": round(completion_tokens / max(1e-6, elapsed_ms / 1000.0), 1) if completion_tokens else None,
        }

    in_thinking = False
    with requests.post(url, json=payload, headers=headers, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = (
                raw_line.decode("utf-8", errors="replace").strip()
                if isinstance(raw_line, bytes)
                else str(raw_line).strip()
            )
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
            if isinstance(usage, dict):
                if isinstance(usage.get("prompt_tokens"), int):
                    prompt_tokens = int(usage["prompt_tokens"])
                if isinstance(usage.get("completion_tokens"), int):
                    completion_tokens = int(usage["completion_tokens"])
            choices = chunk.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                continue
            delta = choices[0].get("delta")
            if not isinstance(delta, dict):
                continue
            reasoning = delta.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                thinking_parts.append(reasoning)
                if show_thinking:
                    if not in_thinking:
                        typer.echo("[thinking] ", nl=False)
                        in_thinking = True
                    typer.echo(reasoning, nl=False)
            text = delta.get("content")
            if isinstance(text, str) and text:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                if in_thinking:
                    typer.echo("\n[/thinking]")
                    in_thinking = False
                content_parts.append(text)
                typer.echo(text, nl=False)
    typer.echo("")
    ended = time.perf_counter()
    reply = "".join(content_parts)
    approx_tokens = completion_tokens or max(1, len(reply + "".join(thinking_parts)) // 4) if (reply or thinking_parts) else 0
    ttft_ms = round(((first_token_at or ended) - started) * 1000.0, 1)
    decode_s = max(1e-6, ended - (first_token_at or started))
    tps = round(approx_tokens / decode_s, 1) if approx_tokens else None
    return reply, {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": approx_tokens,
        "ttft_ms": ttft_ms,
        "latency_ms": round((ended - started) * 1000.0, 1),
        "tok_per_sec": tps,
    }


def run_chat_command(
    model: str | None = None,
    *,
    prompt: str | None = None,
    system: str | None = None,
    image: Path | None = None,
    server_url: str | None = None,
    api_key: str | None = None,
    stream: bool = True,
    show_thinking: bool = False,
    max_tokens: int | None = None,
) -> None:
    """Interactive terminal chat or single-shot prompt test against a served model."""
    resolved_url = (server_url or "").strip()
    resolved_key = (api_key or "").strip() or None
    resolved_model = (model or "").strip()

    if not resolved_url:
        cfg = _ensure_gateway_config_or_exit()
        store = GatewayStore()
        store.sync_from_connection_store()
        route = store.resolve_route(resolved_model or "default")
        if route is None:
            active = [r.alias for r in store.list_routes(active_only=True)]
            hint = f"Active models: {', '.join(active)}" if active else "No active models; deploy one with `launchpad up`."
            typer.echo(f"Error: could not resolve model {resolved_model or 'default'!r}. {hint}", err=True)
            raise typer.Exit(code=1)
        from ..gateway.daemon import probe_gateway_health

        if probe_gateway_health(cfg) is not None:
            resolved_url = cfg.openai_base_url
            resolved_key = cfg.api_key
            resolved_model = route.alias
        else:
            # Talk directly to the upstream endpoint when the gateway isn't running.
            resolved_url = route.upstream_url
            resolved_key = route.upstream_api_key or None
            resolved_model = route.model_id
    elif not resolved_model:
        resolved_model = "default"

    messages: list[dict[str, Any]] = []
    if system and system.strip():
        messages.append({"role": "system", "content": system.strip()})

    def _build_user_message(text: str, img: Path | None = None) -> dict[str, Any]:
        if img is None:
            return {"role": "user", "content": text}
        return {"role": "user", "content": [{"type": "text", "text": text}, _encode_image_part(img)]}

    if prompt is not None:
        try:
            messages.append(_build_user_message(prompt, image))
            _, stats = send_chat_turn(
                base_url=resolved_url,
                model=resolved_model,
                messages=messages,
                api_key=resolved_key,
                stream=stream,
                show_thinking=show_thinking,
                max_tokens=max_tokens,
            )
            tps_part = f" · {stats['tok_per_sec']} tok/s" if stats.get("tok_per_sec") else ""
            typer.echo(
                f"\n(ttft={stats['ttft_ms']}ms{tps_part}, out={stats['completion_tokens']} tok)",
                err=True,
            )
        except Exception as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from None
        return

    typer.echo(f"Chatting with {resolved_model} via {resolved_url} (type /quit to exit, /clear to reset).")
    pending_image = image
    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo("")
            break
        if not user_input:
            continue
        if user_input in {"/quit", "/exit", "exit", "quit"}:
            break
        if user_input == "/clear":
            messages = [m for m in messages if m["role"] == "system"]
            typer.echo("(conversation cleared)")
            continue
        try:
            messages.append(_build_user_message(user_input, pending_image))
            pending_image = None
            reply, stats = send_chat_turn(
                base_url=resolved_url,
                model=resolved_model,
                messages=messages,
                api_key=resolved_key,
                stream=stream,
                show_thinking=show_thinking,
                max_tokens=max_tokens,
            )
            messages.append({"role": "assistant", "content": reply})
            tps_part = f" · {stats['tok_per_sec']} tok/s" if stats.get("tok_per_sec") else ""
            typer.echo(f"(ttft={stats['ttft_ms']}ms{tps_part}, out={stats['completion_tokens']} tok)", err=True)
        except Exception as exc:
            typer.echo(f"Error: {exc}", err=True)
