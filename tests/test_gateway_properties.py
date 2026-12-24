"""Property-based and concurrency invariants for the local gateway and connectors."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import time
from typing import Any
import unittest

import aiohttp
from aiohttp import web
from hypothesis import given, settings, strategies as st

from llm_launchpad.clients.connectors import connect_client
from llm_launchpad.gateway.anthropic import AnthropicStreamTranslator
from llm_launchpad.gateway.config import GatewayConfig
from llm_launchpad.gateway.server import GatewayServer
from llm_launchpad.gateway.store import GatewayRoute, GatewayStore
from scripts.verify_gateway_e2e import _bound_port, parse_anthropic_sse, validate_anthropic_sse_protocol

_SHORT_TEXT = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 _-.,\n", min_size=1, max_size=24)


@dataclass(frozen=True)
class _ExpectedStream:
    thinking: str
    text: str
    tools: dict[int, tuple[str, str, dict[str, Any]]]
    output_tokens: int


def _split_json_into_chunks(obj: dict[str, object], cuts: list[int]) -> list[str]:
    encoded = json.dumps(obj, separators=(",", ":"))
    if not cuts:
        return [encoded]
    points = sorted({c % len(encoded) for c in cuts if 0 < (c % len(encoded)) < len(encoded)})
    out: list[str] = []
    start = 0
    for pt in points:
        out.append(encoded[start:pt])
        start = pt
    out.append(encoded[start:])
    return [piece for piece in out if piece]


@st.composite
def _openai_stream_scenario(draw: st.DrawFn) -> tuple[list[dict[str, Any]], _ExpectedStream]:
    """Generate arbitrary valid OpenAI SSE chunk sequences with interleaved tools/thinking/text."""
    events: list[tuple[str, Any]] = []

    expected_thinking: list[str] = []
    expected_text: list[str] = []
    expected_tools: dict[int, tuple[str, str, dict[str, Any]]] = {}

    for _ in range(draw(st.integers(min_value=0, max_value=4))):
        piece = draw(_SHORT_TEXT)
        expected_thinking.append(piece)
        field = draw(st.sampled_from(("reasoning_content", "reasoning")))
        events.append(("reasoning", (field, piece)))

    for _ in range(draw(st.integers(min_value=0, max_value=4))):
        piece = draw(_SHORT_TEXT)
        expected_text.append(piece)
        events.append(("text", piece))

    tool_count = draw(st.integers(min_value=0, max_value=3))
    for tc_idx in range(tool_count):
        tool_id = f"call_{tc_idx}"
        tool_name = f"tool_{tc_idx}"
        payload_obj: dict[str, Any] = {"arg": draw(_SHORT_TEXT), "n": draw(st.integers(-50, 50))}
        expected_tools[tc_idx] = (tool_id, tool_name, payload_obj)
        arg_parts = _split_json_into_chunks(payload_obj, draw(st.lists(st.integers(1, 30), max_size=3)))
        for part_i, part in enumerate(arg_parts):
            events.append(("tool", (tc_idx, tool_id if part_i == 0 else None, tool_name if part_i == 0 else None, part)))

    # Group streams by source lane and interleave randomly while preserving per-lane order.
    lanes: dict[str, list[tuple[str, Any]]] = {}
    for ev in events:
        if ev[0] == "tool":
            tc_idx = int(ev[1][0])
            lanes.setdefault(f"tool_{tc_idx}", []).append(ev)
        else:
            lanes.setdefault(ev[0], []).append(ev)

    interleaved: list[tuple[str, Any]] = []
    active_keys = sorted(lanes)
    while active_keys:
        chosen = draw(st.sampled_from(active_keys))
        interleaved.append(lanes[chosen].pop(0))
        if not lanes[chosen]:
            active_keys.remove(chosen)

    chunks: list[dict[str, Any]] = []
    for kind, data in interleaved:
        if kind == "reasoning":
            field, piece = data
            chunks.append({"choices": [{"delta": {field: piece}}]})
        elif kind == "text":
            chunks.append({"choices": [{"delta": {"content": data}}]})
        else:
            tc_idx, tid, tname, partial = data
            fn: dict[str, Any] = {"arguments": partial}
            if tname is not None:
                fn["name"] = tname
            tc: dict[str, Any] = {"index": tc_idx, "function": fn}
            if tid is not None:
                tc["id"] = tid
            chunks.append({"choices": [{"delta": {"tool_calls": [tc]}}]})

    if draw(st.booleans()):
        chunks.append({"choices": [{"delta": {}}]})
    finish_reason = draw(st.sampled_from(("stop", "length", "tool_calls", None)))
    in_tok = draw(st.integers(min_value=0, max_value=1000))
    out_tok = draw(st.integers(min_value=0, max_value=1000))
    final_chunk: dict[str, Any] = {
        "choices": [{"delta": {}, **({"finish_reason": finish_reason} if finish_reason else {})}],
        "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok},
    }
    chunks.append(final_chunk)
    return chunks, _ExpectedStream(
        thinking="".join(expected_thinking),
        text="".join(expected_text),
        tools=expected_tools,
        output_tokens=out_tok,
    )


class AnthropicStreamPropertyTests(unittest.TestCase):
    @settings(max_examples=120, deadline=None)
    @given(_openai_stream_scenario())
    def test_stream_translator_satisfies_strict_anthropic_protocol_for_all_interleavings(
        self,
        scenario: tuple[list[dict[str, Any]], _ExpectedStream],
    ) -> None:
        chunks, expected = scenario
        translator = AnthropicStreamTranslator(requested_model="coder", message_id="msg_prop")
        raw_parts: list[bytes] = []
        for chunk in chunks:
            raw_parts.extend(translator.feed_openai_chunk(chunk))
        raw_parts.extend(translator.finish_events())
        self.assertEqual(translator.finish_events(), [])
        self.assertEqual(translator.feed_openai_chunk({"choices": [{"delta": {"content": "late"}}]}), [])

        frames = parse_anthropic_sse(b"".join(raw_parts).decode("utf-8"))
        validated = validate_anthropic_sse_protocol(frames)

        got_thinking = "".join(b["thinking"] for b in validated["blocks"] if b["type"] == "thinking")
        got_text = "".join(b["text"] for b in validated["blocks"] if b["type"] == "text")
        got_tools = {
            (b["id"], b["name"]): b["input"] for b in validated["blocks"] if b["type"] == "tool_use"
        }

        self.assertEqual(got_thinking, expected.thinking)
        self.assertEqual(got_text, expected.text)
        expected_tool_map = {
            (tid, tname): payload for tid, tname, payload in expected.tools.values()
        }
        self.assertEqual(got_tools, expected_tool_map)
        self.assertEqual(validated["output_tokens"], expected.output_tokens)
        if expected_tool_map:
            self.assertIn(validated["stop_reason"], {"tool_use", "max_tokens", "refusal"})


class GatewayConcurrencyAndConnectorSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_dropped_tunnel_coalesces_to_single_heal(self) -> None:
        async def _ok(request: web.Request) -> web.Response:
            await request.json()
            return web.json_response(
                {"id": "1", "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}
            )

        with tempfile.TemporaryDirectory() as tmp:
            up_app = web.Application()
            up_app.router.add_post("/v1/chat/completions", _ok)
            up_runner = web.AppRunner(up_app)
            await up_runner.setup()
            up_site = web.TCPSite(up_runner, "127.0.0.1", 0)
            await up_site.start()
            up_url = f"http://127.0.0.1:{_bound_port(up_site)}"

            heals = 0

            async def _healer(_route: GatewayRoute) -> str | None:
                nonlocal heals
                heals += 1
                await asyncio.sleep(0.05)
                return up_url

            store = GatewayStore(Path(tmp) / "gw.db")
            store.upsert_route(
                GatewayRoute(alias="vast-1", provider="vast", resource_id="r1", upstream_url="http://127.0.0.1:1", model_id="m")
            )
            gw = GatewayServer(
                GatewayConfig(host="127.0.0.1", port=0, api_key="k"),
                store,
                tunnel_healer=_healer,
                budget_sweep_interval_seconds=None,
            )
            gw_runner = web.AppRunner(gw.build_app())
            await gw_runner.setup()
            gw_site = web.TCPSite(gw_runner, "127.0.0.1", 0)
            await gw_site.start()
            gw_url = f"http://127.0.0.1:{_bound_port(gw_site)}"

            try:
                async with aiohttp.ClientSession() as session:

                    async def _call() -> int:
                        async with session.post(
                            f"{gw_url}/v1/chat/completions",
                            headers={"Authorization": "Bearer k"},
                            json={"model": "vast-1", "messages": [{"role": "user", "content": "hi"}]},
                        ) as resp:
                            return resp.status

                    statuses = await asyncio.gather(*[_call() for _ in range(5)])
            finally:
                await gw_runner.cleanup()
                await up_runner.cleanup()

            self.assertEqual(statuses, [200, 200, 200, 200, 200])
            self.assertEqual(heals, 1)

    async def test_budget_teardown_retries_after_failure_and_sweeps_idle_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = GatewayStore(Path(tmp) / "gw.db")
            store.upsert_route(
                GatewayRoute(
                    alias="idle-capped",
                    provider="vast",
                    upstream_url="http://127.0.0.1:1",
                    model_id="m",
                    hourly_cost_usd=2.0,
                    max_spend_usd=1.0,
                    registered_at=time.time() - 3600,
                )
            )
            attempts = 0

            async def _flaky(_route: GatewayRoute) -> None:
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise RuntimeError("transient API failure")

            gw = GatewayServer(
                GatewayConfig(host="127.0.0.1", port=0, api_key="k"),
                store,
                on_budget_exceeded=_flaky,
                budget_sweep_interval_seconds=0.05,
            )
            gw_runner = web.AppRunner(gw.build_app())
            await gw_runner.setup()
            try:
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    route = store.get_route("idle-capped")
                    if route is not None and not route.active:
                        break
                    await asyncio.sleep(0.03)
            finally:
                await gw_runner.cleanup()

            self.assertGreaterEqual(attempts, 2)
            final_route = store.get_route("idle-capped")
            assert final_route is not None
            self.assertFalse(final_route.active)

    def test_connectors_preserve_jsonc_and_refuse_corrupt_files_without_wiping(self) -> None:
        cfg = GatewayConfig(host="127.0.0.1", port=4100, api_key="llp-k")
        routes = [GatewayRoute(alias="coder", upstream_url="http://127.0.0.1:8000", model_id="m")]
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            claude_path = home / ".claude" / "settings.json"
            claude_path.parent.mkdir(parents=True)
            claude_path.write_text('// keep\n{"permissions": {"allow": ["Read"]},}\n', encoding="utf-8")
            connect_client("claude-code", cfg, routes, apply=True, home=home)
            parsed = json.loads(claude_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["permissions"], {"allow": ["Read"]})
            self.assertTrue(claude_path.with_suffix(".json.bak").exists())

            oc_jsonc = home / ".config" / "opencode" / "opencode.jsonc"
            oc_jsonc.parent.mkdir(parents=True)
            oc_jsonc.write_text('{\n  // comment\n  "theme": "dark",\n}\n', encoding="utf-8")
            res = connect_client("opencode", cfg, routes, apply=True, home=home)
            self.assertEqual(res.config_path, oc_jsonc)
            oc_parsed = json.loads(oc_jsonc.read_text(encoding="utf-8"))
            self.assertEqual(oc_parsed["theme"], "dark")
            self.assertTrue(oc_jsonc.with_suffix(".jsonc.bak").exists())

            corrupt_home = Path(tmp) / "corrupt"
            corrupt_claude = corrupt_home / ".claude" / "settings.json"
            corrupt_claude.parent.mkdir(parents=True)
            corrupt_claude.write_text("{broken", encoding="utf-8")
            with self.assertRaises(ValueError):
                connect_client("claude-code", cfg, routes, apply=True, home=corrupt_home)
            self.assertEqual(corrupt_claude.read_text(encoding="utf-8"), "{broken")


if __name__ == "__main__":
    unittest.main()
