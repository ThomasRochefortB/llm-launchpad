"""Built-in async OpenAI streaming benchmark and summary reporting."""

from __future__ import annotations

import asyncio
import csv
from dataclasses import asdict
from datetime import datetime, UTC
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import sys
import time
from typing import Any
from collections.abc import Iterable

import aiohttp

from ..protocol.enums import BackendType, ComputeProvider
from ..protocol.models import (
    BenchmarkConcurrencyResult,
    BenchmarkConfig,
    BenchmarkRunSummary,
    EndpointInfo,
)
from .config import SETTINGS_DIR
from .coerce import optional_float
from .diagnostics import log_exception
from .naming import default_llamacpp_served_model_name, default_served_model_name, slugify_instance_name
from .shutdown import is_shutting_down

DEFAULT_CONCURRENCY = [1, 2, 4, 8]
DEFAULT_INPUT_TOKENS = 550
DEFAULT_OUTPUT_TOKENS = 128
DEFAULT_TOKENIZER = "gpt2"
DEFAULT_RANDOM_SEED = 42
DEFAULT_REQUEST_TIMEOUT_SECONDS = 300
BENCHMARKS_DIR = SETTINGS_DIR / "benchmarks"
SUMMARY_FILENAME = "benchmark_summary.json"
BENCHMARK_UNAVAILABLE_REASON = (
    "AIPerf CLI is optional and not installed; Launchpad uses its built-in "
    "async streaming benchmark by default."
)

# Each concurrency level runs a warmup phase followed by the timed phase.
# Only the timed phase scores, so cold-start prefill never distorts rates.
BENCHMARK_WARMUP_FRACTION = 0.2
MIN_REQUESTS_FOR_P95 = 20

METRIC_KEYS = (
    "output_token_throughput",
    "single_stream_tok_s",
    "request_throughput",
    "request_count",
    "time_to_first_token_avg",
    "time_to_first_token_p50",
    "time_to_first_token_p90",
    "time_to_first_token_p99",
    "inter_token_latency_avg",
    "inter_token_latency_p90",
    "request_latency_avg",
    "request_latency_p90",
    "request_latency_p99",
    "effective_cost_per_million_tokens",
)

_METRIC_ALIASES = {
    "output_token_throughput": (
        "outputtokenthroughput",
        "outputtokenthroughputtokenssec",
        "outputtokenthroughputtokenspersec",
    ),
    "request_throughput": (
        "requestthroughput",
        "requestthroughputrequestssec",
        "requestthroughputrequestspersec",
    ),
    "request_count": ("requestcount", "requestcountrequests"),
    "time_to_first_token": (
        "timetofirsttoken",
        "ttft",
        "timetofirstoutputtoken",
    ),
    "inter_token_latency": ("intertokenlatency", "itl"),
    "request_latency": ("requestlatency", "latency"),
}


def parse_concurrency_values(value: str | Iterable[int] | None) -> list[int]:
    """Parse a comma/space separated concurrency list into positive integers."""
    if value is None:
        return list(DEFAULT_CONCURRENCY)
    if isinstance(value, str):
        parts = [part for part in re.split(r"[\s,]+", value.strip()) if part]
    else:
        parts = [str(item) for item in value]
    values: list[int] = []
    for part in parts:
        try:
            parsed = int(part)
        except ValueError as exc:
            raise ValueError(f"Invalid concurrency value: {part!r}") from exc
        if parsed < 1:
            raise ValueError("Concurrency values must be >= 1.")
        if parsed not in values:
            values.append(parsed)
    if not values:
        raise ValueError("At least one concurrency value is required.")
    return values


def request_count_for_concurrency(concurrency: int, override: int | None = None) -> int:
    """Return the default or overridden request count for a concurrency run."""

    return benchmark_request_count(concurrency, override)


def aiperf_cli_path() -> str | None:
    """Resolve the AIPerf CLI, preferring the active environment's scripts dir."""
    candidates = [
        Path(sys.prefix) / "bin" / "aiperf",
        Path(sys.prefix) / "Scripts" / "aiperf.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return shutil.which("aiperf")


def normalize_aiperf_url(server_url: str) -> str:
    """Return the endpoint root URL expected by AIPerf."""
    text = (server_url or "").strip().rstrip("/")
    if text.endswith("/v1"):
        return text[: -len("/v1")].rstrip("/")
    return text


def default_benchmark_run_dir(app_name: str, now: datetime | None = None) -> Path:
    """Build the default benchmark run directory for an app."""
    timestamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    safe_app_name = slugify_instance_name(app_name or "endpoint")
    return BENCHMARKS_DIR / safe_app_name / timestamp


def benchmark_config_from_endpoint(
    row: EndpointInfo | None,
    *,
    backend: BackendType,
    username: str = "",
    app_name: str | None = None,
    instance_name: str | None = None,
    server_url: str | None = None,
    model_name: str | None = None,
    concurrency: list[int] | None = None,
    request_count: int | None = None,
    input_tokens: int = DEFAULT_INPUT_TOKENS,
    output_tokens: int = DEFAULT_OUTPUT_TOKENS,
    tokenizer: str = DEFAULT_TOKENIZER,
    request_timeout_seconds: int = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    output_dir: str | None = None,
    aiperf_args: list[str] | None = None,
    provider: ComputeProvider | None = None,
    api_key: str | None = None,
) -> BenchmarkConfig:
    """Create a benchmark config from a Modal row and explicit overrides."""
    resolved_app_name = (app_name or (row.name if row else "") or "").strip()
    resolved_instance = (instance_name or (row.instance_name if row else "") or "").strip() or None
    resolved_url = (server_url or (row.web_url if row else "") or "").strip()
    resolved_provider = provider or (row.provider if row else ComputeProvider.MODAL)
    if (
        not resolved_url
        and resolved_provider == ComputeProvider.MODAL
        and username.strip()
        and resolved_app_name
    ):
        from .backend import ModalBackend

        resolved_url = ModalBackend.default_server_url(username.strip(), app_name=resolved_app_name)

    resolved_model = (model_name or "").strip()
    if not resolved_model and row is not None:
        if backend == BackendType.VLLM:
            resolved_model = (
                (row.served_model_name or "").strip()
                or default_served_model_name(row.model_name)
            )
        else:
            resolved_model = (
                (row.served_model_name or "").strip()
                or default_llamacpp_served_model_name(row.repo_id, row.quant)
            )
    if not resolved_model:
        resolved_model = "default" if backend == BackendType.LLAMACPP else "llm"

    return BenchmarkConfig(
        backend=backend,
        provider=resolved_provider,
        app_name=resolved_app_name or None,
        instance_name=resolved_instance,
        server_url=normalize_aiperf_url(resolved_url),
        model_name=resolved_model,
        concurrency=concurrency or list(DEFAULT_CONCURRENCY),
        request_count=request_count,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        tokenizer=(tokenizer or DEFAULT_TOKENIZER).strip() or DEFAULT_TOKENIZER,
        request_timeout_seconds=request_timeout_seconds,
        output_dir=output_dir,
        aiperf_args=list(aiperf_args or []),
        api_key=api_key or (row.endpoint_api_key if row else None),
        hourly_cost_usd=row.hourly_cost_usd if row else None,
    )


def merge_cached_benchmark_connections(rows: list[EndpointInfo]) -> None:
    """Hydrate benchmark rows from the shared connection store.

    This used to be a second, weaker copy of that merge. It had no resource-id
    or URL conflict checks, and no Vast guard, so it handed a benchmark the
    loopback port of a rental whose SSH tunnel had since closed -- a port the
    local machine may well have reassigned to something else.
    """
    from .connection_store import merge_connections

    merge_connections(
        rows,
        SETTINGS_DIR / "deployment_connection_summaries.json",
        SETTINGS_DIR / "storage_snapshot.json",
        persist_backfill=False,
    )


def build_aiperf_command(
    config: BenchmarkConfig,
    *,
    concurrency: int,
    artifact_dir: Path,
    executable: str = "aiperf",
) -> list[str]:
    """Build the AIPerf profile command for one concurrency value.

    Request counts are sized so the timed phase (after the warmup fraction)
    still holds enough samples for tail percentiles: small concurrencies get
    at least ``MIN_REQUESTS_FOR_P95`` timed requests rather than the raw
    ``concurrency * 4`` minimum.
    """
    if not (config.server_url or "").strip():
        raise ValueError("Benchmark target server URL is required.")
    if not (config.model_name or "").strip():
        raise ValueError("Benchmark target model name is required.")

    total_requests = benchmark_request_count(concurrency, config.request_count)
    cmd = [
        executable,
        "profile",
        "--model",
        str(config.model_name),
        "--url",
        normalize_aiperf_url(str(config.server_url)),
        "--endpoint-type",
        "chat",
        "--streaming",
        "--use-legacy-max-tokens",
        "--tokenizer",
        config.tokenizer,
        "--ui",
        "none",
        "--no-server-metrics",
        "--export-level",
        "summary",
        "--prompt-input-tokens-mean",
        str(config.input_tokens),
        "--output-tokens-mean",
        str(config.output_tokens),
        "--random-seed",
        str(DEFAULT_RANDOM_SEED),
        "--request-timeout-seconds",
        str(config.request_timeout_seconds),
        "--concurrency",
        str(concurrency),
        "--request-count",
        str(total_requests),
        "--warmup-request-count",
        str(benchmark_warmup_requests(total_requests)),
        "--artifact-dir",
        str(artifact_dir),
    ]
    cmd.extend(config.aiperf_args)
    return cmd


def benchmark_request_count(concurrency: int, override: int | None = None) -> int:
    """Return total requests so the timed phase supports tail percentiles."""

    if override is not None:
        if override < 1:
            raise ValueError("Request count must be >= 1.")
        return override
    timed_floor = int(MIN_REQUESTS_FOR_P95 / (1.0 - BENCHMARK_WARMUP_FRACTION))
    return max(24, concurrency * 4, timed_floor)


def benchmark_warmup_requests(total_requests: int) -> int:
    """Return warmup requests excluded from the timed measurement."""

    return max(1, int(total_requests * BENCHMARK_WARMUP_FRACTION))


def benchmark_timed_requests(total_requests: int) -> int:
    """Return requests in the timed phase after warmup is excluded."""

    return max(0, total_requests - benchmark_warmup_requests(total_requests))


def expected_export_paths(artifact_dir: Path) -> tuple[Path, Path]:
    """Return default AIPerf JSON and CSV summary export paths for a run."""
    return artifact_dir / "profile_export_aiperf.json", artifact_dir / "profile_export_aiperf.csv"


def parse_aiperf_summary(json_path: Path, csv_path: Path) -> tuple[dict[str, float | None], str]:
    """Parse AIPerf exports, preferring JSON and falling back to CSV."""
    json_metrics: dict[str, float | None] | None = None
    if json_path.exists():
        try:
            payload = json.loads(json_path.read_text())
            json_metrics = _extract_metrics_from_json(payload)
            if any(value is not None for value in json_metrics.values()):
                return json_metrics, str(json_path)
        except Exception:
            log_exception(f"Could not read benchmark metrics from {json_path}")
    if csv_path.exists():
        return _extract_metrics_from_csv(csv_path), str(csv_path)
    if json_metrics is not None:
        return json_metrics, str(json_path)
    raise FileNotFoundError(f"No AIPerf summary export found in {json_path.parent}")


def aiperf_metrics_have_successful_requests(metrics: dict[str, float | None]) -> bool:
    """Return True when parsed AIPerf metrics include evidence of completed requests."""
    request_count = metrics.get("request_count")
    if request_count is not None and request_count <= 0:
        return False
    required_metric_keys = (
        "output_token_throughput",
        "request_throughput",
        "time_to_first_token_avg",
        "request_latency_avg",
    )
    return any(metrics.get(key) is not None for key in required_metric_keys)


def build_run_summary(config: BenchmarkConfig, run_dir: Path, results: list[BenchmarkConcurrencyResult]) -> BenchmarkRunSummary:
    """Build aggregate summary for a completed benchmark sweep."""
    best_result: BenchmarkConcurrencyResult | None = None
    best_value: float | None = None
    for result in results:
        if not result.success:
            continue
        value = optional_float(result.metrics.get("output_token_throughput"))
        if value is None:
            continue
        if best_value is None or value > best_value:
            best_value = value
            best_result = result
    return BenchmarkRunSummary(
        config=config,
        run_dir=str(run_dir),
        results=results,
        success=bool(results) and all(result.success for result in results),
        best_concurrency=best_result.concurrency if best_result else None,
        best_output_token_throughput=best_value,
    )


def write_run_summary(summary: BenchmarkRunSummary) -> Path:
    """Persist a benchmark run summary JSON file."""
    run_dir = Path(summary.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / SUMMARY_FILENAME
    summary_path.write_text(json.dumps(benchmark_summary_to_dict(summary), indent=2, sort_keys=True))
    return summary_path


def benchmark_summary_to_dict(summary: BenchmarkRunSummary) -> dict[str, Any]:
    """Convert a benchmark run summary to JSON-serializable data."""
    config_payload = asdict(summary.config)
    config_payload.pop("api_key", None)
    return {
        "config": config_payload,
        "run_dir": summary.run_dir,
        "success": summary.success,
        "best_concurrency": summary.best_concurrency,
        "best_output_token_throughput": summary.best_output_token_throughput,
        "results": [asdict(result) for result in summary.results],
    }


def format_benchmark_summary(summary: BenchmarkRunSummary) -> list[str]:
    """Render a compact text summary sorted by concurrency."""
    lines = ["Benchmark results:"]
    sorted_results = sorted(summary.results, key=lambda result: result.concurrency)
    for result in sorted_results:
        metrics = result.metrics
        throughput = _format_optional(metrics.get("output_token_throughput"))
        single_tps = _format_optional(metrics.get("single_stream_tok_s"))
        request_rate = _format_optional(metrics.get("request_throughput"))
        ttft_p90 = _format_optional(metrics.get("time_to_first_token_p90"))
        latency_p90 = _format_optional(metrics.get("request_latency_p90"))
        cost_1m = metrics.get("effective_cost_per_million_tokens")
        cost_suffix = f"  $/1M_tok=${cost_1m:.2f}" if cost_1m is not None else ""
        status = "ok" if result.success else "failed"
        lines.append(
            f"  c={result.concurrency:<3} {status:<6} "
            f"out_tok/s={throughput:<8} user_tok/s={single_tps:<8} req/s={request_rate:<8} "
            f"ttft_p90_ms={ttft_p90:<8} latency_p90_ms={latency_p90:<8}{cost_suffix}"
        )
    if summary.best_concurrency is not None and summary.best_output_token_throughput is not None:
        lines.append(
            "Best measured output throughput: "
            f"c={summary.best_concurrency} "
            f"({summary.best_output_token_throughput:.2f} tokens/sec)."
        )
    lines.append(f"Summary: {Path(summary.run_dir) / SUMMARY_FILENAME}")
    return lines


_PROMPT_FILLER = (
    "Analyze the concurrency, caching, latency, and correctness tradeoffs in "
    "distributed request routers serving streaming token responses to developer tools. "
)


def _synthetic_prompt(input_tokens: int, request_index: int) -> str:
    """Build a deterministic prompt approximately ``input_tokens`` tokens long."""
    target_chars = max(32, int(input_tokens) * 4)
    prefix = f"[bench-req-{request_index}] "
    repeats = max(1, (target_chars - len(prefix)) // len(_PROMPT_FILLER) + 1)
    body = (_PROMPT_FILLER * repeats)[: max(16, target_chars - len(prefix))]
    return prefix + body + " Respond concisely with numbered engineering points."


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _effective_cost_per_million(
    hourly_cost_usd: float | None,
    output_tok_per_sec: float | None,
) -> float | None:
    if hourly_cost_usd is None or hourly_cost_usd <= 0:
        return None
    if output_tok_per_sec is None or output_tok_per_sec <= 0:
        return None
    cost_per_sec = hourly_cost_usd / 3600.0
    return (cost_per_sec / output_tok_per_sec) * 1_000_000.0


async def _run_single_streaming_request(
    session: aiohttp.ClientSession,
    *,
    endpoint_url: str,
    model_name: str,
    prompt: str,
    output_tokens: int,
    headers: dict[str, str],
    timeout_seconds: int,
) -> dict[str, Any]:
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max(1, int(output_tokens)),
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    started = time.perf_counter()
    first_token_at: float | None = None
    last_token_at: float | None = None
    chunk_tokens = 0
    reported_completion_tokens: int | None = None
    itl_samples_ms: list[float] = []
    timeout = aiohttp.ClientTimeout(total=max(5, int(timeout_seconds)))

    async with session.post(endpoint_url, json=payload, headers=headers, timeout=timeout) as response:
        if response.status >= 400:
            body = (await response.text())[:240].strip()
            raise RuntimeError(f"HTTP {response.status}: {body or 'request failed'}")

        buffer = ""
        async for raw_chunk in response.content.iter_any():
            if is_shutting_down():
                raise RuntimeError("Benchmark cancelled.")
            buffer += raw_chunk.decode("utf-8", errors="replace")
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                stripped = line.strip()
                if not stripped or not stripped.startswith("data:"):
                    continue
                data = stripped[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                usage = event.get("usage")
                if isinstance(usage, dict):
                    comp = usage.get("completion_tokens")
                    if isinstance(comp, int) and comp > 0:
                        reported_completion_tokens = comp
                choices = event.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
                if not isinstance(delta, dict):
                    continue
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    now = time.perf_counter()
                    if first_token_at is None:
                        first_token_at = now
                    elif last_token_at is not None:
                        itl_samples_ms.append((now - last_token_at) * 1000.0)
                    last_token_at = now
                    chunk_tokens += max(1, len(piece) // 4)

    ended = time.perf_counter()
    total_tokens = reported_completion_tokens if reported_completion_tokens is not None else chunk_tokens
    if total_tokens <= 0:
        raise RuntimeError("Streaming response yielded no completion tokens.")
    ttft_ms = ((first_token_at or ended) - started) * 1000.0
    latency_ms = (ended - started) * 1000.0
    decode_s = max(1e-6, ended - (first_token_at or started))
    single_stream_tps = (max(1, total_tokens - 1) / decode_s) if total_tokens > 1 else (total_tokens / max(1e-6, ended - started))
    return {
        "tokens": total_tokens,
        "ttft_ms": ttft_ms,
        "latency_ms": latency_ms,
        "itl_ms": itl_samples_ms,
        "single_stream_tps": single_stream_tps,
    }


async def run_streaming_benchmark_level(
    config: BenchmarkConfig,
    *,
    concurrency: int,
    artifact_dir: Path,
) -> BenchmarkConcurrencyResult:
    """Execute one built-in concurrent streaming benchmark level via aiohttp."""
    if not (config.server_url or "").strip():
        raise ValueError("Benchmark target server URL is required.")
    if not (config.model_name or "").strip():
        raise ValueError("Benchmark target model name is required.")

    root = normalize_aiperf_url(str(config.server_url))
    endpoint_url = f"{root}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"

    if config.request_count is not None:
        total_requests = max(1, int(config.request_count))
        warmup_count = benchmark_warmup_requests(total_requests) if total_requests >= 5 else 0
        timed_count = max(1, total_requests - warmup_count)
    else:
        # Fast, practical default: enough samples to stabilize throughput and p90
        # without burning 5 minutes of GPU rent per concurrency level.
        warmup_count = min(concurrency, 2)
        timed_count = max(concurrency * 2, 6)

    await asyncio.to_thread(artifact_dir.mkdir, parents=True, exist_ok=True)
    connector = aiohttp.TCPConnector(limit=max(4, concurrency * 2))
    semaphore = asyncio.Semaphore(max(1, concurrency))
    errors: list[str] = []

    async with aiohttp.ClientSession(connector=connector) as session:
        async def _guarded(req_idx: int) -> dict[str, Any] | None:
            async with semaphore:
                try:
                    return await _run_single_streaming_request(
                        session,
                        endpoint_url=endpoint_url,
                        model_name=str(config.model_name),
                        prompt=_synthetic_prompt(config.input_tokens, req_idx),
                        output_tokens=config.output_tokens,
                        headers=headers,
                        timeout_seconds=config.request_timeout_seconds,
                    )
                except Exception as exc:
                    errors.append(str(exc))
                    return None

        if warmup_count > 0:
            await asyncio.gather(*(_guarded(idx) for idx in range(warmup_count)))
            errors.clear()

        phase_start = time.perf_counter()
        raw_results = await asyncio.gather(
            *(_guarded(warmup_count + idx) for idx in range(timed_count))
        )
        phase_elapsed = max(1e-6, time.perf_counter() - phase_start)

    samples = [sample for sample in raw_results if sample is not None]
    metrics = _empty_metrics()
    if not samples:
        detail = errors[0] if errors else "All benchmark requests failed."
        return BenchmarkConcurrencyResult(
            concurrency=concurrency,
            command=["builtin-streaming", endpoint_url, f"c={concurrency}"],
            artifact_dir=str(artifact_dir),
            exit_code=1,
            success=False,
            detail=detail,
            metrics=metrics,
        )

    total_tokens = sum(int(sample["tokens"]) for sample in samples)
    ttfts = [float(sample["ttft_ms"]) for sample in samples]
    latencies = [float(sample["latency_ms"]) for sample in samples]
    itls = [val for sample in samples for val in sample["itl_ms"]]
    single_tps = [float(sample["single_stream_tps"]) for sample in samples]
    agg_tps = total_tokens / phase_elapsed

    metrics["output_token_throughput"] = round(agg_tps, 2)
    metrics["single_stream_tok_s"] = round(statistics.median(single_tps), 2)
    metrics["request_throughput"] = round(len(samples) / phase_elapsed, 3)
    metrics["request_count"] = float(len(samples))
    metrics["time_to_first_token_avg"] = round(statistics.fmean(ttfts), 2)
    metrics["time_to_first_token_p50"] = round(_percentile(ttfts, 50) or 0.0, 2)
    metrics["time_to_first_token_p90"] = round(_percentile(ttfts, 90) or 0.0, 2)
    metrics["time_to_first_token_p99"] = round(_percentile(ttfts, 99) or 0.0, 2)
    metrics["inter_token_latency_avg"] = round(statistics.fmean(itls), 2) if itls else None
    metrics["inter_token_latency_p90"] = round(_percentile(itls, 90) or 0.0, 2) if itls else None
    metrics["request_latency_avg"] = round(statistics.fmean(latencies), 2)
    metrics["request_latency_p90"] = round(_percentile(latencies, 90) or 0.0, 2)
    metrics["request_latency_p99"] = round(_percentile(latencies, 99) or 0.0, 2)
    cost_1m = _effective_cost_per_million(config.hourly_cost_usd, agg_tps)
    metrics["effective_cost_per_million_tokens"] = round(cost_1m, 4) if cost_1m is not None else None

    await asyncio.to_thread(
        (artifact_dir / "builtin_benchmark.json").write_text,
        json.dumps({"concurrency": concurrency, "metrics": metrics, "errors": errors}, indent=2),
    )

    detail = f"{len(errors)} of {timed_count} requests failed" if errors else ""
    return BenchmarkConcurrencyResult(
        concurrency=concurrency,
        command=["builtin-streaming", endpoint_url, f"c={concurrency}"],
        artifact_dir=str(artifact_dir),
        exit_code=0,
        success=True,
        detail=detail,
        metrics=metrics,
    )


def run_streaming_benchmark_level_sync(
    config: BenchmarkConfig,
    *,
    concurrency: int,
    artifact_dir: Path,
) -> BenchmarkConcurrencyResult:
    """Synchronous wrapper around ``run_streaming_benchmark_level`` for threads/CLI."""
    return asyncio.run(
        run_streaming_benchmark_level(
            config,
            concurrency=concurrency,
            artifact_dir=artifact_dir,
        )
    )


def _format_optional(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}"


def _extract_metrics_from_json(payload: Any) -> dict[str, float | None]:
    metrics = _empty_metrics()
    for metric_name in ("output_token_throughput", "request_throughput", "request_count"):
        source = _find_metric_payload(payload, metric_name)
        metrics[metric_name] = _extract_stat(source, ("avg", "value", "total", "count"))
    for metric_name in ("time_to_first_token", "inter_token_latency", "request_latency"):
        source = _find_metric_payload(payload, metric_name)
        if metric_name == "inter_token_latency":
            stats = ("avg", "p90")
        elif metric_name == "request_latency":
            stats = ("avg", "p90", "p99")
        else:
            stats = ("avg", "p50", "p90", "p99")
        for stat in stats:
            metrics[f"{metric_name}_{stat}"] = _extract_stat(source, (stat,))
    return metrics


def _extract_metrics_from_csv(csv_path: Path) -> dict[str, float | None]:
    metrics = _empty_metrics()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            metric_label = _first_present(row, ("Metric", "metric", "name", "Metric Name"))
            metric_name = _metric_name_from_label(metric_label)
            if metric_name is None:
                continue
            if metric_name in {"output_token_throughput", "request_throughput", "request_count"}:
                metrics[metric_name] = _coerce_float(_first_present(row, ("avg", "value", "Value", "mean")))
                continue
            for stat in ("avg", "p50", "p90", "p99"):
                key = f"{metric_name}_{stat}"
                if key in metrics:
                    metrics[key] = _coerce_float(_first_present(row, (stat, stat.upper())))
    return metrics


def _empty_metrics() -> dict[str, float | None]:
    return dict.fromkeys(METRIC_KEYS)


def _find_metric_payload(payload: Any, metric_name: str) -> Any:
    aliases = _METRIC_ALIASES[metric_name]
    return _find_metric_payload_inner(payload, aliases)


def _find_metric_payload_inner(payload: Any, aliases: tuple[str, ...]) -> Any:
    if isinstance(payload, dict):
        for key, value in payload.items():
            if _normalize_key(str(key)) in aliases:
                return value
        label = _first_present(payload, ("metric", "Metric", "name", "label"))
        if _metric_name_from_label(label) is not None:
            normalized = _normalize_key(label)
            if normalized in aliases:
                return payload
        for value in payload.values():
            found = _find_metric_payload_inner(value, aliases)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = _find_metric_payload_inner(value, aliases)
            if found is not None:
                return found
    return None


def _extract_stat(payload: Any, stat_names: tuple[str, ...]) -> float | None:
    if payload is None:
        return None
    if isinstance(payload, (int, float, str)) and "value" in stat_names:
        return _coerce_float(payload)
    if isinstance(payload, dict):
        for stat in stat_names:
            for key, value in payload.items():
                if _normalize_key(str(key)) == _normalize_key(stat):
                    nested = _extract_value(value)
                    if nested is not None:
                        return nested
        if "value" in stat_names:
            return _extract_value(payload)
    return None


def _extract_value(payload: Any) -> float | None:
    if isinstance(payload, (int, float, str)):
        return _coerce_float(payload)
    if isinstance(payload, dict):
        for key in ("value", "Value", "avg", "mean"):
            if key in payload:
                parsed = _coerce_float(payload[key])
                if parsed is not None:
                    return parsed
    return None


def _metric_name_from_label(label: str) -> str | None:
    normalized = _normalize_key(label)
    for metric_name, aliases in _METRIC_ALIASES.items():
        if normalized in aliases:
            return metric_name
    for metric_name, aliases in _METRIC_ALIASES.items():
        if any(alias and alias in normalized for alias in aliases):
            return metric_name
    return None


def _normalize_key(value: str) -> str:
    text = (value or "").casefold()
    text = text.replace("/sec", "persec")
    text = re.sub(r"\([^)]*\)", "", text)
    return re.sub(r"[^a-z0-9]+", "", text)


def _first_present(mapping: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return str(value)
    return ""


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, str):
        value = value.strip().replace(",", "")
    return optional_float(value)
