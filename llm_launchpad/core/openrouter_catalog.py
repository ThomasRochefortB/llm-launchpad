"""Read optional Artificial Analysis scores from OpenRouter's model listing."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Literal

import requests

from .coerce import clean_string, optional_float
from .diagnostics import log_debug

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
BENCHMARK_ATTRIBUTION = "Artificial Analysis Intelligence Index via OpenRouter (https://openrouter.ai/models)."
ModelSizeBucket = Literal["compact", "medium", "large"]


@dataclass(frozen=True)
class RankedModelCandidate:
    """Normalized Artificial Analysis Intelligence Index row."""

    benchmark_model_id: str
    name: str
    slug: str
    creator_name: str
    intelligence_score: float
    rank: int
    parameter_count_b: float | None = None
    max_context_tokens: int | None = None
    huggingface_url: str | None = None
    active_parameter_count_b: float | None = None
    base_repo_id: str | None = None


def load_openrouter_rankings() -> tuple[RankedModelCandidate, ...] | None:
    """Fetch scores anonymously. Trending discovery works if the source is unavailable."""
    try:
        response = requests.get(OPENROUTER_MODELS_URL, timeout=4)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            return None
        return _normalize_rankings(payload)
    except (requests.RequestException, ValueError) as exc:
        log_debug(f"OpenRouter benchmark scores unavailable: {exc}")
        return None


def _normalize_rankings(payload: Any) -> tuple[RankedModelCandidate, ...]:
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return ()
    by_repo: dict[str, RankedModelCandidate] = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("is_open_weight") is not True:
            continue
        repo_id = clean_string(row.get("hugging_face_id"))
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id):
            continue
        benchmarks = row.get("benchmarks")
        report = benchmarks.get("artificial_analysis") if isinstance(benchmarks, dict) else None
        score = optional_float(report.get("intelligence_index")) if isinstance(report, dict) else None
        if score is None or not 0 <= score <= 100:
            continue
        repo_key = repo_id.casefold()
        previous = by_repo.get(repo_key)
        if previous is not None and previous.intelligence_score >= score:
            continue
        author, model = repo_id.split("/", 1)
        by_repo[repo_key] = RankedModelCandidate(
            benchmark_model_id=repo_key,
            name=model.removesuffix("-GGUF"),
            slug=clean_string(row.get("canonical_slug")),
            creator_name=author,
            intelligence_score=score,
            rank=0,
            parameter_count_b=_parameter_count_from_name(model),
            huggingface_url=f"https://huggingface.co/{repo_id}",
            base_repo_id=repo_id,
        )
    ordered = sorted(by_repo.values(), key=lambda model: (-model.intelligence_score, model.benchmark_model_id))
    return tuple(replace(model, rank=rank) for rank, model in enumerate(ordered, start=1))


def _parameter_count_from_name(value: str) -> float | None:
    if not value:
        return None
    mixture = re.search(
        r"(?i)(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)\s*([bt])(?:illion|rillion)?\b",
        value,
    )
    if mixture:
        multiplier = 1_000.0 if mixture.group(3).casefold() == "t" else 1.0
        return float(mixture.group(1)) * float(mixture.group(2)) * multiplier
    compact_moe = re.search(
        r"(?i)(?<![a-z0-9])(\d+(?:\.\d+)?)\s*a\s*\d+(?:\.\d+)?\s*b\b",
        value,
    )
    if compact_moe:
        return float(compact_moe.group(1))
    match = re.search(
        r"(?i)(?<![a-z0-9])(\d+(?:\.\d+)?)\s*([bt])(?:illion|rillion)?\b",
        value,
    )
    if match is None:
        return None
    multiplier = 1_000.0 if match.group(2).casefold() == "t" else 1.0
    return float(match.group(1)) * multiplier

def _size_bucket_for_parameters(parameter_count_b: float | None) -> ModelSizeBucket | None:
    if parameter_count_b is None or parameter_count_b <= 0:
        return None
    if parameter_count_b <= 40:
        return "compact"
    if parameter_count_b <= 150:
        return "medium"
    return "large"

def _model_key(value: str) -> str:
    cleaned = re.sub(r"\(([^)]*)\)", lambda match: match[1] if re.search(r"\d{3,}", match[1]) else "", value.casefold())
    cleaned = re.sub(r"(?i)gguf", "", cleaned)
    return re.sub(r"[^a-z0-9]+", "", cleaned)
