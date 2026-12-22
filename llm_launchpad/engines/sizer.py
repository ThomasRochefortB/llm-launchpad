"""Universal Hugging Face model sizing and cross-provider placement planner.

Works for *any* Hugging Face repo (GGUF from any author, safetensors/FP8/AWQ
for vLLM, text or vision) without requiring static catalog allowlists.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from ..core.gguf_metadata import fetch_gguf_serving_metadata
from ..core.hf_models import fetch_gguf_quant_metadata, fetch_vllm_memory_breakdown
from ..core.modal_gpu import MODAL_GPU_MEMORY_GB, modal_gpu_capacity_gib, modal_gpu_count_options
from ..core.runtime_support import evaluate_llamacpp_architecture
from ..protocol.enums import BackendType, VisionMode
from .parsers import ParserRecommendation, detect_vllm_parsers
from .spec import DeploySpec, LaunchpadManifest

DEFAULT_PREFERRED_QUANTS: tuple[str, ...] = (
    "Q4_K_M",
    "UD-Q4_K_XL",
    "Q5_K_M",
    "Q6_K",
    "Q8_0",
    "UD-Q3_K_XL",
    "IQ4_XS",
)
_VISION_EXTRA_VRAM_GIB = 3.5
_MIN_HEADROOM_FACTOR = 1.18


@dataclass(frozen=True)
class ModelInspection:
    """Universal sizing and capability facts gathered from one Hugging Face repo."""

    repo_id: str
    engine: BackendType
    quant: str | None
    weights_gib: float
    kv_and_overhead_gib: float
    vision_supported: bool
    vision_enabled: bool
    projector_file: str | None = None
    architecture: str | None = None
    architecture_warning: str | None = None
    parsers: ParserRecommendation = ParserRecommendation()
    context_tokens: int = 65_536

    @property
    def total_vram_gib(self) -> float:
        return round(self.weights_gib + self.kv_and_overhead_gib, 2)


@dataclass(frozen=True)
class PlacementCandidate:
    """One ranked GPU placement across BYO-SSH, Vast, Prime, or Modal."""

    provider: str  # "ssh:<name>" | "vast" | "prime" | "modal"
    gpu_type: str
    gpu_count: int
    per_gpu_vram_gib: float
    hourly_cost_usd: float | None
    one_time_cost_usd: float = 0.0
    reliability_score: float = 1.0
    offer_id: str | None = None
    region: str | None = None
    notes: str = ""

    @property
    def total_vram_gib(self) -> float:
        return round(self.per_gpu_vram_gib * self.gpu_count, 2)

    @property
    def first_hour_cost_usd(self) -> float | None:
        if self.hourly_cost_usd is None:
            return None
        return round(self.hourly_cost_usd + self.one_time_cost_usd, 4)


def detect_engine(repo_id: str, explicit_engine: str = "auto", *, repo_files: list[str] | None = None) -> BackendType:
    """Determine whether a repo should run on llama.cpp or vLLM."""
    cleaned = (explicit_engine or "auto").strip().lower()
    if cleaned == "llamacpp":
        return BackendType.LLAMACPP
    if cleaned == "vllm":
        return BackendType.VLLM
    if repo_id.strip().casefold().endswith("-gguf") or "gguf" in repo_id.strip().casefold().rsplit("/", 1)[-1]:
        return BackendType.LLAMACPP
    if repo_files and any(name.casefold().endswith(".gguf") for name in repo_files):
        return BackendType.LLAMACPP
    return BackendType.VLLM


def _pick_gguf_quant(available: list[str], requested: str | None) -> str | None:
    if requested and requested.strip():
        wanted = requested.strip()
        for candidate in available:
            if candidate.casefold() == wanted.casefold():
                return candidate
        return wanted
    for preferred in DEFAULT_PREFERRED_QUANTS:
        for candidate in available:
            if candidate.casefold() == preferred.casefold():
                return candidate
    return available[0] if available else None


def _read_hf_json_optional(repo_id: str, filename: str, revision: str | None = None) -> dict[str, Any] | None:
    try:
        import json
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
        with open(local, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _list_hf_repo_files(repo_id: str, revision: str | None = None) -> list[str]:
    try:
        from huggingface_hub import HfApi

        return list(HfApi().list_repo_files(repo_id=repo_id, revision=revision))
    except Exception:
        return []


def inspect_model(
    spec: DeploySpec,
    *,
    repo_files: list[str] | None = None,
    model_config: dict[str, Any] | None = None,
    tokenizer_config: dict[str, Any] | None = None,
) -> ModelInspection:
    """Inspect any Hugging Face repo to compute engine, sizing, vision, and parsers."""
    files = repo_files if repo_files is not None else _list_hf_repo_files(spec.repo_id, spec.revision)
    engine = detect_engine(spec.repo_id, spec.engine, repo_files=files)

    if engine == BackendType.LLAMACPP:
        meta = fetch_gguf_quant_metadata(spec.repo_id)
        chosen_quant = _pick_gguf_quant(meta.quantizations, spec.quant)
        weights_gb = (meta.vram_gb_by_quant.get(chosen_quant or "") if chosen_quant else None) or 0.0
        weights_gib = weights_gb / 1.073741824 if weights_gb > 0 else 8.0

        # Estimate KV + compute scratch pragmatically at requested context
        kv_gib = max(1.5, weights_gib * 0.18 + (spec.context_tokens / 65_536.0) * max(1, spec.concurrency) * 1.2)
        if meta.serving_metadata is None and meta.artifacts_by_quant and chosen_quant:
            artifact = meta.artifacts_by_quant.get(chosen_quant)
            if artifact is not None:
                try:
                    fetch_gguf_serving_metadata(spec.repo_id, artifact.entrypoint, revision=artifact.revision)
                except Exception:
                    pass

        projectors = [f for f in files if "mmproj" in f.casefold() and f.casefold().endswith(".gguf")]
        vision_supported = bool(projectors)
        if spec.vision == VisionMode.ON and not vision_supported:
            raise ValueError(f"{spec.repo_id} has no mmproj GGUF projector for --vision on.")
        vision_enabled = spec.vision == VisionMode.ON or (spec.vision == VisionMode.AUTO and vision_supported)
        if vision_enabled:
            kv_gib += _VISION_EXTRA_VRAM_GIB

        arch_warning: str | None = None
        if meta.architecture:
            decision = evaluate_llamacpp_architecture(meta.architecture)
            if not decision.is_supported:
                if spec.strict_arch:
                    raise ValueError(decision.message)
                arch_warning = (
                    f"Architecture {meta.architecture!r} is not in the bundled b13499 manifest; "
                    "continuing anyway (pass --runtime-image for a newer build if loading fails)."
                )

        return ModelInspection(
            repo_id=spec.repo_id,
            engine=BackendType.LLAMACPP,
            quant=chosen_quant,
            weights_gib=round(weights_gib, 2),
            kv_and_overhead_gib=round(kv_gib, 2),
            vision_supported=vision_supported,
            vision_enabled=vision_enabled,
            projector_file=projectors[0] if vision_enabled and projectors else None,
            architecture=meta.architecture,
            architecture_warning=arch_warning,
            context_tokens=spec.context_tokens,
        )

    # vLLM path
    cfg = model_config if model_config is not None else _read_hf_json_optional(spec.repo_id, "config.json", spec.revision)
    tok_cfg = (
        tokenizer_config
        if tokenizer_config is not None
        else _read_hf_json_optional(spec.repo_id, "tokenizer_config.json", spec.revision)
    )
    chat_template = str(tok_cfg.get("chat_template") or "") if isinstance(tok_cfg, dict) else None
    parsers = detect_vllm_parsers(spec.repo_id, model_config=cfg, chat_template=chat_template)
    if spec.tool_call_parser:
        parsers = ParserRecommendation(
            tool_call_parser=spec.tool_call_parser,
            reasoning_parser=spec.reasoning_parser or parsers.reasoning_parser,
            family=parsers.family,
        )
    elif spec.reasoning_parser:
        parsers = ParserRecommendation(
            tool_call_parser=parsers.tool_call_parser,
            reasoning_parser=spec.reasoning_parser,
            family=parsers.family,
        )

    vision_supported = bool(
        (isinstance(cfg, dict) and any(k in cfg for k in ("vision_config", "visual", "image_token_id")))
        or any(f.endswith("preprocessor_config.json") for f in files)
    )
    if spec.vision == VisionMode.ON and not vision_supported:
        raise ValueError(f"{spec.repo_id} does not advertise a vision encoder for --vision on.")
    vision_enabled = spec.vision == VisionMode.ON or (spec.vision == VisionMode.AUTO and vision_supported)

    breakdown = fetch_vllm_memory_breakdown(
        spec.repo_id,
        revision=spec.revision,
        context_tokens=spec.context_tokens,
    )
    if breakdown is not None:
        weights_gib = breakdown.weights_gb / 1.073741824
        overhead_gib = (breakdown.kv_cache_gb + breakdown.overhead_gb) / 1.073741824
    else:
        weights_gib = 16.0
        overhead_gib = max(4.0, weights_gib * 0.25)
    if vision_enabled:
        overhead_gib += _VISION_EXTRA_VRAM_GIB

    return ModelInspection(
        repo_id=spec.repo_id,
        engine=BackendType.VLLM,
        quant=None,
        weights_gib=round(weights_gib, 2),
        kv_and_overhead_gib=round(overhead_gib, 2),
        vision_supported=vision_supported,
        vision_enabled=vision_enabled,
        parsers=parsers,
        context_tokens=spec.context_tokens,
    )


def _gpu_fits(
    required_vram_gib: float,
    *,
    per_gpu_vram_gib: float,
    gpu_count: int,
    engine: BackendType,
) -> bool:
    if gpu_count < 1 or per_gpu_vram_gib <= 0:
        return False
    if engine == BackendType.VLLM and gpu_count not in {1, 2, 4, 8}:
        return False
    usable_per_gpu = max(0.0, per_gpu_vram_gib - max(1.5, per_gpu_vram_gib * 0.05))
    return usable_per_gpu * gpu_count >= required_vram_gib * _MIN_HEADROOM_FACTOR / 1.18


def rank_placements(
    spec: DeploySpec,
    inspection: ModelInspection,
    *,
    manifest: LaunchpadManifest | None = None,
    modal_prices: dict[str, float] | None = None,
    vast_offers: list[Any] | None = None,
    prime_offers: list[Any] | None = None,
    ssh_host_gpus: dict[str, tuple[str, int, float]] | None = None,
) -> list[PlacementCandidate]:
    """Build and rank fitting GPU placements across BYO-SSH, Vast, Prime, and Modal."""
    wanted_providers = {p.strip().lower() for p in spec.providers}
    allow_all = "any" in wanted_providers
    candidates: list[PlacementCandidate] = []
    required = inspection.total_vram_gib
    gpu_filter = (spec.gpu_type or "").strip().upper().replace("_", "-")

    def _matches_gpu(gpu_type: str, count: int) -> bool:
        if spec.gpu_count is not None and count != spec.gpu_count:
            return False
        return not (gpu_filter and gpu_filter not in gpu_type.upper().replace("_", "-"))

    # 1. BYO-SSH hosts ($0 incremental cost, instant start)
    for host_name, (gpu_name, gpu_count, per_gpu_gib) in (ssh_host_gpus or {}).items():
        provider_key = f"ssh://{host_name}"
        if not (allow_all or "ssh" in wanted_providers or provider_key.lower() in wanted_providers or host_name.lower() in wanted_providers):
            continue
        if not _matches_gpu(gpu_name, gpu_count):
            continue
        if _gpu_fits(required, per_gpu_vram_gib=per_gpu_gib, gpu_count=gpu_count, engine=inspection.engine):
            candidates.append(
                PlacementCandidate(
                    provider=provider_key,
                    gpu_type=gpu_name,
                    gpu_count=gpu_count,
                    per_gpu_vram_gib=per_gpu_gib,
                    hourly_cost_usd=0.0,
                    one_time_cost_usd=0.0,
                    reliability_score=1.0,
                    notes="BYO-SSH host (instant start, $0 incremental)",
                )
            )

    # 2. Vast offers
    if allow_all or "vast" in wanted_providers:
        for offer in vast_offers or []:
            gpu_name = str(getattr(offer, "gpu_name", None) or getattr(offer, "gpu_type", "") or "")
            gpu_count = int(getattr(offer, "gpu_count", 1) or 1)
            mem_mib = getattr(offer, "gpu_ram_mib", None)
            per_gpu_gib = (float(mem_mib) / 1024.0) if mem_mib else float(getattr(offer, "gpu_memory_gb", 0.0) or 0.0)
            hourly = getattr(offer, "total_per_hour", None)
            if hourly is None:
                hourly = getattr(offer, "dph_total", None)
            if hourly is None:
                continue
            hourly_f = float(hourly)
            if spec.max_hourly_usd is not None and hourly_f > spec.max_hourly_usd:
                continue
            if not _matches_gpu(gpu_name, gpu_count):
                continue
            if not _gpu_fits(required, per_gpu_vram_gib=per_gpu_gib, gpu_count=gpu_count, engine=inspection.engine):
                continue
            dl_rate = getattr(offer, "inet_down_cost_per_gb", None)
            one_time = (float(dl_rate) * inspection.weights_gib * 1.073741824) if isinstance(dl_rate, (int, float)) else 0.0
            rel = float(getattr(offer, "reliability", 0.99) or 0.99)
            candidates.append(
                PlacementCandidate(
                    provider="vast",
                    gpu_type=gpu_name,
                    gpu_count=gpu_count,
                    per_gpu_vram_gib=round(per_gpu_gib, 1),
                    hourly_cost_usd=round(hourly_f, 4),
                    one_time_cost_usd=round(one_time, 4),
                    reliability_score=rel,
                    offer_id=str(getattr(offer, "id", "")),
                    region=str(getattr(offer, "geolocation", "") or getattr(offer, "country", "") or "") or None,
                    notes="on-demand rental + local gateway tunnel",
                )
            )

    # 3. Prime offers
    if allow_all or "prime" in wanted_providers:
        for offer in prime_offers or []:
            gpu_name = str(getattr(offer, "gpu_type", "") or "")
            gpu_count = int(getattr(offer, "gpu_count", 1) or 1)
            per_gpu_gib = float(getattr(offer, "gpu_memory_gb", 0.0) or 0.0)
            hourly = getattr(offer, "price_per_hour", None)
            if hourly is None:
                continue
            hourly_f = float(hourly)
            if spec.max_hourly_usd is not None and hourly_f > spec.max_hourly_usd:
                continue
            if not _matches_gpu(gpu_name, gpu_count):
                continue
            if not _gpu_fits(required, per_gpu_vram_gib=per_gpu_gib, gpu_count=gpu_count, engine=inspection.engine):
                continue
            candidates.append(
                PlacementCandidate(
                    provider="prime",
                    gpu_type=gpu_name,
                    gpu_count=gpu_count,
                    per_gpu_vram_gib=round(per_gpu_gib, 1),
                    hourly_cost_usd=round(hourly_f, 4),
                    one_time_cost_usd=0.0,
                    reliability_score=0.98,
                    offer_id=str(getattr(offer, "id", "")),
                    region=str(getattr(offer, "region", "") or getattr(offer, "country", "") or "") or None,
                    notes="on-demand pod + HTTPS tunnel",
                )
            )

    # 4. Modal serverless scale-to-zero
    if allow_all or "modal" in wanted_providers:
        prices = modal_prices if modal_prices is not None else _default_modal_prices()
        for gpu_name, unit_price in prices.items():
            per_gpu_gib = modal_gpu_capacity_gib(gpu_name) or MODAL_GPU_MEMORY_GB.get(gpu_name, 0.0)
            if per_gpu_gib <= 0:
                continue
            for count in modal_gpu_count_options(gpu_name):
                if not _matches_gpu(gpu_name, count):
                    continue
                total_hourly = round(unit_price * count, 4)
                if spec.max_hourly_usd is not None and total_hourly > spec.max_hourly_usd:
                    continue
                if not _gpu_fits(required, per_gpu_vram_gib=per_gpu_gib, gpu_count=count, engine=inspection.engine):
                    continue
                candidates.append(
                    PlacementCandidate(
                        provider="modal",
                        gpu_type=gpu_name,
                        gpu_count=count,
                        per_gpu_vram_gib=round(per_gpu_gib, 1),
                        hourly_cost_usd=total_hourly,
                        one_time_cost_usd=0.0,
                        reliability_score=0.99,
                        notes="serverless scale-to-zero (public HTTPS)",
                    )
                )
                break  # keep smallest fitting count per Modal GPU SKU

    def _sort_key(c: PlacementCandidate) -> tuple[float, float, int, str]:
        first_hr = c.first_hour_cost_usd if c.first_hour_cost_usd is not None else math.inf
        # Slight penalty for lower historical reliability on marketplace hosts.
        adjusted = first_hr / max(0.5, c.reliability_score)
        return (adjusted, first_hr, c.gpu_count, c.provider)

    del manifest
    return sorted(candidates, key=_sort_key)


def _default_modal_prices() -> dict[str, float]:
    """Versioned bundled Modal per-GPU hourly rates (no HTML scraping required)."""
    from ..core.modal_gpu import load_bundled_modal_prices

    return load_bundled_modal_prices()
