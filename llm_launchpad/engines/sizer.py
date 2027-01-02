"""Universal Hugging Face model sizing and cross-provider placement planner.

Works for *any* Hugging Face repo (GGUF from any author, safetensors/FP8/AWQ
for vLLM, text or vision) without requiring static catalog allowlists.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import math
from typing import Any

from ..core.gguf_metadata import GgufMtpStatus, GgufServingMetadata, fetch_gguf_serving_metadata
from ..core.hf_models import (
    fetch_gguf_quant_metadata,
    fetch_vllm_memory_breakdown,
    gguf_metadata_for_artifact,
    host_resident_ple_bytes,
    resolve_sidecar_speculative_decoding,
)
from ..core.llamacpp_planner import (
    attention_head_count,
    bytes_to_gib,
    estimate_memory,
    memory_fits_device,
    memory_on_topology,
    predict_performance,
    serving_requirements,
    tuning_for_architecture,
    tuning_for_attention_scratch,
    tuning_for_objective,
)
from ..core.modal_gpu import MODAL_GPU_MEMORY_GB, modal_gpu_capacity_gib, modal_gpu_count_options
from ..core.prime_offers import prime_gpu_capacity_gib
from ..core.runtime_support import (
    DEFAULT_MTP_DRAFT_TOKENS,
    evaluate_llamacpp_architecture,
    evaluate_llamacpp_mtp,
)
from ..core.vast_comparison import (
    VAST_DRIVER_OVERHEAD_GIB,
    VAST_FAST_DEPLOY_MIN_COMPUTE_CAPABILITY,
    _is_excluded_vast_gpu,
    _is_mainland_china_location,
    _vast_cn_allowed,
    _vast_min_download_mbps,
)
from ..core.vast_runtime import VAST_MIN_CUDA_VERSION
from ..protocol.enums import BackendType, ServingObjective, SpeculativeDecodingMethod, VisionMode
from ..protocol.models import (
    ComputeOffer,
    GgufArtifact,
    MemoryEstimate,
    NormalizedOffer,
    RuntimeTuning,
    SpeculativeDecodingConfig,
    VastOffer,
)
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
    disk_weights_gib: float | None = None
    memory_estimate: MemoryEstimate | None = None
    serving_metadata: GgufServingMetadata | None = None
    runtime_tuning: RuntimeTuning | None = None
    gguf_artifact: GgufArtifact | None = None
    speculative_decoding: SpeculativeDecodingConfig | None = None

    @property
    def total_vram_gib(self) -> float:
        return round(self.weights_gib + self.kv_and_overhead_gib, 2)

    @property
    def disk_gib(self) -> float:
        return self.disk_weights_gib if self.disk_weights_gib is not None else self.weights_gib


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
    estimated_output_tokens_per_second: float | None = None
    estimated_cost_per_million_output_tokens_usd: float | None = None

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
        try:
            meta = fetch_gguf_quant_metadata(spec.repo_id, inspect_serving=True, require_weight_sizes=True)
        except Exception:
            meta = fetch_gguf_quant_metadata(spec.repo_id, inspect_serving=True)
        chosen_quant = _pick_gguf_quant(meta.quantizations, spec.quant)
        artifact: GgufArtifact | None = None
        if meta.artifacts_by_quant and chosen_quant:
            artifact = meta.artifacts_by_quant.get(chosen_quant) or next(
                (
                    cand
                    for key, cand in meta.artifacts_by_quant.items()
                    if key.casefold() == chosen_quant.casefold()
                ),
                None,
            )
        if artifact is not None and meta.serving_metadata is None:
            try:
                meta = gguf_metadata_for_artifact(spec.repo_id, meta, artifact)
            except Exception:
                try:
                    layout = fetch_gguf_serving_metadata(
                        spec.repo_id, None, revision=artifact.revision, filename=artifact.entrypoint,
                    )
                    if layout is not None:
                        meta = replace(meta, architecture=layout.architecture or meta.architecture, serving_metadata=layout)
                except Exception:
                    pass
        if artifact is not None:
            disk_gib = bytes_to_gib(artifact.size_bytes)
            ple_bytes = host_resident_ple_bytes(spec.repo_id, meta.architecture, artifact)
            weights_gib = bytes_to_gib(max(1, artifact.size_bytes - ple_bytes))
        else:
            weights_gb = (meta.vram_gb_by_quant.get(chosen_quant or "") if chosen_quant else None) or 0.0
            weights_gib = weights_gb / 1.073741824 if weights_gb > 0 else 8.0
            disk_gib = weights_gib

        projectors = [f for f in files if "mmproj" in f.casefold() and f.casefold().endswith(".gguf")]
        vision_supported = bool(projectors)
        if spec.vision == VisionMode.ON and not vision_supported:
            raise ValueError(f"{spec.repo_id} has no mmproj GGUF projector for --vision on.")
        vision_enabled = spec.vision == VisionMode.ON or (spec.vision == VisionMode.AUTO and vision_supported)

        speculative: SpeculativeDecodingConfig | None = None
        if (
            meta.mtp is not None
            and meta.mtp.status == GgufMtpStatus.SUPPORTED
            and meta.mtp.nextn_predict_layers
            and evaluate_llamacpp_mtp(meta.architecture, meta.mtp.nextn_predict_layers).is_supported
        ):
            speculative = SpeculativeDecodingConfig(
                method=SpeculativeDecodingMethod.MTP,
                num_speculative_tokens=DEFAULT_MTP_DRAFT_TOKENS,
                nextn_predict_layers=meta.mtp.nextn_predict_layers,
            )
        elif meta.sidecar_drafts:
            speculative = resolve_sidecar_speculative_decoding(spec.repo_id, meta)
        if speculative is not None and speculative.draft_artifact is not None:
            disk_gib += bytes_to_gib(speculative.draft_artifact.size_bytes)

        req = serving_requirements(spec.context_tokens, objective=ServingObjective.GENERAL_PURPOSE)
        tuning = replace(
            tuning_for_objective(req.objective, speculative_decoding=speculative),
            parallel_slots=max(1, spec.concurrency),
        )
        tuning = tuning_for_architecture(tuning, meta.architecture, layout=meta.serving_metadata)
        tuning = tuning_for_attention_scratch(
            tuning,
            context_tokens=req.context_tokens,
            attention_head_count=attention_head_count(meta),
        )
        planned = estimate_memory(meta, weights_gb=weights_gib, requirements=req, tuning=tuning)
        memory_estimate: MemoryEstimate | None = None
        if planned.source != "conservative-fallback":
            if vision_enabled:
                planned = replace(planned, compute_gb=planned.compute_gb + _VISION_EXTRA_VRAM_GIB)
            memory_estimate = planned
            kv_gib = (
                planned.kv_cache_gb
                + planned.compute_gb
                + planned.attention_scratch_gb
                + planned.speculative_gb
            )
        else:
            kv_gib = max(1.5, weights_gib * 0.18 + (spec.context_tokens / 65_536.0) * max(1, spec.concurrency) * 1.2)
            if vision_enabled:
                kv_gib += _VISION_EXTRA_VRAM_GIB

        arch_warning: str | None = None
        if meta.architecture:
            decision = evaluate_llamacpp_architecture(meta.architecture)
            if not decision.is_supported:
                if spec.strict_arch:
                    raise ValueError(decision.message)
                arch_warning = (
                    f"Architecture {meta.architecture!r} is not in the bundled "
                    f"{decision.runtime_build} manifest; "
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
            disk_weights_gib=round(disk_gib, 2),
            memory_estimate=memory_estimate,
            serving_metadata=meta.serving_metadata,
            runtime_tuning=tuning,
            gguf_artifact=artifact,
            speculative_decoding=speculative,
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
    vast_offers: Sequence[VastOffer | NormalizedOffer] | None = None,
    prime_offers: Sequence[ComputeOffer | NormalizedOffer] | None = None,
    ssh_host_gpus: dict[str, tuple[str, int, float]] | None = None,
    local_gpu: tuple[str, int, float] | None = None,
) -> list[PlacementCandidate]:
    """Build and rank fitting GPU placements across Local, BYO-SSH, Vast, Prime, and Modal."""
    wanted_providers = {p.strip().lower() for p in spec.providers}
    allow_all = "any" in wanted_providers
    candidates: list[PlacementCandidate] = []
    required = inspection.total_vram_gib
    gpu_filter = (spec.gpu_type or "").strip().upper().replace("_", "-")
    tuning = inspection.runtime_tuning or RuntimeTuning(parallel_slots=max(1, spec.concurrency))
    active_weights = inspection.memory_estimate.active_weights_gb if inspection.memory_estimate else None
    allow_cn = _vast_cn_allowed()
    min_mbps = _vast_min_download_mbps()

    def _matches_gpu(gpu_type: str, count: int) -> bool:
        if spec.gpu_count is not None and count != spec.gpu_count:
            return False
        return not (gpu_filter and gpu_filter not in gpu_type.upper().replace("_", "-"))

    def _topology_fits(per_gpu_gib: float, count: int) -> bool:
        if inspection.engine == BackendType.LLAMACPP and inspection.memory_estimate is not None:
            return memory_fits_device(
                memory_on_topology(inspection.memory_estimate, count, per_gpu_gib),
                per_gpu_gib,
            )
        return _gpu_fits(required, per_gpu_vram_gib=per_gpu_gib, gpu_count=count, engine=inspection.engine)

    def _estimate_speed_and_ppm(
        gpu_type: str, count: int, hourly: float | None,
    ) -> tuple[float | None, float | None, float]:
        points = predict_performance(
            weights_gb=max(1.0, inspection.weights_gib),
            gpu_type=gpu_type,
            gpu_count=count,
            tuning=tuning,
            price_per_hour_usd=hourly,
            active_weights_gb=active_weights,
        )
        single = max((p.output_tokens_per_second or 0.0 for p in points if p.concurrency == 1), default=0.0)
        agg = max((p.aggregate_output_tokens_per_second or 0.0 for p in points), default=single)
        if hourly is None or agg <= 0:
            return (round(single, 1) if single > 0 else None, None, agg)
        if hourly == 0.0:
            return (round(single, 1) if single > 0 else None, 0.0, agg)
        ppm = round((hourly * 1_000_000.0) / (agg * 3600.0), 4)
        return (round(single, 1) if single > 0 else None, ppm, agg)

    # 0. Local workstation GPU / Apple Silicon (zero-account, $0 incremental)
    if local_gpu is not None and (allow_all or "local" in wanted_providers):
        gpu_name, gpu_count, per_gpu_gib = local_gpu
        if _matches_gpu(gpu_name, gpu_count) and _topology_fits(per_gpu_gib, gpu_count):
            tps, ppm, _ = _estimate_speed_and_ppm(gpu_name, gpu_count, 0.0)
            candidates.append(
                PlacementCandidate(
                    provider="local",
                    gpu_type=gpu_name,
                    gpu_count=gpu_count,
                    per_gpu_vram_gib=per_gpu_gib,
                    hourly_cost_usd=0.0,
                    one_time_cost_usd=0.0,
                    reliability_score=1.0,
                    notes="Local machine (zero-account, $0 incremental)",
                    estimated_output_tokens_per_second=tps,
                    estimated_cost_per_million_output_tokens_usd=ppm,
                )
            )

    # 1. BYO-SSH hosts ($0 incremental cost, instant start)
    for host_name, (gpu_name, gpu_count, per_gpu_gib) in (ssh_host_gpus or {}).items():
        provider_key = f"ssh://{host_name}"
        if not (allow_all or "ssh" in wanted_providers or provider_key.lower() in wanted_providers or host_name.lower() in wanted_providers):
            continue
        if not _matches_gpu(gpu_name, gpu_count):
            continue
        if _topology_fits(per_gpu_gib, gpu_count):
            tps, ppm, _ = _estimate_speed_and_ppm(gpu_name, gpu_count, 0.0)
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
                    estimated_output_tokens_per_second=tps,
                    estimated_cost_per_million_output_tokens_usd=ppm,
                )
            )

    # 2. Vast offers (typed VastOffer / NormalizedOffer boundary)
    if allow_all or "vast" in wanted_providers:
        for raw_offer in vast_offers or ():
            offer = (
                raw_offer
                if isinstance(raw_offer, NormalizedOffer)
                else NormalizedOffer.from_vast_offer(raw_offer)
            )
            gpu_name = offer.gpu_type
            if _is_excluded_vast_gpu(gpu_name):
                continue
            region = offer.region
            if not allow_cn and _is_mainland_china_location(region):
                continue
            if offer.compute_capability is not None and offer.compute_capability < VAST_FAST_DEPLOY_MIN_COMPUTE_CAPABILITY:
                continue
            if offer.cuda_max_good is not None and offer.cuda_max_good < VAST_MIN_CUDA_VERSION:
                continue
            if offer.inet_down_mbps is not None and offer.inet_down_mbps < min_mbps:
                continue
            gpu_count = offer.gpu_count
            raw_gib = offer.per_gpu_vram_gib
            per_gpu_gib = max(0.0, raw_gib - VAST_DRIVER_OVERHEAD_GIB) if raw_gib > 4.0 else raw_gib
            if offer.hourly_cost_usd is None:
                continue
            hourly_f = offer.hourly_cost_usd
            if spec.max_hourly_usd is not None and hourly_f > spec.max_hourly_usd:
                continue
            if not _matches_gpu(gpu_name, gpu_count):
                continue
            if not _topology_fits(per_gpu_gib, gpu_count):
                continue
            one_time = (
                offer.download_per_gb_usd * inspection.disk_gib * 1.073741824
                if offer.download_per_gb_usd is not None
                else 0.0
            )
            rel = offer.reliability or 0.99
            tps, ppm, _ = _estimate_speed_and_ppm(gpu_name, gpu_count, hourly_f)
            candidates.append(
                PlacementCandidate(
                    provider="vast",
                    gpu_type=gpu_name,
                    gpu_count=gpu_count,
                    per_gpu_vram_gib=round(per_gpu_gib, 1),
                    hourly_cost_usd=round(hourly_f, 4),
                    one_time_cost_usd=round(one_time, 4),
                    reliability_score=rel,
                    offer_id=offer.offer_id,
                    region=region,
                    notes="on-demand rental + local gateway tunnel",
                    estimated_output_tokens_per_second=tps,
                    estimated_cost_per_million_output_tokens_usd=ppm,
                )
            )

    # 3. Prime offers (typed ComputeOffer / NormalizedOffer boundary)
    if allow_all or "prime" in wanted_providers:
        for raw_prime in prime_offers or ():
            prime = (
                raw_prime
                if isinstance(raw_prime, NormalizedOffer)
                else NormalizedOffer.from_compute_offer(raw_prime)
            )
            if prime.is_spot != spec.spot:
                continue
            if prime.offer_id.startswith("sandbox-") and not spec.prime_volume and inspection.disk_gib + 16 > (prime.root_disk_gib or 0):
                continue
            gpu_name = prime.gpu_type
            gpu_count = prime.gpu_count
            raw_gib = prime.per_gpu_vram_gib
            per_gpu_gib = prime_gpu_capacity_gib(gpu_name, raw_gib) if raw_gib > 0 else raw_gib
            if prime.hourly_cost_usd is None:
                continue
            hourly_f = prime.hourly_cost_usd
            if prime.offer_id.startswith("sandbox-") and spec.max_spend_usd is not None and spec.max_spend_usd < hourly_f / 60:
                continue
            if spec.max_hourly_usd is not None and hourly_f > spec.max_hourly_usd:
                continue
            if not _matches_gpu(gpu_name, gpu_count):
                continue
            if not _topology_fits(per_gpu_gib, gpu_count):
                continue
            tps, ppm, _ = _estimate_speed_and_ppm(gpu_name, gpu_count, hourly_f)
            candidates.append(
                PlacementCandidate(
                    provider="prime",
                    gpu_type=gpu_name,
                    gpu_count=gpu_count,
                    per_gpu_vram_gib=round(per_gpu_gib, 1),
                    hourly_cost_usd=round(hourly_f, 4),
                    one_time_cost_usd=0.0,
                    reliability_score=prime.reliability,
                    offer_id=prime.offer_id,
                    region=prime.region,
                    notes=(
                        "estimated • interruptible spot sandbox" if spec.spot else
                        "estimated • on-demand sandbox (beta access required)" if prime.offer_id.startswith("sandbox-")
                        else "on-demand pod + HTTPS tunnel"
                    ),
                    estimated_output_tokens_per_second=tps,
                    estimated_cost_per_million_output_tokens_usd=ppm,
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
                if not _topology_fits(per_gpu_gib, count):
                    continue
                tps, ppm, _ = _estimate_speed_and_ppm(gpu_name, count, total_hourly)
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
                        estimated_output_tokens_per_second=tps,
                        estimated_cost_per_million_output_tokens_usd=ppm,
                    )
                )
                break  # keep smallest fitting count per Modal GPU SKU

    def _sort_key(c: PlacementCandidate) -> tuple[int, float, float, int, str]:
        first_hr = c.first_hour_cost_usd if c.first_hour_cost_usd is not None else math.inf
        # Free BYO-SSH always wins first, fastest local GPU preferred.
        if first_hr == 0.0:
            return (0, -(c.estimated_output_tokens_per_second or 0.0), 0.0, c.gpu_count, c.provider)
        # Paid cloud placements rank by effective $/1M output tokens (amortizing
        # first-hour download fee + slight reliability discount).
        tps = c.estimated_output_tokens_per_second or 0.0
        if tps > 0 and math.isfinite(first_hr):
            effective_ppm = (first_hr * 1_000_000.0) / (tps * 3600.0 * max(0.5, c.reliability_score))
        else:
            effective_ppm = first_hr / max(0.5, c.reliability_score)
        return (1, effective_ppm, first_hr, c.gpu_count, c.provider)

    del manifest
    return sorted(candidates, key=_sort_key)


def _default_modal_prices() -> dict[str, float]:
    """Versioned bundled Modal per-GPU hourly rates (no HTML scraping required)."""
    from ..core.modal_gpu import load_bundled_modal_prices

    return load_bundled_modal_prices()
