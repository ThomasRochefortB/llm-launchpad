"""Model-aware Vast rental comparisons for Fast Deploy."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import math
import os
import re
from typing import Any

from ..protocol.enums import BackendType, BillingModel, ComputeProvider, QuoteAvailability
from ..protocol.models import InferencePlan, OfferCostBreakdown, ProviderQuote, VastModelOffer, VastOffer, VastProviderOptions
from .compute_availability import canonical_gpu_identity, recipe_for_placement
from .llamacpp_planner import assess_memory_placement
from .quick_deploy import QuickDeployModel, QuickDeployProfile, quick_deploy_recipe
from .inference_options import COMPARISON_RENT_HOURS, COST_SCENARIO_WORKDAY, evaluate_quote_cost
from .runtime_support import load_llamacpp_support_manifest
from .modal_gpu import modal_gpu_capacity_gib
from .vast_runtime import VAST_MAX_GPU_COUNT, VAST_MIN_CUDA_VERSION
from .vast_startup_history import (
    load_vast_startup_history,
    machine_startup_stats,
)

# Fast Deploy targets interactive LLM serving with FlashAttention and tensor
# cores: Turing (sm_75) and newer. Keep VAST_MIN_COMPUTE_CAPABILITY at 5.0 in
# vast_runtime for manual deploys while filtering out legacy/mining SKUs and
# HF-throttled Mainland China hosts from automated marketplace rankings.
VAST_FAST_DEPLOY_MIN_COMPUTE_CAPABILITY = 7.5
# Baseline CUDA driver/host framebuffer reservation observed on idle NVIDIA
# marketplace cards (e.g. ~0.5-0.6 GiB between nvidia-smi memory.total and
# memory.free on RTX 5090D / RTX 4090D). Accounting for it before rental stops
# plans within 0.5 GiB of total VRAM from renting and failing pre-start checks.
VAST_DRIVER_OVERHEAD_GIB = 0.6
# Exclude ultra-slow residential links (< 250 Mbps when reported) so a 30+ GB
# model does not burn 20-45 minutes of billed rent waiting on download. Override
# with LLM_LAUNCHPAD_VAST_MIN_MBPS (set 0 to disable).
VAST_MIN_DOWNLOAD_MBPS = 250.0
_EXCLUDED_VAST_GPU_RE = re.compile(r"^(?:nvidia\s+)?cmp\b", re.IGNORECASE)


def _vast_cn_allowed() -> bool:
    return os.environ.get("LLM_LAUNCHPAD_VAST_ALLOW_CN", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _vast_min_download_mbps() -> float:
    raw = os.environ.get("LLM_LAUNCHPAD_VAST_MIN_MBPS", "").strip()
    if not raw:
        return VAST_MIN_DOWNLOAD_MBPS
    try:
        return max(0.0, float(raw))
    except ValueError:
        return VAST_MIN_DOWNLOAD_MBPS


def _is_excluded_vast_gpu(gpu_type: str | None) -> bool:
    return bool(_EXCLUDED_VAST_GPU_RE.match((gpu_type or "").strip()))


def _is_mainland_china_location(location: str | None) -> bool:
    normalized = (location or "").strip().upper()
    return normalized == "CN" or normalized.endswith(", CN") or normalized.endswith(",CN")


def vast_first_hour_cost_usd(costs: OfferCostBreakdown, download_gb: float) -> float | None:
    """An hour of rent plus downloading the weights once; ``None`` if either price is unknown.

    Hourly price alone ranked a host charging $0.039/GB first, whose ~$0.47
    of transfer outweighed the rent it saved several times over.
    """
    hourly, per_gb = costs.total_per_hour_usd, costs.download_per_gb_usd
    if (hourly is None or not math.isfinite(hourly) or hourly <= 0 or per_gb is None
            or not math.isfinite(per_gb) or per_gb < 0 or not math.isfinite(download_gb) or download_gb < 0):
        return None
    return hourly * COMPARISON_RENT_HOURS + per_gb * download_gb


def _cost_rank(costs: OfferCostBreakdown, download_gb: float) -> tuple[bool, float, bool, float]:
    """Known first-hour cost first, then hourly price; unknown prices sort last."""
    total = vast_first_hour_cost_usd(costs, download_gb)
    hourly = costs.total_per_hour_usd
    return (
        total is None, total if total is not None else math.inf,
        hourly is None, hourly if hourly is not None else math.inf,
    )


def vast_gpu_label(offer: VastOffer) -> str:
    """Use planner memory units so equivalent cards share the GPU filter."""
    return canonical_gpu_identity(offer.gpu_type, offer.gpu_memory_gib)[1]


def vast_gpu_capacity_gib(offer: VastOffer) -> float:
    """Use the reported MiB, bound by SKU framebuffer, or minus driver overhead on consumer GPUs."""
    known = modal_gpu_capacity_gib(offer.gpu_type)
    if known is not None:
        return min(offer.gpu_memory_gib, known)
    return (
        max(0.0, offer.gpu_memory_gib - VAST_DRIVER_OVERHEAD_GIB)
        if offer.gpu_memory_gib > 4.0
        else offer.gpu_memory_gib
    )


def vast_offer_is_rentable(offer: VastOffer) -> bool:
    """Whether a rental could serve *something*, independently of the model.

    The GPU filter spans every model, so it can only apply the checks that do
    not depend on one: bundle size, a known price, and the driver/architecture
    floors the pinned runtime was built against.
    """
    price = offer.costs.total_per_hour_usd
    return (
        _vast_offer_meets_runtime_floors(offer)
        and price is not None and math.isfinite(price) and price > 0
    )


def _vast_offer_meets_runtime_floors(
    offer: VastOffer,
    *,
    allow_cn: bool | None = None,
    min_mbps: float | None = None,
) -> bool:
    """Whether a host clears the model-independent Fast Deploy runtime floors.

    This is the eligibility subset of ``vast_offer_is_rentable`` that does not
    depend on pricing. It must run *before* cheapest-offer selection: picking
    the cheapest host per topology first and checking rentability afterward
    lets a cheaper incompatible host shadow a slightly more expensive host
    that could actually serve the model.
    """
    cn_ok = _vast_cn_allowed() if allow_cn is None else allow_cn
    mbps_floor = _vast_min_download_mbps() if min_mbps is None else min_mbps
    return (
        1 <= offer.gpu_count <= VAST_MAX_GPU_COUNT
        and offer.cuda_max_good is not None and offer.cuda_max_good >= VAST_MIN_CUDA_VERSION
        and offer.compute_capability is not None
        and offer.compute_capability >= VAST_FAST_DEPLOY_MIN_COMPUTE_CAPABILITY
        and not _is_excluded_vast_gpu(offer.gpu_type)
        and (cn_ok or not _is_mainland_china_location(offer.location))
        and (offer.inet_down_mbps is None or offer.inet_down_mbps >= mbps_floor)
    )


def vast_plan_for_offer(row: VastModelOffer, profile: QuickDeployProfile) -> InferencePlan | None:
    """Promote a supported runtime to a deployable local endpoint."""
    price = row.costs.total_per_hour_usd
    manifest = load_llamacpp_support_manifest(profile.gguf_architecture)
    # An architecture Launchpad can only build has no pinned image to rent, so
    # no offer can serve it however capable the hardware is.
    if manifest.build_recipe or not vast_offer_is_rentable(row.offer) or price is None or not math.isfinite(price) or price <= 0:
        return None
    single_tps = max(
        (
            point.output_tokens_per_second or 0.0
            for point in row.assessment.performance
            if point.concurrency == 1
        ),
        default=0.0,
    ) or None
    quote = ProviderQuote(
        id=row.id.replace(":comparison:", ":deploy:"), recipe_id=row.recipe.id,
        # Modal and Prime quotes carry this, and the deploy screen resolves a
        # plan's catalog profile through it. Without it a Vast plan fell back to
        # matching recipe ids across a separately cached catalog, which failed.
        configuration_id=profile.id,
        provider=ComputeProvider.VAST, provider_reference=row.offer.id,
        gpu_type=row.offer.gpu_type, gpu_count=row.offer.gpu_count,
        gpu_memory_gb=vast_gpu_capacity_gib(row.offer) if row.recipe.gguf_artifact else row.offer.gpu_memory_gib,
        price_per_hour_usd=price, billing_model=BillingModel.PROVISIONED,
        availability=QuoteAvailability.AVAILABLE, region=row.offer.location,
        security="datacenter" if row.offer.datacenter else "verified marketplace",
        estimated_output_tokens_per_second=single_tps,
        provider_options=VastProviderOptions(
            row.offer.id, row.disk_gb, price, row.offer.machine_id, row.offer.gpu_count,
            max_first_hour_cost_usd=vast_first_hour_cost_usd(row.costs, row.download_gb),
            download_gb=row.download_gb,
        ),
        is_estimate=True,
        one_time_cost_usd=(
            row.costs.download_per_gb_usd * row.download_gb
            if row.costs.download_per_gb_usd is not None else None
        ),
    )
    evaluation = evaluate_quote_cost(quote, COST_SCENARIO_WORKDAY, includes_storage=True)
    return InferencePlan(
        recipe=row.recipe, quote=quote, assessment=row.assessment,
        estimated_monthly_cost_usd=evaluation.estimated_monthly_cost_usd,
        estimated_cost_per_million_output_tokens_usd=(
            evaluation.estimated_cost_per_million_output_tokens_usd
        ),
        cost=evaluation,
    )


def deployable_vast_offers(
    model: QuickDeployModel,
    offers: tuple[VastOffer, ...],
) -> tuple[VastModelOffer, ...]:
    """Return only the rows a user can actually rent for this model.

    Fast Deploy showed every memory-fitting offer and labelled the unrentable
    ones, which advertised prices and GPU types that led nowhere.
    """
    return _deployable_vast_offers_cached(model, offers, _vast_cn_allowed(), _vast_min_download_mbps())


@lru_cache(maxsize=128)
def _deployable_vast_offers_cached(
    model: QuickDeployModel,
    offers: tuple[VastOffer, ...],
    allow_cn: bool,
    min_mbps: float,
) -> tuple[VastModelOffer, ...]:
    profiles = {quick_deploy_recipe(profile).id: profile for profile in model.profiles}
    return tuple(
        row for row in _vast_offers_for_model_cached(model, offers, allow_cn, min_mbps)
        if row.recipe.id in profiles
        and vast_plan_for_offer(row, profiles[row.recipe.id]) is not None
    )


def _costs_for_disk(offer: VastOffer, disk_gb: int) -> OfferCostBreakdown:
    """Estimate resized disk at the quoted per-GB rate; retain unknown prices."""
    costs = offer.costs
    if disk_gb == offer.disk_gb:
        return costs
    if costs.disk_per_hour_usd is None or offer.disk_gb <= 0:
        return replace(costs, disk_per_hour_usd=None, total_per_hour_usd=None)
    disk = costs.disk_per_hour_usd * disk_gb / offer.disk_gb
    total = (
        costs.total_per_hour_usd - costs.disk_per_hour_usd + disk
        if costs.total_per_hour_usd is not None else None
    )
    return replace(costs, disk_per_hour_usd=disk, total_per_hour_usd=total)


def vast_offers_for_model(
    model: QuickDeployModel,
    offers: tuple[VastOffer, ...],
) -> tuple[VastModelOffer, ...]:
    """Return the cheapest full-context fit for each quant and GPU topology.

    These comparisons do not certify the host, runtime, or endpoint transport.
    Incomplete model metadata cannot establish a fit and is excluded.
    """
    return _vast_offers_for_model_cached(model, offers, _vast_cn_allowed(), _vast_min_download_mbps())


@lru_cache(maxsize=128)
def _vast_offers_for_model_cached(
    model: QuickDeployModel,
    offers: tuple[VastOffer, ...],
    allow_cn: bool,
    min_mbps: float,
) -> tuple[VastModelOffer, ...]:
    result: list[VastModelOffer] = []
    seen_recipes: set[str] = set()
    for profile in model.profiles:
        memory = profile.memory_estimate
        recipe = quick_deploy_recipe(profile)
        if (
            recipe.id in seen_recipes or recipe.backend != BackendType.LLAMACPP
            or memory is None or recipe.serving_requirements is None
            or recipe.runtime_tuning is None
            or recipe.serving_requirements.context_tokens < model.max_context_tokens
            or not math.isfinite(memory.weights_gb) or memory.weights_gb <= 0
        ):
            continue
        seen_recipes.add(recipe.id)
        artifact = recipe.gguf_artifact
        draft_bytes = (
            recipe.speculative_decoding.draft_artifact.size_bytes
            if recipe.speculative_decoding is not None
            and recipe.speculative_decoding.draft_artifact is not None
            else 0
        )
        download_gb = (
            (artifact.size_bytes + draft_bytes) / 1e9
            if artifact is not None
            else memory.weights_gb + draft_bytes / 1e9
        )
        # Model weights plus download/metadata headroom and room for the image.
        # Keep at least the discovery allocation so small models are not shown
        # at an artificially discounted disk price.
        required_disk = max(100, math.ceil(download_gb * 1.1 + 10))
        grouped: dict[tuple[str, int, float], tuple[VastOffer, int, OfferCostBreakdown]] = {}
        for offer in offers:
            if not _vast_offer_meets_runtime_floors(offer, allow_cn=allow_cn, min_mbps=min_mbps):
                # Skip hosts that can never run the pinned runtime before
                # price selection: an incompatible host must not shadow the
                # cheapest eligible host of the same topology.
                continue
            disk = max(required_disk, offer.disk_gb)
            capacity = offer.disk_capacity_gb if offer.disk_capacity_gb is not None else offer.disk_gb
            if capacity < disk:
                continue
            costs = _costs_for_disk(offer, disk)
            shape = (offer.gpu_type, offer.gpu_count, offer.gpu_memory_gib)
            existing = grouped.get(shape)
            if existing is None or (
                (_cost_rank(costs, download_gb), -(offer.inet_down_mbps or 0.0), offer.id)
                < (_cost_rank(existing[2], download_gb), -(existing[0].inet_down_mbps or 0.0), existing[0].id)
            ):
                grouped[shape] = (offer, disk, costs)
        for offer, disk, costs in grouped.values():
            capacity = vast_gpu_capacity_gib(offer) if artifact else offer.gpu_memory_gib
            offer_recipe = recipe_for_placement(recipe, capacity)
            assert offer_recipe.runtime_tuning is not None
            assessment = assess_memory_placement(
                memory, model_id=offer_recipe.model_id,
                revision=None,
                quant=offer_recipe.quant,
                runtime_id=profile.llamacpp_runtime_id,
                requirements=recipe.serving_requirements,
                tuning=offer_recipe.runtime_tuning,
                gpu_type=offer.gpu_type, gpu_count=offer.gpu_count,
                gpu_memory_gb=capacity,
                price_per_hour_usd=costs.total_per_hour_usd,
                artifact=artifact,
                provider=ComputeProvider.VAST,
            )
            if not assessment.fits or not assessment.gpu_resident:
                continue
            result.append(VastModelOffer(
                id=f"vast:comparison:{recipe.id}:{offer.id}", recipe=offer_recipe,
                offer=offer, gpu_label=vast_gpu_label(offer), disk_gb=disk,
                costs=costs, assessment=assessment, download_gb=download_gb,
            ))
    if not result:
        return ()
    history = _cached_startup_history()
    return tuple(sorted(result, key=lambda row: _vast_row_sort_key(row, history)))


def _cached_startup_history() -> dict[str, Any] | None:
    """Best-effort measured history; a corrupt file means no evidence."""
    try:
        return load_vast_startup_history()
    except Exception:
        return None


def _vast_row_sort_key(
    row: VastModelOffer, history: dict[str, Any] | None
) -> tuple[bool, float, bool, float, int, float, str]:
    """Cost first, measured startup second: keep the cheapest-host default.

    Cost is the first hour including the weight download, not the hourly
    price: transfer is billed per GB and varies more than rent between hosts.
    A machine with a recent successful observation sorts ahead of an
    unmeasured one at the *same* cost, so evidence moves the needle without
    ever spending more than the cheapest tier. ``inet_down`` stays out of the
    ranking entirely: advertised bandwidth predicts startup poorly.
    """
    stats = machine_startup_stats(history, row.offer.machine_id or "")
    return (
        *_cost_rank(row.costs, row.download_gb),
        0 if stats is not None else 1,
        stats["healthy_seconds"] if stats is not None else 0.0,
        row.id,
    )
