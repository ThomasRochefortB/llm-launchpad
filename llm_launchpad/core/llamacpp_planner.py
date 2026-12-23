"""Full-context memory planning and runtime argument generation for llama.cpp."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, UTC
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
from typing import Any
from collections.abc import Iterable

from ..protocol.enums import CertificationState, ComputeProvider, EvidenceLevel, ServingObjective
from ..protocol.models import (
    GgufArtifact,
    MemoryEstimate,
    PerformancePoint,
    PlacementAssessment,
    RuntimeAttestation,
    RuntimeTuning,
    ServingRequirements,
    SpeculativeDecodingConfig,
)
from .config import SETTINGS_DIR
from .coerce import optional_float
from .fit_calibration import calibration_key, load_memory_calibration
from .gguf_metadata import GgufServingMetadata
from .hf_models import GgufQuantMetadata


PLANNER_SCHEMA_VERSION = 4
CERTIFICATE_CACHE_PATH = SETTINGS_DIR / "serving_certificates.json"

# Conservative relative decode capacity (roughly memory-bandwidth anchored to
# T4 = 1.0). The values only rank unmeasured candidates; measured performance
# always supersedes them. Keys are matched canonically (exact first, then the
# normalized form), so "A100-80GB" resolves to its own entry rather than to
# the earlier "A100" substring.
_GPU_THROUGHPUT_INDEX = {
    "A16": 0.8,
    "P40": 0.9,
    "T4": 1.0,
    "RTX 3060": 1.1,
    "RTX 4060 Ti": 1.1,
    "L4": 1.25,
    "RTX A4000": 1.3,
    "RTX 4000 Ada": 1.3,
    "A10": 1.4,
    "RTX 3070": 1.4,
    "RTX 2080 Ti": 1.6,
    "RTX 4070": 1.6,
    "RTX 4500 Ada": 1.6,
    "RTX A4500": 1.7,
    "RTX 5060 Ti": 1.7,
    "Q RTX 6000": 1.8,
    "RTX 4070 Ti": 1.8,
    "A40": 2.0,
    "RTX 3080": 2.0,
    "RTX A5000": 2.0,
    "RTX 5000 Ada": 2.1,
    "RTX PRO 4000": 2.1,
    "A30": 2.2,
    "RTX 3080 Ti": 2.2,
    "RTX 5070": 2.2,
    "RTX A6000": 2.2,
    "RTX 3090": 2.3,
    "RTX 4080": 2.4,
    "RTX PRO 4500": 2.4,
    "A100": 2.8,
    "A100-40GB": 2.8,
    "RTX 5070 Ti": 2.8,
    "A100-80GB": 3.0,
    "RTX 5080": 3.1,
    "RTX 5880 Ada": 3.1,
    "RTX 6000 Ada": 3.2,
    "L40S": 3.3,
    "RTX 4090": 3.5,
    "RTX PRO 5000": 3.9,
    "RTX 6000D": 4.4,
    "RTX 5090": 4.7,
    "RTX-PRO-6000": 4.8,
    "H100": 5.5,
    "H100!": 5.5,
    "H20": 5.8,
    "GH200": 6.0,
    "H200": 6.1,
    "B100": 8.5,
    "B200": 9.0,
    "B200+": 9.0,
    "B300": 9.8,
}

# Canonical names plus the spellings providers and logs use for the same card.
_GPU_TYPE_ALIASES = {
    "A100": ("A100-40GB",),
    "A100-80GB": (
        "A100 SXM4",
        "A100-SXM4-80GB",
        "A100 PCIE",
        "A100-PCIE-80GB",
        "A800",
        "A800-80GB",
        "A800 SXM4",
        "A800 PCIE",
    ),
    "H100": (
        "H100!",
        "H100 SXM",
        "H100 SXM5",
        "H100 NVL",
        "H100 PCIE",
        "H100 80GB HBM3",
        "H800",
        "H800 SXM",
        "H800 PCIE",
        "H800 NVL",
    ),
    "H200": ("H200 SXM", "H200 SXM5", "H200 NVL", "H200 141GB"),
    "B200": ("B200+", "B200 SXM", "B200 SXM6"),
    "B300": ("B300+", "B300 SXM"),
    "Q RTX 6000": ("Quadro RTX 6000",),
    "RTX 3090": ("RTX 3090 Ti",),
    "RTX 4000 Ada": ("RTX 4000Ada", "RTX 4000 SFF Ada", "RTX 4000 Ada Generation"),
    "RTX 4070": ("RTX 4070 SUPER", "GeForce RTX 4070"),
    "RTX 5000 Ada": ("RTX 5000Ada", "RTX 5000 Ada Generation"),
    "RTX 5880 Ada": ("RTX 5880Ada", "RTX 5880 Ada Generation"),
    "RTX 4070 Ti": ("RTX 4070 Ti SUPER",),
    "RTX 4080": ("RTX 4080 SUPER",),
    "RTX 4090": ("RTX 4090D", "GeForce RTX 4090", "RTX 4090 48G", "RTX 4090D 48G"),
    "RTX 5090": ("RTX 5090D", "RTX 5090D v2", "GeForce RTX 5090"),
    "RTX 6000 Ada": ("RTX 6000Ada", "RTX 6000 Ada Generation", "L40"),
    "RTX 6000D": ("RTX PRO 6000D", "RTX 6000D Blackwell", "RTX PRO 6000D Blackwell"),
    "RTX PRO 4000": ("RTX PRO 4000 Blackwell", "RTX PRO 4000 SFF"),
    "RTX PRO 4500": ("RTX PRO 4500 Blackwell", "RTX PRO 4500 WS"),
    "RTX PRO 5000": (
        "RTX PRO 5000 Blackwell",
        "RTX PRO 5000 WS",
        "RTX PRO 5000 48G",
        "RTX PRO 5000 72G",
    ),
    "RTX-PRO-6000": (
        "RTX PRO 6000",
        "RTXPRO6000",
        "RTX-PRO6000",
        "RTX PRO 6000 WS",
        "RTX PRO 6000 S",
        "RTX PRO 6000 Max-Q",
        "RTX PRO 6000 Blackwell",
        "RTX PRO 6000 Blackwell Workstation Edition",
        "RTX PRO 6000 Blackwell Server Edition",
        "RTX PRO 6000 Blackwell Max-Q",
    ),
}

_CACHE_BLOCKS = {
    "f32": (1, 4),
    "f16": (1, 2),
    "bf16": (1, 2),
    "q8_0": (32, 34),
    "q5_0": (32, 22),
    "q5_1": (32, 24),
    "q4_0": (32, 18),
    "q4_1": (32, 20),
}
_RECURRENT_QWEN_ARCHITECTURES = frozenset({"qwen35", "qwen35moe", "qwen3next", "qwen4exp"})
_NEMOTRON_HYBRID_ARCHITECTURES = frozenset({"nemotron_h", "nemotron_h_moe"})
_HOUSEHOLDER_SSM_ARCHITECTURES = frozenset({"nemochonk"})
_SSM_HYBRID_ARCHITECTURES = (
    _RECURRENT_QWEN_ARCHITECTURES | _NEMOTRON_HYBRID_ARCHITECTURES | _HOUSEHOLDER_SSM_ARCHITECTURES
)
_MLA_HYBRID_ARCHITECTURES = frozenset({"kimi-k3", "kimi-linear", "glm5next", "glm5-next"})
# Known users of the standard dual sliding-window/full cache (metadata-driven
# SWA also handles any architecture that supplies sliding_window + pattern).
_SWA_ARCHITECTURES = frozenset({
    "beam", "cohere2", "cohere2moe", "ergo", "gemma2", "gemma3", "gemma4",
    "gpt-oss", "inkling2", "inkling2_loop", "mimo2", "muse-glimmer", "muse-spark",
})
# DeepSeek V4/V4.1 declare sliding_window for local attention but manage KV
# through custom compression ratios rather than llama_kv_cache_iswa.
_NON_STANDARD_SWA_ARCHITECTURES = frozenset({"deepseek4", "deepseek41"})

_MANAGED_FLAGS_WITH_VALUES = {
    "-c",
    "--ctx-size",
    "-np",
    "--parallel",
    "-b",
    "--batch-size",
    "-ub",
    "--ubatch-size",
    "-ctk",
    "--cache-type-k",
    "-ctv",
    "--cache-type-v",
    "-fa",
    "--flash-attn",
    "-ngl",
    "--n-gpu-layers",
    "--gpu-layers",
    "--kv-unified-per-slot",
    "-fit",
    "--fit",
    "-fitt",
    "--fit-target",
}

_MANAGED_STANDALONE_FLAGS = {
    "-kvu",
    "--kv-unified",
    "-no-kvu",
    "--no-kv-unified",
    "--swa-full",
}

_PLACEMENT_FLAGS_WITH_VALUES = {"-sm", "--split-mode", "-ts", "--tensor-split", "-lv", "--verbosity"}


def serving_requirements(
    context_tokens: int,
    *,
    objective: ServingObjective = ServingObjective.GENERAL_PURPOSE,
    max_hourly_cost_usd: float | None = None,
) -> ServingRequirements:
    """Build the invariant requirements used by Fast Deploy."""

    return ServingRequirements(
        context_tokens=max(1, int(context_tokens)),
        objective=objective,
        full_context_per_request=True,
        gpu_only=True,
        max_hourly_cost_usd=max_hourly_cost_usd,
    )


def tuning_for_objective(
    objective: ServingObjective,
    *,
    speculative_decoding: SpeculativeDecodingConfig | None = None,
) -> RuntimeTuning:
    """Return stable initial tuning for a workload objective.

    Calibration evidence can replace this in future catalog revisions. These
    defaults use llama.cpp's unified KV cache: every slot advertises the full
    model context while concurrent requests share one dynamically allocated
    pool instead of reserving a full worst-case context per slot. The slot
    count comes from ``ServingObjective.parallel_slots`` so vLLM plans use
    the same capacity per tier.
    """

    return RuntimeTuning(
        parallel_slots=objective.parallel_slots,
        batch_size=2048,
        ubatch_size=512,
        cache_type_k=QUANTIZED_KV_CACHE_TYPE,
        cache_type_v=QUANTIZED_KV_CACHE_TYPE,
        flash_attention=True,
        gpu_layers="all",
        speculative_decoding=speculative_decoding,
    )


# Memory fields on estimates, quotes and assessments are planner GiB; provider
# capacities arrive in their own display units. Converting the requirement to
# bytes once keeps GB/GiB/MiB boundaries explicit instead of scattering
# ``/ 1000`` and ``/ 1024`` through every comparison.
_GIB_TO_BYTES = 1024**3
_MIB_TO_BYTES = 1024**2


def gib_to_bytes(gib: float) -> int:
    """Convert planner GiB to whole bytes for a unit-safe comparison."""
    return int(round(max(0.0, float(gib)) * _GIB_TO_BYTES))


def bytes_to_gib(size: int) -> float:
    return size / _GIB_TO_BYTES


def device_capacity_bytes(capacity_gib: float) -> int:
    """Return the usable bytes of one device quoted in planner GiB."""
    return gib_to_bytes(capacity_gib)


def _gpu_reserve_mib(capacity_bytes: int) -> int:
    return max(2048, (capacity_bytes + 20 * _MIB_TO_BYTES - 1) // (20 * _MIB_TO_BYTES))


def _ceil_div(size: int, divisor: int) -> int:
    return (size + divisor - 1) // divisor


def _align(size: int, quantum: int) -> int:
    return _ceil_div(size, quantum) * quantum


# A graph built without flash attention reserves its attention scores in full,
# and that reservation is linear in the physical batch. Prompt processing is
# faster with a larger batch, so the planner spends up to this much device
# memory on it -- the same ceiling the compute-buffer heuristic uses -- and
# then trades batch size for the context rather than buying GPUs to hold a
# buffer none of them can share.
ATTENTION_SCRATCH_BUDGET_GB = 16.0

# Below 64 tokens per batch llama.cpp's prompt processing degrades sharply, so
# that is the floor: a plan that still does not fit there is one the hardware
# genuinely cannot serve, not one to shrink further.
_UBATCH_LADDER: tuple[int, ...] = (512, 256, 128, 64)

# Explicit smaller-context alternatives offered alongside the full-context
# default. The default never moves: these are labeled fallbacks for hardware
# that cannot hold the whole window, not a silent reduction of what is served.
CONTEXT_ALTERNATIVES: tuple[int, ...] = (131_072, 65_536, 32_768)

# Bounded physical-batch alternatives for memory search. The default 512 leads;
# smaller rungs only trade prompt-processing speed for fit, never quality.
BATCH_ALTERNATIVES: tuple[int, ...] = (2048, 1024, 512)


@dataclass(frozen=True)
class ServingVariant:
    """One labeled serving configuration evaluated for a hardware pairing."""

    requirements: ServingRequirements
    tuning: RuntimeTuning
    memory: MemoryEstimate
    assessment: PlacementAssessment
    label: str


def ubatch_for_attention_scratch(
    gb_per_ubatch_token: float,
    *,
    max_ubatch: int = _UBATCH_LADDER[0],
) -> int:
    """Return the largest physical batch whose attention scratch stays in budget.

    The ladder is where a batch is stepped *down* to, never a ceiling to impose:
    a caller asking for a batch above it that already fits the budget keeps the
    batch it asked for. Clamping to the ladder's top rung silently shrank a
    configured batch on the strength of a scratch cost of nearly nothing, while
    a cost of exactly nothing was left alone -- the same request answered two
    different ways either side of zero.
    """

    if gb_per_ubatch_token <= 0:
        return max_ubatch
    if gb_per_ubatch_token * max_ubatch <= ATTENTION_SCRATCH_BUDGET_GB:
        return max_ubatch
    for ubatch in _UBATCH_LADDER:
        if ubatch <= max_ubatch and gb_per_ubatch_token * ubatch <= ATTENTION_SCRATCH_BUDGET_GB:
            return ubatch
    return min(max_ubatch, _UBATCH_LADDER[-1])


def tuning_for_attention_scratch(
    tuning: RuntimeTuning,
    *,
    context_tokens: int,
    attention_head_count: int | None,
) -> RuntimeTuning:
    """Size the physical batch against a non-flash-attention graph's scores.

    Flash attention keeps the scores out of memory, so the batch is free to
    stay at its default. Without it the scores are reserved as
    ``[n_ctx x n_ubatch x n_head]``, which at a long context is larger than any
    device -- and since every device builds its own graph, adding GPUs does not
    help. Trading the batch down is the lever that does.
    """

    if tuning.flash_attention or not attention_head_count or attention_head_count <= 0:
        return tuning
    # Only the scores matter for this trade: they are the plane count that
    # makes a long context unservable, and they scale with the batch exactly
    # as the masks do.
    per_token_gb = bytes_to_gib(_align(context_tokens, 256) * (attention_head_count + 1) * 4)
    ubatch = ubatch_for_attention_scratch(per_token_gb, max_ubatch=tuning.ubatch_size)
    return replace(tuning, ubatch_size=ubatch)


def tuning_for_architecture(
    tuning: RuntimeTuning,
    architecture: str | None,
    *,
    layout: GgufServingMetadata | None = None,
) -> RuntimeTuning:
    """Apply correctness requirements and safe KV defaults for an architecture."""
    if architecture == "glm5next":
        return replace(tuning, flash_attention=False, cache_type_k="f16", cache_type_v="f16")
    if not tuning.flash_attention and (tuning.cache_type_k != "f16" or tuning.cache_type_v != "f16"):
        tuning = replace(tuning, cache_type_k="f16", cache_type_v="f16")
    if (
        default_cache_type(architecture, layout=layout) == "f16"
        and tuning.cache_type_k == QUANTIZED_KV_CACHE_TYPE
        and tuning.cache_type_v == QUANTIZED_KV_CACHE_TYPE
    ):
        tuning = replace(tuning, cache_type_k="f16", cache_type_v="f16")
    if layout is not None:
        cache_k = tuning.cache_type_k
        cache_v = tuning.cache_type_v
        if cache_k != "f16" and not _head_dims_support_cache_type(layout, cache_k):
            cache_k = "f16"
        if cache_v != "f16" and not _head_dims_support_cache_type(layout, cache_v):
            cache_v = "f16"
        if cache_k != tuning.cache_type_k or cache_v != tuning.cache_type_v:
            tuning = replace(tuning, cache_type_k=cache_k, cache_type_v=cache_v)
    return tuning


# Ordered most to least precise. The runtime accepts more types than these;
# the planner only offers the ones whose memory cost it models exactly.
KV_CACHE_TYPES: tuple[str, ...] = ("f16", "q8_0", "q4_0")


# Default to q8_0 KV cache on standard, SWA, and SSM-hybrid architectures when
# FlashAttention is enabled and head dimensions align with q8_0's 32-element
# block size. Keep MLA-compressed families (which already compress KV in the
# attention design itself) and FlashAttention-disabled architectures on f16.
F16_KV_ARCHITECTURES: frozenset[str] = frozenset({
    "deepseek2", "deepseek32", "deepseek4", "deepseek41", "dots3note",
    "glm-dsa", "glm5-next", "glm5next", "kimi-k3", "kimi-k31", "kimi-linear",
    "mistral-large4",
})
QUANTIZED_KV_CACHE_TYPE = "q8_0"


def _head_dims_support_cache_type(layout: GgufServingMetadata | None, cache_type: str) -> bool:
    """Return True when known head dimensions divide the cache block size."""
    block, _ = _CACHE_BLOCKS.get(cache_type.strip().casefold(), (1, 2))
    if block <= 1 or layout is None:
        return True
    dims = (
        layout.attention_key_length,
        layout.attention_value_length,
        layout.attention_key_length_swa,
        layout.attention_value_length_swa,
    )
    return all(dim % block == 0 for dim in dims if dim and dim > 0)


def default_cache_type(
    architecture: str | None,
    *,
    layout: GgufServingMetadata | None = None,
) -> str:
    """Return the KV precision Fast Deploy plans with for an architecture."""

    key = (architecture or "").strip().casefold()
    if key and key in F16_KV_ARCHITECTURES:
        return "f16"
    if layout is not None and (layout.attention_key_length_mla or layout.attention_value_length_mla):
        return "f16"
    if not _head_dims_support_cache_type(layout, QUANTIZED_KV_CACHE_TYPE):
        return "f16"
    return QUANTIZED_KV_CACHE_TYPE


def with_cache_type(tuning: RuntimeTuning, cache_type: str) -> RuntimeTuning:
    """Return tuning that stores the KV cache at one precision.

    The pinned runtime can only quantize the V cache while flash attention is
    enabled, so a quantized request without it is a planner error rather than
    something to silently downgrade. Callers compare precisions by deploying
    each one: quantization halves cache bandwidth but adds dequantization work,
    so whether it is faster is a property of the placement, not of the format.
    """

    kind = cache_type.strip().casefold()
    if kind not in KV_CACHE_TYPES:
        supported = ", ".join(KV_CACHE_TYPES)
        raise ValueError(f"Unsupported KV cache type {cache_type!r}; expected one of {supported}.")
    if kind != "f16" and not tuning.flash_attention:
        raise ValueError("A quantized KV cache requires flash attention in the pinned runtime.")
    return replace(tuning, cache_type_k=kind, cache_type_v=kind)


def memory_for_cache_type(
    memory: MemoryEstimate,
    *,
    from_cache_type: str,
    to_cache_type: str,
) -> MemoryEstimate:
    """Retarget an existing estimate at a different KV precision.

    The KV term is linear in bytes per cache element, so a known estimate can be
    rescaled exactly instead of re-reading GGUF metadata. Weights, compute and
    speculative buffers are unaffected by cache precision. The reserve is left
    alone here because it is a property of the device, not the cache; callers
    pass the result to ``assess_memory_placement``, which recomputes it.
    """

    source_key = from_cache_type.strip().casefold()
    target_key = to_cache_type.strip().casefold()
    if source_key not in _CACHE_BLOCKS:
        raise ValueError(f"Unknown source cache type: {from_cache_type!r}")
    if target_key not in _CACHE_BLOCKS:
        raise ValueError(f"Unknown target cache type: {to_cache_type!r}")
    if memory.source != "gguf-metadata" or memory.recurrent_gb > 0 or memory.speculative_gb > 0:
        raise ValueError(
            "Only a metadata-derived estimate can be rescaled; the fallback "
            "heuristic and recurrent or draft state do not model this cache precision change."
        )
    source_width, source_bytes = _CACHE_BLOCKS[source_key]
    target_width, target_bytes = _CACHE_BLOCKS[target_key]
    numerator = target_bytes * source_width
    denominator = source_bytes * target_width
    layers = tuple(_ceil_div(value * numerator, denominator) for value in memory.layer_cache_bytes)
    kv_bytes = (
        sum(layers) if layers else _ceil_div(gib_to_bytes(memory.kv_cache_gb) * numerator, denominator)
    )
    kv_gb = bytes_to_gib(kv_bytes)
    count = max(1, len(memory.per_device_required_gb))
    retuned = replace(memory, kv_cache_gb=kv_gb, layer_cache_bytes=layers)
    per_device = _estimate_device_requirements(
        retuned, gpu_count=count, reserve_bytes=gib_to_bytes(memory.reserve_gb / count),
    )
    return replace(retuned, total_gb=sum(per_device), per_device_required_gb=per_device)


def compile_server_args(
    requirements: ServingRequirements,
    tuning: RuntimeTuning,
    *,
    extra_args: Iterable[str] = (),
    gpu_count: int | None = None,
) -> tuple[str, ...]:
    """Compile canonical llama.cpp arguments, stripping managed duplicates."""

    extras = _without_managed_args(tuple(extra_args), pinned_topology=gpu_count is not None)
    arguments = [
        "--ctx-size",
        str(requirements.context_tokens),
        "--parallel",
        str(max(1, tuning.parallel_slots)),
        "--batch-size",
        str(max(1, tuning.batch_size)),
        "--ubatch-size",
        str(max(1, min(tuning.ubatch_size, tuning.batch_size))),
        "--cache-type-k",
        tuning.cache_type_k,
        "--cache-type-v",
        tuning.cache_type_v,
        "--flash-attn",
        "on" if tuning.flash_attention else "off",
        # An explicit parallel count otherwise selects llama.cpp's partitioned
        # KV mode in the pinned runtime, which divides --ctx-size by the number
        # of slots. Unified KV plus a per-slot cap preserves the full advertised
        # context for every individual request while retaining continuous
        # batching for ordinary shorter requests.
        "--kv-unified",
        "--kv-unified-per-slot",
        str(requirements.context_tokens),
        # Keep context and layer count explicit; the runtime projection is
        # checked separately because llama-server may start after a refused fit.
        "--fit",
        "on",
        "--fit-target",
        str(max(2048, tuning.fit_target_mib)),
    ]
    if requirements.gpu_only:
        arguments.extend(["--n-gpu-layers", tuning.gpu_layers or "all"])
    if gpu_count is not None:
        arguments.extend(["--verbosity", "4", "--split-mode", "layer"])
        if gpu_count > 1:
            # Match the planner's contiguous equal split. Without this flag
            # llama.cpp assigns layers in proportion to each GPU's free VRAM.
            arguments.extend(["--tensor-split", ",".join(["1"] * gpu_count)])
    arguments.extend(extras)
    return tuple(arguments)


def compile_server_args_string(
    requirements: ServingRequirements,
    tuning: RuntimeTuning,
    *,
    extra_args: Iterable[str] = (),
    gpu_count: int | None = None,
) -> str:
    """Return shell-safe canonical llama.cpp server arguments."""

    return shlex.join(compile_server_args(requirements, tuning, extra_args=extra_args, gpu_count=gpu_count))


def _distribute_uniform_bytes(
    shardable_bytes: int, fixed_bytes: int, gpu_count: int, layer_count: int | None,
) -> tuple[int, ...]:
    """Split whole layers across GPUs, replicating fixed bytes on each GPU."""
    count = max(1, gpu_count)
    layers = max(count, layer_count or 0)
    base, extra = divmod(layers, count)
    return tuple(_ceil_div(shardable_bytes * (base + (index < extra)), layers) + fixed_bytes for index in range(count))


def _estimate_device_requirements(
    memory: MemoryEstimate, *, gpu_count: int, reserve_bytes: int,
) -> tuple[float, ...]:
    count = max(1, gpu_count)
    workspace = gib_to_bytes(memory.compute_gb) + gib_to_bytes(memory.attention_scratch_gb)
    fixed = workspace + reserve_bytes
    weights = gib_to_bytes(memory.weights_gb)
    cache = gib_to_bytes(memory.kv_cache_gb)
    draft_workspace = gib_to_bytes(memory.speculative_gb)
    if not memory.layer_cache_bytes:
        assigned = _distribute_uniform_bytes(weights + cache + draft_workspace, fixed, count, memory.total_layer_count)
    else:
        # The layer split is contiguous. Include the output layer when
        # estimating the weight split; it has no KV cache of its own.
        layers = (*memory.layer_cache_bytes, 0)
        block_weights = _ceil_div(weights, len(layers))
        assigned_bytes = [fixed + draft_workspace] * count
        for index, layer_bytes in enumerate(layers):
            device = (index * count) // len(layers)
            assigned_bytes[device] += block_weights + layer_bytes
        assigned = tuple(assigned_bytes)
    return tuple(bytes_to_gib(value) for value in assigned)


def memory_on_topology(
    memory: MemoryEstimate, gpu_count: int, gpu_memory_gb: float | None,
) -> MemoryEstimate:
    """Rebase memory on a topology using the same margin as the runtime."""
    reserve_bytes = _gpu_reserve_mib(device_capacity_bytes(gpu_memory_gb)) * _MIB_TO_BYTES if gpu_memory_gb else 0
    per_device = _estimate_device_requirements(memory, gpu_count=gpu_count, reserve_bytes=reserve_bytes)
    return replace(
        memory,
        per_device_required_gb=per_device,
        total_gb=sum(per_device),
        reserve_gb=bytes_to_gib(reserve_bytes * len(per_device)),
    )


def memory_fits_device(memory: MemoryEstimate, capacity_gib: float) -> bool:
    """Compare before rounding for display."""
    return max(map(gib_to_bytes, memory.per_device_required_gb), default=gib_to_bytes(memory.total_gb)) <= device_capacity_bytes(capacity_gib)


def estimate_memory(
    metadata: GgufQuantMetadata,
    *,
    weights_gb: float,
    requirements: ServingRequirements,
    tuning: RuntimeTuning,
    gpu_count: int = 1,
    gpu_memory_gb: float | None = None,
) -> MemoryEstimate:
    """Estimate full-context llama.cpp memory using GGUF architecture metadata."""

    weights = gib_to_bytes(weights_gb)
    context = _align(max(1, requirements.context_tokens), 256)
    allocation = _cache_allocation(metadata, context, tuning, weights_bytes=weights)

    # Compute graphs, CUDA workspaces, and allocations outside the model/KV
    # tensors are deliberately conservative until an exact runtime certificate
    # replaces this estimate. Every device builds the whole graph for the
    # layers it holds, so this is a per-device cost that extra GPUs replicate
    # rather than divide.
    compute = max(3 * _GIB_TO_BYTES // 2, min(
        16 * _GIB_TO_BYTES,
        _ceil_div(weights * 8, 100) + _ceil_div(tuning.batch_size * _GIB_TO_BYTES, 4096),
    ))
    layout = metadata.serving_metadata
    if (
        metadata.architecture == "gemma4" and layout is not None and not layout.expert_count
        and allocation.complete and tuning.flash_attention and tuning.ubatch_size <= 512
        and tuning.batch_size <= 2048
    ):
        # At these batches, b12464's dense Gemma 4 graphs reserve under 0.6 GiB
        # beyond the attention masks (E4B and 31B, native CUDA fit). Keep a
        # 1 GiB allowance for activations and workspace independent of quant.
        compute = _GIB_TO_BYTES
    scratch, scratch_known = _attention_scratch_bytes(metadata, context, tuning)
    draft_bytes = (
        tuning.speculative_decoding.draft_artifact.size_bytes
        if tuning.speculative_decoding is not None
        and tuning.speculative_decoding.draft_artifact is not None
        else 0
    )
    speculative = (
        draft_bytes
        + max(
            _GIB_TO_BYTES if draft_bytes else _GIB_TO_BYTES // 2,
            _ceil_div(weights * 4, 100),
        )
        if tuning.speculative_decoding is not None
        else 0
    )
    hybrid = (
        metadata.architecture in _MLA_HYBRID_ARCHITECTURES
        or _uses_ssm_hybrid(metadata.architecture, layout)
    )
    source = "gguf-hybrid-metadata" if hybrid else "gguf-metadata"
    nextn = layout.nextn_predict_layers if layout else 0
    layers = metadata.block_count or (layout.block_count if layout else None)
    layer_count = layers - nextn if layers else None
    complete = allocation.complete and scratch_known
    active_weights_gb: float | None = None
    if (
        layout is not None
        and layout.expert_count > 0
        and 0 < layout.expert_used_count < layout.expert_count
    ):
        # MoE decode reads shared attention/norms/embeddings plus active experts.
        active_ratio = min(1.0, 0.12 + 0.88 * (layout.expert_used_count / layout.expert_count))
        active_weights_gb = bytes_to_gib(weights) * active_ratio
    memory = MemoryEstimate(
        weights_gb=bytes_to_gib(weights),
        kv_cache_gb=bytes_to_gib(allocation.total_bytes),
        compute_gb=bytes_to_gib(compute),
        attention_scratch_gb=bytes_to_gib(scratch),
        speculative_gb=bytes_to_gib(speculative),
        reserve_gb=0.0,
        total_gb=0.0,
        confidence=0.82 if complete else 0.55,
        source=source if complete else "conservative-fallback",
        total_layer_count=layer_count,
        recurrent_gb=bytes_to_gib(allocation.recurrent_bytes),
        recurrent_state_copies=_recurrent_state_copies(tuning),
        layer_cache_bytes=allocation.layer_bytes,
        active_weights_gb=active_weights_gb,
    )
    return memory_on_topology(memory, gpu_count, gpu_memory_gb)


def serving_variants(
    metadata: GgufQuantMetadata,
    *,
    model_id: str,
    revision: str | None,
    quant: str | None,
    runtime_id: str | None,
    weights_gb: float,
    context_tokens: int,
    objective: ServingObjective = ServingObjective.GENERAL_PURPOSE,
    speculative_decoding: SpeculativeDecodingConfig | None = None,
    gpu_type: str,
    gpu_count: int,
    gpu_memory_gb: float,
    price_per_hour_usd: float | None = None,
    max_variants: int = 6,
) -> tuple[ServingVariant, ...]:
    """Evaluate a bounded set of labeled serving configurations for hardware.

    The full-context default is always first and always evaluated. Smaller
    contexts, smaller batches, and a non-speculative fallback follow, each
    recomputed from GGUF metadata rather than scaled from the default's total.
    At most ``max_variants`` are returned, deployable estimates first, so
    matching stays responsive while a GPU that fails the default can still
    surface with an explicitly labeled alternative.
    """
    candidates: list[tuple[ServingRequirements, RuntimeTuning, str]] = []
    base_requirements = serving_requirements(context_tokens, objective=objective)
    arch_tuning = tuning_for_architecture(
        tuning_for_objective(objective, speculative_decoding=speculative_decoding),
        metadata.architecture,
        layout=metadata.serving_metadata,
    )
    base_tuning = tuning_for_attention_scratch(
        arch_tuning,
        context_tokens=base_requirements.context_tokens,
        attention_head_count=attention_head_count(metadata),
    )
    candidates.append((base_requirements, base_tuning, "full context"))
    for alternative in CONTEXT_ALTERNATIVES:
        if alternative >= base_requirements.context_tokens or alternative <= 0:
            continue
        requirements = replace(base_requirements, context_tokens=alternative)
        tuning = tuning_for_attention_scratch(
            replace(arch_tuning),
            context_tokens=alternative,
            attention_head_count=attention_head_count(metadata),
        )
        candidates.append((requirements, tuning, f"{alternative:,} ctx"))
    if speculative_decoding is not None:
        plain = replace(base_tuning, speculative_decoding=None)
        plain = tuning_for_attention_scratch(
            plain,
            context_tokens=base_requirements.context_tokens,
            attention_head_count=attention_head_count(metadata),
        )
        candidates.append((base_requirements, plain, "no speculative decoding"))
    for batch in BATCH_ALTERNATIVES:
        if batch >= base_tuning.batch_size:
            continue
        tuned = replace(base_tuning, batch_size=batch, ubatch_size=min(base_tuning.ubatch_size, batch))
        candidates.append((base_requirements, tuned, f"batch {batch}"))
    variants: list[ServingVariant] = []
    seen: set[tuple[ServingRequirements, RuntimeTuning]] = set()
    for requirements, tuning, label in candidates:
        tuning = tuning_for_gpu_memory(tuning, gpu_memory_gb)
        key = (requirements, tuning)
        if key in seen:
            continue
        seen.add(key)
        memory = estimate_memory(
            metadata,
            weights_gb=weights_gb,
            requirements=requirements,
            tuning=tuning,
            gpu_count=gpu_count,
            gpu_memory_gb=gpu_memory_gb,
        )
        assessment = _assess_with_evidence(
            memory=memory,
            model_id=model_id,
            revision=revision,
            quant=quant,
            runtime_id=runtime_id,
            weights_gb=weights_gb,
            requirements=requirements,
            tuning=tuning,
            gpu_type=gpu_type,
            gpu_count=gpu_count,
            gpu_memory_gb=gpu_memory_gb,
            price_per_hour_usd=price_per_hour_usd,
        )
        variants.append(
            ServingVariant(requirements=requirements, tuning=tuning, memory=memory, assessment=assessment, label=label)
        )
        if len(variants) >= max(1, max_variants):
            break
    variants.sort(
        key=lambda variant: (
            not (variant.assessment.fits and variant.assessment.gpu_resident),
            variant.requirements.context_tokens != base_requirements.context_tokens,
            variant.label != "full context",
        )
    )
    return tuple(variants)


def _assess_with_evidence(
    *,
    memory: MemoryEstimate,
    model_id: str,
    revision: str | None,
    quant: str | None,
    runtime_id: str | None,
    requirements: ServingRequirements,
    tuning: RuntimeTuning,
    gpu_type: str,
    gpu_count: int,
    gpu_memory_gb: float,
    price_per_hour_usd: float | None,
    weights_gb: float,
    artifact: GgufArtifact | None = None,
    provider: ComputeProvider | None = None,
) -> PlacementAssessment:
    """Apply one evidence rule to a computed requirement vector.

    The formula may reject a placement that an exact successful runtime
    observation already accepted; the observation wins. An explicit failure
    rejects only that exact configuration, and missing evidence falls back to
    the estimate. ``assess_placement`` and ``assess_memory_placement`` differ
    only in how they build ``memory``; both must end here so the two paths
    cannot disagree about what evidence means.

    All ``*_gb`` values here are planner GiB. Requirement and capacity are
    compared in whole bytes so a GB/GiB rounding boundary cannot flip a fit
    decision; the human-readable rejection keeps GiB for continuity.
    """
    count = max(1, int(gpu_count))
    entrypoint = artifact.entrypoint if artifact is not None else None
    capacity_bytes = device_capacity_bytes(gpu_memory_gb) if artifact is not None else None
    fingerprint = serving_fingerprint(
        model_id=model_id,
        revision=revision,
        quant=quant,
        runtime_id=runtime_id,
        requirements=requirements,
        tuning=tuning,
        gpu_type=gpu_type,
        gpu_count=count,
        entrypoint=entrypoint,
        provider=provider if artifact is not None else None,
        capacity_bytes=capacity_bytes,
    )
    measured_key = calibration_key(
        model_id=model_id,
        revision=revision,
        quant=quant,
        runtime_id=runtime_id,
        requirements=requirements,
        tuning=tuning,
        gpu_type=_normalized_gpu(gpu_type),
        gpu_count=count,
        entrypoint=entrypoint,
        provider=provider,
        capacity_bytes=capacity_bytes,
    ) if artifact is not None else ""
    measured = load_memory_calibration(measured_key)
    projected = measured is not None and len(measured.per_device_bytes) == count
    if measured is not None and projected:
        reserve_per_device = gib_to_bytes(memory.reserve_gb) // count
        per_device = tuple(bytes_to_gib(value + reserve_per_device) for value in measured.per_device_bytes)
        memory = replace(
            memory, source="runtime-projection", total_gb=sum(per_device), per_device_required_gb=per_device,
        )
    fits = memory_fits_device(memory, gpu_memory_gb)
    cached = load_runtime_attestation(fingerprint)
    attested = (
        cached is not None
        and cached.gpu_resident
        and cached.effective_context_tokens >= requirements.context_tokens
    )
    if cached is not None and not attested:
        return PlacementAssessment(
            fingerprint=fingerprint,
            calibration_key=measured_key,
            runtime_id=runtime_id,
            gpu_type=gpu_type,
            memory=memory,
            tuning=tuning,
            performance=cached.performance,
            certification=CertificationState.REJECTED,
            fits=False,
            gpu_resident=False,
            rejection_reason="Cached runtime attestation does not satisfy full-context GPU residency.",
        )
    certified = bool(
        cached is not None and attested and (fits or not projected)
        and (cached.residency_evidence == EvidenceLevel.OBSERVED if artifact else
             cached.residency_evidence != EvidenceLevel.PREDICTED)
    )
    eligible = fits or (certified and artifact is None)
    performance = (
        cached.performance
        if certified and cached is not None and cached.performance
        else predict_performance(
            weights_gb=weights_gb,
            gpu_type=gpu_type,
            gpu_count=count,
            tuning=tuning,
            price_per_hour_usd=price_per_hour_usd,
            active_weights_gb=memory.active_weights_gb,
        )
    )
    # Evidence precedence: an exact successful runtime observation outranks
    # the formula and may confirm a placement the heuristic rejects, while
    # an explicit failure rejects only that exact configuration. Missing
    # evidence falls back to the estimate.
    return PlacementAssessment(
        fingerprint=fingerprint,
        calibration_key=measured_key,
        runtime_id=runtime_id,
        gpu_type=gpu_type,
        # A serving certificate can establish residency, but its attached
        # memory is the old plan's estimate, not an allocator observation.
        memory=memory,
        tuning=tuning,
        performance=performance,
        certification=(
            CertificationState.CERTIFIED if certified else CertificationState.ESTIMATED
        ),
        fits=eligible,
        gpu_resident=eligible and requirements.gpu_only,
        rejection_reason=(
            None
            if eligible
            else (
                f"Full-context plan needs {max(memory.per_device_required_gb, default=memory.total_gb):.1f} "
                f"GiB per GPU; {gpu_type} provides {gpu_memory_gb:.1f} GiB."
            )
        ),
    )


def assess_placement(
    metadata: GgufQuantMetadata,
    *,
    model_id: str,
    revision: str | None,
    quant: str | None,
    runtime_id: str | None,
    weights_gb: float,
    requirements: ServingRequirements,
    tuning: RuntimeTuning,
    gpu_type: str,
    gpu_count: int,
    gpu_memory_gb: float,
    price_per_hour_usd: float | None = None,
) -> PlacementAssessment:
    """Assess one GPU topology against full-context serving requirements."""

    memory = estimate_memory(
        metadata,
        weights_gb=weights_gb,
        requirements=requirements,
        tuning=tuning,
        gpu_count=gpu_count,
        gpu_memory_gb=gpu_memory_gb,
    )
    return _assess_with_evidence(
        memory=memory,
        model_id=model_id,
        revision=revision,
        quant=quant,
        runtime_id=runtime_id,
        requirements=requirements,
        tuning=tuning,
        gpu_type=gpu_type,
        gpu_count=gpu_count,
        gpu_memory_gb=gpu_memory_gb,
        price_per_hour_usd=price_per_hour_usd,
        weights_gb=weights_gb,
    )


def assess_memory_placement(
    base_memory: MemoryEstimate,
    *,
    model_id: str,
    revision: str | None,
    quant: str | None,
    runtime_id: str | None,
    requirements: ServingRequirements,
    tuning: RuntimeTuning,
    gpu_type: str,
    gpu_count: int,
    gpu_memory_gb: float,
    price_per_hour_usd: float | None = None,
    artifact: GgufArtifact | None = None,
    provider: ComputeProvider | None = None,
) -> PlacementAssessment:
    """Assess a topology from a catalog's model/KV/compute breakdown."""

    count = max(1, int(gpu_count))
    if artifact is not None:
        tuning = tuning_for_gpu_memory(tuning, gpu_memory_gb)
    if not base_memory.layer_cache_bytes:
        # Older aggregate estimates can still resize recurrent state without
        # a GGUF layout. New block-level estimates are retuned from metadata.
        state_copies = _recurrent_state_copies(tuning)
        recurrent = base_memory.recurrent_gb * state_copies / max(1, base_memory.recurrent_state_copies)
        base_memory = replace(
            base_memory,
            kv_cache_gb=base_memory.kv_cache_gb - base_memory.recurrent_gb + recurrent,
            recurrent_gb=recurrent,
            recurrent_state_copies=state_copies,
        )
    memory = memory_on_topology(base_memory, count, gpu_memory_gb)
    return _assess_with_evidence(
        memory=memory,
        model_id=model_id,
        revision=artifact.revision if artifact is not None else revision,
        quant=quant,
        runtime_id=runtime_id,
        requirements=requirements,
        tuning=tuning,
        gpu_type=gpu_type,
        gpu_count=count,
        gpu_memory_gb=gpu_memory_gb,
        price_per_hour_usd=price_per_hour_usd,
        weights_gb=base_memory.weights_gb,
        artifact=artifact,
        provider=provider,
    )


def tuning_for_gpu_memory(
    tuning: RuntimeTuning,
    gpu_memory_gb: float | None,
) -> RuntimeTuning:
    """Apply the runtime margin promised by the placement memory model."""

    if gpu_memory_gb is None or gpu_memory_gb <= 0:
        return tuning
    target_mib = _gpu_reserve_mib(device_capacity_bytes(gpu_memory_gb))
    return replace(tuning, fit_target_mib=target_mib)


def predict_performance(
    *,
    weights_gb: float,
    gpu_type: str,
    gpu_count: int,
    tuning: RuntimeTuning,
    price_per_hour_usd: float | None,
    active_weights_gb: float | None = None,
) -> tuple[PerformancePoint, ...]:
    """Return heuristic relative performance for an uncertified placement.

    This is a ranking heuristic calibrated against live llama.cpp measurements,
    accounting for GPU memory bandwidth, MoE active-weight growth across
    concurrent batches and multi-token speculative verification, and standalone
    sidecar draft reads. Callers must present it as an estimate and never
    compare its ratios against measured points.
    """

    from ..protocol.enums import CachePolicy, SpeculativeDecodingMethod

    index = _gpu_index(gpu_type)
    total_weights = max(1.0, float(weights_gb))
    is_moe = active_weights_gb is not None and 0.0 < active_weights_gb < total_weights
    base_active = float(active_weights_gb) if is_moe and active_weights_gb is not None else total_weights
    shared_weights = min(base_active, 0.12 * total_weights) if is_moe else total_weights
    expert_pool = max(0.0, total_weights - shared_weights)
    expert_prob = (base_active - shared_weights) / expert_pool if expert_pool > 0.0 else 0.0

    # Scattered small-expert GEMVs and routing across deep MoE layers achieve
    # lower effective memory-bandwidth utilization than a dense model whose
    # total weights equal active_weights_gb.
    sparsity = (1.0 - (base_active / total_weights)) if is_moe else 0.0
    moe_efficiency = 1.0 - 0.32 * sparsity

    def _base_step_rate(effective_gb: float) -> float:
        return max(1.0, 24.0 * index * (10.0 / max(1.0, effective_gb)) ** 0.82)

    def _step_weights(streams: int, verify_tokens_per_stream: int) -> float:
        if not is_moe:
            return total_weights
        # Independent streams activate mostly distinct experts while sequential
        # speculative tokens within one stream share more experts.
        effective_tokens = (
            (1.0 + 0.80 * (streams - 1))
            * (1.0 + 0.50 * (verify_tokens_per_stream - 1))
        )
        return shared_weights + expert_pool * (1.0 - (1.0 - expert_prob) ** effective_tokens)

    # llama.cpp splits layers across devices (--split-mode layer, the default
    # everywhere in this codebase -- nothing here emits --tensor-split). One
    # request walks those layers in sequence, so a second GPU buys memory, not
    # decode speed. A real number for a topology comes from the measured
    # attestation, never from this estimate.
    del gpu_count

    spec = tuning.speculative_decoding
    draft_gb = (
        bytes_to_gib(spec.draft_artifact.size_bytes)
        if spec is not None and spec.draft_artifact is not None and spec.draft_artifact.size_bytes > 0
        else 0.0
    )

    def _aggregate_for_concurrency(concurrency: int) -> float:
        if spec is None:
            if not is_moe:
                single = _base_step_rate(total_weights)
                return single * (1.0 + 0.58 * (concurrency - 1))
            step_gb = _step_weights(concurrency, 1)
            overhead = 1.0 + 0.14 * (concurrency - 1)
            return (_base_step_rate(step_gb) * moe_efficiency / overhead) * concurrency

        n_draft = max(1, int(spec.num_speculative_tokens))
        verify_tokens = 1 + n_draft
        if spec.method == SpeculativeDecodingMethod.DFLASH:
            # DFlash generates a whole block in a single parallel draft pass.
            accepted_per_round = 1.0 + min(2.4, 0.20 * n_draft)
            draft_passes_per_slot = 1.0
        else:
            # Autoregressive MTP / DSpark (~2.15 tokens/round at n_max=3).
            accepted_per_round = 1.0 + sum(0.54 ** (step + 1) for step in range(n_draft))
            draft_passes_per_slot = float(n_draft)
        verify_gb = _step_weights(concurrency, verify_tokens)
        per_draft_gb = draft_gb if draft_gb > 0.0 else max(0.30, min(0.80, base_active * 0.12))
        # llama-server runs speculative drafting per active slot before batch
        # verification; standalone sidecar weights dominate at higher concurrency.
        slot_draft_factor = (
            1.0 + 0.65 * (concurrency - 1)
            if draft_gb > 0.0
            else 1.0 + 0.25 * (concurrency - 1)
        )
        draft_traffic_gb = slot_draft_factor * draft_passes_per_slot * per_draft_gb
        verify_overhead = 1.0 + 0.12 * (concurrency - 1) + (0.24 if is_moe else 0.15)
        round_rate = _base_step_rate(verify_gb + draft_traffic_gb) * moe_efficiency / verify_overhead
        return round_rate * concurrency * accepted_per_round

    single_tps = max(1.0, _aggregate_for_concurrency(1))
    prev_aggregate = single_tps
    points: list[PerformancePoint] = []
    for concurrency in (1, 2, 4, 8):
        if concurrency > max(1, tuning.parallel_slots):
            continue
        aggregate = single_tps if concurrency == 1 else max(prev_aggregate, _aggregate_for_concurrency(concurrency))
        prev_aggregate = aggregate
        per_stream = aggregate / concurrency
        per_dollar = (
            aggregate * 3600.0 / price_per_hour_usd
            if price_per_hour_usd is not None and price_per_hour_usd > 0
            else None
        )
        points.append(
            PerformancePoint(
                prompt_tokens=4096,
                output_tokens=128,
                concurrency=concurrency,
                prompt_tokens_per_second=round(single_tps * 5.0, 2),
                output_tokens_per_second=round(per_stream, 2),
                aggregate_output_tokens_per_second=round(aggregate, 2),
                time_to_first_token_seconds=round(4096.0 / max(1.0, single_tps * 5.0), 3),
                output_tokens_per_dollar=(round(per_dollar, 2) if per_dollar else None),
                measured=False,
                actual_prompt_tokens=4096,
                actual_output_tokens=128,
                sample_count=0,
                completion_reason="heuristic-estimate",
                cache_policy=CachePolicy.UNSPECIFIED,
                evidence=EvidenceLevel.PREDICTED,
            )
        )
    return tuple(points)


def serving_fingerprint(
    *,
    model_id: str,
    revision: str | None,
    quant: str | None,
    runtime_id: str | None,
    requirements: ServingRequirements,
    tuning: RuntimeTuning,
    gpu_type: str,
    gpu_count: int,
    entrypoint: str | None = None,
    provider: ComputeProvider | None = None,
    capacity_bytes: int | None = None,
) -> str:
    """Return a stable identifier for all serving-affecting inputs."""

    payload = {
        "schema": PLANNER_SCHEMA_VERSION,
        "model_id": model_id.strip(),
        "revision": (revision or "").strip(),
        "quant": (quant or "").strip(),
        "runtime_id": (runtime_id or "").strip(),
        "requirements": {
            "context_tokens": requirements.context_tokens,
            "objective": requirements.objective.value,
            "full_context_per_request": requirements.full_context_per_request,
            "gpu_only": requirements.gpu_only,
        },
        "tuning": _jsonable(asdict(tuning)),
        "gpu_type": _normalized_gpu(gpu_type),
        "gpu_count": max(1, int(gpu_count)),
        "entrypoint": entrypoint,
        "provider": provider,
        "capacity_bytes": capacity_bytes,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def assessment_score(
    assessment: PlacementAssessment,
    objective: ServingObjective,
) -> float:
    """Score an eligible placement from its conservative performance curve.

    Rankings compare physical speed only. Evidence strength (measured versus
    estimated, certified versus predicted) is tracked separately on the
    assessment and the tier, because a 10% bonus for being measured is not a
    speed the hardware delivers.
    """

    if not assessment.fits or not assessment.gpu_resident:
        return float("-inf")
    points = [
        point
        for point in assessment.performance
        if point.error_rate <= 0.05
        and (point.measured or _measured_context_matches(point, assessment))
    ]
    if not points:
        return 0.0
    single = max((point.output_tokens_per_second or 0.0 for point in points if point.concurrency == 1), default=0.0)
    aggregate = max((point.aggregate_output_tokens_per_second or 0.0 for point in points), default=single)
    efficiency = max((point.output_tokens_per_dollar or 0.0 for point in points), default=0.0)
    prompt = max((point.prompt_tokens_per_second or 0.0 for point in points), default=0.0)
    if objective == ServingObjective.INTERACTIVE:
        return math.sqrt(max(0.001, single) * max(0.001, prompt))
    if objective == ServingObjective.THROUGHPUT:
        return efficiency or aggregate
    if objective == ServingObjective.BENCHMARK:
        return aggregate
    values = [max(0.001, single), max(0.001, aggregate), max(0.001, efficiency or aggregate)]
    return math.prod(values) ** (1.0 / len(values))


def _measured_context_matches(point: PerformancePoint, assessment: PlacementAssessment) -> bool:
    """Whether an estimated point may rank this assessment.

    Estimated points share the planner's fixed prompt length and workload, so
    they are comparable across placements. A measured point from a different
    workload (short-prompt calibration versus a long-context bake-off) must
    not outrank an estimate on speed alone; comparability is checked where
    the two are combined.
    """

    _ = assessment
    return not point.measured


def save_runtime_attestation(
    attestation: RuntimeAttestation,
    path: Path | None = None,
) -> None:
    """Persist a successful or rejected runtime attestation atomically."""

    path = path if path is not None else CERTIFICATE_CACHE_PATH
    payload = _read_certificate_payload(path)
    entries = payload.setdefault("entries", {})
    if not isinstance(entries, dict):
        entries = {}
        payload["entries"] = entries
    entries[attestation.fingerprint] = _jsonable(asdict(attestation))
    payload["schema_version"] = PLANNER_SCHEMA_VERSION
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.chmod(temp_path, 0o600)
    temp_path.replace(path)


def load_runtime_attestation(
    fingerprint: str,
    path: Path | None = None,
) -> RuntimeAttestation | None:
    """Load one compatible cached attestation.

    The cache location is resolved on every call so tests and alternate
    settings roots can redirect it without rebinding a default argument.
    """

    payload = _read_certificate_payload(path if path is not None else CERTIFICATE_CACHE_PATH)
    entries = payload.get("entries")
    raw = entries.get(fingerprint) if isinstance(entries, dict) else None
    return runtime_attestation_from_dict(raw)


def runtime_attestation_to_dict(attestation: RuntimeAttestation | None) -> dict[str, Any] | None:
    """Serialize an attestation for connection and certificate stores."""

    return _jsonable(asdict(attestation)) if attestation is not None else None


def runtime_attestation_from_dict(raw: Any) -> RuntimeAttestation | None:
    """Deserialize an attestation from a versioned local store."""

    return _attestation_from_dict(raw)


def attestation_now(
    *,
    fingerprint: str,
    requested_context_tokens: int,
    effective_context_tokens: int,
    gpu_layers: int,
    total_layers: int,
    gpu_resident: bool,
    memory: MemoryEstimate | None,
    performance: tuple[PerformancePoint, ...],
    runtime_id: str | None,
    residency_evidence: EvidenceLevel | None = None,
) -> RuntimeAttestation:
    """Build a timestamped attestation from runtime verification evidence."""

    return RuntimeAttestation(
        fingerprint=fingerprint,
        requested_context_tokens=requested_context_tokens,
        effective_context_tokens=effective_context_tokens,
        gpu_layers=gpu_layers,
        total_layers=total_layers,
        gpu_resident=gpu_resident,
        memory=memory,
        performance=performance,
        runtime_id=runtime_id,
        verified_at=datetime.now(UTC).isoformat(),
        residency_evidence=residency_evidence,
    )


def _attention_scratch_bytes(
    metadata: GgufQuantMetadata,
    context_tokens: int,
    tuning: RuntimeTuning,
) -> tuple[int, bool]:
    """Return per-device scratch for attention masks and any materialized scores.

    Flash attention never materializes the scores, so its working set is small
    and context-independent. Without it llama.cpp builds the full
    ``kq = K @ Q`` tensor, shaped ``[n_ctx, n_ubatch, n_head]`` in f32, plus an
    f32 mask of ``[n_ctx, n_ubatch]``; both are reserved at the worst case, so
    the buffer grows linearly with the advertised context. See
    ``llm_graph_context::build_attn_mha`` in the pinned runtime.

    The graph is rebuilt on every device that holds an attention layer and the
    allocator reuses one buffer across layers, so the cost is one copy per
    device rather than one per layer, and adding GPUs does not divide it.

    Returns the estimate and whether the architecture could be measured at all:
    a runtime that forbids flash attention cannot be sized without a head
    count, and guessing one would understate the requirement by an order of
    magnitude.
    """

    heads = attention_head_count(metadata)
    if heads is None and not tuning.flash_attention:
        return 0, False
    # llama.cpp reserves the graph one physical batch at a time.
    tokens = max(1, min(context_tokens, tuning.ubatch_size))
    planes = _attention_plane_bytes(metadata, tuning, heads)
    scratch = context_tokens * tokens * planes
    layout = metadata.serving_metadata
    if _uses_sliding_window(metadata.architecture, layout) and layout is not None:
        window = _sliding_window(metadata.architecture, layout)
        if window:
            # Full and sliding-window masks can coexist in the same graph.
            scratch += _sliding_cache_tokens(context_tokens, window, tuning) * tokens * planes
    return scratch, True


def attention_head_count(metadata: GgufQuantMetadata) -> int | None:
    """Return the query-head count GGUF headers report, if they report one."""

    layout = metadata.serving_metadata
    heads = metadata.attention_head_count or (layout.attention_head_count if layout else None)
    return heads if heads and heads > 0 else None


# Intermediates of the sparse-attention path, each shaped like the mask:
# the duplicated selection mask, the top-k scatter, the candidate add, the
# f16 cast, and the add of the base mask. Counted from build_attn_sparse in
# the pinned runtime. Measured against a live 2x A100 GLM-5.3-Flash fit,
# whose compute buffers came to 14.7 GiB per device where the plain
# heuristic predicted 8.8 GiB.
_SPARSE_ATTENTION_MASK_PLANES = 5


def _attention_plane_bytes(
    metadata: GgufQuantMetadata,
    tuning: RuntimeTuning,
    heads: int | None,
) -> int:
    """Bytes per context-token, per batch-token, of attention working memory.

    Every attention implementation reserves at least one ``[n_ctx, n_ubatch]``
    mask, f16 under flash attention and f32 without it. Without flash
    attention the scores are materialized too, one f32 plane per query head,
    which is what makes a long context impossible to serve that way.

    A sparse-attention model adds more planes of the same shape whether or not
    flash attention is on: its indexer builds the top-k mask by duplicating,
    scattering into and adding masks, and those intermediates are the
    difference between a compute-buffer guess and what the runtime allocates.
    """

    mask_bytes = 2 if tuning.flash_attention else 4
    planes = 1
    layout = metadata.serving_metadata
    if (
        layout is not None
        and layout.indexer_key_length
        # qwen4exp with FlashAttention uses compact fused sel_group row lists
        # (ggml_internal_top_k_rows), not dense [n_ctx, n_ubatch] mask planes.
        and not (metadata.architecture == "qwen4exp" and tuning.flash_attention)
    ):
        planes += _SPARSE_ATTENTION_MASK_PLANES
    total = planes * mask_bytes
    if not tuning.flash_attention and heads:
        total += heads * 4
    return total


@dataclass(frozen=True)
class _CacheAllocation:
    total_bytes: int
    recurrent_bytes: int = 0
    layer_bytes: tuple[int, ...] = ()
    complete: bool = True


def _cache_allocation(
    metadata: GgufQuantMetadata,
    context_tokens: int,
    tuning: RuntimeTuning,
    *,
    weights_bytes: int,
) -> _CacheAllocation:
    layout = metadata.serving_metadata
    fallback_bytes = max(_GIB_TO_BYTES, _ceil_div(context_tokens * weights_bytes, 32768 * 10))
    fallback = _CacheAllocation(fallback_bytes, complete=False)
    if metadata.architecture in _MLA_HYBRID_ARCHITECTURES:
        # Never interpret missing hybrid arrays as dense multi-head attention.
        return _mla_hybrid_cache(metadata, context_tokens, tuning) or fallback

    layers = metadata.block_count or (layout.block_count if layout else None) or 0
    heads = attention_head_count(metadata)
    embedding = metadata.embedding_length or (layout.embedding_length if layout else None)
    kv_heads = metadata.attention_head_count_kv
    if kv_heads is None and layout is not None:
        kv_heads = layout.attention_head_count_kv
    if kv_heads is None:
        kv_heads = heads or 0
    heads_by_layer = (layout.attention_head_count_kv_by_layer if layout else ()) or (kv_heads,) * layers
    key_length = metadata.attention_key_length or (layout.attention_key_length if layout else None)
    key_length = key_length or (max(1, embedding // heads) if embedding and heads else 0)
    value_length = metadata.attention_value_length or (layout.attention_value_length if layout else None) or key_length
    if not layers or len(heads_by_layer) != layers or not key_length or not value_length:
        return fallback

    uses_ssm = _uses_ssm_hybrid(metadata.architecture, layout)
    if uses_ssm and layout is not None:
        recurrent = _ssm_hybrid_cache(layout, heads_by_layer, key_length, value_length, context_tokens, tuning)
        if recurrent is not None:
            return recurrent
    window = None
    if _uses_sliding_window(metadata.architecture, layout) and layout is not None:
        window = _sliding_window(metadata.architecture, layout)
        if window:
            sliding = _sliding_cache(
                metadata.architecture, layout, heads_by_layer,
                key_length, value_length, context_tokens, window, tuning,
            )
            if sliding is not None:
                return sliding
    if 0 in heads_by_layer:
        return fallback

    # The absorbed MLA latent is stored once. Without a verified specialized
    # layout, budget every known attention layer at the full context.
    mla = bool(layout and layout.attention_key_length_mla and layout.attention_value_length_mla)
    value_width = 0 if mla else max(heads_by_layer) * value_length
    trunk = layers - (layout.nextn_predict_layers if layout else 0)
    index_width = (layout.indexer_key_length or 0) if layout and metadata.architecture in {
        "glm-dsa", "mistral-large4",
    } else 0
    kv = []
    for index, count in enumerate(heads_by_layer):
        if index >= trunk and tuning.speculative_decoding is None:
            kv.append(0)
            continue
        key_type = tuning.cache_type_k if index < trunk else "f16"
        value_type = tuning.cache_type_v if index < trunk else "f16"
        value = count * value_length if tuning.flash_attention and not mla else value_width
        kv.append(context_tokens * (
            _cache_row_bytes(count * key_length, key_type)
            + _cache_row_bytes(value, value_type)
            + _cache_row_bytes(index_width, key_type)
        ))
    full_bytes = sum(kv)
    if window is not None or uses_ssm or metadata.architecture == "gemma4":
        return _CacheAllocation(max(full_bytes, fallback_bytes), complete=False)
    return _CacheAllocation(full_bytes, layer_bytes=tuple(kv))


def _uses_sliding_window(architecture: str | None, layout: GgufServingMetadata | None) -> bool:
    if layout is None or architecture in _NON_STANDARD_SWA_ARCHITECTURES:
        return False
    if architecture in _SWA_ARCHITECTURES:
        return True
    window = _sliding_window(architecture, layout)
    return bool(window and (layout.sliding_window_pattern or layout.sliding_window_interval is not None))


def _uses_ssm_hybrid(architecture: str | None, layout: GgufServingMetadata | None) -> bool:
    if layout is None:
        return False
    if architecture in _SSM_HYBRID_ARCHITECTURES:
        return True
    has_ssm_dims = bool(
        layout.ssm_conv_kernel and layout.ssm_inner_size and layout.ssm_state_size and layout.ssm_group_count
    )
    if not has_ssm_dims:
        return False
    return (
        0 in layout.attention_head_count_kv_by_layer
        or bool(layout.recurrent_layers)
        or layout.full_attention_interval is not None
    )


def _sliding_window(architecture: str | None, layout: GgufServingMetadata) -> int | None:
    return layout.sliding_window or (4096 if architecture == "gemma2" else None)


def _sliding_cache_tokens(context_tokens: int, window: int, tuning: RuntimeTuning) -> int:
    # b12464's unified cache accounts for each slot's sliding window and
    # one physical batch, then pads to 256 cells.
    ubatch = min(context_tokens, tuning.batch_size, tuning.ubatch_size)
    return min(context_tokens, _align(window * max(1, tuning.parallel_slots) + ubatch, 256))


def _sliding_cache(
    architecture: str | None,
    layout: GgufServingMetadata,
    heads_by_layer: tuple[int, ...],
    key_length: int,
    value_length: int,
    context_tokens: int,
    window: int,
    tuning: RuntimeTuning,
) -> _CacheAllocation | None:
    layers = len(heads_by_layer)
    pattern = layout.sliding_window_pattern
    if not pattern:
        interval = layout.sliding_window_interval
        if interval is None:
            interval = {
                "gemma2": 2, "gemma3": 6, "gpt-oss": 2, "muse-glimmer": 4, "cohere2": 4, "cohere2moe": 4,
            }.get(architecture or "")
        if interval is None:
            return None
        dense_first = architecture == "cohere2moe"
        pattern = tuple(interval == 0 or (index + (not dense_first)) % interval != 0 for index in range(layers))
    owned_layers = layers - layout.shared_kv_layers
    if len(pattern) != layers or owned_layers <= 0 or 0 in heads_by_layer[:owned_layers]:
        return None
    if architecture == "gemma4" and not (layout.attention_key_length_swa and layout.attention_value_length_swa):
        return None
    loop_start = loop_end = 0
    loop_count = 1
    if architecture == "inkling2_loop":
        if (
            layout.loop_start is None
            or layout.loop_end is None
            or layout.loop_count is None
            or layout.loop_count < 1
            or not (0 < layout.loop_start < layout.loop_end <= layers)
            or layout.nextn_predict_layers > 0
            or layout.shared_kv_layers > 0
        ):
            return None
        loop_start = layout.loop_start
        loop_end = layout.loop_end
        loop_count = layout.loop_count
    swa_tokens = _sliding_cache_tokens(context_tokens, window, tuning)
    k_swa = layout.attention_key_length_swa or key_length
    v_swa = layout.attention_value_length_swa or value_length
    max_value_width = max(count * (v_swa if sliding else value_length)
                          for count, sliding in zip(heads_by_layer, pattern, strict=True))
    per_layer_state = 0
    if architecture in {"inkling2", "inkling2_loop"}:
        conv = layout.shortconv_cache_length
        if not conv or not layout.embedding_length:
            return None
        channels = 2 * (max(heads_by_layer) * key_length + layout.embedding_length)
        per_layer_state = channels * (conv - 1) * 4 * max(1, tuning.parallel_slots)

    trunk = layers - layout.nextn_predict_layers
    cache = []
    total_recurrent = 0
    for index, (count, sliding) in enumerate(zip(heads_by_layer, pattern, strict=True)):
        if index >= owned_layers or (index >= trunk and tuning.speculative_decoding is None):
            cache.append(0)
            continue
        if index >= trunk:
            cache.append(_attention_cache_bytes(count, key_length, value_length, context_tokens, "f16", "f16"))
            continue
        passes = loop_count if loop_start <= index < loop_end else 1
        k_width = count * (k_swa if sliding else key_length)
        v_width = count * (v_swa if sliding else value_length) if tuning.flash_attention else max_value_width
        tokens = swa_tokens if sliding else context_tokens
        slot_bytes = per_layer_state + tokens * (
            _cache_row_bytes(k_width, tuning.cache_type_k) + _cache_row_bytes(v_width, tuning.cache_type_v)
        )
        cache.append(slot_bytes * passes)
        total_recurrent += per_layer_state * passes
    return _CacheAllocation(sum(cache), total_recurrent, tuple(cache))


def _ssm_hybrid_cache(
    layout: GgufServingMetadata,
    heads_by_layer: tuple[int, ...],
    key_length: int,
    value_length: int,
    context_tokens: int,
    tuning: RuntimeTuning,
) -> _CacheAllocation | None:
    layers = len(heads_by_layer)
    trunk = layers - layout.nextn_predict_layers
    conv, inner, state, groups = (
        layout.ssm_conv_kernel, layout.ssm_inner_size, layout.ssm_state_size, layout.ssm_group_count,
    )
    if trunk <= 0 or not conv or not inner or not state or not groups:
        return None
    if layout.architecture in _NEMOTRON_HYBRID_ARCHITECTURES:
        feed_forward = layout.feed_forward_length_by_layer
        if not feed_forward and layout.feed_forward_length is not None:
            feed_forward = (layout.feed_forward_length,) * layers
        if len(feed_forward) != layers:
            return None
        recurrent = tuple(not heads and not ffn for heads, ffn in zip(heads_by_layer, feed_forward, strict=True))
        attended = tuple(bool(heads) and not ffn for heads, ffn in zip(heads_by_layer, feed_forward, strict=True))
    elif 0 in heads_by_layer[:trunk]:
        recurrent = tuple(index < trunk and heads_by_layer[index] == 0 for index in range(layers))
        attended = tuple(index < trunk and heads_by_layer[index] > 0 for index in range(layers))
    else:
        recurrent = layout.recurrent_layers
        interval = layout.full_attention_interval or 4
        if not recurrent:
            recurrent = tuple(index < trunk and (index + 1) % interval != 0 for index in range(layers))
        attended = tuple(not uses_state for uses_state in recurrent)
    if len(recurrent) != layers or any(attended[index] and not heads_by_layer[index] for index in range(trunk)):
        return None
    if tuning.speculative_decoding is not None and 0 in heads_by_layer[trunk:]:
        return None
    # n_embd_r() + n_embd_s(), both f32, including optional rollback copies.
    if layout.architecture in _HOUSEHOLDER_SSM_ARCHITECTURES:
        # NemoChonk uses 3 Householder steps (ssm_householder_count = 3).
        q = groups * state
        state_bytes = ((conv - 1) * (q + 3 * (q + inner)) + state * state * groups) * 4
    else:
        state_bytes = ((conv - 1) * (inner + 2 * groups * state) + inner * state) * 4
    copies = max(1, tuning.parallel_slots) if layout.architecture == "qwen3next" else _recurrent_state_copies(tuning)
    per_layer_state = state_bytes * copies
    index_width = 0
    if layout.indexer_key_length:
        # qwen4exp stores raw and pooled indexer keys side by side; single-row
        # indexers like nemochonk store one key vector per token.
        index_width = (
            2 * layout.indexer_key_length
            if layout.architecture == "qwen4exp" or layout.indexer_kpool
            else layout.indexer_key_length
        )
    index_bytes = context_tokens * _cache_row_bytes(index_width, tuning.cache_type_k)
    kv = tuple(
        per_layer_state if recurrent[index] else index_bytes + _attention_cache_bytes(
            heads_by_layer[index], key_length, value_length, context_tokens,
            tuning.cache_type_k, tuning.cache_type_v,
        ) if attended[index] else 0
        for index in range(trunk)
    )
    # The native draft shares model weights but allocates its own f16 context.
    draft = tuple(
        index_width * context_tokens * 2 + _attention_cache_bytes(
            count, key_length, value_length, context_tokens, "f16", "f16",
        )
        if tuning.speculative_decoding is not None else 0
        for count in heads_by_layer[trunk:]
    )
    return _CacheAllocation(sum(kv) + sum(draft), sum(recurrent[:trunk]) * per_layer_state, kv + draft)


def _attention_cache_bytes(
    heads: int, key_length: int, value_length: int, tokens: int, key_type: str, value_type: str,
) -> int:
    return tokens * (_cache_row_bytes(heads * key_length, key_type) + _cache_row_bytes(heads * value_length, value_type))


def _cache_row_bytes(elements: int, cache_type: str) -> int:
    block, size = _CACHE_BLOCKS.get(cache_type.strip().casefold(), (1, 2))
    return _ceil_div(elements, block) * size


def _mla_hybrid_cache(
    metadata: GgufQuantMetadata,
    context_tokens: int,
    tuning: RuntimeTuning,
) -> _CacheAllocation | None:
    """Account for KDA state, absorbed MLA cache, and GLM's pooled indexer.

    Mirrors llama-hparams.cpp, llama-kv-cache.cpp and llama-memory-hybrid.cpp;
    see docs/fast-deploy-model-support.md for the pinned source and equations.
    """
    layout = metadata.serving_metadata
    if layout is None or not layout.block_count:
        return None
    layers = layout.block_count - layout.nextn_predict_layers
    kv_heads = layout.attention_head_count_kv_by_layer
    if (
        layers <= 0 or len(kv_heads) != layout.block_count
        or not layout.attention_key_length_mla or not layout.attention_value_length_mla
        or not layout.attention_kv_lora_rank or not layout.attention_key_length
        or not layout.kda_head_dim or not layout.attention_head_count
        or not layout.ssm_conv_kernel or layout.ssm_conv_kernel < 2
    ):
        return None
    trunk = kv_heads[:layers]
    recurrent_layers = trunk.count(0)
    attention_layers = layers - recurrent_layers
    if not recurrent_layers or not attention_layers:
        return None
    # Cache dimensions in GGUF already describe the compressed latent, not
    # the expanded query-head projections. Zero heads identify recurrent layers.
    indexer_row_bytes = 0
    if metadata.architecture in {"glm5next", "glm5-next"}:
        if not layout.indexer_key_length or not layout.indexer_kpool:
            return None
        # Full per-token key, compressor gate, and pooled key. The indexer is
        # never below f16 precision even when the target cache is quantized.
        index_width = layout.indexer_key_length
        indexer_row_bytes = 3 * max(index_width * 2, _cache_row_bytes(index_width, tuning.cache_type_k))
    state_per_layer = _mla_recurrent_bytes(layout, tuning)
    layer_bytes = tuple(
        context_tokens * (_cache_row_bytes(count * layout.attention_key_length, tuning.cache_type_k) + indexer_row_bytes)
        if count else state_per_layer
        for count in trunk
    ) + (0,) * layout.nextn_predict_layers
    return _CacheAllocation(sum(layer_bytes), state_per_layer * recurrent_layers, layer_bytes)


def _recurrent_state_copies(tuning: RuntimeTuning) -> int:
    rollback = tuning.speculative_decoding.num_speculative_tokens if tuning.speculative_decoding else 0
    return max(1, tuning.parallel_slots) * (1 + rollback)


def _mla_recurrent_bytes(layout: GgufServingMetadata, tuning: RuntimeTuning) -> int:
    head_dim = layout.kda_head_dim or 0
    heads = layout.attention_head_count or 0
    conv_elements = 3 * ((layout.ssm_conv_kernel or 4) - 1) * heads * head_dim
    state_elements = heads * head_dim * head_dim
    return (conv_elements + state_elements) * 4 * _recurrent_state_copies(tuning)


def _without_managed_args(tokens: tuple[str, ...], *, pinned_topology: bool) -> tuple[str, ...]:
    filtered: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        key = token.split("=", 1)[0]
        if key in _MANAGED_STANDALONE_FLAGS:
            index += 1
            continue
        if key in _MANAGED_FLAGS_WITH_VALUES or (pinned_topology and key in _PLACEMENT_FLAGS_WITH_VALUES):
            index += 1 if "=" in token else 2
            continue
        filtered.append(token)
        index += 1
    return tuple(filtered)


def _normalized_gpu(gpu_type: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "-", gpu_type.upper()).strip("-")


def canonical_gpu_name(gpu_type: str) -> str:
    """Return the planner's canonical name for a provider GPU spelling."""

    normalized = _normalized_gpu(gpu_type)
    for key in _GPU_THROUGHPUT_INDEX:
        candidates = (key, *_GPU_TYPE_ALIASES.get(key, ()))
        if any(_normalized_gpu(candidate) == normalized for candidate in candidates):
            return key
    return (gpu_type or "").strip() or normalized


def _compact_gpu(gpu_type: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", gpu_type.upper())


def _strip_gpu_vendor_prefix(normalized: str) -> str:
    return re.sub(r"^(?:(?:NVIDIA|GEFORCE|TESLA)-)+", "", normalized)


def _gpu_index(gpu_type: str) -> float:
    normalized = _strip_gpu_vendor_prefix(_normalized_gpu(gpu_type))
    if not normalized:
        return 1.0
    # 1. Exact normalized match (keeps A100-80GB distinct from A100 and RTX 6000D distinct from Quadro/Ada).
    for key, value in _GPU_THROUGHPUT_INDEX.items():
        candidates = (key, *_GPU_TYPE_ALIASES.get(key, ()))
        if any(_strip_gpu_vendor_prefix(_normalized_gpu(candidate)) == normalized for candidate in candidates):
            return value
    # 2. Exact compact match (handles spaceless spellings like RTX4090, RTX4000Ada, RTX5880Ada, RTXPRO6000)
    #    and capacity-stripped compact match (handles spellings like RTX4090_24GB, RTX_PRO_5000_72G, H100_80GB).
    compact = _compact_gpu(normalized)
    stripped_norm = re.sub(r"-\d+GB?$", "", normalized)
    stripped_compact = _compact_gpu(stripped_norm)
    for target in (compact, stripped_compact):
        if not target:
            continue
        for key, value in _GPU_THROUGHPUT_INDEX.items():
            candidates = (key, *_GPU_TYPE_ALIASES.get(key, ()))
            if any(_compact_gpu(_strip_gpu_vendor_prefix(_normalized_gpu(candidate))) == target for candidate in candidates):
                return value
    # 3. Longest token-boundary prefix match so provider edition suffixes
    #    (e.g. "RTX PRO 6000 Blackwell Max-Q", "H100 SXM5 80GB") resolve to
    #    the right GPU family rather than T4-class fallback speed.
    best_len = 0
    best_value = 1.0
    for key, value in _GPU_THROUGHPUT_INDEX.items():
        for candidate in (key, *_GPU_TYPE_ALIASES.get(key, ())):
            cand_norm = _strip_gpu_vendor_prefix(_normalized_gpu(candidate))
            if cand_norm and len(cand_norm) > best_len and normalized.startswith(f"{cand_norm}-"):
                best_len = len(cand_norm)
                best_value = value
    return best_value


def _jsonable(value: Any) -> Any:
    if hasattr(value, "value"):
        return value.value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _read_certificate_payload(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"schema_version": PLANNER_SCHEMA_VERSION, "entries": {}}
    if not isinstance(payload, dict) or payload.get("schema_version") != PLANNER_SCHEMA_VERSION:
        return {"schema_version": PLANNER_SCHEMA_VERSION, "entries": {}}
    return payload


def _attestation_from_dict(raw: Any) -> RuntimeAttestation | None:
    if not isinstance(raw, dict):
        return None
    try:
        memory_raw = raw.get("memory")
        memory = (
            MemoryEstimate(
                weights_gb=float(memory_raw["weights_gb"]),
                kv_cache_gb=float(memory_raw["kv_cache_gb"]),
                compute_gb=float(memory_raw["compute_gb"]),
                speculative_gb=float(memory_raw["speculative_gb"]),
                reserve_gb=float(memory_raw["reserve_gb"]),
                total_gb=float(memory_raw["total_gb"]),
                per_device_required_gb=tuple(float(value) for value in memory_raw.get("per_device_required_gb", ())),
                confidence=float(memory_raw.get("confidence", 0.0)),
                source=str(memory_raw.get("source") or "runtime"),
                recurrent_gb=float(memory_raw.get("recurrent_gb", 0.0)),
                recurrent_state_copies=int(memory_raw.get("recurrent_state_copies", 1)),
                attention_scratch_gb=float(memory_raw.get("attention_scratch_gb", 0.0)),
                active_weights_gb=optional_float(memory_raw.get("active_weights_gb")),
                total_layer_count=(
                    int(memory_raw["total_layer_count"])
                    if memory_raw.get("total_layer_count") is not None
                    else None
                ),
            )
            if isinstance(memory_raw, dict)
            else None
        )
        performance = tuple(_performance_from_dict(item) for item in raw.get("performance", ()))
        return RuntimeAttestation(
            fingerprint=str(raw["fingerprint"]),
            requested_context_tokens=int(raw["requested_context_tokens"]),
            effective_context_tokens=int(raw["effective_context_tokens"]),
            gpu_layers=int(raw.get("gpu_layers", 0)),
            total_layers=int(raw.get("total_layers", 0)),
            gpu_resident=bool(raw.get("gpu_resident")),
            memory=memory,
            performance=performance,
            runtime_id=str(raw.get("runtime_id") or "") or None,
            verified_at=str(raw.get("verified_at") or "") or None,
            residency_evidence=_evidence_level_or_none(raw.get("residency_evidence")),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _evidence_level_or_none(raw: Any) -> EvidenceLevel | None:
    """Read a stored evidence grade, treating anything unrecognised as unknown.

    Certificates written before residency carried a grade have no value here,
    and an absent grade must not read as a graded one.
    """

    if isinstance(raw, EvidenceLevel):
        return raw
    try:
        return EvidenceLevel(str(raw))
    except (TypeError, ValueError):
        return None


def _performance_from_dict(raw: Any) -> PerformancePoint:
    if not isinstance(raw, dict):
        raise TypeError("performance point must be an object")
    from ..protocol.enums import CachePolicy as _CachePolicy
    from ..protocol.enums import EvidenceLevel as _EvidenceLevel

    measured = bool(raw.get("measured"))
    evidence_raw = str(raw.get("evidence") or "").strip()
    try:
        evidence = _EvidenceLevel(evidence_raw) if evidence_raw else None
    except ValueError:
        evidence = None
    if evidence is None:
        evidence = (
            _EvidenceLevel.OBSERVED if measured else _EvidenceLevel.PREDICTED
        )
    cache_raw = str(raw.get("cache_policy") or "").strip()
    try:
        cache_policy = _CachePolicy(cache_raw) if cache_raw else _CachePolicy.UNSPECIFIED
    except ValueError:
        cache_policy = _CachePolicy.UNSPECIFIED
    sample_raw = raw.get("sample_count")
    try:
        sample_count = int(sample_raw) if sample_raw is not None else None
    except (TypeError, ValueError):
        sample_count = None
    # Tail percentiles from tiny samples are not evidence; old records that
    # stored one are read back without it rather than kept as a false p95.
    p95 = optional_float(raw.get("p95_latency_seconds"))
    if p95 is not None and (sample_count or 0) < 20 and measured:
        p95 = None
    actual_prompt_raw = raw.get("actual_prompt_tokens")
    actual_output_raw = raw.get("actual_output_tokens")
    try:
        actual_prompt = int(actual_prompt_raw) if actual_prompt_raw is not None else None
    except (TypeError, ValueError):
        actual_prompt = None
    try:
        actual_output = int(actual_output_raw) if actual_output_raw is not None else None
    except (TypeError, ValueError):
        actual_output = None
    return PerformancePoint(
        prompt_tokens=int(raw.get("prompt_tokens", 0)),
        output_tokens=int(raw.get("output_tokens", 0)),
        concurrency=max(1, int(raw.get("concurrency", 1))),
        prompt_tokens_per_second=optional_float(raw.get("prompt_tokens_per_second")),
        output_tokens_per_second=optional_float(raw.get("output_tokens_per_second")),
        aggregate_output_tokens_per_second=optional_float(raw.get("aggregate_output_tokens_per_second")),
        time_to_first_token_seconds=optional_float(raw.get("time_to_first_token_seconds")),
        p95_latency_seconds=p95,
        error_rate=float(raw.get("error_rate", 0.0)),
        output_tokens_per_dollar=optional_float(raw.get("output_tokens_per_dollar")),
        measured=measured,
        actual_prompt_tokens=actual_prompt,
        actual_output_tokens=actual_output,
        sample_count=sample_count,
        completion_reason=(
            str(raw.get("completion_reason") or "") or None
        ),
        cache_policy=cache_policy,
        evidence=evidence,
    )
