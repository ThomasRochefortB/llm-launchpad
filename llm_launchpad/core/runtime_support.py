"""Runtime compatibility checks for GGUF model recommendations and deploys."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from importlib import resources
import json
import re
from typing import Any
from collections.abc import Iterable

from ..protocol.enums import BackendType
from .coerce import positive_int
from .runtime_resolver import runtime_definition


DEFAULT_LLAMACPP_IMAGE_REF = runtime_definition(BackendType.LLAMACPP).image_reference
LLAMACPP_SUPPORT_MANIFEST_FILENAME = "llamacpp_runtime_support.json"

# Draft length requested whenever MTP is resolved without an explicit ask. The
# catalog and deploy-time preflight must agree on it, or a profile built with
# one budget would deploy against another and invalidate its placement.
DEFAULT_MTP_DRAFT_TOKENS = 3

_ARCHITECTURE_ROW_RE = re.compile(r'\{\s*(LLM_ARCH_[A-Z0-9_]+)\s*,\s*"([^"]+)"\s*\}')
_IGNORED_ARCHITECTURE_ENUMS = {"LLM_ARCH_CLIP", "LLM_ARCH_UNKNOWN"}
_MODEL_SYMBOL_RE = re.compile(r"\b(?:llm|llama)_(?:model|build)_([a-z0-9_]+)\b")


class RuntimeCompatibility(StrEnum):
    """Compatibility of one model architecture with a serving runtime."""

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class LlamaCppSupportManifest:
    """Versioned architecture capabilities for one exact llama.cpp image."""

    runtime_id: str
    runtime_build: str
    image_ref: str
    image_digest: str
    source_revision: str
    source_url: str
    generated_at: str
    architectures: frozenset[str]
    compatible_image_refs: frozenset[str] = frozenset()
    mtp_architectures: frozenset[str] = frozenset()
    dflash_architectures: frozenset[str] = frozenset()
    mtp_support_known: bool = False
    build_recipe: str | None = None


@dataclass(frozen=True)
class RuntimeCompatibilityDecision:
    """Result of checking GGUF metadata against a runtime manifest."""

    status: RuntimeCompatibility
    architecture: str | None
    runtime_id: str
    runtime_build: str
    image_ref: str
    message: str

    @property
    def is_supported(self) -> bool:
        """Return whether the architecture can be recommended or deployed."""

        return self.status == RuntimeCompatibility.SUPPORTED


def extract_llamacpp_architectures(source: str) -> list[str]:
    """Extract loadable ``general.architecture`` values from llama-arch.cpp."""

    architectures = {
        architecture.strip().casefold()
        for enum_name, architecture in _ARCHITECTURE_ROW_RE.findall(source)
        if enum_name not in _IGNORED_ARCHITECTURE_ENUMS and architecture.strip()
    }
    return sorted(architectures)


def _architecture_by_symbol(architecture_source: str) -> dict[str, str]:
    return {
        re.sub(r"[^a-z0-9]+", "", enum_name.removeprefix("LLM_ARCH_").casefold()): architecture.strip().casefold()
        for enum_name, architecture in _ARCHITECTURE_ROW_RE.findall(architecture_source)
        if enum_name not in _IGNORED_ARCHITECTURE_ENUMS and architecture.strip()
    }


def extract_llamacpp_mtp_architectures(
    architecture_source: str,
    model_sources: Iterable[str],
) -> list[str]:
    """Extract architectures whose pinned model code implements native MTP."""

    architecture_by_symbol = _architecture_by_symbol(architecture_source)
    supported: set[str] = set()
    for source in model_sources:
        # Newer releases read the NextN count centrally. A graph dispatch
        # that throws (as on DeepSeek 4.1 or Hy-V4-Flash) does not implement
        # native MTP, whereas templated graph_mtp<...> (Mellum) and inline
        # build_mtp() dispatch (NemoChonk) do.
        dispatches_graph_mtp = re.search(
            r"LLM_GRAPH_TYPE_DECODER_MTP\s*\)\s*\{[^}]*return\s+std::make_unique<graph_mtp\b",
            source,
            re.DOTALL,
        )
        dispatches_inline_mtp = (
            "LLM_GRAPH_TYPE_DECODER_MTP" in source
            and "build_mtp(" in source
            and not re.search(r"LLM_GRAPH_TYPE_DECODER_MTP\s*\)\s*\{\s*throw\b", source)
        )
        legacy_mtp = "LLM_KV_NEXTN_PREDICT_LAYERS" in source and "LLM_GRAPH_TYPE_DECODER_MTP" in source
        if not (dispatches_graph_mtp or dispatches_inline_mtp or legacy_mtp):
            continue
        for symbol in _MODEL_SYMBOL_RE.findall(source):
            architecture = architecture_by_symbol.get(re.sub(r"[^a-z0-9]+", "", symbol.casefold()))
            if architecture:
                supported.add(architecture)
    return sorted(supported)


def extract_llamacpp_dflash_architectures(
    architecture_source: str,
    model_sources: Iterable[str],
) -> list[str]:
    """Extract target architectures exposing t_layer_inp for DFlash/DSpark drafts."""

    architecture_by_symbol = _architecture_by_symbol(architecture_source)
    supported: set[str] = set()
    for source in model_sources:
        if "t_layer_inp" not in source:
            continue
        for symbol in _MODEL_SYMBOL_RE.findall(source):
            architecture = architecture_by_symbol.get(re.sub(r"[^a-z0-9]+", "", symbol.casefold()))
            if architecture:
                supported.add(architecture)
    return sorted(supported)


@lru_cache(maxsize=4)
def load_llamacpp_support_manifest(architecture: str | None = None) -> LlamaCppSupportManifest:
    """Load and validate the bundled support manifest."""

    normalized_architecture = _optional_string(architecture)
    filename = (
        "llamacpp_glm5next_support.json"
        if normalized_architecture == "glm5next" else LLAMACPP_SUPPORT_MANIFEST_FILENAME
    )
    resource = resources.files("llm_launchpad.data").joinpath(filename)
    payload = json.loads(resource.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("llama.cpp support manifest must be a JSON object")

    schema_version = positive_int(payload.get("schema_version"))
    if schema_version not in {1, 2}:
        raise RuntimeError(f"Unsupported llama.cpp support manifest schema: {schema_version!r}")

    catalog = runtime_definition(BackendType.LLAMACPP)
    runtime_id = _required_string(payload, "runtime_id")
    runtime_build = _required_string(payload, "runtime_build")
    image_ref = _required_string(payload, "image_ref")
    build_recipe = _optional_string(payload.get("build_recipe"))
    image_digest = "" if build_recipe else _required_string(payload, "image_digest")
    if not build_recipe:
        for label, expected, actual in (
            ("runtime_id", catalog.runtime_id, runtime_id),
            ("runtime_build", catalog.runtime_build, runtime_build),
            ("image_ref", catalog.image_reference, image_ref),
            ("image_digest", catalog.image_digest, image_digest),
        ):
            if actual != expected:
                raise RuntimeError(
                    f"llama.cpp support manifest {label} {actual!r} does not match "
                    f"the runtime catalog {expected!r}; update both together."
                )
    source_revision = _required_string(payload, "source_revision")
    source_url = _required_string(payload, "source_url")
    generated_at = _required_string(payload, "generated_at")
    architectures = _string_set(payload.get("architectures"))
    if not architectures:
        raise RuntimeError("llama.cpp support manifest has no architectures")

    return LlamaCppSupportManifest(
        runtime_id=runtime_id,
        runtime_build=runtime_build,
        image_ref=image_ref,
        image_digest=image_digest,
        source_revision=source_revision,
        source_url=source_url,
        generated_at=generated_at,
        architectures=architectures,
        compatible_image_refs=_string_set(payload.get("compatible_image_refs")),
        mtp_architectures=_string_set(payload.get("mtp_architectures")),
        dflash_architectures=_string_set(payload.get("dflash_architectures")),
        mtp_support_known=schema_version >= 2,
        build_recipe=build_recipe,
    )


def evaluate_llamacpp_architecture(
    architecture: str | None,
    *,
    image_ref: str | None = None,
    manifest: LlamaCppSupportManifest | None = None,
) -> RuntimeCompatibilityDecision:
    """Check one GGUF architecture against the exact configured llama.cpp image."""

    support = manifest or _manifest_for_image(architecture, image_ref)
    selected_image = (image_ref or support.image_ref).strip()
    normalized_architecture = _optional_string(architecture)
    if not _image_matches_manifest(selected_image, support):
        status = RuntimeCompatibility.UNKNOWN
        message = (
            f"Compatibility is unknown for custom llama.cpp image "
            f"{selected_image!r}; the bundled support list targets {support.image_ref!r}."
        )
    elif normalized_architecture is None:
        status = RuntimeCompatibility.UNKNOWN
        message = (
            "Hugging Face did not expose this GGUF's general.architecture, "
            "so llama.cpp compatibility could not be verified."
        )
    elif normalized_architecture in support.architectures:
        status = RuntimeCompatibility.SUPPORTED
        message = (
            f"GGUF architecture {normalized_architecture!r} is supported by llama.cpp {support.runtime_build}."
        )
    else:
        status = RuntimeCompatibility.UNSUPPORTED
        message = (
            f"GGUF architecture {normalized_architecture!r} is not recognized by "
            f"llama.cpp {support.runtime_build} ({support.image_ref})."
        )
    return RuntimeCompatibilityDecision(
        status, normalized_architecture, support.runtime_id, support.runtime_build, selected_image, message,
    )


def evaluate_llamacpp_mtp(
    architecture: str | None,
    nextn_predict_layers: int | None,
    *,
    image_ref: str | None = None,
    manifest: LlamaCppSupportManifest | None = None,
) -> RuntimeCompatibilityDecision:
    """Check embedded MTP metadata against one exact llama.cpp runtime."""

    support = manifest or _manifest_for_image(architecture, image_ref)
    selected_image = (image_ref or support.image_ref).strip()
    normalized_architecture = _optional_string(architecture)
    if not _image_matches_manifest(selected_image, support):
        status = RuntimeCompatibility.UNKNOWN
        message = f"MTP compatibility is unknown for custom llama.cpp image {selected_image!r}."
    elif normalized_architecture is None or nextn_predict_layers is None:
        status = RuntimeCompatibility.UNKNOWN
        message = "Embedded MTP metadata could not be verified."
    elif nextn_predict_layers <= 0:
        status = RuntimeCompatibility.UNSUPPORTED
        message = "The selected target GGUF has no embedded MTP heads."
    elif not support.mtp_support_known:
        status = RuntimeCompatibility.UNKNOWN
        message = "The bundled runtime manifest predates MTP capability tracking."
    elif normalized_architecture in support.mtp_architectures:
        status = RuntimeCompatibility.SUPPORTED
        message = (
            f"Native MTP is supported for {normalized_architecture!r} with "
            f"{nextn_predict_layers} embedded NextN layer(s)."
        )
    else:
        status = RuntimeCompatibility.UNSUPPORTED
        message = (
            f"llama.cpp {support.runtime_build} does not advertise native MTP for "
            f"architecture {normalized_architecture!r}."
        )
    return RuntimeCompatibilityDecision(
        status, normalized_architecture, support.runtime_id, support.runtime_build, selected_image, message,
    )


def evaluate_llamacpp_dflash(
    architecture: str | None,
    *,
    draft_architecture: str | None = "dflash",
    image_ref: str | None = None,
    manifest: LlamaCppSupportManifest | None = None,
) -> RuntimeCompatibilityDecision:
    """Check whether one exact llama.cpp runtime supports DFlash/DSpark drafts for a target."""

    support = manifest or _manifest_for_image(architecture, image_ref)
    selected_image = (image_ref or support.image_ref).strip()
    normalized_architecture = _optional_string(architecture)
    normalized_draft = _optional_string(draft_architecture)
    if not _image_matches_manifest(selected_image, support):
        status = RuntimeCompatibility.UNKNOWN
        message = f"DFlash/DSpark compatibility is unknown for custom llama.cpp image {selected_image!r}."
    elif normalized_architecture is None or normalized_draft is None:
        status = RuntimeCompatibility.UNKNOWN
        message = "DFlash/DSpark draft metadata could not be verified."
    elif normalized_draft != "dflash":
        status = RuntimeCompatibility.UNSUPPORTED
        message = f"Expected draft GGUF architecture 'dflash', got {normalized_draft!r}."
    elif "dflash" not in support.architectures:
        status = RuntimeCompatibility.UNSUPPORTED
        message = f"llama.cpp {support.runtime_build} does not support DFlash/DSpark draft models."
    elif normalized_architecture in support.dflash_architectures:
        status = RuntimeCompatibility.SUPPORTED
        message = (
            f"DFlash/DSpark speculative decoding is supported for {normalized_architecture!r} "
            f"on llama.cpp {support.runtime_build}."
        )
    else:
        status = RuntimeCompatibility.UNSUPPORTED
        message = (
            f"llama.cpp {support.runtime_build} does not expose DFlash/DSpark target layers for "
            f"architecture {normalized_architecture!r}."
        )
    return RuntimeCompatibilityDecision(
        status, normalized_architecture, support.runtime_id, support.runtime_build, selected_image, message,
    )


def _image_matches_manifest(
    image_ref: str,
    manifest: LlamaCppSupportManifest,
) -> bool:
    accepted = {
        manifest.image_ref.strip().casefold(),
        *(ref.strip().casefold() for ref in manifest.compatible_image_refs),
    }
    if manifest.image_digest:
        accepted.update({
            f"{manifest.image_ref}@{manifest.image_digest}".strip().casefold(),
            f"{manifest.image_ref.split(':', 1)[0]}@{manifest.image_digest}".strip().casefold(),
        })
    return image_ref.strip().casefold() in accepted


def _manifest_for_image(architecture: str | None, image_ref: str | None) -> LlamaCppSupportManifest:
    default = load_llamacpp_support_manifest()
    if image_ref and _image_matches_manifest(image_ref, default):
        return default
    return load_llamacpp_support_manifest(_optional_string(architecture))


def llamacpp_build_recipe(architecture: str | None) -> str | None:
    """Return the bundled Dockerfile for a model-specific source runtime."""
    manifest = load_llamacpp_support_manifest(architecture)
    if manifest.build_recipe is None:
        return None
    return resources.files("llm_launchpad.data").joinpath(manifest.build_recipe).read_text(encoding="utf-8")


def llamacpp_cuda_architecture(gpu_type: str | None) -> str | None:
    """Map a GPU name to its CUDA compute capability for source builds.

    Provider GPU names carry suffixes that do not change the architecture
    ("A6000_48GB", "H100!", "RTX-4090-24GB"), so matching is on the
    normalized family, not the raw string. Unknown families return None and
    the Dockerfile default (all families) applies.
    """
    gpu = (gpu_type or "").strip().upper().removesuffix("!")
    normalized = re.sub(r"[^A-Z0-9]+", "-", gpu).strip("-")
    table = {
        "T4": "75",
        "A100": "80",
        "A100-40GB": "80",
        "A100-80GB": "80",
        "A10": "86",
        "A6000": "86",
        "L4": "89",
        "L40S": "89",
        "H100": "90",
        "H200": "90",
        "B200": "100",
        "RTX-PRO-6000": "120",
    }
    if normalized in table:
        return table[normalized]
    family = re.sub(r"-\d+GB$", "", normalized)
    return table.get(family)


def _required_string(payload: dict[str, Any], key: str) -> str:
    value = _optional_string(payload.get(key))
    if value is None:
        raise RuntimeError(f"llama.cpp support manifest is missing {key!r}")
    return value


def _optional_string(value: Any) -> str | None:
    text = str(value or "").strip().casefold()
    return text or None


def _string_set(value: Any) -> frozenset[str]:
    if not isinstance(value, list):
        return frozenset()
    return frozenset(text for item in value if (text := _optional_string(item)) is not None)
