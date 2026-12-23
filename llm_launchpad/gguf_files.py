"""GGUF weight-file rules shared by Hub discovery and serving images."""

from __future__ import annotations

import re

GGUF_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_CACHED_QUANT_RE = re.compile(r"(Q\d(?:_[A-Z0-9]+)+|IQ\d+_[A-Z0-9_]+)", re.IGNORECASE)
# Drafters (dspark, dflash, draft, eagle) are loaded through the
# speculative-decoding path, never as the target model: a dflash file named
# Q4_K_M once became the catalog's cheapest "Q4_K_M" recipe for a 30B model.
_AUXILIARY_GGUF_MARKERS = ("mmproj", "imatrix", "dspark", "dflash", "draft", "eagle")
_AUXILIARY_GGUF_DIRS = ("mtp", "mtp-*", "engram")


def cached_gguf_quant(path: str) -> str | None:
    """Find the quantization shown in the Modal cache inventory."""
    match = _CACHED_QUANT_RE.search(path.upper())
    return match[1].upper() if match else None


def is_dspark_gguf(filename: str) -> bool:
    """Identify a GGUF explicitly named as a DSpark draft."""
    name = filename.casefold()
    return name.endswith(".gguf") and "dspark" in name


def is_dflash_gguf(filename: str) -> bool:
    """Identify a GGUF explicitly named as a DFlash draft (excluding DSpark)."""
    name = filename.casefold()
    return name.endswith(".gguf") and "dflash" in name and "dspark" not in name


def is_standalone_mtp_gguf(filename: str) -> bool:
    """Identify a standalone sidecar MTP drafter GGUF (``mtp-*.gguf``)."""
    lowered = filename.strip().casefold()
    if not lowered.endswith(".gguf"):
        return False
    parts = lowered.split("/")
    basename = parts[-1]
    if not basename.startswith("mtp-"):
        return False
    return (
        not is_engram_table_file(filename)
        and not any(marker in lowered for marker in _AUXILIARY_GGUF_MARKERS)
    )


def is_speculative_draft_gguf(filename: str) -> bool:
    """Identify any standalone speculative draft GGUF (MTP, DSpark, or DFlash)."""
    return (
        is_standalone_mtp_gguf(filename)
        or is_dspark_gguf(filename)
        or is_dflash_gguf(filename)
    )


def is_engram_table_file(filename: str) -> bool:
    """Identify a standalone external Engram (--ple) GGUF table."""
    lowered = filename.strip().casefold()
    if not lowered.endswith((".gguf_file", ".gguf")):
        return False
    parts = lowered.split("/")
    return "engram" in parts[:-1] or "engram" in parts[-1]


def is_target_gguf(filename: str) -> bool:
    """Identify serving weights, excluding known GGUF add-ons."""
    lowered = filename.casefold()
    parts = lowered.split("/")
    return (
        lowered.endswith(".gguf")
        and not is_engram_table_file(filename)
        # Leading "mtp-" names standalone drafters. Trailing "-mtp" can
        # instead be a full target with an embedded NextN block.
        and not parts[-1].startswith("mtp-")
        and not any(marker in lowered for marker in _AUXILIARY_GGUF_MARKERS)
        and not any(part in ("mtp", "engram") or part.startswith("mtp-") for part in parts[:-1])
    )


def auxiliary_gguf_ignore_patterns() -> list[str]:
    """Build case-insensitive Hugging Face glob exclusions for weight downloads."""
    def case_insensitive(pattern: str) -> str:
        return "".join(f"[{char}{char.upper()}]" if char.isalpha() else char for char in pattern)

    patterns = [f"*{marker}*" for marker in (*_AUXILIARY_GGUF_MARKERS, "engram")]
    for directory in _AUXILIARY_GGUF_DIRS:
        patterns.extend((f"{directory}/*", f"*/{directory}/*"))
    patterns.extend(("mtp-*.gguf", "*/mtp-*.gguf"))
    return [case_insensitive(pattern) for pattern in patterns]
