from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any
from collections.abc import Callable, Generator, Sequence
from typing import TypedDict
import json
import os
import threading
import time
import fnmatch
import re
import shutil
import subprocess
import sys
import tempfile
from uuid import uuid4

import modal

from llm_launchpad.backends.modal_env import read_bool_env as _read_bool_env
from llm_launchpad.backends.modal_env import read_int_env as _read_int_env
from llm_launchpad.backends.modal_env import read_optional_bool_env as _read_optional_bool_env
from llm_launchpad.core.hf_download import allocated_file_size as _allocated_file_size
from llm_launchpad.core.hf_download import classify_download_failure as _classify_download_failure
from llm_launchpad.core.hf_download import describe_transport as _describe_transport_env
from llm_launchpad.core.hf_download import env_value_is_true as _env_value_is_true
from llm_launchpad.core.hf_download import download_path_with_fallback, download_worker_code, hf_download_env
from llm_launchpad.core.naming import default_llamacpp_served_model_name as _default_llamacpp_served_model_name
from llm_launchpad.core.naming import modal_web_label as _modal_web_label
from llm_launchpad.core.runtime_resolver import runtime_definition as _runtime_definition
from llm_launchpad.protocol.enums import BackendType
from llm_launchpad.core.serving_runtime import llamacpp_fit_relevant_args as _fit_relevant_args
from llm_launchpad.gguf_files import (
    auxiliary_gguf_ignore_patterns,
    cached_gguf_quant as _extract_quant,
    is_dspark_gguf,
    is_engram_table_file,
    is_speculative_draft_gguf,
    is_target_gguf,
)
from llm_launchpad.protocol.models import LLAMACPP_FIT_START_MARKER


# --- App configuration
APP_NAME = os.environ.get("MODAL_APP_NAME", "llamacpp-server").strip() or "llamacpp-server"
app = modal.App(APP_NAME)


# --- Hardware / build settings
# You can override this at deploy time with environment variable GPU_CONFIG
GPU_CONFIG = os.environ.get("GPU_CONFIG", "A100-80GB:1")
MINUTES = 60


def _slugify_name(raw: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "-" else "-" for ch in raw.lower()).strip("-")


def _read_function_slug() -> str:
    raw = os.environ.get("MODAL_FUNCTION_SLUG", "").strip()
    if raw:
        slug = _slugify_name(raw)
        if slug:
            return slug
    return _slugify_name(uuid4().hex[:8])


FUNCTION_SLUG = _read_function_slug()
WEB_LABEL = _modal_web_label(APP_NAME, FUNCTION_SLUG)


def _function_name(base_name: str) -> str:
    return f"{base_name}-{FUNCTION_SLUG}"


def _server_args_define_alias(args: list[str] | None) -> bool:
    if not args:
        return False
    return any(token in {"--alias", "-a"} for token in args)


def _split_api_key(args: list[str]) -> tuple[list[str], str | None]:
    """Honor legacy key overrides without forwarding them in process arguments."""
    remaining = []
    key = None
    tokens = iter(args)
    for token in tokens:
        if token == "--api-key":
            key = next(tokens, "")
        elif token.startswith("--api-key="):
            key = token.partition("=")[2]
        else:
            remaining.append(token)
            continue
        if not key.strip() or key.startswith("--"):
            raise ValueError("--api-key requires a non-empty key")
    return remaining, key


def _config_for_log(config: dict[str, Any]) -> dict[str, Any]:
    """Return a copy safe to print: the endpoint key is dropped, not masked.

    The key is removed outright (rather than replaced) so the printed JSON
    cannot carry it in any form.
    """
    return {key: value for key, value in config.items() if key not in {"api_key", "server_args"}}


PREDOWNLOAD_TIMEOUT_MINUTES = _read_int_env("PREDOWNLOAD_TIMEOUT_MINUTES", 6 * 60)
SNAPSHOT_MAX_WORKERS = _read_int_env("HF_SNAPSHOT_MAX_WORKERS", 32)
DOWNLOAD_CPU = _read_int_env("HF_DOWNLOAD_CPU", 8)
SERVE_CPU = _read_int_env("LLAMACPP_SERVE_CPU", 4)
SERVE_PORT = _read_int_env("LLAMACPP_SERVE_PORT", 8080)
# First llama-server mmap after a large volume write can exceed 30 minutes on a
# cold Modal volume (GLM-5.3-Flash ~109GiB). Sequential hydration plus a longer
# bind wait covers that first GPU host read; later starts stay fast.
SERVE_TIMEOUT_MINUTES = _read_int_env("LLAMACPP_SERVE_TIMEOUT_MINUTES", 60)
SERVE_STARTUP_TIMEOUT_MINUTES = _read_int_env("LLAMACPP_SERVE_STARTUP_TIMEOUT_MINUTES", 90)
WARM_VOLUME = _read_bool_env("LLAMACPP_WARM_VOLUME", True)
VOLUME_WARM_CHUNK_BYTES = _read_int_env("LLAMACPP_VOLUME_WARM_CHUNK_BYTES", 16 * 1024 * 1024)
VOLUME_WARM_LOG_INTERVAL_SECONDS = _read_int_env("LLAMACPP_VOLUME_WARM_LOG_INTERVAL_SECONDS", 10)
HF_HUB_DISABLE_XET_DEFAULT = _read_bool_env("HF_HUB_DISABLE_XET", False)
HF_XET_HIGH_PERFORMANCE_DEFAULT = _read_bool_env("HF_XET_HIGH_PERFORMANCE", True)
LLAMA_CPP_IMAGE_REF = (
    os.environ.get("LLAMA_CPP_IMAGE_REF", "").strip()
    or _runtime_definition(BackendType.LLAMACPP).image_reference
)
LLAMA_CPP_IMAGE_NO_CACHE = _read_optional_bool_env("LLAMA_CPP_IMAGE_NO_CACHE")
# Prefer cached image layers by default. Set LLAMA_CPP_IMAGE_NO_CACHE=true (or LLAMA_CPP_IMAGE_FORCE_BUILD=true)
# to force a fresh pull/build from the latest tag.
_llama_cpp_force_build_override = _read_optional_bool_env("LLAMA_CPP_IMAGE_FORCE_BUILD")
if _llama_cpp_force_build_override is not None:
    LLAMA_CPP_IMAGE_FORCE_BUILD = _llama_cpp_force_build_override
elif LLAMA_CPP_IMAGE_NO_CACHE is not None:
    LLAMA_CPP_IMAGE_FORCE_BUILD = LLAMA_CPP_IMAGE_NO_CACHE
else:
    LLAMA_CPP_IMAGE_FORCE_BUILD = False
LLAMA_CPP_SERVER_BIN = os.environ.get("LLAMA_CPP_SERVER_BIN", "/app/llama-server").strip() or "/app/llama-server"


# --- Model configuration (from Hugging Face)
# Defaults can be overridden via the CLI local entrypoint or by writing config
REPO_ID = "unsloth/Qwen3-Coder-480B-A35B-Instruct-1M-GGUF"
QUANT = "Q4_K_M"


# --- Persistent cache for model weights (shared with vLLM)
HF_CACHE_VOLUME_NAME = "huggingface-cache"
HF_CACHE_DIR = "/root/.cache/huggingface"
cache_dir = HF_CACHE_DIR  # backwards-compatible alias used throughout this module
model_cache = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)
HF_DOWNLOAD_LEASES_NAME = "llm-launchpad-hf-download-leases"
HF_DOWNLOAD_LOCK_WAIT_SECONDS = _read_int_env("HF_DOWNLOAD_LOCK_WAIT_SECONDS", 10)
HF_DOWNLOAD_LOCK_WAIT_TIMEOUT_SECONDS = _read_int_env("HF_DOWNLOAD_LOCK_WAIT_TIMEOUT_SECONDS", 5 * 60)
HF_DOWNLOAD_LOCK_STALE_SECONDS = _read_int_env("HF_DOWNLOAD_LOCK_STALE_SECONDS", 15 * 60)
download_leases = modal.Dict.from_name(HF_DOWNLOAD_LEASES_NAME, create_if_missing=True)
_LEGACY_CONFIG_PATH = f"{HF_CACHE_DIR}/serve_config.json"
CONFIG_PATH = f"{HF_CACHE_DIR}/serve_configs/{_slugify_name(APP_NAME) or 'default'}.json"
HF_HUB_DIR = Path(HF_CACHE_DIR) / "hub"
_GGUF_SPLIT_RE = re.compile(r"-(\d+)-of-(\d+)\.gguf$", flags=re.IGNORECASE)

# --- Simple presets for convenience (model-agnostic)
# Note: Import presets lazily inside the local entrypoint to avoid container import issues.


def _download_image_env() -> dict[str, str]:
    return hf_download_env(
        disable_xet=HF_HUB_DISABLE_XET_DEFAULT, high_performance=HF_XET_HIGH_PERFORMANCE_DEFAULT, environ={},
    )


def _load_config() -> dict[str, Any]:
    """Load configuration from the volume, with sane defaults."""
    for candidate in (Path(CONFIG_PATH), Path(_LEGACY_CONFIG_PATH)):
        if candidate.exists():
            with open(candidate) as f:
                return json.load(f)
    # Fall back to module defaults
    return {
        "repo_id": REPO_ID,
        "quant": QUANT,
        "revision": None,
        "server_args": None,  # use DEFAULT_SERVER_ARGS
        "port": SERVE_PORT,
        "host": "0.0.0.0",
        "n_gpu_layers": None,
        "api_key": None,
    }


def _hub_repo_slug(repo_id: str) -> str:
    return repo_id.strip().replace("/", "--")


def _hub_model_dir(repo_id: str) -> Path:
    return HF_HUB_DIR / f"models--{_hub_repo_slug(repo_id)}"


def _read_hub_ref(model_dir: Path, revision: str | None) -> str | None:
    ref_name = (revision or "").strip() or "main"
    ref_path = model_dir / "refs" / ref_name
    if not ref_path.exists() or not ref_path.is_file():
        return None
    try:
        value = ref_path.read_text(encoding="utf-8").strip()
    except Exception:
        return None
    return value or None


def _resolve_hub_snapshot_dir(repo_id: str, revision: str | None) -> Path | None:
    model_dir = _hub_model_dir(repo_id)
    snapshots_root = model_dir / "snapshots"
    if not snapshots_root.exists() or not snapshots_root.is_dir():
        return None

    preferred = (revision or "").strip()
    candidate_names: list[str] = []
    if preferred:
        candidate_names.append(preferred)
        ref_sha = _read_hub_ref(model_dir, preferred)
        if ref_sha:
            candidate_names.append(ref_sha)
    else:
        ref_sha = _read_hub_ref(model_dir, "main")
        if ref_sha:
            candidate_names.append(ref_sha)

    seen: set[str] = set()
    for name in candidate_names:
        if name in seen:
            continue
        seen.add(name)
        candidate = snapshots_root / name
        if candidate.exists() and candidate.is_dir():
            return candidate

    snapshots = [entry for entry in snapshots_root.iterdir() if entry.is_dir()]
    if not snapshots:
        return None
    snapshots.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return snapshots[0]


def _normalize_excluded_files(exclude_files: Sequence[str] | None) -> set[str]:
    if not exclude_files:
        return set()
    normalized: set[str] = set()
    for raw in exclude_files:
        item = str(raw or "").strip().casefold()
        if not item:
            continue
        normalized.add(item)
        normalized.add(Path(item).name.casefold())
    return normalized


def _is_excluded_gguf_path(path: str | Path, excluded: set[str]) -> bool:
    if not excluded:
        return False
    text = path.as_posix().casefold() if isinstance(path, Path) else str(path).strip().casefold()
    name = Path(text).name.casefold()
    return text in excluded or name in excluded


def _excluded_split_keys(exclude_files: Sequence[str] | None) -> set[tuple[str, int, int]]:
    keys: set[tuple[str, int, int]] = set()
    for raw in exclude_files or ():
        name = Path(str(raw or "").strip()).name
        match = _GGUF_SPLIT_RE.search(name)
        if not match:
            continue
        try:
            shard_index = int(match.group(1))
            shard_total = int(match.group(2))
        except ValueError:
            continue
        keys.add((name[: match.start()].casefold(), shard_index, shard_total))
    return keys


def _fetch_expected_gguf_sizes(
    repo_id: str, revision: str | None, allow_patterns: list[str], exclude_files: Sequence[str] | None = None,
) -> dict[str, int]:
    from huggingface_hub import HfApi

    excluded = _normalize_excluded_files(exclude_files)
    info = HfApi().repo_info(repo_id=repo_id, revision=revision, files_metadata=True)
    expected: dict[str, int] = {}
    # repo_info's union includes KernelInfo, which has no siblings.
    for sibling in getattr(info, "siblings", None) or []:
        repo_path = str(getattr(sibling, "rfilename", "") or "").strip()
        if not is_target_gguf(repo_path):
            continue
        if _is_excluded_gguf_path(repo_path, excluded):
            continue
        if not _matches_gguf_patterns(repo_path, Path(repo_path).name, allow_patterns):
            continue
        size = getattr(sibling, "size", None)
        if isinstance(size, int) and size > 0:
            expected[repo_path] = size
    return expected


def _validate_cached_gguf_matches(
    repo_id: str, revision: str | None, allow_patterns: list[str], exclude_files: Sequence[str] | None = None,
) -> tuple[list[str], list[str]]:
    snapshot_dir = _resolve_hub_snapshot_dir(repo_id, revision)
    if snapshot_dir is None:
        return [], []

    matched_candidates = _matched_snapshot_gguf_candidates(snapshot_dir, allow_patterns)
    complete_candidates, incomplete_groups = _partition_complete_gguf_candidates(
        matched_candidates,
        exclude_files=exclude_files,
    )
    if not complete_candidates:
        if incomplete_groups:
            return [], [f"incomplete split groups: {_describe_incomplete_split_groups(incomplete_groups)}"]
        return [], []

    expected_sizes = _fetch_expected_gguf_sizes(repo_id, revision, allow_patterns, exclude_files=exclude_files)
    if not expected_sizes:
        return [], [f"could not resolve expected GGUF sizes for repo {repo_id!r}"]

    candidate_by_repo_path: dict[str, Path] = {}
    matches: list[str] = []
    for gguf in complete_candidates:
        repo_path = gguf.relative_to(snapshot_dir).as_posix()
        candidate_by_repo_path[repo_path] = gguf
        matches.append(str(gguf.relative_to(cache_dir)))

    problems: list[str] = []
    for repo_path, expected_size in sorted(expected_sizes.items()):
        local_path = candidate_by_repo_path.get(repo_path)
        if local_path is None:
            problems.append(f"missing {repo_path}")
            continue
        try:
            local_size = local_path.stat().st_size
        except OSError as exc:
            problems.append(f"stat failed for {repo_path}: {exc}")
            continue
        if local_size != expected_size:
            problems.append(f"{repo_path} size={local_size} expected={expected_size}")

    if problems:
        return [], problems

    matches.sort()
    return matches, []


def _estimate_completed_expected_gguf_size(
    repo_id: str, revision: str | None, expected_sizes: dict[str, int],
) -> tuple[int, int]:
    snapshot_dir = _resolve_hub_snapshot_dir(repo_id, revision)
    if snapshot_dir is None:
        return 0, 0

    total_bytes = 0
    file_count = 0
    for repo_path, expected_size in expected_sizes.items():
        local_path = snapshot_dir / repo_path
        if not local_path.is_file():
            continue
        try:
            local_size = local_path.stat().st_size
        except OSError:
            continue
        if local_size != expected_size:
            continue
        total_bytes += local_size
        file_count += 1
    return total_bytes, file_count


def _cached_artifact_matches(
    repo_id: str, revision: str | None, expected_sizes: dict[str, int],
) -> tuple[list[str], list[str]]:
    """Check the planned snapshot directly; a different revision is never a hit."""
    snapshot = _hub_model_dir(repo_id) / "snapshots" / str(revision)
    if not snapshot.is_dir():
        return [], []
    paths = [snapshot / name for name in expected_sizes]
    problems = []
    mismatched = False
    for path, size in zip(paths, expected_sizes.values(), strict=True):
        try:
            with path.open("rb") as shard:
                matches = path.stat().st_size == size and shard.read(4) == b"GGUF"
            if not matches:
                mismatched = True
                problems.append(f"GGUF size or header mismatch: {path.name}")
        except OSError:
            problems.append(f"Missing GGUF: {path.name}")
    if problems:
        # A missing file can be filled by snapshot_download without discarding
        # existing blobs. A corrupt one needs a forced fetch.
        return [], problems if mismatched else []
    return [str(path.relative_to(cache_dir)) for path in paths], []


def _matched_snapshot_gguf_candidates(snapshot_dir: Path, allow_patterns: list[str]) -> list[Path]:
    candidates: list[Path] = []
    for path in snapshot_dir.glob("**/*"):
        if not path.is_file():
            continue
        rel_path = path.relative_to(snapshot_dir).as_posix()
        if not is_target_gguf(rel_path):
            continue
        if not _matches_gguf_patterns(rel_path, path.name, allow_patterns):
            continue
        candidates.append(path)
    return candidates


class _SplitGroup(TypedDict):
    parent: str
    prefix: str
    expected_total: int
    indices: set[int]
    paths: list[Path]


def _partition_complete_gguf_candidates(
    candidates: list[Path], *, exclude_files: Sequence[str] | None = None,
) -> tuple[list[Path], list[dict[str, Any]]]:
    complete: list[Path] = []
    split_groups: dict[tuple[str, str], _SplitGroup] = {}
    excluded_splits = _excluded_split_keys(exclude_files)

    for candidate in candidates:
        match = _GGUF_SPLIT_RE.search(candidate.name)
        if not match:
            complete.append(candidate)
            continue
        try:
            shard_index = int(match.group(1))
            shard_total = int(match.group(2))
        except ValueError:
            complete.append(candidate)
            continue
        group_key = (str(candidate.parent), candidate.name[: match.start()])
        group = split_groups.get(group_key)
        if group is None:
            group = _SplitGroup(
                parent=str(candidate.parent),
                prefix=candidate.name[: match.start()],
                expected_total=shard_total,
                indices=set(),
                paths=[],
            )
            split_groups[group_key] = group
        else:
            group["expected_total"] = max(int(group["expected_total"]), shard_total)
        group["indices"].add(shard_index)
        group["paths"].append(candidate)

    incomplete: list[dict[str, Any]] = []
    for group in split_groups.values():
        expected_total = int(group["expected_total"])
        prefix_folded = str(group["prefix"]).casefold()
        missing = [
            idx
            for idx in range(1, expected_total + 1)
            if idx not in group["indices"]
            and (prefix_folded, idx, expected_total) not in excluded_splits
        ]
        if not missing:
            complete.extend(group["paths"])
            continue
        incomplete.append(
            {
                "parent": group["parent"],
                "prefix": group["prefix"],
                "expected_total": expected_total,
                "missing": missing,
            }
        )

    return complete, incomplete


def _describe_incomplete_split_groups(groups: list[dict[str, Any]]) -> str:
    details: list[str] = []
    for group in groups:
        missing = ", ".join(f"{idx:05d}" for idx in group["missing"])
        details.append(
            f"{group['prefix']}*-of-{int(group['expected_total']):05d}.gguf "
            f"in {group['parent']} is missing shard(s) {missing}"
        )
    return "; ".join(details)


def _matches_any_pattern(name: str, patterns: list[str]) -> bool:
    """Case-insensitive fnmatch to tolerate mixed-case quant/file naming."""
    folded = name.casefold()
    return any(fnmatch.fnmatch(folded, pat.casefold()) for pat in patterns)


def _matches_gguf_patterns(rel_path: str, name: str, allow_patterns: list[str]) -> bool:
    """True when ``allow_patterns`` is empty or matches the snapshot-relative path or file name."""
    if not allow_patterns:
        return True
    return _matches_any_pattern(rel_path, allow_patterns) or _matches_any_pattern(name, allow_patterns)


def _gguf_allow_patterns(quant: str | None) -> list[str]:
    """Build HF allow_patterns that tolerate common case variants."""
    if not quant:
        return ["*.gguf", "*.GGUF"]

    quant_variants: list[str] = []
    for value in (quant, quant.upper(), quant.lower()):
        if value not in quant_variants:
            quant_variants.append(value)

    patterns: list[str] = []
    for q in quant_variants:
        for ext in (".gguf", ".GGUF"):
            pattern = f"*{q}*{ext}"
            if pattern not in patterns:
                patterns.append(pattern)
    return patterns


def _snapshot_gguf_candidates(snapshot_dir: Path, quant: str | None) -> list[Path]:
    return _matched_snapshot_gguf_candidates(snapshot_dir, _gguf_allow_patterns(quant))


def _raise_missing_gguf_match(
    repo_id: str, allow_patterns: list[str], revision: str | None,
) -> None:
    patterns = ", ".join(repr(pat) for pat in allow_patterns) if allow_patterns else "'*.gguf'"
    revision_text = f", revision={revision}" if revision else ""
    raise RuntimeError(
        "No target-model GGUF files matched the requested repo/quant for llama.cpp "
        f"(repo_id={repo_id!r}, patterns=[{patterns}]{revision_text}). "
        "Use a GGUF repo and the correct quant name, or omit the quant filter."
    )


def _resolve_or_download_model_entrypoint(
    repo_id: str, revision: str | None, quant: str | None, exclude_files: Sequence[str] | None = None,
) -> Path:
    """Resolve a cached GGUF path first; download only on cache miss."""
    try:
        model_path = _resolve_model_entrypoint(repo_id, revision, quant, exclude_files=exclude_files)
        print(f"🦙 cache hit: using cached GGUF for {repo_id}")
        return model_path
    except RuntimeError as exc:
        print(f"🦙 cache miss for requested model ({exc}); downloading...")

    allow_patterns = _gguf_allow_patterns(quant)
    exclude_list = list(exclude_files) if exclude_files else None
    matches = (
        download_model.remote(repo_id, allow_patterns, revision, exclude_list)
        if exclude_list
        else download_model.remote(repo_id, allow_patterns, revision)
    )
    if not matches:
        _raise_missing_gguf_match(repo_id, allow_patterns, revision)
    # The download happens in a separate Modal function with the shared Volume
    # mounted. Reload before re-resolving so this container sees the new snapshot
    # immediately instead of failing one startup cycle behind.
    model_cache.reload()
    return _resolve_model_entrypoint(repo_id, revision, quant, exclude_files=exclude_files)


def _gguf_split_index(path: Path) -> int | None:
    match = _GGUF_SPLIT_RE.search(path.name)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _pick_preferred_gguf_entrypoint(candidates: list[Path]) -> Path:
    """Choose a loadable GGUF path, preferring the first shard for split GGUF sets."""
    split_first: list[Path] = []
    unsplit: list[Path] = []
    split_nonfirst: list[Path] = []

    for candidate in candidates:
        split_idx = _gguf_split_index(candidate)
        if split_idx is None:
            unsplit.append(candidate)
        elif split_idx == 1:
            split_first.append(candidate)
        else:
            split_nonfirst.append(candidate)

    def _largest(paths: list[Path]) -> Path:
        paths.sort(key=lambda p: (p.stat().st_size, str(p)), reverse=True)
        return paths[0]

    if split_first:
        return _largest(split_first)
    if unsplit:
        return _largest(unsplit)
    return _largest(split_nonfirst)


def _gguf_weight_paths(entrypoint: Path | str) -> list[Path]:
    """Return the files llama.cpp opens for this GGUF, including split shards."""
    path = Path(entrypoint)
    parent = path.parent
    match = _GGUF_SPLIT_RE.search(path.name)
    if match is None or not parent.is_dir():
        return [path]
    prefix = path.name[: match.start()]
    expected_total = int(match.group(2))
    found: dict[int, Path] = {}
    try:
        entries = list(parent.iterdir())
    except OSError:
        return [path]
    for candidate in entries:
        if not candidate.is_file():
            continue
        shard_match = _GGUF_SPLIT_RE.search(candidate.name)
        if shard_match is None or candidate.name[: shard_match.start()] != prefix:
            continue
        if int(shard_match.group(2)) != expected_total:
            continue
        found[int(shard_match.group(1))] = candidate
    if not found:
        return [path]
    return [found[index] for index in sorted(found)]


# --- Volume hydration caching
# The first GPU mmap after a large volume write can exceed 30 minutes on a
# cold Modal volume (GLM-5.3-Flash ~109GiB); sequential hydration covers that
# first read, and later starts stay fast because pages remain hot. A hydration
# marker per snapshot makes "already hydrated" cheap: an empty string means
# skip the cache entirely, "marker" trusts the marker (default), "always"
# preserves the old behaviour of hydrating on every start.
HYDRATION_MARKER_DIRNAME = ".llm-launchpad-hydrated"
# ``or "marker"`` here would fold an explicit empty value back into the default,
# making the documented skip mode unreachable while the error below went on
# advertising it. Only an unset variable takes the default.
LLAMACPP_HYDRATION_MODE = os.environ.get("LLAMACPP_HYDRATION_MODE", "marker").strip().casefold()
if LLAMACPP_HYDRATION_MODE not in {"", "marker", "always"}:
    raise RuntimeError(
        f"Environment variable LLAMACPP_HYDRATION_MODE must be one of "
        f"'marker', 'always', or empty (skip), got: {LLAMACPP_HYDRATION_MODE!r}"
    )


def _hub_snapshot_name(model_path: Path | str) -> str | None:
    """Return the HF snapshot directory name containing a weight file."""
    try:
        parts = Path(model_path).resolve().parts
    except OSError:
        parts = Path(model_path).parts
    if "snapshots" in parts:
        index = len(parts) - 1 - parts[::-1].index("snapshots")
        if index + 1 < len(parts):
            return parts[index + 1]
    return None


def _hydration_marker_path(repo_id: str | None, snapshot: str | None) -> Path:
    """Location of the marker proving one snapshot's weights were hydrated."""
    repo_slug = _hub_repo_slug((repo_id or "").strip() or "unknown")
    snap = (snapshot or "").strip() or "unknown"
    safe_snap = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "-" for ch in snap).strip("-.") or "unknown"
    return Path(HF_CACHE_DIR) / HYDRATION_MARKER_DIRNAME / repo_slug / f"{safe_snap}.json"


def _hydration_fingerprint(paths: Sequence[Path | str]) -> list[dict[str, Any]]:
    """Describe weight files so a later start can confirm nothing changed."""
    entries: list[dict[str, Any]] = []
    for raw in paths:
        path = Path(raw)
        try:
            resolved = str(path.resolve())
        except OSError:
            resolved = str(path)
        try:
            size = path.stat().st_size
        except OSError:
            size = -1
        entries.append({"path": resolved, "size": size})
    return entries


def _hydration_marker_matches(marker_path: Path, paths: Sequence[Path | str]) -> bool:
    """Check whether the marker proves these exact weight files were hydrated."""
    try:
        payload = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    recorded = payload.get("files")
    if not isinstance(recorded, list):
        return False
    return recorded == _hydration_fingerprint(paths)


def _write_hydration_marker(marker_path: Path, paths: Sequence[Path | str]) -> None:
    """Record that these exact weight files were read end to end."""
    try:
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "files": _hydration_fingerprint(paths),
                    "hydrated_at_epoch": time.time(),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        try:
            if not modal.is_local() and str(marker_path.resolve()).startswith(str(Path(HF_CACHE_DIR).resolve())):
                model_cache.commit()
        except Exception as exc:
            print(f"🦙 hydration marker commit skipped: {exc}")
    except OSError as exc:
        # A missing marker only means the next start hydrates again; never
        # fail a serve for bookkeeping.
        print(f"🦙 hydration marker write skipped: {exc}")


def _warm_volume_paths(
    paths: Sequence[Path | str], *, chunk_bytes: int | None = None, record_marker: Path | None = None,
) -> None:
    """Read weight files sequentially so the first GPU mmap is not a cold volume fault."""
    chunk = VOLUME_WARM_CHUNK_BYTES if chunk_bytes is None else chunk_bytes
    if chunk <= 0:
        raise RuntimeError("LLAMACPP_VOLUME_WARM_CHUNK_BYTES must be a positive integer.")
    files: list[Path] = []
    seen: set[str] = set()
    total = 0
    for raw in paths:
        path = Path(raw)
        try:
            resolved = str(path.resolve())
        except OSError:
            resolved = str(path)
        if resolved in seen:
            continue
        seen.add(resolved)
        if not path.is_file():
            print(f"🦙 skip volume warm; missing {path}")
            continue
        files.append(path)
        try:
            total += path.stat().st_size
        except OSError:
            continue
    if not files:
        return

    print(f"🦙 warming {len(files)} volume file(s) ({total / (1024 ** 3):.2f}GiB) " "before llama-server starts")
    started = time.time()
    done = 0
    last_log = started
    log_interval = max(1, VOLUME_WARM_LOG_INTERVAL_SECONDS)
    for path in files:
        with path.open("rb") as handle:
            while True:
                data = handle.read(chunk)
                if not data:
                    break
                done += len(data)
                now = time.time()
                if now - last_log >= log_interval:
                    elapsed = max(now - started, 1e-6)
                    rate = (done / (1024 ** 2)) / elapsed
                    print(
                        "🦙 volume warm in progress... "
                        f"elapsed={int(elapsed)}s size={done / (1024 ** 3):.2f}GiB/"
                        f"{total / (1024 ** 3):.2f}GiB avg_rate={rate:.2f}MiB/s"
                    )
                    last_log = now
    elapsed = max(time.time() - started, 1e-6)
    rate = (done / (1024 ** 2)) / elapsed
    print(f"🦙 volume warm complete: {done / (1024 ** 3):.2f}GiB in {elapsed:.1f}s " f"({rate:.2f}MiB/s)")
    if record_marker is not None:
        _write_hydration_marker(record_marker, files)


def _should_hydrate_volume(marker_path: Path | None, warm_paths: list[Path | str]) -> bool:
    """Decide whether the expensive pre-bind sequential read can be skipped."""
    if LLAMACPP_HYDRATION_MODE == "":
        return False
    if LLAMACPP_HYDRATION_MODE == "always" or marker_path is None:
        return WARM_VOLUME
    if not WARM_VOLUME:
        return False
    if _hydration_marker_matches(marker_path, warm_paths):
        print("🦙 volume already hydrated for this snapshot; skipping warm read")
        return False
    return True


def _download_lease_key(repo_id: str, revision: str | None) -> str:
    revision_text = (revision or "").strip() or "main"
    return f"hf-download::{_hub_repo_slug(repo_id)}::{revision_text}"


def _download_lease_payload(
    owner_id: str, repo_id: str, revision: str | None, allow_patterns: list[str], timestamp: float,
) -> dict[str, Any]:
    return {
        "owner_id": owner_id, "repo_id": repo_id, "revision": revision, "allow_patterns": list(allow_patterns),
        "acquired_at": timestamp, "heartbeat_at": timestamp,
    }


def _refresh_download_lease(
    lease_key: str, owner_id: str, repo_id: str, revision: str | None, allow_patterns: list[str],
) -> None:
    current = download_leases.get(lease_key, None)
    if not isinstance(current, dict) or current.get("owner_id") != owner_id:
        raise RuntimeError(f"Lost download lease for {repo_id!r}; another worker took over.")
    acquired_at = float(current.get("acquired_at", time.time()))
    download_leases.put(
        lease_key,
        _download_lease_payload(
            owner_id=owner_id,
            repo_id=repo_id,
            revision=revision,
            allow_patterns=allow_patterns,
            timestamp=acquired_at,
        )
        | {"heartbeat_at": time.time()},
    )


def _release_download_lease(lease_key: str, owner_id: str) -> None:
    current = download_leases.get(lease_key, None)
    if isinstance(current, dict) and current.get("owner_id") == owner_id:
        download_leases.pop(lease_key, None)


@contextmanager
def _acquire_download_lease(
    repo_id: str, revision: str | None, allow_patterns: list[str],
) -> Generator[Callable[[], None], None, None]:
    lease_key = _download_lease_key(repo_id, revision)
    owner_id = f"{FUNCTION_SLUG}:{os.getpid()}:{uuid4().hex[:8]}"
    wait_started = time.time()

    while True:
        now = time.time()
        payload = _download_lease_payload(owner_id, repo_id, revision, allow_patterns, now)
        if download_leases.put(lease_key, payload, skip_if_exists=True):
            print(f"🦙 acquired download lease for {repo_id} (revision: {revision or 'main'})")

            def _heartbeat() -> None:
                _refresh_download_lease(lease_key, owner_id, repo_id, revision, allow_patterns)

            try:
                yield _heartbeat
            finally:
                _release_download_lease(lease_key, owner_id)
            return

        current = download_leases.get(lease_key, None)
        if not isinstance(current, dict):
            time.sleep(HF_DOWNLOAD_LOCK_WAIT_SECONDS)
            continue

        heartbeat_at_raw = current.get("heartbeat_at", current.get("acquired_at", 0.0))
        try:
            heartbeat_at = float(heartbeat_at_raw)
        except (TypeError, ValueError):
            heartbeat_at = 0.0
        age_seconds = max(0, int(now - heartbeat_at))

        if heartbeat_at <= 0 or now - heartbeat_at > HF_DOWNLOAD_LOCK_STALE_SECONDS:
            print(
                f"🦙 removing stale download lease for {repo_id} "
                f"(owner={current.get('owner_id')!r}, age={age_seconds}s)"
            )
            latest = download_leases.get(lease_key, None)
            if latest == current:
                download_leases.pop(lease_key, None)
            time.sleep(1)
            continue

        waited_seconds = max(0, int(now - wait_started))
        owner_text = current.get("owner_id", "unknown")
        if waited_seconds >= HF_DOWNLOAD_LOCK_WAIT_TIMEOUT_SECONDS:
            raise RuntimeError(
                f"Another download for {repo_id!r} is already in progress on Modal "
                f"(owner={owner_text!r}, waited={waited_seconds}s). "
                "Wait for it to finish or stop the other run before retrying."
            )

        print(
            f"🦙 another download is active for {repo_id}; waiting for lease release "
            f"(owner={owner_text!r}, waited={waited_seconds}s)"
        )
        time.sleep(HF_DOWNLOAD_LOCK_WAIT_SECONDS)
        model_cache.reload()


# --- Use the official image, or the bundled model-specific source build.
def _serving_image() -> modal.Image:
    recipe = os.environ.get("LLAMA_CPP_BUILD_RECIPE", "").strip()
    if recipe:
        if recipe != "llamacpp_glm5next.dockerfile":
            raise ValueError(f"Unknown llama.cpp build recipe: {recipe}")
        cuda_arch = os.environ.get("LLAMA_CPP_CUDA_ARCHITECTURES", "").strip()
        if cuda_arch and cuda_arch not in {"75", "80", "86", "89", "90", "100", "120"}:
            raise ValueError(f"Unknown CUDA architecture: {cuda_arch}")
        build_jobs = os.environ.get("LLAMA_CPP_BUILD_JOBS", "").strip() or "4"
        runtime_image = modal.Image.from_dockerfile(
            Path(__file__).resolve().parents[1] / "data" / recipe,
            add_python="3.12", force_build=LLAMA_CPP_IMAGE_FORCE_BUILD,
            build_args={
                **({"CUDA_ARCHITECTURES": cuda_arch} if cuda_arch else {}),
                "BUILD_JOBS": build_jobs,
            },
        )
    else:
        runtime_image = modal.Image.from_registry(
            LLAMA_CPP_IMAGE_REF, add_python="3.12", force_build=LLAMA_CPP_IMAGE_FORCE_BUILD,
        )
    return runtime_image.entrypoint([])


_RUNTIME_SOURCES = (
    "llm_launchpad.backends.modal_env",
    "llm_launchpad.core.coerce",
    "llm_launchpad.core.hf_download",
    "llm_launchpad.core.naming",
    "llm_launchpad.core.runtime_resolver",
    "llm_launchpad.core.serving_runtime",
    "llm_launchpad.gguf_files",
    "llm_launchpad.protocol",
)
image = _serving_image().add_local_python_source(*_RUNTIME_SOURCES)


# --- Separate lightweight image for downloading models
download_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface-hub==0.36.0", "hf-xet>=1.0.0")
    .env(_download_image_env())
    .add_local_python_source(*_RUNTIME_SOURCES)
)


@app.function(
    image=download_image, volumes={cache_dir: model_cache}, timeout=PREDOWNLOAD_TIMEOUT_MINUTES * MINUTES, cpu=DOWNLOAD_CPU,
)
def download_model(
    repo_id: str = REPO_ID, allow_patterns: list[str] | None = None, revision: str | None = None,
    exclude_files: list[str] | None = None, expected_sizes: dict[str, int] | None = None,
) -> list[str]:
    """Download model files from Hugging Face into a persistent Modal Volume.

    Returns a list of relative paths of GGUF files matching the quantization.
    """
    return _download_model_files(
        repo_id, allow_patterns, revision, exclude_files=exclude_files, expected_sizes=expected_sizes,
    )


def _download_model_files(
    repo_id: str, allow_patterns: list[str] | None, revision: str | None, *,
    exclude_files: Sequence[str] | None = None, expected_sizes: dict[str, int] | None = None,
) -> list[str]:
    if allow_patterns is None:
        allow_patterns = _gguf_allow_patterns(QUANT)

    def validate_cache() -> tuple[list[str], list[str]]:
        if expected_sizes is not None:
            return _cached_artifact_matches(repo_id, revision, expected_sizes)
        return _validate_cached_gguf_matches(repo_id, revision, allow_patterns, exclude_files=exclude_files)

    matches, validation_errors = validate_cache()
    if matches:
        print(f"🦙 cache hit: using existing GGUF entries for {repo_id}")
        print(f"🦙 found GGUF entries: {matches}")
        return matches
    force_download = False
    if validation_errors:
        force_download = True
        print(f"🦙 cached GGUF validation failed for {repo_id}: {'; '.join(validation_errors)}")
        print(f"🦙 forcing fresh GGUF download for {repo_id}")

    with _acquire_download_lease(repo_id, revision, allow_patterns) as heartbeat_download_lease:
        model_cache.reload()
        matches, validation_errors = validate_cache()
        if matches:
            print(f"🦙 cache filled while waiting for download lease; using cached GGUF for {repo_id}")
            print(f"🦙 found GGUF entries: {matches}")
            return matches
        if validation_errors:
            force_download = True
            print(f"🦙 cached GGUF validation still failing for {repo_id}: {'; '.join(validation_errors)}")
            print(f"🦙 retrying download with force_download=True for {repo_id}")

        print(f"🦙 downloading {repo_id} (patterns: {allow_patterns}, revision: {revision}) " f"into {HF_HUB_DIR}")

        _snapshot_download_with_keepalive(
            repo_id=repo_id, revision=revision, cache_dir=str(HF_HUB_DIR), allow_patterns=allow_patterns,
            force_download=force_download, heartbeat=heartbeat_download_lease,
            exclude_files=exclude_files, expected_sizes=expected_sizes,
        )

        matches, validation_errors = validate_cache()
        if validation_errors or (expected_sizes is not None and not matches):
            raise RuntimeError(
                f"Downloaded GGUF cache validation failed for {repo_id!r}: "
                f"{'; '.join(validation_errors) or 'pinned shards are missing'}"
            )

        # Expose the validated snapshot to other functions.
        model_cache.commit()
        print(f"🦙 found GGUF entries: {matches}")
        return matches


def _download_attempt_env(
    config_var: str, payload: dict[str, Any], *, disable_xet: bool = False,
) -> dict[str, str]:
    env = {
        **os.environ,
        config_var: json.dumps(payload),
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    }
    if disable_xet:
        env["HF_HUB_DISABLE_XET"] = "1"
    if _env_value_is_true(env.get("HF_HUB_DISABLE_XET")):
        env.pop("HF_XET_HIGH_PERFORMANCE", None)
    else:
        env.pop("HF_HUB_DISABLE_XET", None)
        override = _read_optional_bool_env("HF_XET_HIGH_PERFORMANCE")
        if override is False:
            env.pop("HF_XET_HIGH_PERFORMANCE", None)
        elif override is True or HF_XET_HIGH_PERFORMANCE_DEFAULT:
            env["HF_XET_HIGH_PERFORMANCE"] = "1"
    return env


def _run_download_with_keepalive(
    worker_code: str, env: dict[str, str], report: Callable[[int, str], None], *, capture_stdout: bool = False,
) -> tuple[int, str, str]:
    """Poll a fresh Hub process and retain its output without filling a pipe."""
    def output_file():
        return tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")

    with (output_file() if capture_stdout else nullcontext()) as stdout_file, output_file() as stderr_file:
        process = subprocess.Popen(
            [sys.executable, "-c", worker_code], env=env, stdout=stdout_file, stderr=stderr_file, text=True,
        )
        started = time.time()
        transport = _describe_transport_env(env)
        try:
            while process.poll() is None:
                report(int(time.time() - started), transport)
                time.sleep(20)
            try:
                stdout, stderr = process.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                stdout, stderr = process.communicate()
            if stdout_file is not None:
                stdout_file.seek(0)
                stdout = stdout_file.read() or stdout
            stderr_file.seek(0)
            return process.returncode, (stdout or "").strip(), stderr_file.read() or stderr or ""
        finally:
            if process.poll() is None:
                process.kill()
                try:
                    process.wait(timeout=5)
                except Exception:
                    pass


def _snapshot_download_with_keepalive(
    repo_id: str, revision: str | None, cache_dir: str, allow_patterns: list[str],
    max_workers: int = SNAPSHOT_MAX_WORKERS, force_download: bool = False,
    heartbeat: Callable[[], None] | None = None, exclude_files: Sequence[str] | None = None,
    expected_sizes: dict[str, int] | None = None,
) -> None:
    """Run snapshot_download in a subprocess and print periodic keepalives.

    The first attempt uses Xet high-performance transfers by default; failures
    that are not auth/missing-repo/disk errors retry once over plain HTTP.
    """
    if expected_sizes is None:
        try:
            expected_sizes = _fetch_expected_gguf_sizes(repo_id, revision, allow_patterns, exclude_files=exclude_files)
        except Exception:
            expected_sizes = {}
    total_expected_bytes = sum(expected_sizes.values())
    ignore_patterns = list(auxiliary_gguf_ignore_patterns())
    for raw in exclude_files or ():
        excluded_entry = str(raw or "").strip()
        if not excluded_entry:
            continue
        if excluded_entry not in ignore_patterns:
            ignore_patterns.append(excluded_entry)
        basename = Path(excluded_entry).name
        if basename and basename not in ignore_patterns:
            ignore_patterns.append(f"*{basename}")
    payload = {
        "repo_id": repo_id, "revision": revision, "cache_dir": cache_dir, "allow_patterns": allow_patterns,
        "ignore_patterns": ignore_patterns, "max_workers": max_workers, "force_download": force_download,
    }
    worker_code = download_worker_code("snapshot_download", "LLM_LAUNCHPAD_SNAPSHOT_CFG", print_path=False)

    def _run_attempt(env: dict[str, str]) -> tuple[int, str]:
        try:
            baseline_bytes, _ = _estimate_completed_expected_gguf_size_fallback(
                repo_id=repo_id, revision=revision, expected_sizes=expected_sizes, allow_patterns=allow_patterns,
            )
        except OSError:
            baseline_bytes = 0
        last_bytes = -1
        stalled_intervals = 0

        def report(elapsed: int, transport: str) -> None:
            nonlocal last_bytes, stalled_intervals
            try:
                if expected_sizes:
                    complete_bytes, complete_files = _estimate_completed_expected_gguf_size(
                        repo_id=repo_id, revision=revision, expected_sizes=expected_sizes)
                else:
                    complete_bytes, complete_files = _estimate_matched_snapshot_size(
                        repo_id=repo_id, revision=revision, allow_patterns=allow_patterns)
                inflight_bytes, inflight_files = _estimate_incomplete_blob_size(repo_id=repo_id)
            except OSError:
                complete_bytes, complete_files = 0, 0
                inflight_bytes, inflight_files = 0, 0
            observed_bytes = complete_bytes + inflight_bytes
            progress_text = ""
            if total_expected_bytes > 0:
                observed_bytes = min(observed_bytes, total_expected_bytes)
                total_gib = total_expected_bytes / (1024**3)
                pct = max(0, min(100, int(observed_bytes * 100 / total_expected_bytes)))
                progress_text = f"/{total_gib:.2f}GiB pct={pct}%"
            size_gib = observed_bytes / (1024**3)
            transferred_bytes = max(0, observed_bytes - baseline_bytes)
            rate_mib_s = (transferred_bytes / (1024**2)) / elapsed if elapsed > 0 else 0.0
            stalled_intervals = stalled_intervals + 1 if observed_bytes <= last_bytes else 0
            last_bytes = observed_bytes
            stall_note = " (no growth detected)" if stalled_intervals >= 3 else ""
            print(
                f"🦙 download in progress... transport={transport} elapsed={elapsed}s "
                f"files={complete_files + inflight_files} size={size_gib:.2f}GiB{progress_text} "
                f"complete={complete_files} inflight={inflight_files} "
                f"avg_rate={rate_mib_s:.2f}MiB/s{stall_note}"
            )
            if heartbeat is not None:
                heartbeat()

        returncode, _, stderr = _run_download_with_keepalive(worker_code, env, report)
        return returncode, stderr

    env = _download_attempt_env("LLM_LAUNCHPAD_SNAPSHOT_CFG", payload)
    returncode, stderr_text = _run_attempt(env)
    xet_was_enabled = not _env_value_is_true(env.get("HF_HUB_DISABLE_XET"))
    if returncode == 0:
        return
    failure_kind = _classify_download_failure(stderr_text)
    if failure_kind is not None:
        raise RuntimeError(
            f"snapshot_download failed with exit code {returncode} ({failure_kind}); "
            "not retrying across transports because the error is not transport-specific. "
            f"Last error: {stderr_text.strip().splitlines()[-1] if stderr_text.strip() else 'unknown'}"
        )
    if xet_was_enabled:
        print(
            f"🦙 snapshot_download failed with exit code {returncode} "
            f"(transport={_describe_transport_env(env)}); "
            "retrying once with HF_HUB_DISABLE_XET=1"
        )
        fallback_returncode, fallback_stderr = _run_attempt(
            _download_attempt_env("LLM_LAUNCHPAD_SNAPSHOT_CFG", payload, disable_xet=True)
        )
        if fallback_returncode == 0:
            return
        raise RuntimeError(
            "snapshot_download failed with exit code "
            f"{fallback_returncode} after retrying with HF_HUB_DISABLE_XET=1. "
            f"Last error: {fallback_stderr.strip().splitlines()[-1] if fallback_stderr.strip() else 'unknown'}"
        )

    raise RuntimeError(
        f"snapshot_download failed with exit code {returncode}. "
        f"Last error: {stderr_text.strip().splitlines()[-1] if stderr_text.strip() else 'unknown'}"
    )


def _estimate_completed_expected_gguf_size_fallback(
    *, repo_id: str, revision: str | None, expected_sizes: dict[str, int], allow_patterns: list[str],
) -> tuple[int, int]:
    if expected_sizes:
        return _estimate_completed_expected_gguf_size(repo_id=repo_id, revision=revision, expected_sizes=expected_sizes)
    return _estimate_matched_snapshot_size(repo_id=repo_id, revision=revision, allow_patterns=allow_patterns)


def _estimate_matched_snapshot_size(
    repo_id: str, revision: str | None, allow_patterns: list[str],
) -> tuple[int, int]:
    """Estimate size of files matching allow_patterns in the resolved snapshot."""
    snapshot_dir = _resolve_hub_snapshot_dir(repo_id, revision)
    if snapshot_dir is None:
        return 0, 0

    total_bytes = 0
    file_count = 0
    for path in snapshot_dir.glob("**/*"):
        if not path.is_file():
            continue
        rel_path = path.relative_to(snapshot_dir).as_posix()
        if not _matches_gguf_patterns(rel_path, path.name, allow_patterns):
            continue
        file_count += 1
        try:
            total_bytes += path.stat().st_size
        except OSError:
            continue
    return total_bytes, file_count


def _estimate_incomplete_blob_size(repo_id: str) -> tuple[int, int]:
    """Estimate active download size from .incomplete blob files.

    Uses allocated blocks rather than logical size: Xet preallocates sparse
    files whose logical length is not progress.
    """
    blobs_dir = _hub_model_dir(repo_id) / "blobs"
    if not blobs_dir.exists() or not blobs_dir.is_dir():
        return 0, 0

    total_bytes = 0
    file_count = 0
    for path in blobs_dir.glob("*.incomplete"):
        if not path.is_file():
            continue
        file_count += 1
        total_bytes += _allocated_file_size(path)
    return total_bytes, file_count


def _download_exact_gguf(
    *, repo_id: str, revision: str | None, filename: str, label: str, force_download: bool = False,
    heartbeat: Callable[[], None] | None = None, expected_bytes: int | None = None,
) -> str:
    """Download one file in a fresh process so transport env applies.

    ``huggingface_hub`` reads transport flags at import time, so the parent
    process env is not enough: each attempt runs isolated with Xet enabled
    first and plain HTTP as the bounded fallback.
    """
    payload = {
        "repo_id": repo_id, "revision": revision, "filename": filename,
        "cache_dir": str(HF_HUB_DIR), "force_download": force_download,
    }
    worker_code = download_worker_code("hf_hub_download", "LLM_LAUNCHPAD_EXACT_GGUF_CFG")

    def _run(env: dict[str, str]) -> tuple[int, str, str]:
        if heartbeat is None:
            completed = subprocess.run([sys.executable, "-c", worker_code], env=env, capture_output=True, text=True)
            return completed.returncode, (completed.stdout or "").strip(), completed.stderr or ""
        keepalive = heartbeat

        def report(elapsed: int, transport: str) -> None:
            try:
                inflight_bytes, _ = _estimate_incomplete_blob_size(repo_id=repo_id)
            except OSError:
                inflight_bytes = 0
            progress_text = ""
            if expected_bytes and expected_bytes > 0:
                pct = max(0, min(100, int(inflight_bytes * 100 / expected_bytes)))
                progress_text = f" size={inflight_bytes / (1024**3):.2f}GiB/{expected_bytes / (1024**3):.2f}GiB pct={pct}%"
            print(f"🦙 {label} download in progress... transport={transport} elapsed={elapsed}s{progress_text}")
            keepalive()

        return _run_download_with_keepalive(worker_code, env, report, capture_stdout=True)

    env = _download_attempt_env("LLM_LAUNCHPAD_EXACT_GGUF_CFG", payload)
    print(f"🦙 downloading {label} with transport={_describe_transport_env(env)}")
    return download_path_with_fallback(_run, env, label=f"{label} download", marker="🦙")


def _cache_exact_gguf(
    artifact: dict[str, Any], label: str, *, with_keepalive: bool = False,
) -> str:
    repo, revision, filename = artifact["repo_id"], artifact["revision"], artifact["filename"]
    expected = artifact.get("size_bytes")
    expected_bytes = expected if isinstance(expected, int) else None
    with _acquire_download_lease(repo, revision, [filename]) as heartbeat_download_lease:
        hb = heartbeat_download_lease if with_keepalive else None

        def fetch(force_download: bool = False) -> str:
            return _download_exact_gguf(
                repo_id=repo, revision=revision, filename=filename, label=label,
                force_download=force_download, heartbeat=hb, expected_bytes=expected_bytes,
            )

        path = Path(fetch())
        if expected and path.stat().st_size != expected:
            path = Path(fetch(force_download=True))
        if path.stat().st_size == 0 or (expected and path.stat().st_size != expected):
            raise RuntimeError(f"{label} download has an unexpected size.")
        with path.open("rb") as handle:
            if handle.read(4) != b"GGUF":
                raise RuntimeError(f"Downloaded {label} is not a GGUF file.")
        model_cache.commit()
        return str(path)


@app.function(
    image=download_image, volumes={cache_dir: model_cache}, timeout=PREDOWNLOAD_TIMEOUT_MINUTES * MINUTES, cpu=DOWNLOAD_CPU,
)
def download_projector(artifact: dict[str, Any]) -> str:
    """Cache an exact projector revision independently of the model quant."""
    return _cache_exact_gguf(artifact, "Projector")


@app.function(
    image=download_image, volumes={cache_dir: model_cache}, timeout=PREDOWNLOAD_TIMEOUT_MINUTES * MINUTES, cpu=DOWNLOAD_CPU,
)
def download_dspark(artifact: dict[str, Any]) -> str:
    """Cache a pinned DSpark draft independently of the main-model weights."""
    filename = artifact["filename"]
    if not is_dspark_gguf(filename) or Path(filename).is_absolute() or ".." in Path(filename).parts:
        raise ValueError("DSpark draft must identify a GGUF in the selected revision.")
    return _cache_exact_gguf(artifact, "DSpark draft")


@app.function(
    image=download_image, volumes={cache_dir: model_cache}, timeout=PREDOWNLOAD_TIMEOUT_MINUTES * MINUTES, cpu=DOWNLOAD_CPU,
)
def download_spec_draft(artifact: dict[str, Any]) -> str:
    """Cache a pinned speculative draft GGUF (MTP, DSpark, or DFlash)."""
    filename = artifact["filename"]
    if not is_speculative_draft_gguf(filename) or Path(filename).is_absolute() or ".." in Path(filename).parts:
        raise ValueError("Speculative draft must identify a draft GGUF in the selected revision.")
    return _cache_exact_gguf(artifact, "Speculative draft")


@app.function(
    image=download_image, volumes={cache_dir: model_cache}, timeout=PREDOWNLOAD_TIMEOUT_MINUTES * MINUTES, cpu=DOWNLOAD_CPU,
)
def download_engram(artifact: dict[str, Any]) -> str:
    """Cache a pinned external Engram (--ple) GGUF table in the shared volume."""
    filename = artifact["filename"]
    if not is_engram_table_file(filename) or Path(filename).is_absolute() or ".." in Path(filename).parts:
        raise ValueError("Engram table must identify an external Engram GGUF in the selected revision.")
    return _cache_exact_gguf(artifact, "Engram table", with_keepalive=True)


@app.function(
    image=download_image, volumes={cache_dir: model_cache}, timeout=PREDOWNLOAD_TIMEOUT_MINUTES * MINUTES, cpu=DOWNLOAD_CPU,
)
def predownload_model(repo_id: str, quant: str | None = None, revision: str | None = None) -> list[str]:
    """Pre-download model files for storage management workflows."""
    allow_patterns = _gguf_allow_patterns(quant)
    return _download_model_files(repo_id, allow_patterns, revision)


class _DownloadedModelEntry(TypedDict):
    backend: str
    model_id: str
    revision: str | None
    quant: str | None
    size_bytes: int
    file_count: int
    source_volume: str
    paths: list[str]


@app.function(image=download_image, volumes={cache_dir: model_cache})
def list_downloaded_models() -> list[_DownloadedModelEntry]:
    """List cached llama.cpp GGUF entries from Hugging Face Hub cache layout."""
    grouped: dict[tuple[str, str | None, str | None], _DownloadedModelEntry] = {}
    if HF_HUB_DIR.exists():
        for model_dir in sorted(HF_HUB_DIR.glob("models--*")):
            if not model_dir.is_dir():
                continue
            encoded = model_dir.name[len("models--") :]
            model_id = encoded.replace("--", "/", 1)
            snapshots_root = model_dir / "snapshots"
            if not snapshots_root.exists() or not snapshots_root.is_dir():
                continue
            for snapshot_dir in snapshots_root.iterdir():
                if not snapshot_dir.is_dir():
                    continue
                revision = snapshot_dir.name
                for gguf in snapshot_dir.glob("**/*"):
                    if not gguf.name.casefold().endswith(".gguf"):
                        continue
                    try:
                        if not gguf.is_file():
                            continue
                        size_bytes = int(gguf.stat().st_size)
                    except OSError:
                        continue
                    rel = str(gguf.relative_to(cache_dir))
                    quant = _extract_quant(gguf.name)
                    key = (model_id, revision, quant)
                    entry = grouped.get(key)
                    if entry is None:
                        entry = _DownloadedModelEntry(
                            backend="llamacpp",
                            model_id=model_id,
                            revision=revision,
                            quant=quant,
                            size_bytes=0,
                            file_count=0,
                            source_volume=HF_CACHE_VOLUME_NAME,
                            paths=[],
                        )
                        grouped[key] = entry
                    entry["size_bytes"] += size_bytes
                    entry["file_count"] += 1
                    entry["paths"].append(rel)

    return list(grouped.values())


@app.local_entrypoint()
def list_downloaded_models_json() -> None:
    """Print cached llama.cpp models as JSON for local tooling."""
    rows = list_downloaded_models.remote()
    print("LLM_LAUNCHPAD_STORAGE_JSON_BEGIN")
    print(json.dumps(rows, separators=(",", ":")))
    print("LLM_LAUNCHPAD_STORAGE_JSON_END")


DEFAULT_SERVER_ARGS = ["--ctx-size", "32768", "--threads", "16"]


def _resolve_llama_server_binary() -> str:
    """Resolve llama-server binary path for official docker image with PATH fallback."""
    configured = os.environ.get("LLAMA_CPP_SERVER_BIN", LLAMA_CPP_SERVER_BIN).strip() or LLAMA_CPP_SERVER_BIN
    candidates: list[str] = []
    for candidate in (configured, "llama-server"):
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    for candidate in candidates:
        if os.path.isabs(candidate):
            if Path(candidate).exists():
                return candidate
            continue
        resolved = shutil.which(candidate)
        if resolved:
            return resolved

    raise RuntimeError(
        "Could not find llama-server binary. "
        f"Tried {candidates}. Set LLAMA_CPP_SERVER_BIN to the correct path in the image."
    )


def _resolve_fit_binary() -> str | None:
    """Return llama.cpp's runtime memory planner when shipped by the image."""

    for candidate in ("/app/llama-fit-params", "llama-fit-params"):
        if os.path.isabs(candidate) and Path(candidate).exists():
            return candidate
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


# Trace, not debug: enough for the memory planner's own arithmetic without
# turning on every backend's device chatter.
FIT_LOG_VERBOSITY = 4

# Lines the planner logs while deciding, ordered as it prints them.
_FIT_EVIDENCE_MARKERS = (
    "projected to use",
    "need to reduce device memory by",
    "MiB less in total",
    "free vs. target of",
)


def fit_evidence_lines(output: str) -> list[str]:
    """Return llama.cpp's own memory arithmetic from a fit run's output."""

    return [
        line.strip()
        for line in output.splitlines()
        if any(marker in line for marker in _FIT_EVIDENCE_MARKERS)
    ]


def _fit_rejection_message(output: str, *, returncode: int) -> str:
    """Explain a rejected plan in terms of the memory it was short of.

    llama.cpp reports the guard it stopped at, which for a GPU-only plan is
    always the explicit ``--n-gpu-layers``: the planner only reaches that guard
    after finding it cannot meet the free-memory margin and cannot shrink a
    context the caller pinned. Quoting that message alone reads like a bad
    argument rather than a placement that is too small, so lead with the cause
    and carry the planner's numbers.
    """

    message = (
        "llama.cpp rejected the full-context GPU-only serving plan: the model, "
        "its full-context cache and the compute graph do not fit this "
        f"placement's GPUs with the requested margin (fit exit {returncode})."
    )
    evidence = fit_evidence_lines(output)
    if evidence:
        return message + " llama.cpp measured: " + "; ".join(evidence)
    return message


def _dspark_fit_args(server_args: list[str], size_bytes: int) -> list[str]:
    """Reserve the draft weights even when llama.cpp cannot measure its context."""
    draft_mib = (size_bytes + 1024**2 - 1) // (1024**2)
    args = list(server_args)
    for index in range(len(args) - 1, -1, -1):
        flag, separator, value = args[index].partition("=")
        if flag in {"-fitt", "--fit-target"}:
            if separator:
                target = value
            elif index + 1 < len(args):
                target = args[index + 1]
            else:
                raise ValueError(f"{flag} requires a comma-separated MiB value.")
            tokens = [token.strip() for token in target.split(",")]
            if not target.strip() or any(not token for token in tokens):
                raise ValueError(f"Invalid {flag} value: {target!r}")
            try:
                margins = ",".join(str(int(margin) + draft_mib) for margin in tokens)
            except ValueError as exc:
                raise ValueError(f"Invalid {flag} value: {target!r}") from exc
            args[index:index + (1 if separator else 2)] = ["--fit-target", margins]
            return args
    # llama.cpp's default margin is 1024 MiB on every device. The draft's
    # largest per-device weight allocation is bounded by its total size.
    return [*args, "--fit-target", str(1024 + draft_mib)]


def _llama_server_runtime_env(server_bin: str) -> tuple[dict[str, str], str | None]:
    """Prepare env/cwd so official docker image shared libs resolve under Modal."""
    env = dict(os.environ)

    ld_entries: list[str] = []
    if os.path.isabs(server_bin):
        bin_dir = str(Path(server_bin).parent)
        if bin_dir:
            ld_entries.append(bin_dir)
    if "/app" not in ld_entries:
        ld_entries.append("/app")

    existing_ld = env.get("LD_LIBRARY_PATH", "").strip()
    if existing_ld:
        ld_entries.append(existing_ld)
    env["LD_LIBRARY_PATH"] = ":".join(entry for entry in ld_entries if entry)

    cwd: str | None = "/app" if Path("/app").is_dir() else None
    return env, cwd


def _resolve_model_entrypoint(
    repo_id: str | None, revision: str | None, quant: str | None, exclude_files: Sequence[str] | None = None,
) -> Path:
    """Pick a GGUF file from HF hub cache."""
    if repo_id:
        snapshot_dir = _resolve_hub_snapshot_dir(repo_id, revision)
        if snapshot_dir is None:
            raise RuntimeError(f"No cached snapshot found for repo {repo_id!r} in HF cache {HF_HUB_DIR}")
        scoped_candidates = _snapshot_gguf_candidates(snapshot_dir, quant)
        complete_candidates, incomplete_groups = _partition_complete_gguf_candidates(
            scoped_candidates,
            exclude_files=exclude_files,
        )
        if complete_candidates:
            return _pick_preferred_gguf_entrypoint(complete_candidates)
        if incomplete_groups:
            raise RuntimeError(
                f"Incomplete GGUF shard set for repo {repo_id!r} in cached snapshot {snapshot_dir}: "
                f"{_describe_incomplete_split_groups(incomplete_groups)}"
            )
        if quant:
            raise RuntimeError(
                f"No GGUF files matching '*{quant}*.gguf' found for repo {repo_id!r} "
                f"in cached snapshot {snapshot_dir}"
            )
        raise RuntimeError(f"No GGUF files found for repo {repo_id!r} in cached snapshot {snapshot_dir}")

    candidates: list[Path] = []
    for snapshot_dir in HF_HUB_DIR.glob("models--*/snapshots/*"):
        if snapshot_dir.is_dir():
            candidates.extend(_snapshot_gguf_candidates(snapshot_dir, quant))
    if not candidates:
        if quant:
            raise RuntimeError(f"No GGUF files matching '*{quant}*.gguf' in HF cache {HF_HUB_DIR}")
        raise RuntimeError(f"No GGUF files found in HF cache {HF_HUB_DIR}")
    return _pick_preferred_gguf_entrypoint(candidates)


try:
    SCALEDOWN_WINDOW = int(os.environ.get("SCALEDOWN_WINDOW", str(30 * MINUTES)))
except Exception:
    SCALEDOWN_WINDOW = 30 * MINUTES


@app.function(
    name=_function_name("serve"),
    image=image,
    volumes={cache_dir: model_cache},
    gpu=GPU_CONFIG,
    cpu=SERVE_CPU,
    timeout=SERVE_TIMEOUT_MINUTES * MINUTES,
    scaledown_window=SCALEDOWN_WINDOW,  # keep container warm after requests (overridable via env)
    max_containers=1,  # cap number of containers (replicas) to 1
)
@modal.concurrent(max_inputs=32)
@modal.web_server(SERVE_PORT, startup_timeout=SERVE_STARTUP_TIMEOUT_MINUTES * MINUTES, label=WEB_LABEL)
def serve():
    """Run llama.cpp's HTTP server for the specified model.

    This exposes an OpenAI-compatible API by default at /v1/chat/completions and /v1/completions.
    """
    import subprocess

    # Resolve configuration from persisted config (with sensible defaults)
    cfg = _load_config()
    model_repo_id = cfg.get("repo_id", REPO_ID)
    quant = cfg.get("quant", QUANT)
    revision = cfg.get("revision", None)
    served_model_name = str(
        cfg.get("served_model_name") or _default_llamacpp_served_model_name(model_repo_id, quant)
    ).strip() or _default_llamacpp_served_model_name(model_repo_id, quant)
    extra_server_args: list[str] | None = cfg.get("server_args")
    serving_fingerprint = str(cfg.get("serving_fingerprint") or "").strip()
    host = str(cfg.get("host", "0.0.0.0"))
    port = int(cfg.get("port", 8080))

    engram = cfg.get("engram")
    replaced_shard = str(engram.get("replaced_shard") or "").strip() if isinstance(engram, dict) else ""
    exclude_files = [replaced_shard] if replaced_shard else None

    # Prefer cached GGUFs already in the shared volume; download only on cache miss.
    if artifact := cfg.get("gguf_artifact"):
        revision = artifact["revision"]
        expected_sizes = {name: size for name, size in artifact["files"] if name != replaced_shard}
        matches, _ = _cached_artifact_matches(model_repo_id, revision, expected_sizes)
        if not matches:
            download_model.remote(model_repo_id, list(expected_sizes), revision, expected_sizes=expected_sizes)
            model_cache.reload()
            matches, _ = _cached_artifact_matches(model_repo_id, revision, expected_sizes)
        if not matches:
            raise RuntimeError(f"Pinned GGUF shards for {model_repo_id}@{revision} are missing or invalid.")
        model_path = Path(cache_dir) / matches[0]
    elif exclude_files:
        model_path = _resolve_or_download_model_entrypoint(model_repo_id, revision, quant, exclude_files=exclude_files)
    else:
        model_path = _resolve_or_download_model_entrypoint(model_repo_id, revision, quant)
    print(f"🦙 using model file: {model_path}")

    # Leave GPU layer placement unset by default so llama.cpp can fit the
    # requested context into available device memory. Only an explicit user
    # override should disable that automatic placement.
    n_gpu_layers_cfg = cfg.get("n_gpu_layers")
    # Prefer the persisted config; fall back to the deploy-time env for a
    # manual `modal deploy` that never ran the local entrypoint.
    api_key = str(cfg.get("api_key") or os.environ.get("LLAMA_ARG_API_KEY", "")).strip() or None
    server_bin = _resolve_llama_server_binary()
    server_env, server_cwd = _llama_server_runtime_env(server_bin)
    server_args, override = _split_api_key(extra_server_args or DEFAULT_SERVER_ARGS)
    server_env.pop("LLAMA_ARG_API_KEY", None)
    if effective_key := override or api_key:
        server_env["LLAMA_API_KEY"] = effective_key
    print(f"🦙 using llama-server binary: {server_bin}")
    if server_cwd:
        print(f"🦙 using llama-server cwd: {server_cwd}")

    engram_path: str | None = None
    if isinstance(engram, dict):
        engram_path = download_engram.remote(engram)
        print(f"🦙 using external Engram table (--ple): {engram_path}")
    draft_path: str | None = None
    draft_spec_type = "draft-dspark"
    draft_n_max: int | None = None
    if draft := cfg.get("dspark"):
        draft_path = download_dspark.remote(draft)
        print(f"🦙 using DSpark draft file: {draft_path}")
        server_args = _dspark_fit_args(server_args, draft["size_bytes"])
    elif spec_draft := cfg.get("spec_draft"):
        draft_path = download_spec_draft.remote(spec_draft)
        draft_spec_type = str(spec_draft.get("spec_type") or "draft-dflash")
        raw_n_max = spec_draft.get("draft_n_max")
        draft_n_max = int(raw_n_max) if isinstance(raw_n_max, int) and raw_n_max > 0 else None
        print(f"🦙 using speculative draft file ({draft_spec_type}): {draft_path}")
        server_args = _dspark_fit_args(server_args, spec_draft["size_bytes"])
    vision = cfg.get("vision") or {}
    projector_path: str | None = None
    if vision.get("enabled"):
        projector = vision.get("projector")
        if not projector:
            raise RuntimeError("Vision enabled without a resolved projector.")
        projector_path = download_projector.remote(projector)
    if projector_path or draft_path or engram_path:
        model_cache.reload()

    if WARM_VOLUME:
        excluded_warm = _normalize_excluded_files(exclude_files)
        warm_paths: list[Path | str] = [
            path
            for path in _gguf_weight_paths(model_path)
            if not _is_excluded_gguf_path(path, excluded_warm)
        ]
        warm_paths += [path for path in (engram_path, projector_path, draft_path) if path]
        marker_path: Path | None = None
        if _hub_snapshot_name(model_path) is not None or model_repo_id:
            marker_path = _hydration_marker_path(model_repo_id, _hub_snapshot_name(model_path))
        hydrate = _should_hydrate_volume(marker_path, warm_paths)
    else:
        warm_paths = []
        marker_path = None
        hydrate = False

    fit_binary: str | None = None
    fit_command: list[str] | None = None
    if serving_fingerprint and not artifact:
        fit_binary = _resolve_fit_binary()
        if fit_binary:
            fit_command = [
                fit_binary,
                "--model",
                str(model_path),
                *(["--ple", engram_path] if engram_path else []),
                # The planner's measurements are logged at trace level. Without
                # this the only thing a rejected plan leaves behind is the
                # abort message, which names whichever guard the planner
                # reached rather than the memory it was short of.
                "--verbosity",
                str(FIT_LOG_VERBOSITY),
                *_fit_relevant_args(server_args),
            ]

    def _print_fit_output(stdout: str, stderr: str, returncode: int) -> None:
        if stdout:
            print(stdout.rstrip())
        if stderr:
            print(stderr.rstrip())
        if returncode != 0:
            raise RuntimeError(_fit_rejection_message(f"{stdout}\n{stderr}", returncode=returncode))

    def _run_fit_command(command: list[str]) -> None:
        result = subprocess.run(
            command, env=server_env, cwd=server_cwd, capture_output=True, text=True, timeout=15 * 60,
        )
        _print_fit_output(result.stdout or "", result.stderr or "", result.returncode)

    if serving_fingerprint:
        # Arm the calibration recorder before any fit output, not just for the
        # pinned-artifact path: without the marker the recorder stays inactive
        # and a refused fit leaves nothing behind for the next placement.
        print(f"{LLAMACPP_FIT_START_MARKER} {serving_fingerprint}", flush=True)

    if hydrate and fit_command is not None:
        # Both steps are read-only on the volume (sequential warm read plus the
        # planner's header/sizing pass), so run them together instead of paying
        # both latencies back to back before the server can bind.
        print("🧭 verifying full-context device fit (in parallel with volume warm):")
        fit_error: list[BaseException | None] = [None]

        active_fit_command = fit_command

        def _run_fit_check() -> None:
            try:
                _run_fit_command(active_fit_command)
            except BaseException as exc:  # keep the warm read from masking it
                fit_error[0] = exc

        fit_thread = threading.Thread(target=_run_fit_check, daemon=True)
        fit_thread.start()
        try:
            _warm_volume_paths(warm_paths, record_marker=marker_path)
        finally:
            fit_thread.join()
        if fit_error[0] is not None:
            raise fit_error[0]
        fit_command = None
    elif hydrate:
        _warm_volume_paths(warm_paths, record_marker=marker_path)

    if serving_fingerprint and fit_command is not None:
        assert fit_binary is not None
        assert fit_command is not None
        print("🧭 verifying full-context device fit:")
        _run_fit_command(fit_command)
    elif serving_fingerprint and not fit_binary and not artifact:
        print(
            "⚠️ llama-fit-params is unavailable; startup success with explicit "
            "all-GPU layers will be used as the residency guard."
        )
    command = [
        server_bin,
        "--model",
        str(model_path),
        "--host",
        host,
        "--port",
        str(port),
        "--metrics",  # Enable metrics endpoint
    ]
    if n_gpu_layers_cfg is not None:
        command += ["--n-gpu-layers", str(int(n_gpu_layers_cfg))]
    if not _server_args_define_alias(server_args):
        command += ["--alias", served_model_name]
    if projector_path:
        command += ["--mmproj", projector_path]
    elif cfg.get("vision") is not None:
        command += ["--no-mmproj"]
    if draft_path:
        command += ["--spec-type", draft_spec_type, "--spec-draft-model", draft_path, "--spec-draft-ngl", "all"]
        if draft_n_max is not None:
            command += ["--spec-draft-n-max", str(draft_n_max)]
    if engram_path:
        command += ["--ple", engram_path]
    command += server_args

    print("🦙 starting llama-server:")
    if serving_fingerprint:
        requested_context = None
        for index, argument in enumerate(command[:-1]):
            if argument in {"-c", "--ctx-size"}:
                try:
                    requested_context = int(command[index + 1])
                except (TypeError, ValueError):
                    requested_context = None
        marker = {
            "schema_version": 1,
            "fingerprint": serving_fingerprint,
            "requested_context_tokens": requested_context,
            "gpu_only_requested": "--n-gpu-layers" in command,
            "gpu_config": GPU_CONFIG,
        }
        print("LLM_LAUNCHPAD_ATTESTATION_JSON_BEGIN")
        print(json.dumps(marker, separators=(",", ":")))
        print("LLM_LAUNCHPAD_ATTESTATION_JSON_END")

    # Start server process; the web_server decorator will keep the container alive
    subprocess.Popen(command, env=server_env, cwd=server_cwd)


@app.function(image=download_image, volumes={cache_dir: model_cache})
def save_config_remote(config: dict[str, Any]) -> None:
    """Persist configuration inside the Modal Volume so web server can read it.

    This avoids attempting to write to /root locally when running the local entrypoint.
    """
    config_path = Path(CONFIG_PATH)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(config, f)
    model_cache.commit()


@app.local_entrypoint()
def main(
    preload: bool = True, preset: str | None = None, repo_id: str | None = None, quant: str | None = None,
    revision: str | None = None, server_args: str | None = None, host: str = "0.0.0.0", port: int = 8080,
    n_gpu_layers: int | None = None, serving_fingerprint: str | None = None, vision_json: str | None = None,
    dspark_json: str | None = None, spec_draft_json: str | None = None, engram_json: str | None = None,
    deploy: bool = False, gguf_artifact_json: str | None = None,
):
    """Configure, optionally preload weights, and optionally deploy the server.

    Usage examples:
      modal run -m llm_launchpad.backends.modal_llamacpp_app::main --preset qwen2.5-coder-7b --preload True --deploy True
      modal run -m llm_launchpad.backends.modal_llamacpp_app::main --repo-id Qwen/Qwen2.5-Coder-7B-Instruct-GGUF --quant Q4_K_M --deploy True
    """
    # Lazy import here so containers importing this module don't need the package
    from llm_launchpad.core.paths import MODAL_LLAMACPP_SCRIPT
    from llm_launchpad.presets import PRESETS
    from llm_launchpad.protocol.models import GgufArtifact

    # Merge preset with explicit arguments
    cfg: dict[str, Any] = {}
    if preset:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}. Available: {', '.join(PRESETS.keys())}")
        cfg.update(PRESETS[preset])

    for key, value in (("repo_id", repo_id), ("quant", quant), ("revision", revision)):
        if value is not None:
            cfg[key] = value

    # Fill missing with defaults
    cfg.setdefault("repo_id", REPO_ID)
    cfg.setdefault("quant", QUANT)
    cfg.setdefault("revision", None)
    cfg["served_model_name"] = _default_llamacpp_served_model_name(cfg.get("repo_id"), cfg.get("quant"))
    cfg["vision"] = json.loads(vision_json) if vision_json else None
    cfg["dspark"] = json.loads(dspark_json) if dspark_json else None
    cfg["spec_draft"] = json.loads(spec_draft_json) if spec_draft_json else None
    cfg["engram"] = json.loads(engram_json) if engram_json else None
    artifact = None
    if gguf_artifact_json:
        payload = json.loads(gguf_artifact_json)
        artifact = GgufArtifact(payload["revision"], tuple((name, size) for name, size in payload["files"]))
        cfg["gguf_artifact"] = {"revision": artifact.revision, "files": artifact.files}
        cfg["revision"] = artifact.revision
    cfg["host"] = host
    cfg["port"] = int(port)
    if cfg["port"] != SERVE_PORT:
        raise ValueError(
            f"Modal llama.cpp web_server is bound to port {SERVE_PORT}; "
            f"set LLAMACPP_SERVE_PORT={cfg['port']} to match."
        )
    cfg["n_gpu_layers"] = n_gpu_layers if n_gpu_layers is not None else None
    cfg["serving_fingerprint"] = (serving_fingerprint or "").strip() or None
    # Carried by env (see env_for_backend), not argv, so it never appears in
    # `modal run`'s process list. Persist it with the rest of the config so
    # the deployed web server can enforce it; `modal deploy` itself runs
    # without this env.
    api_key = os.environ.get("LLAMA_ARG_API_KEY", "").strip()
    if api_key:
        cfg["api_key"] = api_key

    if server_args:
        # Tokenize simple space-separated string to list; respect quotes
        import shlex
        cfg["server_args"] = shlex.split(server_args)

    # Save the config inside the Modal Volume (remote) to avoid local filesystem issues
    save_config_remote.remote(cfg)
    # codeql[py/clear-text-logging-sensitive-data]: _config_for_log drops
    # the api_key entry before serialization; no secret reaches this log.
    print(f"📝 Saved config (remote volume): {json.dumps(_config_for_log(cfg), indent=2)}")

    vision_cfg = cfg.get("vision")
    if preload and isinstance(vision_cfg, dict) and vision_cfg.get("projector"):
        download_projector.remote(vision_cfg["projector"])
    dspark_cfg = cfg.get("dspark")
    if preload and isinstance(dspark_cfg, dict):
        download_dspark.remote(dspark_cfg)
    spec_draft_cfg = cfg.get("spec_draft")
    if preload and isinstance(spec_draft_cfg, dict):
        download_spec_draft.remote(spec_draft_cfg)
    engram_cfg = cfg.get("engram")
    if preload and isinstance(engram_cfg, dict):
        download_engram.remote(engram_cfg)
    if preload and artifact is not None:
        replaced = (cfg["engram"] or {}).get("replaced_shard")
        expected_sizes = {name: size for name, size in artifact.files if name != replaced}
        matches = download_model.remote(
            cfg["repo_id"], list(expected_sizes), artifact.revision, expected_sizes=expected_sizes,
        )
        print(f"✅ Weights cached in Modal Volume ({len(matches)} GGUF file(s)).")
    elif preload:
        allow_patterns = _gguf_allow_patterns(cfg.get("quant"))
        engram_cfg = cfg.get("engram")
        replaced_shard = str(engram_cfg.get("replaced_shard") or "").strip() if isinstance(engram_cfg, dict) else ""
        matches = (
            download_model.remote(cfg["repo_id"], allow_patterns, cfg.get("revision"), [replaced_shard])
            if replaced_shard
            else download_model.remote(cfg["repo_id"], allow_patterns, cfg.get("revision"))
        )
        if not matches:
            _raise_missing_gguf_match(cfg["repo_id"], allow_patterns, cfg.get("revision"))
        print(f"✅ Weights cached in Modal Volume ({len(matches)} GGUF file(s)).")

    module_ref = MODAL_LLAMACPP_SCRIPT
    print("\nNext steps:")
    print(f"1) Deploy the server: modal deploy -m {module_ref}")
    print("2) Once deployed, curl the server (OpenAI-compatible):")
    print("   Use the exact URL from the `Created web function serve => ...` line above.")
    print("   (Modal may truncate long labels and append a hash, so guessed hostnames can be wrong.)")
    # The example stays copy-pasteable without printing the key: this output
    # is captured into job logs. The real key is shown on the connection card.
    auth_header = " -H 'Authorization: Bearer <endpoint-api-key>' " if cfg.get("api_key") else ""
    print(
        "   curl -sS -X POST "
        "-H 'Content-Type: application/json' "
        f"{auth_header}"
        f"-d '{{\"model\": \"{cfg['served_model_name']}\", \"prompt\": \"Hello!\", \"max_tokens\": 64, \"temperature\": 0.7}}' "
        "https://<ACTUAL_MODAL_WEB_URL>/v1/completions"
    )
    print("3) Faster iteration (avoids nested deploy after preload):")
    print(f"   modal run -m {module_ref}::main --preload True")
    print(f"   modal deploy -m {module_ref}")
    print("4) Image cache behavior (llama.cpp backend):")
    print("   Default: reuse cached image layers for faster runs.")
    print("   Force fresh latest image pull/build: set LLAMA_CPP_IMAGE_NO_CACHE=true")
    print(f"   Example: LLAMA_CPP_IMAGE_NO_CACHE=true modal deploy -m {module_ref}")

    if deploy:
        try:
            import subprocess
            print("\nℹ️ `--deploy` runs `modal deploy` after this `modal run`, so a second image build is expected.")
            print("\n🚀 Deploying...")
            subprocess.run(["modal", "deploy", "-m", module_ref], check=True)
            print("✅ Deploy triggered. Check the Modal dashboard for status.")
        except Exception as e:
            print(f"⚠️ Failed to deploy automatically: {e}")
