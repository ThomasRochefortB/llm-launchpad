#!/usr/bin/env python3
"""Generate the llama.cpp architecture manifest for one pinned image build."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, UTC
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import tarfile

import requests

from llm_launchpad.core.runtime_support import (
    extract_llamacpp_architectures,
    extract_llamacpp_dflash_architectures,
    extract_llamacpp_mtp_architectures,
)


DEFAULT_SOURCE_REVISION = "2836c22f36f803f83b7bf6804f52f3d8ace96562"
DEFAULT_IMAGE_DIGEST = "sha256:1626a2b4224eb377afd993594a26a9b33aac5c4bc90fad3c642735eec585af30"
DEFAULT_RUNTIME_BUILD = "b13880"
DEFAULT_IMAGE_REPOSITORY = "ghcr.io/ggml-org/llama.cpp"
DEFAULT_RELEASE_REPO = "ggml-org/llama.cpp"
PRIME_INSTALL_ASSET_TEMPLATE = "llama-{build}-bin-ubuntu-cuda-12.8-x64.tar.gz"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PRIME_BUILD_RE = re.compile(r"^build=\S+$", re.MULTILINE)
_PRIME_SHA256_RE = re.compile(r"^sha256=[0-9a-fA-F]{64}$", re.MULTILINE)
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "llm_launchpad"
    / "data"
    / "llamacpp_runtime_support.json"
)


def build_manifest(
    source: str,
    *,
    model_sources: Sequence[str] = (),
    source_revision: str,
    image_ref: str,
    image_digest: str,
    runtime_build: str,
    generated_at: str | None = None,
) -> dict[str, object]:
    """Build a deterministic support manifest from llama.cpp source."""

    architectures = extract_llamacpp_architectures(source)
    if not architectures:
        raise ValueError("No llama.cpp architectures were found in llama-arch.cpp")
    source_url = (
        "https://raw.githubusercontent.com/ggml-org/llama.cpp/"
        f"{source_revision}/src/llama-arch.cpp"
    )
    return {
        "schema_version": 2,
        "runtime_id": f"llama.cpp-{runtime_build}-cuda12",
        "runtime_build": runtime_build,
        "image_ref": image_ref,
        "image_digest": image_digest,
        "compatible_image_refs": [
            image_ref.replace(":server-cuda-", ":server-cuda12-"),
        ],
        "source_revision": source_revision,
        "source_url": source_url,
        "generated_at": generated_at or _utc_now_iso(),
        "architectures": architectures,
        "mtp_architectures": extract_llamacpp_mtp_architectures(
            source,
            model_sources,
        ),
        "dflash_architectures": extract_llamacpp_dflash_architectures(
            source,
            model_sources,
        ),
    }


def fetch_architecture_source(source_revision: str, timeout: float = 20.0) -> str:
    """Fetch llama-arch.cpp at the source revision embedded in the image."""

    url = (
        "https://raw.githubusercontent.com/ggml-org/llama.cpp/"
        f"{source_revision}/src/llama-arch.cpp"
    )
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.text


def fetch_model_sources(source_revision: str, timeout: float = 60.0) -> list[str]:
    """Fetch all model implementations from the same pinned source archive."""

    url = f"https://github.com/ggml-org/llama.cpp/archive/{source_revision}.tar.gz"
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    sources: list[str] = []
    with tarfile.open(fileobj=BytesIO(response.content), mode="r:gz") as archive:
        for member in archive.getmembers():
            path = member.name
            if not member.isfile() or "/src/models/" not in path or not path.endswith(".cpp"):
                continue
            extracted = archive.extractfile(member)
            if extracted is not None:
                sources.append(extracted.read().decode("utf-8"))
    if not sources:
        raise RuntimeError("No llama.cpp model sources were found in the pinned archive")
    return sources


def write_manifest(payload: dict[str, object], output: Path) -> None:
    """Write a stable, reviewable JSON manifest."""

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(f"{json.dumps(payload, indent=2)}\n", encoding="utf-8")


def fetch_release_asset_sha256(
    runtime_build: str,
    *,
    repo: str = DEFAULT_RELEASE_REPO,
    asset_name: str | None = None,
    timeout: float = 20.0,
    token: str | None = None,
) -> str:
    """Fetch the published SHA-256 for the matching Ubuntu CUDA 12.8 tarball."""

    name = asset_name or PRIME_INSTALL_ASSET_TEMPLATE.format(build=runtime_build)
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    response = requests.get(
        f"https://api.github.com/repos/{repo}/releases/tags/{runtime_build}",
        headers=headers,
        timeout=timeout,
    )
    response.raise_for_status()
    release = response.json()
    assets = release.get("assets") if isinstance(release, dict) else None
    if not isinstance(assets, list):
        raise RuntimeError(f"Release {runtime_build} did not list any assets")
    for asset in assets:
        if not isinstance(asset, dict) or asset.get("name") != name:
            continue
        digest = asset.get("digest")
        if isinstance(digest, str):
            normalized = digest.strip().lower().removeprefix("sha256:")
            if _SHA256_RE.match(normalized):
                return normalized
        download_url = asset.get("browser_download_url")
        if isinstance(download_url, str) and download_url:
            return _download_sha256(download_url, timeout=timeout)
        raise RuntimeError(f"Release asset {name} did not publish a SHA-256 digest")
    raise RuntimeError(f"Release {runtime_build} has no asset named {name}")


def _download_sha256(url: str, *, timeout: float) -> str:
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                digest.update(chunk)
    return digest.hexdigest()


def sync_runtime_catalog(payload: dict[str, object], catalog: Path) -> None:
    """Keep the single-source runtime catalog in step with the manifest.

    ``llm_launchpad/core/runtime_support.py`` rejects a support manifest that
    disagrees with ``llm_launchpad/data/runtimes.json``, so refreshing one
    without the other would break every llama.cpp deploy.
    """

    image_ref = str(payload["image_ref"])
    repository, _, tag = image_ref.rpartition(":")
    compatible = payload.get("compatible_image_refs")
    compatible_tags = (
        [item.rpartition(":")[2] for item in compatible if isinstance(item, str)]
        if isinstance(compatible, list)
        else []
    )
    entry = {
        "runtime_id": payload["runtime_id"],
        "runtime_build": payload["runtime_build"],
        "image_repository": repository,
        "image_tag": tag,
        "image_digest": payload["image_digest"],
        "compatible_image_tags": compatible_tags,
        "min_cuda_version": 12.8,
        "min_compute_capability": 7.5,
    }
    data = json.loads(catalog.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("runtimes"), dict):
        raise RuntimeError("Runtime catalog must be a JSON object with runtimes")
    data["runtimes"]["llamacpp"] = entry
    catalog.write_text(f"{json.dumps(data, indent=2)}\n", encoding="utf-8")


def sync_prime_install_script(
    payload: dict[str, object],
    asset_sha256: str,
    script: Path,
) -> None:
    """Pin the Prime bootstrap to the manifest build and verified release tarball."""

    runtime_build = str(payload["runtime_build"])
    if not re.fullmatch(r"b\d+", runtime_build):
        raise ValueError(f"Runtime build {runtime_build!r} is not a bNNNNN release tag")
    normalized = asset_sha256.strip().lower().removeprefix("sha256:")
    if not _SHA256_RE.match(normalized):
        raise ValueError(f"Invalid release asset SHA-256: {asset_sha256!r}")
    text = script.read_text(encoding="utf-8")
    expected_asset = PRIME_INSTALL_ASSET_TEMPLATE.format(build="$build")
    if expected_asset not in text:
        raise RuntimeError(f"{script} does not download {expected_asset}")
    updated, build_count = _PRIME_BUILD_RE.subn(f"build={runtime_build}", text)
    updated, sha_count = _PRIME_SHA256_RE.subn(f"sha256={normalized}", updated)
    if build_count != 1 or sha_count != 1:
        raise RuntimeError(
            f"{script} must contain exactly one build= and sha256= pin "
            f"(found {build_count} and {sha_count})"
        )
    if updated != text:
        script.write_text(updated, encoding="utf-8")


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-revision", default=DEFAULT_SOURCE_REVISION)
    parser.add_argument(
        "--image-ref",
        default=None,
        help="Defaults to the pinned repository tagged with --runtime-build.",
    )
    parser.add_argument("--image-digest", default=DEFAULT_IMAGE_DIGEST)
    parser.add_argument("--runtime-build", default=DEFAULT_RUNTIME_BUILD)
    args = parser.parse_args(argv)

    runtime_build = args.runtime_build
    image_ref = args.image_ref or f"{DEFAULT_IMAGE_REPOSITORY}:server-cuda-{runtime_build}"
    source = fetch_architecture_source(args.source_revision)
    model_sources = fetch_model_sources(args.source_revision)
    payload = build_manifest(
        source,
        model_sources=model_sources,
        source_revision=args.source_revision,
        image_ref=image_ref,
        image_digest=args.image_digest,
        runtime_build=runtime_build,
    )
    asset_sha256 = fetch_release_asset_sha256(
        runtime_build,
        token=os.environ.get("GITHUB_TOKEN"),
    )
    write_manifest(payload, args.output)
    sync_runtime_catalog(
        payload,
        args.output.parent / "runtimes.json",
    )
    sync_prime_install_script(
        payload,
        asset_sha256,
        args.output.parent / "prime_llamacpp_install.sh",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
