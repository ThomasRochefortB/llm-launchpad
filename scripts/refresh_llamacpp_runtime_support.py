#!/usr/bin/env python3
"""Generate the llama.cpp architecture manifest for one pinned image build."""

from __future__ import annotations

import argparse
from datetime import datetime, UTC
from io import BytesIO
import json
from pathlib import Path
import tarfile
from collections.abc import Sequence

import requests

from llm_launchpad.core.runtime_support import (
    DEFAULT_LLAMACPP_IMAGE_REF,
    extract_llamacpp_architectures,
    extract_llamacpp_dflash_architectures,
    extract_llamacpp_mtp_architectures,
)


DEFAULT_SOURCE_REVISION = "4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009"
DEFAULT_IMAGE_DIGEST = "sha256:c2a5213104868a3620e65d19d7610433783f59bdd08595425d9b7b3f47acf631"
DEFAULT_RUNTIME_BUILD = "b13709"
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


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-revision", default=DEFAULT_SOURCE_REVISION)
    parser.add_argument("--image-ref", default=DEFAULT_LLAMACPP_IMAGE_REF)
    parser.add_argument("--image-digest", default=DEFAULT_IMAGE_DIGEST)
    parser.add_argument("--runtime-build", default=DEFAULT_RUNTIME_BUILD)
    args = parser.parse_args(argv)

    source = fetch_architecture_source(args.source_revision)
    model_sources = fetch_model_sources(args.source_revision)
    payload = build_manifest(
        source,
        model_sources=model_sources,
        source_revision=args.source_revision,
        image_ref=args.image_ref,
        image_digest=args.image_digest,
        runtime_build=args.runtime_build,
    )
    write_manifest(payload, args.output)
    sync_runtime_catalog(
        payload,
        args.output.parent / "runtimes.json",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
