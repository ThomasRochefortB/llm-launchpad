#!/usr/bin/env python3
"""Check whether the pinned llama.cpp runtime has drifted from upstream.

The bundled support manifest (``llm_launchpad/data/llamacpp_runtime_support.json``)
is generated once per llama.cpp build. A new architecture -- ``nemochonk``
arrived in b13525-era builds, for example -- silently stays invisible to the
catalog until someone bumps the pin by hand. This check makes that drift
observable: it compares the pinned build against the newest upstream build
release and, when the architectures can be fetched, reports architectures
the pin does not cover yet.

Exit codes: 0 = up to date, 1 = drifted, 2 = the check itself failed
(network, malformed manifest, unparsable upstream tag). Drift is a finding,
not a tool failure, so callers can distinguish "needs a bump" from "could
not tell".
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import urljoin

import requests

from llm_launchpad.core.runtime_support import extract_llamacpp_architectures


DEFAULT_REPO = "ggml-org/llama.cpp"
DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "llm_launchpad"
    / "data"
    / "llamacpp_runtime_support.json"
)

_BUILD_TAG_RE = re.compile(r"^b(\d+)$", re.IGNORECASE)


def parse_build_number(value: str | None) -> int | None:
    """Return the numeric build for a ``bNNNNN`` tag, else ``None``."""

    if not value:
        return None
    match = _BUILD_TAG_RE.match(value.strip())
    return int(match.group(1)) if match else None


@dataclass(frozen=True)
class DriftReport:
    pinned_build: str
    pinned_revision: str
    latest_build: str
    latest_revision: str | None
    new_architectures: tuple[str, ...] = ()
    architectures_checked: bool = False
    checked_at: str = ""

    @property
    def drifted(self) -> bool:
        pinned = parse_build_number(self.pinned_build)
        latest = parse_build_number(self.latest_build)
        if pinned is None or latest is None:
            return False
        return latest > pinned or bool(self.new_architectures)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["drifted"] = self.drifted
        payload["new_architectures"] = list(self.new_architectures)
        return payload


def assess_drift(
    pinned: dict[str, Any],
    latest_tag: str,
    latest_revision: str | None,
    latest_architectures: list[str] | None = None,
    *,
    checked_at: str | None = None,
) -> DriftReport:
    """Compare a parsed manifest against the newest upstream build tag."""

    new_architectures: tuple[str, ...] = ()
    if latest_architectures is not None:
        pinned_architectures = {
            str(value).casefold() for value in pinned.get("architectures", [])
        }
        new_architectures = tuple(
            sorted(
                {
                    arch.casefold()
                    for arch in latest_architectures
                    if arch.casefold() not in pinned_architectures
                }
            )
        )
    return DriftReport(
        pinned_build=str(pinned.get("runtime_build", "")),
        pinned_revision=str(pinned.get("source_revision", "")),
        latest_build=latest_tag,
        latest_revision=latest_revision,
        new_architectures=new_architectures,
        architectures_checked=latest_architectures is not None,
        checked_at=checked_at or _utc_now_iso(),
    )


def load_pinned_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or parse_build_number(
        str(payload.get("runtime_build", ""))
    ) is None:
        raise ValueError(f"{path} does not record a parseable runtime_build")
    return payload


def fetch_latest_build_release(
    repo: str = DEFAULT_REPO,
    *,
    timeout: float = 20.0,
    token: str | None = None,
) -> tuple[str, str | None]:
    """Return ``(tag, target_commitish)`` for the newest ``bNNNNN`` release."""

    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    response = requests.get(
        f"https://api.github.com/repos/{repo}/releases",
        params={"per_page": 20},
        headers=headers,
        timeout=timeout,
    )
    response.raise_for_status()
    releases = response.json()
    if not isinstance(releases, list):
        raise ValueError("GitHub releases response was not a list")
    for release in releases:
        if not isinstance(release, dict):
            continue
        tag = str(release.get("tag_name", ""))
        if parse_build_number(tag) is not None:
            commit = release.get("target_commitish")
            return tag, str(commit) if commit else None
    raise ValueError(f"No bNNNNN build release found for {repo}")


_SERVER_CUDA_TAG_RE = re.compile(r"^server-cuda-b(\d+)$")


def _max_server_cuda_build(tags: list[str]) -> str | None:
    """Newest ``server-cuda-bNNNNN`` tag in a registry tag list, if any."""

    best: str | None = None
    best_number = -1
    for tag in tags:
        match = _SERVER_CUDA_TAG_RE.match(tag)
        if match and int(match.group(1)) > best_number:
            best_number = int(match.group(1))
            best = match.group(1)
    return f"b{best}" if best is not None else None


def _tag_commit(repo: str, tag: str, *, timeout: float, token: str | None) -> str | None:
    """Commit SHA behind a git tag, dereferencing annotated tags."""

    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        response = requests.get(
            f"https://api.github.com/repos/{repo}/git/ref/tags/{tag}",
            headers=headers,
            timeout=timeout,
        )
        response.raise_for_status()
        obj = response.json().get("object", {})
        sha = str(obj.get("sha", ""))
        if obj.get("type") == "tag" and sha:
            response = requests.get(
                f"https://api.github.com/repos/{repo}/git/tags/{sha}",
                headers=headers,
                timeout=timeout,
            )
            response.raise_for_status()
            sha = str(response.json().get("object", {}).get("sha", sha))
        return sha or None
    except Exception:
        return None


def fetch_latest_published_build(
    repo: str = DEFAULT_REPO,
    *,
    timeout: float = 20.0,
    token: str | None = None,
) -> tuple[str, str | None]:
    """Newest ``bNNNNN`` whose ``server-cuda`` image is published on GHCR.

    Releases land hours before their images are built and pushed, and the
    releases API does not even list every published build, so "latest" is
    defined by the registry tag list rather than by GitHub releases. The
    pin is only stale once a newer build is actually published.
    """

    try:
        token_response = requests.get(
            "https://ghcr.io/token",
            params={"service": "ghcr.io", "scope": f"repository:{repo}:pull"},
            timeout=timeout,
        )
        token_response.raise_for_status()
        registry_token = str(token_response.json().get("token", ""))
        if not registry_token:
            raise ValueError("GHCR did not issue a pull token")
        headers = {"Authorization": f"Bearer {registry_token}"}
        tags: list[str] = []
        url: str | None = f"https://ghcr.io/v2/{repo}/tags/list?n=1000"
        while url:
            response = requests.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("tags"), list):
                raise ValueError("GHCR tags response was malformed")
            tags.extend(str(tag) for tag in payload["tags"])
            link = response.headers.get("Link", "")
            if 'rel="next"' not in link:
                break
            url = urljoin(url, link.split("<", 1)[1].split(">", 1)[0])
    except Exception:
        # Never report a clean bill on registry failure: fall back to the
        # newest release, which over-reports drift but never hides it.
        return fetch_latest_build_release(repo, timeout=timeout, token=token)
    latest = _max_server_cuda_build(tags)
    if latest is None:
        return fetch_latest_build_release(repo, timeout=timeout, token=token)
    return latest, _tag_commit(repo, latest, timeout=timeout, token=token)


def fetch_architecture_source(
    ref: str,
    repo: str = DEFAULT_REPO,
    *,
    timeout: float = 20.0,
) -> str:
    """Fetch ``llama-arch.cpp`` at an upstream ref (tag or commit)."""

    url = f"https://raw.githubusercontent.com/{repo}/{ref}/src/llama-arch.cpp"
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.text


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument(
        "--skip-arch-check",
        action="store_true",
        help="Compare build numbers only; do not fetch upstream architectures.",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args(argv)

    try:
        pinned = load_pinned_manifest(args.manifest)
        latest_tag, latest_revision = fetch_latest_published_build(
            args.repo, timeout=args.timeout, token=os.environ.get("GITHUB_TOKEN")
        )
    except Exception as exc:
        print(f"llama.cpp drift check failed: {exc}")
        return 2

    architectures: list[str] | None = None
    if not args.skip_arch_check:
        try:
            source = fetch_architecture_source(
                latest_revision or latest_tag,
                args.repo,
                timeout=args.timeout,
            )
            architectures = extract_llamacpp_architectures(source)
        except Exception as exc:
            # Architecture coverage is a bonus signal; a build gap is still
            # drift and must not be masked by a failed fetch.
            print(f"Warning: could not fetch upstream architectures: {exc}")

    report = assess_drift(pinned, latest_tag, latest_revision, architectures)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    elif report.drifted:
        print(
            f"llama.cpp drift: pinned {report.pinned_build} "
            f"({report.pinned_revision[:12]}) is behind upstream {report.latest_build}"
            + (f" ({report.latest_revision[:12]})" if report.latest_revision else "")
            + "."
        )
        if report.new_architectures:
            print(
                "Architectures the pin does not cover: "
                + ", ".join(report.new_architectures)
            )
        print(
            "Bump the pin, then regenerate the manifest with "
            "scripts/refresh_llamacpp_runtime_support.py."
        )
    else:
        print(f"llama.cpp pin is current: {report.pinned_build} == upstream {report.latest_build}.")
    return 1 if report.drifted else 0


if __name__ == "__main__":
    raise SystemExit(main())
