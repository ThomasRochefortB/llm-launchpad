"""On-demand Prime dedicated inference, separate from self-hosted GPU sandboxes."""

from __future__ import annotations

from collections.abc import Callable
import re
import time
from typing import Any

from .prime_backend import PrimeApiError, PrimeBackend

INFERENCE_ROOT = "https://api.pinference.ai/api"
TERMINAL = {"COMPLETED", "FAILED", "STOPPED", "TOMBSTONED"}


class PrimeInference:
    def __init__(self, backend: PrimeBackend | None = None) -> None:
        self.backend = backend or PrimeBackend()
        team = self.backend.config.team_id
        self.scope = {"teamId": team} if team else {}

    def catalog(self) -> list[dict[str, Any]]:
        payload = self.backend._request("GET", "/inference/catalog", params=self.scope)
        return [m for m in payload["models"] if m.get("enabled") and m.get("onDemandOffered")]

    def resolve(self, target: str) -> dict[str, Any]:
        models = self.catalog()
        for key in ("id", "slug", "repo"):
            matches = [m for m in models if m.get(key) == target]
            if len(matches) == 1:
                return matches[0]
            if matches:
                break
        raise ValueError("Select a unique on-demand model ID from `launchpad prime-inference catalog`.")

    def deployments(self) -> list[dict[str, Any]]:
        return self.backend._request("GET", "/inference/deployments", params=self.scope)["data"]

    def create(self, model_id: str) -> str:
        try:
            result = self.backend._request("POST", "/inference/deploy", json_payload={
                **self.scope, "modelCatalogId": model_id, "replicas": 1,
            }, timeout=60)
        except PrimeApiError as exc:
            if exc.status_code is not None and exc.status_code < 500:
                raise
            raise PrimeApiError(
                f"{exc} Creation unconfirmed; check `launchpad prime-inference list` before retrying."
            ) from exc
        if not isinstance(result, dict) or not result.get("id"):
            raise PrimeApiError("Missing deployment ID; check `launchpad prime-inference list` before retrying.")
        return result["id"]

    @staticmethod
    def _path(deployment_id: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", deployment_id):
            raise ValueError("Invalid Prime deployment ID.")
        return f"/inference/deployments/{deployment_id}"

    def get(self, deployment_id: str) -> dict[str, Any]:
        return self.backend._request("GET", self._path(deployment_id))

    def scale(self, deployment_id: str, replicas: int) -> dict[str, Any]:
        return self.backend._request("POST", self._path(deployment_id) + "/scale", json_payload={"replicas": replicas})

    def wait(self, deployment_id: str, report: Callable[[str], None]) -> dict[str, Any]:
        started = reported_at = time.monotonic()
        deadline = started + 1800
        previous = ""
        while time.monotonic() < deadline:
            row = self.get(deployment_id)
            if row["status"] == "RUNNING":
                if (row.get("endpointUrl") or "").rstrip("/") != INFERENCE_ROOT + "/v1" or not row.get("servedModelAlias"):
                    raise PrimeApiError("Unexpected Prime inference endpoint or missing model alias.")
                return row
            if row["status"] in TERMINAL or row["status"] == "TERMINATING":
                raise PrimeApiError(f"Prime deployment {deployment_id}: {row.get('errorMessage') or row['status']}")
            if previous != row["status"] or time.monotonic() - reported_at >= 30:
                reported_at = time.monotonic()
                previous = row["status"]
                report(f"Prime {deployment_id}: {previous} (waiting {reported_at - started:.0f}s)")
            time.sleep(5)
        raise PrimeApiError(f"Timed out waiting for Prime deployment {deployment_id}.")

    def delete(self, deployment_id: str) -> None:
        deadline = time.monotonic() + 120
        try:
            row = self.backend._request("DELETE", self._path(deployment_id))
            while row["status"] not in TERMINAL:
                if time.monotonic() >= deadline:
                    raise PrimeApiError(f"Deletion of {deployment_id} is unconfirmed. Check `launchpad prime-inference list`.")
                time.sleep(3)
                row = self.get(deployment_id)
        except PrimeApiError as exc:
            if exc.status_code != 404:
                raise
