"""Durable job persistence schema compatibility and recovery tests."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from llm_launchpad.core.job_store import JobStore
from llm_launchpad.protocol.enums import BackendType, ComputeProvider
from llm_launchpad.protocol.models import DeploymentConfig, ServingRequirements


class DurableJobSchemaCompatibilityTests(unittest.TestCase):
    def test_versioned_json_config_roundtrips_including_infinite_cap_and_extra_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(path=Path(tmp) / "jobs.db")
            config = DeploymentConfig(
                backend=BackendType.LLAMACPP,
                provider=ComputeProvider.MODAL,
                app_name="llamacpp-json-v1",
                repo_id="org/model-GGUF",
                serving_requirements=ServingRequirements(
                    context_tokens=65_536,
                    max_hourly_cost_usd=float("inf"),
                ),
            )
            record = store.create_job(config)

            # Verify SQLite stores readable versioned JSON (never pickle) and
            # tolerates unknown fields from newer/older versions gracefully.
            conn = sqlite3.connect(str(store.path))
            try:
                raw_payload = conn.execute(
                    "SELECT config_b64 FROM jobs WHERE id=?;", (record.id,)
                ).fetchone()[0]
                parsed = json.loads(raw_payload)
                self.assertEqual(parsed["__lp_schema__"], 1)
                parsed["value"]["fields"]["removed_legacy_field"] = "ignored-safely"
                conn.execute(
                    "UPDATE jobs SET config_b64=? WHERE id=?;",
                    (json.dumps(parsed), record.id),
                )
                conn.commit()
            finally:
                conn.close()

            fetched = store.get_job(record.id)
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertIsNone(fetched.undecodable)
            self.assertEqual(fetched.config.repo_id, "org/model-GGUF")
            assert fetched.config.serving_requirements is not None
            self.assertEqual(fetched.config.serving_requirements.max_hourly_cost_usd, float("inf"))

    def test_undecodable_job_is_kept_for_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(path=Path(tmp) / "jobs.db")
            config = DeploymentConfig(
                backend=BackendType.VLLM,
                provider=ComputeProvider.PRIME,
                app_name="llp-prime-vllm-legacy",
                model_name="org/model",
            )
            record = store.create_job(config)
            conn = sqlite3.connect(str(store.path))
            try:
                conn.execute(
                    "UPDATE jobs SET config_b64=? WHERE id=?;",
                    ("gASVBAAAAAAAAAB9lC4=", record.id),
                )
                conn.commit()
            finally:
                conn.close()
            fetched = store.get_job(record.id)
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertIsNotNone(fetched.undecodable)
            self.assertEqual(fetched.app_name, "llp-prime-vllm-legacy")
            # Unreadable jobs still list instead of silently disappearing.
            self.assertTrue(any(job.id == record.id for job in store.list_jobs()))

    def test_disallowed_class_in_json_payload_is_rejected_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(path=Path(tmp) / "jobs.db")
            record = store.create_job(
                DeploymentConfig(
                    backend=BackendType.LLAMACPP,
                    provider=ComputeProvider.MODAL,
                    app_name="llamacpp-untrusted",
                )
            )
            malicious = json.dumps(
                {
                    "__lp_schema__": 1,
                    "value": {"__lp_type__": "dataclass", "cls": "os.system", "fields": {}},
                }
            )
            conn = sqlite3.connect(str(store.path))
            try:
                conn.execute("UPDATE jobs SET config_b64=? WHERE id=?;", (malicious, record.id))
                conn.commit()
            finally:
                conn.close()
            fetched = store.get_job(record.id)
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertIsNotNone(fetched.undecodable)


if __name__ == "__main__":
    unittest.main()
