"""Focused coverage for the headless durable-jobs CLI commands."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from typer.testing import CliRunner

from llm_launchpad.cli import jobs
from llm_launchpad.core.job_store import JobStatus, JobStore, StoredEvent
from llm_launchpad.protocol.enums import BackendType, ComputeProvider, OperationType
from llm_launchpad.protocol.events import (
    ErrorEvent,
    LogEvent,
    OperationCompleteEvent,
    StateChangeEvent,
)
from llm_launchpad.protocol.models import DeploymentConfig


def _config(app_name: str, provider: ComputeProvider = ComputeProvider.MODAL) -> DeploymentConfig:
    return DeploymentConfig(
        backend=BackendType.LLAMACPP,
        provider=provider,
        app_name=app_name,
        do_deploy=True,
        do_warmup=False,
    )


class JobsCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "jobs.db"
        self.env = patch.dict(os.environ, {"LLM_LAUNCHPAD_JOB_DB": str(self.db_path)})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.store = JobStore(self.db_path)
        self.runner = CliRunner()

    def test_store_factory_uses_the_configured_database_path(self) -> None:
        store = jobs._store()
        self.assertIsInstance(store, JobStore)
        assert isinstance(store, JobStore)
        self.assertEqual(store.path, self.db_path)

    def test_list_reports_no_jobs(self) -> None:
        result = self.runner.invoke(jobs.jobs_app, ["list"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(result.output, "No deployment jobs.\n")

    def test_list_shows_active_terminal_and_cleanup_failed_jobs(self) -> None:
        active = self.store.create_job(_config("active-app", ComputeProvider.VAST))
        terminal = self.store.create_job(_config("done-app"))
        self.store.finish_job(
            terminal.id,
            JobStatus.SUCCEEDED,
            "Finished",
            cleanup_error="disk still attached",
        )

        result = self.runner.invoke(jobs.jobs_app, ["list"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn(
            f"{active.id} [pending] vast/llamacpp/active-app — Pending",
            result.output,
        )
        self.assertIn(
            f"{terminal.id} [succeeded (cleanup failed)] modal/llamacpp/done-app — Finished",
            result.output,
        )

        active_only = self.runner.invoke(jobs.jobs_app, ["list", "--active"])
        self.assertEqual(active_only.exit_code, 0, active_only.output)
        self.assertIn(active.id, active_only.output)
        self.assertNotIn(terminal.id, active_only.output)

    def test_show_unknown_job_fails(self) -> None:
        result = self.runner.invoke(jobs.jobs_app, ["show", "missing-job"])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("Error: unknown job missing-job", result.output)

    def test_show_prints_metadata_and_event_lines(self) -> None:
        record = self.store.create_job(_config("show-app"))
        self.store.set_resource(record.id, "app-123")
        self.store.append_event(record.id, LogEvent(line="loading weights"))
        self.store.append_event(record.id, ErrorEvent(message="boom"))
        self.store.append_event(
            record.id,
            OperationCompleteEvent(
                operation=OperationType.DEPLOY,
                success=False,
                detail="exit 1",
            ),
        )
        self.store.append_event(record.id, StateChangeEvent())
        self.store.finish_job(
            record.id,
            JobStatus.FAILED,
            "Deploy failed",
            cleanup_error="disk still attached",
        )

        result = self.runner.invoke(jobs.jobs_app, ["show", record.id])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn(f"id: {record.id}", result.output)
        self.assertIn("status: failed", result.output)
        self.assertIn("target: modal/llamacpp/show-app", result.output)
        self.assertIn("outcome: Deploy failed", result.output)
        self.assertIn("resource: app-123", result.output)
        self.assertIn("cleanup-error: disk still attached", result.output)
        self.assertIn("--- recent events ---", result.output)
        self.assertIn("[LogEvent] loading weights", result.output)
        self.assertIn("[ErrorEvent] boom", result.output)
        self.assertIn("[OperationCompleteEvent] exit 1", result.output)
        self.assertIn("[StateChangeEvent] StateChangeEvent", result.output)

    def test_show_omits_optional_fields_and_limits_event_tail(self) -> None:
        plain = self.store.create_job(_config("plain-app"))
        minimal = self.runner.invoke(jobs.jobs_app, ["show", plain.id])
        self.assertEqual(minimal.exit_code, 0, minimal.output)
        self.assertNotIn("resource:", minimal.output)
        self.assertNotIn("cleanup-error:", minimal.output)
        self.assertNotIn("--- recent events ---", minimal.output)

        for index in range(35):
            self.store.append_event(plain.id, LogEvent(line=f"line-{index}"))
        tail = self.runner.invoke(jobs.jobs_app, ["show", plain.id])
        self.assertEqual(tail.exit_code, 0, tail.output)
        self.assertNotIn("line-0\n", tail.output)
        self.assertNotIn("line-4\n", tail.output)
        self.assertIn("[LogEvent] line-5", tail.output)
        self.assertIn("[LogEvent] line-34", tail.output)

    def test_follow_unknown_job_fails(self) -> None:
        result = self.runner.invoke(jobs.jobs_app, ["follow", "missing-job"])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("Error: unknown job missing-job", result.output)

    def test_follow_of_already_terminal_job_replays_events_without_notifying(self) -> None:
        record = self.store.create_job(_config("finished-app"))
        self.store.append_event(record.id, LogEvent(line="done log"))
        self.store.finish_job(record.id, JobStatus.SUCCEEDED, "Ready")

        with patch.object(jobs, "_notify_followed_job") as notify:
            result = self.runner.invoke(jobs.jobs_app, ["follow", record.id])

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("[LogEvent] done log", result.output)
        self.assertIn("[succeeded] Ready", result.output)
        notify.assert_not_called()

    def test_follow_streams_new_events_and_notifies_on_success(self) -> None:
        record = self.store.create_job(_config("streaming-app"))
        sleeps = 0

        def finish_during_sleep(_seconds: float) -> None:
            nonlocal sleeps
            sleeps += 1
            if sleeps == 1:
                self.store.append_event(record.id, LogEvent(line="became ready"))
                self.store.finish_job(record.id, JobStatus.SUCCEEDED, "Serving")

        with patch("llm_launchpad.cli.jobs.time.sleep", side_effect=finish_during_sleep), patch.object(
            jobs, "_notify_followed_job"
        ) as notify:
            result = self.runner.invoke(jobs.jobs_app, ["follow", record.id])

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(sleeps, 1)
        self.assertIn("[LogEvent] became ready", result.output)
        self.assertIn("[succeeded] Serving", result.output)
        notify.assert_called_once()
        notified = notify.call_args.args[0]
        self.assertEqual((notified.status, notified.outcome), (JobStatus.SUCCEEDED, "Serving"))

    def test_follow_does_not_notify_when_job_is_cancelled(self) -> None:
        record = self.store.create_job(_config("cancelled-app"))

        def finish_during_sleep(_seconds: float) -> None:
            self.store.finish_job(record.id, JobStatus.CANCELLED, "Cancelled")

        with patch("llm_launchpad.cli.jobs.time.sleep", side_effect=finish_during_sleep), patch.object(
            jobs, "_notify_followed_job"
        ) as notify:
            result = self.runner.invoke(jobs.jobs_app, ["follow", record.id])

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("[cancelled] Cancelled", result.output)
        notify.assert_not_called()

    def test_follow_stops_cleanly_when_the_job_disappears(self) -> None:
        class DisappearingStore:
            def __init__(self) -> None:
                self.reads = 0

            def reconcile_workers(self) -> list[object]:
                return []

            def get_job(self, _job_id: str) -> SimpleNamespace | None:
                self.reads += 1
                if self.reads == 1:
                    return SimpleNamespace(terminal=False, status="pending", outcome="Pending")
                return None

            def get_events(self, _job_id: str, *, after_seq: int = 0) -> list[object]:
                del after_seq
                return []

        with patch("llm_launchpad.core.job_store.JobStore", return_value=DisappearingStore()), patch.object(
            jobs, "_notify_followed_job"
        ) as notify:
            result = self.runner.invoke(jobs.jobs_app, ["follow", "vanished-job"])

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(result.output, "")
        notify.assert_not_called()

    def test_follow_drains_events_written_after_the_terminal_job_read(self) -> None:
        class TerminalRaceStore:
            def __init__(self) -> None:
                self.job_reads = 0
                self.event_reads = 0

            def reconcile_workers(self) -> list[object]:
                return []

            def get_job(self, _job_id: str) -> SimpleNamespace:
                self.job_reads += 1
                if self.job_reads == 1:
                    return SimpleNamespace(terminal=False, status="running", outcome="Running")
                return SimpleNamespace(terminal=True, status="succeeded", outcome="Done")

            def get_events(self, _job_id: str, *, after_seq: int = 0) -> list[StoredEvent]:
                self.event_reads += 1
                if after_seq == 0 and self.event_reads == 2:
                    return [
                        StoredEvent(
                            seq=1,
                            timestamp=0.0,
                            type="LogEvent",
                            event=LogEvent(line="late event"),
                        )
                    ]
                return []

        with patch("llm_launchpad.core.job_store.JobStore", return_value=TerminalRaceStore()), patch.object(
            jobs, "_notify_followed_job"
        ) as notify:
            result = self.runner.invoke(jobs.jobs_app, ["follow", "racing-job"])

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("[LogEvent] late event", result.output)
        self.assertIn("[succeeded] Done", result.output)
        notify.assert_called_once()

    def test_follow_keyboard_interrupt_exits_130_with_guidance(self) -> None:
        record = self.store.create_job(_config("interrupted-app"))
        with patch("llm_launchpad.cli.jobs.time.sleep", side_effect=KeyboardInterrupt), patch.object(
            jobs, "_notify_followed_job"
        ):
            result = self.runner.invoke(jobs.jobs_app, ["follow", record.id])

        self.assertEqual(result.exit_code, 130)
        self.assertIn("Stopped following; the job keeps running.", result.output)
        self.assertIn("llm-launchpad jobs cancel <id>", result.output)

    def test_cancel_requests_cancellation_for_active_job(self) -> None:
        record = self.store.create_job(_config("cancel-app"))

        result = self.runner.invoke(jobs.jobs_app, ["cancel", record.id])

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn(
            f"Cancellation requested for {record.id}. "
            "The worker stops its resource after the current provider call returns.",
            result.output,
        )
        self.assertTrue(self.store.is_cancel_requested(record.id))

    def test_cancel_reports_terminal_job_without_error(self) -> None:
        record = self.store.create_job(_config("cancel-done-app"))
        self.store.finish_job(record.id, JobStatus.SUCCEEDED, "Ready")

        result = self.runner.invoke(jobs.jobs_app, ["cancel", record.id])

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn(
            f"Job {record.id} is already succeeded; nothing to cancel.",
            result.output,
        )

    def test_cancel_unknown_job_fails(self) -> None:
        result = self.runner.invoke(jobs.jobs_app, ["cancel", "missing-job"])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("Error: unknown job missing-job", result.output)

    def test_notify_followed_job_respects_config_and_missing_config(self) -> None:
        config = _config("notify-app")
        job = SimpleNamespace(config=config, status=JobStatus.SUCCEEDED, outcome="Ready")

        with patch(
            "llm_launchpad.core.config.ConfigStore.load",
            return_value=SimpleNamespace(notify_on_complete=False),
        ), patch("llm_launchpad.core.notifications.emit_terminal_notification") as emit:
            jobs._notify_followed_job(job)
            emit.assert_not_called()

        with patch(
            "llm_launchpad.core.config.ConfigStore.load",
            return_value=SimpleNamespace(notify_on_complete=True),
        ), patch("llm_launchpad.core.notifications.emit_terminal_notification") as emit:
            jobs._notify_followed_job(SimpleNamespace(config=None, status=JobStatus.SUCCEEDED))
            emit.assert_not_called()

    def test_notify_followed_job_emits_success_and_failure_details(self) -> None:
        config = _config("notify-app")
        with patch(
            "llm_launchpad.core.config.ConfigStore.load",
            return_value=SimpleNamespace(notify_on_complete=True),
        ):
            with patch(
                "llm_launchpad.core.notifications.format_deployment_notification",
                return_value=("Title", "Body"),
            ) as fmt, patch(
                "llm_launchpad.core.notifications.emit_terminal_notification"
            ) as emit:
                jobs._notify_followed_job(
                    SimpleNamespace(config=config, status=JobStatus.SUCCEEDED, outcome="Ready")
                )
            fmt.assert_called_once_with(config, success=True, detail="")
            emit.assert_called_once_with("Title", "Body")

            with patch(
                "llm_launchpad.core.notifications.format_deployment_notification",
                return_value=("Title", "Body"),
            ) as fmt, patch(
                "llm_launchpad.core.notifications.emit_terminal_notification"
            ) as emit:
                jobs._notify_followed_job(
                    SimpleNamespace(config=config, status=JobStatus.FAILED, outcome="Boom")
                )
            fmt.assert_called_once_with(config, success=False, detail="Boom")
            emit.assert_called_once_with("Title", "Body")

    def test_notify_followed_job_swallows_unexpected_errors(self) -> None:
        with patch(
            "llm_launchpad.core.config.ConfigStore.load",
            side_effect=RuntimeError("settings unavailable"),
        ):
            jobs._notify_followed_job(
                SimpleNamespace(config=_config("notify-app"), status=JobStatus.FAILED, outcome="Boom")
            )


if __name__ == "__main__":
    unittest.main()
