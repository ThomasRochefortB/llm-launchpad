"""Hypothesis stateful and property tests for durable job & deployment lifecycles.

Drives the real SQLite WAL ``JobStore`` and ``run_lifecycle`` under arbitrary
interleavings of competing worker claims, cancellations, worker crashes,
fallback ladders, and failing provider rollbacks to verify the billing-safety
invariants specified in ``docs/verification/deployment_lifecycle.tla``.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hypothesis import given, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from llm_launchpad.core.deployment_lifecycle import (
    LifecycleAttempt,
    LifecycleCallbacks,
    LifecycleOptions,
    run_lifecycle,
)
from llm_launchpad.core.job_store import (
    ACTIVE_STATUSES,
    TERMINAL_STATUSES,
    JobStatus,
    JobStore,
)
from llm_launchpad.protocol.enums import (
    BackendType,
    CleanupDisposition,
    ComputeProvider,
    OperationType,
)
from llm_launchpad.protocol.events import (
    BaseEvent,
    LogEvent,
    OperationCompleteEvent,
    ResourceAllocatedEvent,
)
from llm_launchpad.protocol.models import DeploymentConfig, EndpointInfo


def _cfg(app_name: str, provider: ComputeProvider = ComputeProvider.MODAL) -> DeploymentConfig:
    return DeploymentConfig(
        backend=BackendType.LLAMACPP,
        provider=provider,
        app_name=app_name,
        repo_id="org/model-GGUF",
        quant="Q4_K_M",
        do_deploy=True,
        do_warmup=True,
    )


class JobStoreStateMachine(RuleBasedStateMachine):
    """Stateful model checking of the real SQLite WAL JobStore."""

    def __init__(self) -> None:
        super().__init__()
        self._tmp = tempfile.TemporaryDirectory()
        self.dead_pids: set[int] = set()
        self.store = JobStore(Path(self._tmp.name) / "jobs.db")
        self.known_jobs: dict[str, str] = {}  # job_id -> app_name
        self.next_pid = 900_000
        self._pid_patch = patch.object(
            self.store,
            "pid_alive",
            side_effect=lambda pid: bool(pid and pid not in self.dead_pids),
        )
        self._pid_patch.start()

    def teardown(self) -> None:
        self._pid_patch.stop()
        self._tmp.cleanup()

    @rule(app=st.sampled_from(["app-a", "app-b", "app-c"]))
    def create_job(self, app: str) -> None:
        active_for_app = [
            rec
            for rec in self.store.list_jobs(include_terminal=False)
            if rec.app_name == app
        ]
        if active_for_app:
            try:
                self.store.create_job(_cfg(app))
            except ValueError:
                return
            raise AssertionError(f"Duplicate active job allowed for {app}")
        rec = self.store.create_job(_cfg(app))
        self.known_jobs[rec.id] = app

    @precondition(lambda self: bool(self.known_jobs))
    @rule(idx=st.integers(0, 20))
    def claim_job(self, idx: int) -> None:
        job_id = sorted(self.known_jobs)[idx % len(self.known_jobs)]
        before = self.store.get_job(job_id)
        assert before is not None
        pid = self.next_pid
        self.next_pid += 1
        claimed = self.store.claim_job(job_id, pid)
        after = self.store.get_job(job_id)
        assert after is not None
        if before.status == JobStatus.PENDING and not before.cancel_requested:
            assert claimed is True
            assert after.status == JobStatus.RUNNING
            assert after.worker_pid == pid
        elif before.status == JobStatus.PENDING and before.cancel_requested:
            assert claimed is False
            assert after.status == JobStatus.CANCELLED
        else:
            assert claimed is False
            assert after.worker_pid == before.worker_pid

    @precondition(lambda self: bool(self.known_jobs))
    @rule(idx=st.integers(0, 20))
    def request_cancel(self, idx: int) -> None:
        job_id = sorted(self.known_jobs)[idx % len(self.known_jobs)]
        before = self.store.get_job(job_id)
        assert before is not None
        accepted = self.store.request_cancel(job_id)
        after = self.store.get_job(job_id)
        assert after is not None
        if before.status in ACTIVE_STATUSES:
            assert accepted is True
            assert after.cancel_requested is True
        else:
            assert accepted is False
            assert after.status == before.status

    @precondition(lambda self: bool(self.known_jobs))
    @rule(idx=st.integers(0, 20), resource_id=st.sampled_from(["pod-1", "pod-2", "inst-9"]))
    def allocate_resource_event(self, idx: int, resource_id: str) -> None:
        job_id = sorted(self.known_jobs)[idx % len(self.known_jobs)]
        rec = self.store.get_job(job_id)
        assert rec is not None
        if rec.status == JobStatus.RUNNING:
            self.store.append_event(job_id, ResourceAllocatedEvent(app_id=resource_id))

    @precondition(lambda self: bool(self.known_jobs))
    @rule(
        idx=st.integers(0, 20),
        terminal=st.sampled_from([JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED]),
        cleanup_failed=st.booleans(),
    )
    def finish_running_job(self, idx: int, terminal: str, cleanup_failed: bool) -> None:
        job_id = sorted(self.known_jobs)[idx % len(self.known_jobs)]
        rec = self.store.get_job(job_id)
        assert rec is not None
        if rec.status != JobStatus.RUNNING:
            return
        err = "cleanup failed; still billing" if (cleanup_failed and terminal != JobStatus.SUCCEEDED) else None
        self.store.finish_job(
            job_id,
            terminal,
            f"Finished with {terminal}",
            result={"url": "https://example.test/v1"} if terminal == JobStatus.SUCCEEDED else None,
            cleanup_error=err,
        )

    @precondition(lambda self: bool(self.known_jobs))
    @rule(idx=st.integers(0, 20))
    def kill_worker_and_reconcile(self, idx: int) -> None:
        job_id = sorted(self.known_jobs)[idx % len(self.known_jobs)]
        rec = self.store.get_job(job_id)
        assert rec is not None
        if rec.status == JobStatus.RUNNING and rec.worker_pid is not None:
            self.dead_pids.add(rec.worker_pid)
        interrupted = self.store.reconcile_workers()
        for item in interrupted:
            assert item.status == JobStatus.INTERRUPTED

    @invariant()
    def single_active_job_per_target(self) -> None:
        active_targets: set[tuple[str, str, str]] = set()
        for rec in self.store.list_jobs(include_terminal=True):
            assert rec.undecodable is None
            if rec.status in ACTIVE_STATUSES:
                key = (rec.provider, rec.backend, rec.app_name)
                assert key not in active_targets, f"Duplicate active target {key}"
                active_targets.add(key)
            else:
                assert rec.status in TERMINAL_STATUSES

    @invariant()
    def dead_worker_never_left_running_after_reconcile(self) -> None:
        for rec in self.store.list_jobs(include_terminal=False):
            if rec.status == JobStatus.RUNNING and rec.worker_pid is not None:
                assert rec.worker_pid not in self.dead_pids


TestJobStoreStateMachine = JobStoreStateMachine.TestCase
TestJobStoreStateMachine.settings = settings(max_examples=40, stateful_step_count=25, deadline=None)


class LifecycleBillingSafetyPropertyTests(unittest.TestCase):
    @settings(max_examples=80, deadline=None)
    @given(
        provider=st.sampled_from([ComputeProvider.MODAL, ComputeProvider.PRIME]),
        attempt_specs=st.lists(
            st.tuples(
                st.booleans(),  # deploy_allocates
                st.booleans(),  # deploy_succeeds
                st.booleans(),  # warmup_succeeds
                st.booleans(),  # stop_succeeds
            ),
            min_size=1,
            max_size=3,
        ),
        cancel_phase=st.sampled_from(["none", "before_alloc", "after_alloc"]),
    )
    def test_lifecycle_never_orphans_billing_resource_or_retries_after_failed_cleanup(
        self,
        provider: ComputeProvider,
        attempt_specs: list[tuple[bool, bool, bool, bool]],
        cancel_phase: str,
    ) -> None:
        live_resources: dict[str, str] = {}  # rid -> app_name
        cancelled_flag = False
        attempt_cursor = -1

        def _deploy(config: DeploymentConfig):
            nonlocal attempt_cursor, cancelled_flag
            attempt_cursor += 1
            allocates, dep_ok, _warm_ok, _stop_ok = attempt_specs[attempt_cursor]
            if cancel_phase == "before_alloc":
                cancelled_flag = True
            yield LogEvent(line=f"deploy attempt {attempt_cursor}")
            rid = f"res-{attempt_cursor}"
            if allocates:
                live_resources[rid] = config.app_name or f"app-{attempt_cursor}"
                yield ResourceAllocatedEvent(app_id=rid)
            if cancel_phase == "after_alloc":
                cancelled_flag = True
            if dep_ok:
                endpoint = EndpointInfo(
                    name=config.app_name or f"app-{attempt_cursor}",
                    app_id=rid if allocates else "",
                    web_url="https://example.test",
                )
                yield OperationCompleteEvent(operation=OperationType.DEPLOY, success=True, data=endpoint)
            else:
                yield OperationCompleteEvent(operation=OperationType.DEPLOY, success=False, detail="deploy boom")

        def _warmup(*_args: object, **_kwargs: object) -> list[BaseEvent]:
            _, _, warm_ok, _ = attempt_specs[attempt_cursor]
            return [
                OperationCompleteEvent(
                    operation=OperationType.WARMUP,
                    success=warm_ok,
                    detail="" if warm_ok else "warmup failed",
                )
            ]

        def _stop_app(
            _backend: object,
            app_name: str | None = None,
            app_id: str | None = None,
            **_kwargs: object,
        ) -> list[BaseEvent]:
            _, _, _, stop_ok = attempt_specs[attempt_cursor]
            if stop_ok:
                if app_id and app_id in live_resources:
                    live_resources.pop(app_id, None)
                elif app_name:
                    for rid, name in list(live_resources.items()):
                        if name == app_name:
                            live_resources.pop(rid, None)
                return [OperationCompleteEvent(operation=OperationType.STOP, success=True)]
            return [OperationCompleteEvent(operation=OperationType.STOP, success=False, detail="destroy 500")]

        attempts = [LifecycleAttempt(config=_cfg(f"app-{i}", provider=provider)) for i in range(len(attempt_specs))]
        orch = SimpleNamespace(deploy=_deploy, warmup=_warmup, stop_app=_stop_app)
        result = run_lifecycle(
            orch,
            attempts,
            options=LifecycleOptions(warmup_enabled=True, verify_tool_calls=False),
            callbacks=LifecycleCallbacks(is_cancelled=lambda: cancelled_flag),
        )

        # Invariant 1: A failed cleanup MUST strictly prevent advancing to any subsequent attempt.
        for idx, outcome in enumerate(result.attempts):
            if outcome.cleanup == CleanupDisposition.FAILED:
                self.assertFalse(outcome.retry_allowed)
                self.assertEqual(idx, len(result.attempts) - 1)

        # Invariant 2: No silent billing orphan — every unstopped allocated resource must either
        # be the published winning deployment OR be explicitly flagged as cleanup FAILED/UNKNOWN.
        if result.succeeded:
            self.assertLessEqual(len(live_resources), 1)
        elif live_resources:
            failed_cleanups = [
                o for o in result.attempts if o.cleanup in {CleanupDisposition.FAILED, CleanupDisposition.UNKNOWN}
            ]
            self.assertTrue(
                failed_cleanups,
                f"Silent billing orphan(s) {live_resources} with outcomes {result.attempts}",
            )


if __name__ == "__main__":
    unittest.main()
