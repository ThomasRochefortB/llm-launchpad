"""Tests for the zero-account local provider, multi-GPU BYO-SSH, and doctor integration."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import typer

from llm_launchpad import Launchpad
from llm_launchpad.cli.up import run_down_command
from llm_launchpad.core import doctor as doctor_module
from llm_launchpad.core.doctor import doctor_exit_code, run_doctor_checks
from llm_launchpad.core.hf_auth import HuggingFaceAuthStatus
from llm_launchpad.core.provider_readiness import ProviderReadiness, ProviderReadinessStage
from llm_launchpad.engines.parsers import ParserRecommendation
from llm_launchpad.engines.sizer import ModelInspection, rank_placements
from llm_launchpad.engines.spec import DeploySpec, SshHostConfig
from llm_launchpad.gateway.server import default_budget_exceeded_handler
from llm_launchpad.gateway.store import GatewayRoute, GatewayStore
from llm_launchpad.protocol.enums import BackendType, ComputeProvider
from llm_launchpad.providers.local_host import (
    LocalComputeInfo,
    LocalDeploymentRecord,
    _is_pid_running,
    _local_container_failure,
    _local_process_identity,
    deploy_local_host,
    list_local_deployments,
    logs_local_deployment,
    probe_local_compute,
    stop_local_deployment,
)
from llm_launchpad.providers.ssh_host import (
    deploy_ssh_host,
    logs_ssh_host_deployment,
)


def _missing(provider: ComputeProvider) -> ProviderReadiness:
    return ProviderReadiness(provider=provider, stage=ProviderReadinessStage.MISSING_CREDENTIALS, detail="missing")


class LocalProviderTests(unittest.TestCase):
    def test_local_docker_auth_failure_removes_container_without_writing_secrets(self) -> None:
        spec = DeploySpec(repo_id="test/model", alias="private", verify_tools=False)
        inspection = ModelInspection(
            repo_id=spec.repo_id, engine=BackendType.VLLM, quant=None, weights_gib=3,
            kv_and_overhead_gib=1, vision_supported=False, vision_enabled=False,
        )
        compute = LocalComputeInfo(accelerator="RTX 4090", count=1, per_device_vram_gib=24, runner="docker", has_nvidia=True)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("llm_launchpad.providers.local_host.settings_dir", return_value=Path(tmp)),
            patch("llm_launchpad.providers.local_host.shutil.which", return_value="docker"),
            patch("llm_launchpad.providers.local_host.subprocess.run", return_value=MagicMock(returncode=0)) as run,
            patch("huggingface_hub.get_token", return_value="fixture-token"),
            patch("llm_launchpad.providers.ssh_driver.requests.Session.get", return_value=MagicMock(status_code=200)),
            patch("llm_launchpad.providers.ssh_driver.requests.Session.post", return_value=MagicMock(status_code=200)),
        ):
            with self.assertRaisesRegex(RuntimeError, "anonymous inference"):
                deploy_local_host(
                    spec=spec, inspection=inspection, compute=compute,
                    state_path=Path(tmp) / "state.json", logs_dir=Path(tmp) / "logs",
                )
            launch = next(call for call in run.call_args_list if call.args[0][1] == "run")
            self.assertEqual(launch.kwargs["env"]["HF_TOKEN"], "fixture-token")
            self.assertNotIn("fixture-token", " ".join(launch.args[0]))
            self.assertNotIn(launch.kwargs["env"]["VLLM_API_KEY"], " ".join(launch.args[0]))
            self.assertNotIn("--env-file", launch.args[0])
            self.assertFalse((Path(tmp) / "local_env").exists())
            self.assertEqual(run.call_args.args[0][1:3], ["rm", "-f"])

    def test_probe_local_compute_detects_nvidia_and_apple_silicon(self) -> None:
        fake_nvidia = "0, NVIDIA GeForce RTX 4090, 24576, 512, 24064, 0000:01:00.0\n"
        with (
            patch("llm_launchpad.providers.local_host.shutil.which", side_effect=lambda b: f"/usr/bin/{b}" if b in {"nvidia-smi", "llama-server"} else None),
            patch("llm_launchpad.providers.local_host.subprocess.run", return_value=MagicMock(returncode=0, stdout=fake_nvidia)),
        ):
            info = probe_local_compute()
        assert info is not None
        self.assertTrue(info.runnable)
        self.assertTrue(info.has_nvidia)
        self.assertEqual(info.runner, "llama-server")
        self.assertEqual(info.count, 1)

        # Apple Silicon fallback when nvidia-smi absent
        with (
            patch("llm_launchpad.providers.local_host.shutil.which", side_effect=lambda b: "/opt/homebrew/bin/llama-server" if b == "llama-server" else None),
            patch("llm_launchpad.providers.local_host.sys.platform", "darwin"),
            patch("llm_launchpad.providers.local_host.platform.machine", return_value="arm64"),
            patch("llm_launchpad.providers.local_host.subprocess.run", return_value=MagicMock(returncode=0, stdout=str(64 * 1024**3))),
        ):
            mac = probe_local_compute()
        assert mac is not None
        self.assertTrue(mac.has_apple_silicon)
        self.assertAlmostEqual(mac.per_device_vram_gib, 44.8, places=1)
        self.assertEqual(mac.runner, "llama-server")

    def test_rank_placements_prefers_local_when_it_fits_and_bursts_to_cloud_when_too_large(self) -> None:
        small_spec = DeploySpec(repo_id="unsloth/Qwen3-8B-GGUF", engine="llamacpp")
        small_insp = ModelInspection(
            repo_id=small_spec.repo_id,
            engine=BackendType.LLAMACPP,
            quant="Q4_K_M",
            weights_gib=5.0,
            kv_and_overhead_gib=2.5,
            vision_supported=False,
            vision_enabled=False,
        )
        ranked_small = rank_placements(
            small_spec,
            small_insp,
            local_gpu=("RTX 4090", 1, 24.0),
            modal_prices={"L4": 0.80},
        )
        self.assertEqual(ranked_small[0].provider, "local")
        self.assertEqual(ranked_small[0].hourly_cost_usd, 0.0)

        # Huge model bursts to Modal when local 24 GiB is insufficient
        big_spec = DeploySpec(repo_id="Qwen/Qwen3-72B-FP8", engine="vllm")
        big_insp = ModelInspection(
            repo_id=big_spec.repo_id,
            engine=BackendType.VLLM,
            quant=None,
            weights_gib=68.0,
            kv_and_overhead_gib=12.0,
            vision_supported=False,
            vision_enabled=False,
        )
        ranked_big = rank_placements(
            big_spec,
            big_insp,
            local_gpu=("RTX 4090", 1, 24.0),
            modal_prices={"H100": 3.95, "B200": 6.25},
        )
        self.assertTrue(all(p.provider != "local" for p in ranked_big))
        self.assertEqual(ranked_big[0].provider, "modal")

    def test_deploy_logs_and_stop_local_llama_server(self) -> None:
        spec = DeploySpec(repo_id="unsloth/Qwen3-4B-GGUF", alias="local-qwen", verify_tools=False, gpu_ids="0")
        insp = ModelInspection(
            repo_id=spec.repo_id,
            engine=BackendType.LLAMACPP,
            quant="Q4_K_M",
            weights_gib=2.6,
            kv_and_overhead_gib=1.2,
            vision_supported=False,
            vision_enabled=False,
        )
        compute = LocalComputeInfo(accelerator="RTX 4090", count=1, per_device_vram_gib=24.0, runner="llama-server", has_nvidia=True)
        captured_cmd: list[str] = []
        captured_env: dict[str, str] = {}

        def _fake_popen(cmd: list[str], *, env: dict[str, str], stdout: object, **_kwargs: object) -> MagicMock:
            captured_cmd.extend(cmd)
            captured_env.update(env)
            if hasattr(stdout, "write"):
                stdout.write(b"llama-server ready\n")  # ty: ignore[not-callable]
            proc = MagicMock(pid=999999)
            proc.poll.return_value = None
            return proc

        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "local_deployments.json"
            logs_dir = Path(tmp) / "logs"
            with (
                patch("llm_launchpad.providers.local_host.shutil.which", side_effect=lambda b: "/usr/bin/llama-server" if b == "llama-server" else None),
                patch("llm_launchpad.providers.local_host.subprocess.Popen", side_effect=_fake_popen),
                patch("llm_launchpad.providers.local_host._wait_local_ready", return_value=True),
            ):
                ep = deploy_local_host(
                    spec=spec,
                    inspection=insp,
                    compute=compute,
                    state_path=state_path,
                    logs_dir=logs_dir,
                )
            self.assertEqual(ep.instance_name, "local-qwen")
            self.assertEqual(ep.hourly_cost_usd, 0.0)
            self.assertEqual(captured_env.get("CUDA_VISIBLE_DEVICES"), "0")
            # Secret API key must pass via env, never argv
            self.assertTrue(captured_env.get("LLAMA_API_KEY"))
            self.assertNotIn(captured_env["LLAMA_API_KEY"], " ".join(captured_cmd))
            self.assertEqual(len(list_local_deployments(state_path)), 1)
            self.assertIn("llama-server ready", logs_local_deployment("local-qwen", state_path=state_path))

            with patch("llm_launchpad.providers.local_host._is_pid_running", return_value=False):
                self.assertTrue(stop_local_deployment("local-qwen", state_path=state_path))
            self.assertEqual(list_local_deployments(state_path), [])

    def test_stop_local_deployment_retains_record_when_docker_stop_fails(self) -> None:
        record = LocalDeploymentRecord(
            alias="local-docker",
            runner="docker",
            pid=None,
            container_name="llm-launchpad-local-local-docker",
            local_port=18080,
            endpoint_api_key="key",
            model_id="local-docker",
            repo_id="test/model",
            backend="vllm",
            gpu_summary="1x RTX 4090",
            log_path="",
            started_at=1.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "local_deployments.json"
            state_path.write_text(json.dumps({"entries": {"local-docker": record.to_dict()}}), encoding="utf-8")
            failed = MagicMock(returncode=1, stdout="", stderr="permission denied")
            with (
                patch("llm_launchpad.providers.local_host.shutil.which", return_value="/usr/bin/docker"),
                patch("llm_launchpad.providers.local_host.subprocess.run", return_value=failed),
            ):
                with self.assertRaisesRegex(RuntimeError, "Failed to stop local container"):
                    stop_local_deployment("local-docker", state_path=state_path)
            self.assertEqual([rec.alias for rec in list_local_deployments(state_path)], ["local-docker"])

            # Docker reporting that an exited --rm container is already gone is
            # confirmed absence, so a retry removes the stale record.
            absent = MagicMock(
                returncode=1,
                stdout="",
                stderr="Error response from daemon: No such container: llm-launchpad-local-local-docker",
            )
            with (
                patch("llm_launchpad.providers.local_host.shutil.which", return_value="/usr/bin/docker"),
                patch("llm_launchpad.providers.local_host.subprocess.run", return_value=absent),
            ):
                self.assertTrue(stop_local_deployment("local-docker", state_path=state_path))
            self.assertEqual(list_local_deployments(state_path), [])

    def test_stop_local_deployment_retains_record_when_process_stop_fails(self) -> None:
        record = LocalDeploymentRecord(
            alias="local-native",
            runner="llama-server",
            pid=424242,
            container_name=None,
            local_port=18081,
            endpoint_api_key="key",
            model_id="local-native",
            repo_id="test/model",
            backend="llamacpp",
            gpu_summary="1x Apple Silicon",
            log_path="",
            started_at=1.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "local_deployments.json"
            state_path.write_text(json.dumps({"entries": {"local-native": record.to_dict()}}), encoding="utf-8")
            with (
                patch("llm_launchpad.providers.local_host._is_pid_running", return_value=True),
                patch(
                    "llm_launchpad.providers.local_host._process_argv",
                    return_value=("/usr/bin/llama-server", "-hf", "test/model"),
                ),
                patch("llm_launchpad.providers.local_host.os.kill", side_effect=OSError("operation not permitted")),
            ):
                with self.assertRaisesRegex(RuntimeError, "Failed to stop local process"):
                    stop_local_deployment("local-native", state_path=state_path)
            self.assertEqual([rec.alias for rec in list_local_deployments(state_path)], ["local-native"])

    def test_stop_local_deployment_does_not_kill_recycled_unrelated_pid(self) -> None:
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            self.assertIsNone(proc.poll())
            record = LocalDeploymentRecord(
                alias="stale-native",
                runner="llama-server",
                pid=proc.pid,
                container_name=None,
                local_port=18082,
                endpoint_api_key="key",
                model_id="stale-native",
                repo_id="test/model",
                backend="llamacpp",
                gpu_summary="1x Apple Silicon",
                log_path="",
                started_at=1.0,
            )
            with tempfile.TemporaryDirectory() as tmp:
                state_path = Path(tmp) / "local_deployments.json"
                state_path.write_text(
                    json.dumps({"entries": {"stale-native": record.to_dict()}}),
                    encoding="utf-8",
                )
                self.assertTrue(stop_local_deployment("stale-native", state_path=state_path))
                self.assertEqual(list_local_deployments(state_path), [])
            # The unrelated process must still be alive after the stale record is pruned.
            self.assertIsNone(proc.poll())
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def test_stop_local_deployment_does_not_kill_python_process_with_llama_server_arg(self) -> None:
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)", "llama-server"]
        )
        try:
            self.assertIsNone(proc.poll())
            record = LocalDeploymentRecord(
                alias="tricky-native",
                runner="llama-server",
                pid=proc.pid,
                container_name=None,
                local_port=18083,
                endpoint_api_key="key",
                model_id="tricky-native",
                repo_id="test/model",
                backend="llamacpp",
                gpu_summary="1x Apple Silicon",
                log_path="",
                started_at=1.0,
            )
            with tempfile.TemporaryDirectory() as tmp:
                state_path = Path(tmp) / "local_deployments.json"
                state_path.write_text(
                    json.dumps({"entries": {"tricky-native": record.to_dict()}}),
                    encoding="utf-8",
                )
                self.assertTrue(stop_local_deployment("tricky-native", state_path=state_path))
                self.assertEqual(list_local_deployments(state_path), [])
            # A trailing "llama-server" argument must not make the python process match.
            self.assertIsNone(proc.poll())
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def test_local_process_identity_matches_executable_or_python_module_target(self) -> None:
        record = LocalDeploymentRecord(
            alias="ident",
            runner="llama-server",
            pid=12345,
            container_name=None,
            local_port=18084,
            endpoint_api_key="key",
            model_id="ident",
            repo_id="test/model",
            backend="llamacpp",
            gpu_summary="1x Apple Silicon",
            log_path="",
            started_at=1.0,
        )
        with patch(
            "llm_launchpad.providers.local_host._process_argv",
            return_value=("/opt/homebrew/bin/llama-server", "-hf", "test/model"),
        ):
            self.assertTrue(_local_process_identity(record))
        with patch(
            "llm_launchpad.providers.local_host._process_argv",
            return_value=(sys.executable, "-c", "import time; time.sleep(30)", "llama-server"),
        ):
            self.assertFalse(_local_process_identity(record))

        vllm_record = LocalDeploymentRecord(
            alias="vllm-ident",
            runner="vllm",
            pid=12345,
            container_name=None,
            local_port=18085,
            endpoint_api_key="key",
            model_id="vllm-ident",
            repo_id="test/model",
            backend="vllm",
            gpu_summary="1x RTX 4090",
            log_path="",
            started_at=1.0,
        )
        with patch(
            "llm_launchpad.providers.local_host._process_argv",
            return_value=(sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--port", "8000"),
        ):
            self.assertTrue(_local_process_identity(vllm_record))
        with patch(
            "llm_launchpad.providers.local_host._process_argv",
            return_value=(sys.executable, "script.py", "-m", "vllm.entrypoints.openai.api_server"),
        ):
            self.assertFalse(_local_process_identity(vllm_record))

    def test_is_pid_running_treats_zombie_as_not_running(self) -> None:
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and _is_pid_running(child.pid):
                time.sleep(0.05)
            self.assertFalse(_is_pid_running(child.pid))
        finally:
            child.wait(timeout=5)

    def test_local_readiness_continues_polling_after_transient_inspect_errors(self) -> None:
        spec = DeploySpec(repo_id="test/model", alias="recovered-local", engine="vllm", verify_tools=False)
        inspection = ModelInspection(
            repo_id=spec.repo_id,
            engine=BackendType.VLLM,
            quant=None,
            weights_gib=3.0,
            kv_and_overhead_gib=1.0,
            vision_supported=False,
            vision_enabled=False,
        )
        compute = LocalComputeInfo(
            accelerator="RTX 4090", count=1, per_device_vram_gib=24, runner="docker", has_nvidia=True
        )
        inspect_calls = 0
        logs_calls = 0

        def _fake_run(cmd: list[str], **_kwargs: object) -> MagicMock:
            nonlocal inspect_calls, logs_calls
            if cmd[1] == "inspect":
                inspect_calls += 1
                if inspect_calls == 1:
                    raise subprocess.TimeoutExpired(cmd, 20)
                if inspect_calls == 2:
                    raise OSError("docker socket unavailable")
                return MagicMock(
                    returncode=1,
                    stdout="",
                    stderr="Cannot connect to the Docker daemon at unix:///var/run/docker.sock",
                )
            if cmd[1] == "logs":
                logs_calls += 1
                return MagicMock(returncode=0, stdout="transient probe", stderr="")
            return MagicMock(returncode=0, stdout="cid\n", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            with (
                patch("llm_launchpad.providers.local_host.settings_dir", return_value=Path(tmp)),
                patch(
                    "llm_launchpad.providers.local_host.shutil.which",
                    side_effect=lambda b: "/usr/bin/docker" if b == "docker" else None,
                ),
                patch("llm_launchpad.providers.local_host.subprocess.run", side_effect=_fake_run),
                patch(
                    "llm_launchpad.providers.local_host.authenticated_endpoint_ready",
                    side_effect=[False, False, False, True],
                ),
                patch("llm_launchpad.providers.local_host.time.sleep", return_value=None),
                patch("huggingface_hub.get_token", return_value=""),
            ):
                endpoint = deploy_local_host(
                    spec=spec,
                    inspection=inspection,
                    compute=compute,
                    state_path=state_path,
                    logs_dir=Path(tmp) / "logs",
                    readiness_timeout_seconds=600,
                )
            self.assertEqual(endpoint.instance_name, "recovered-local")
            self.assertEqual(len(list_local_deployments(state_path)), 1)
        self.assertEqual(inspect_calls, 3)
        self.assertEqual(logs_calls, 0)

    def test_local_docker_readiness_fails_fast_with_logs_and_exit_status(self) -> None:
        spec = DeploySpec(repo_id="test/model", alias="dead-local", engine="vllm", verify_tools=False)
        inspection = ModelInspection(
            repo_id=spec.repo_id,
            engine=BackendType.VLLM,
            quant=None,
            weights_gib=3.0,
            kv_and_overhead_gib=1.0,
            vision_supported=False,
            vision_enabled=False,
        )
        compute = LocalComputeInfo(
            accelerator="RTX 4090", count=1, per_device_vram_gib=24, runner="docker", has_nvidia=True
        )
        seen_commands: list[list[str]] = []

        def _fake_run(cmd: list[str], **_kwargs: object) -> MagicMock:
            seen_commands.append(cmd)
            if cmd[1] == "inspect":
                return MagicMock(returncode=0, stdout="exited|137\n", stderr="")
            if cmd[1] == "logs":
                return MagicMock(returncode=0, stdout="CUDA out of memory\n", stderr="")
            return MagicMock(returncode=0, stdout="cid\n", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch("llm_launchpad.providers.local_host.settings_dir", return_value=Path(tmp)),
                patch("llm_launchpad.providers.local_host.shutil.which", side_effect=lambda b: "/usr/bin/docker" if b == "docker" else None),
                patch("llm_launchpad.providers.local_host.subprocess.run", side_effect=_fake_run),
                patch("llm_launchpad.providers.local_host.authenticated_endpoint_ready", return_value=False),
                patch("llm_launchpad.providers.local_host.time.sleep", side_effect=AssertionError("readiness waited instead of failing fast")),
                patch("huggingface_hub.get_token", return_value=""),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    deploy_local_host(
                        spec=spec,
                        inspection=inspection,
                        compute=compute,
                        state_path=Path(tmp) / "state.json",
                        logs_dir=Path(tmp) / "logs",
                        readiness_timeout_seconds=600,
                    )
        message = str(ctx.exception)
        self.assertIn("exit code 137", message)
        self.assertIn("CUDA out of memory", message)
        self.assertTrue(any(cmd[1] == "inspect" for cmd in seen_commands))
        self.assertTrue(any(cmd[1] == "logs" for cmd in seen_commands))

    def test_local_liveness_failure_only_for_terminal_or_missing_container(self) -> None:
        with patch(
            "llm_launchpad.providers.local_host.subprocess.run",
            return_value=MagicMock(
                returncode=1,
                stdout="",
                stderr="Error response from daemon: No such container: c",
            ),
        ):
            missing = _local_container_failure("/usr/bin/docker", "c")
        self.assertIsNotNone(missing)
        self.assertIn("No such container", missing or "")

        with patch(
            "llm_launchpad.providers.local_host.subprocess.run",
            return_value=MagicMock(
                returncode=1,
                stdout="",
                stderr="Cannot connect to the Docker daemon at unix:///var/run/docker.sock",
            ),
        ):
            self.assertIsNone(_local_container_failure("/usr/bin/docker", "c"))

        with patch(
            "llm_launchpad.providers.local_host.subprocess.run",
            return_value=MagicMock(returncode=0, stdout="running|0\n", stderr=""),
        ):
            self.assertIsNone(_local_container_failure("/usr/bin/docker", "c"))

        with patch(
            "llm_launchpad.providers.local_host.subprocess.run",
            side_effect=[
                MagicMock(returncode=0, stdout="exited|137\n", stderr=""),
                MagicMock(returncode=0, stdout="OOM killed\n", stderr=""),
            ],
        ):
            exited = _local_container_failure("/usr/bin/docker", "c")
        self.assertIsNotNone(exited)
        self.assertIn("exit code 137", exited or "")
        self.assertIn("OOM killed", exited or "")


class MultiGpuSshAndDoctorTests(unittest.TestCase):
    def test_ssh_host_supports_gpu_ids_non_colliding_remote_ports_and_logs(self) -> None:
        host_cfg = SshHostConfig(name="rig", target="dev@10.0.0.9", remote_port=8000)
        insp = ModelInspection(
            repo_id="Qwen/Qwen3-8B",
            engine=BackendType.VLLM,
            quant=None,
            weights_gib=16.0,
            kv_and_overhead_gib=4.0,
            vision_supported=False,
            vision_enabled=False,
            parsers=ParserRecommendation(tool_call_parser="hermes", family="qwen3"),
            context_tokens=32768,
        )
        fake_gpus = (
            "0, NVIDIA GeForce RTX 4090, 24576, 100, 24476, 0000:01:00.0\n"
            "1, NVIDIA GeForce RTX 4090, 24576, 100, 24476, 0000:02:00.0\n"
        )
        seen_cmds: list[str] = []

        def _fake_run(cmd: list[str], **_kwargs: object) -> MagicMock:
            joined = " ".join(cmd)
            seen_cmds.append(joined)
            if "nvidia-smi" in joined:
                return MagicMock(returncode=0, stdout=fake_gpus, stderr="")
            if "docker logs" in joined:
                return MagicMock(returncode=0, stdout="vllm serving ok\n", stderr="")
            return MagicMock(returncode=0, stdout="cid\n", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "ssh.json"
            ctrl_root = Path(tmp) / "tunnels"
            with (
                patch("llm_launchpad.providers.ssh_driver.subprocess.run", side_effect=_fake_run),
                patch("llm_launchpad.providers.ssh_host._wait_endpoint_ready", return_value=True),
            ):
                deploy_ssh_host(
                    host_cfg,
                    spec=DeploySpec(repo_id="Qwen/Qwen3-8B", alias="m1", engine="vllm", gpu_ids="0", verify_tools=False),
                    inspection=insp,
                    state_path=state_path,
                    control_root=ctrl_root,
                )
                deploy_ssh_host(
                    host_cfg,
                    spec=DeploySpec(repo_id="Qwen/Qwen3-8B", alias="m2", engine="vllm", gpu_ids="1", verify_tools=False),
                    inspection=insp,
                    state_path=state_path,
                    control_root=ctrl_root,
                )
                logs_text = logs_ssh_host_deployment("m2", state_path=state_path, control_root=ctrl_root)

            self.assertIn("vllm serving ok", logs_text)
            all_cmds = "\n".join(seen_cmds)
            self.assertIn("--gpus device=0", all_cmds)
            self.assertIn("--gpus device=1", all_cmds)
            self.assertIn("127.0.0.1:8000:8000", all_cmds)
            self.assertIn("127.0.0.1:8001:8000", all_cmds)

    def test_doctor_accepts_byo_ssh_manifest_without_cloud_accounts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "launchpad.toml"
            manifest_path.write_text("[providers.ssh.home-rig]\nhost = 'dev@10.0.0.5'\n", encoding="utf-8")
            with (
                patch.object(doctor_module, "check_modal_readiness", return_value=_missing(ComputeProvider.MODAL)),
                patch.object(doctor_module, "check_prime_readiness", return_value=_missing(ComputeProvider.PRIME)),
                patch.object(doctor_module, "check_vast_readiness", return_value=_missing(ComputeProvider.VAST)),
                patch.object(
                    doctor_module,
                    "get_huggingface_auth_status",
                    return_value=HuggingFaceAuthStatus(authenticated=True, username="dev"),
                ),
                patch("llm_launchpad.engines.spec.GLOBAL_MANIFEST_PATH", manifest_path),
                patch("llm_launchpad.providers.local_host.probe_local_compute", return_value=None),
            ):
                checks = run_doctor_checks(settings_dir=Path(tmp))
            comp = next(c for c in checks if c.name == "Compute provider")
            self.assertTrue(comp.ok)
            self.assertIn("BYO-SSH", comp.detail)
            self.assertEqual(doctor_exit_code(checks), 0)


class StopCallerReliabilityTests(unittest.TestCase):
    def _store_with_route(self, tmp: str, provider: str) -> tuple[GatewayStore, GatewayRoute]:
        store = GatewayStore(Path(tmp) / "gateway.db")
        route = GatewayRoute(
            alias=f"{provider}-one",
            app_name=f"app-{provider}",
            provider=provider,
            backend="llamacpp",
            resource_id="res",
            upstream_url="http://127.0.0.1:18080",
            model_id=f"{provider}-one",
        )
        store.upsert_route(route)
        return store, route

    def test_launchpad_down_does_not_mark_route_stopped_when_local_or_ssh_stop_fails(self) -> None:
        targets = {
            "local": "llm_launchpad.providers.local_host.stop_local_deployment",
            "ssh": "llm_launchpad.providers.ssh_host.stop_ssh_host_deployment",
        }
        for provider, target in targets.items():
            with self.subTest(provider=provider), tempfile.TemporaryDirectory() as tmp:
                store, route = self._store_with_route(tmp, provider)
                launchpad = Launchpad(MagicMock(), gateway_store=store)
                with (
                    patch("llm_launchpad.gateway.store.load_connection_entries", return_value={}),
                    patch("llm_launchpad.api.remove_connection") as remove_connection,
                    patch(target, side_effect=RuntimeError("teardown failed")),
                ):
                    with self.assertRaisesRegex(RuntimeError, "teardown failed"):
                        launchpad.down(route.alias)
                still = store.get_route(route.alias)
                assert still is not None
                self.assertTrue(still.active)
                remove_connection.assert_not_called()

                with (
                    patch("llm_launchpad.gateway.store.load_connection_entries", return_value={}),
                    patch("llm_launchpad.api.remove_connection") as remove_connection,
                    patch(target, return_value=False),
                ):
                    with self.assertRaisesRegex(RuntimeError, "Could not stop"):
                        launchpad.down(route.alias)
                still = store.get_route(route.alias)
                assert still is not None
                self.assertTrue(still.active)
                remove_connection.assert_not_called()

                with (
                    patch("llm_launchpad.gateway.store.load_connection_entries", return_value={}),
                    patch("llm_launchpad.api.remove_connection") as remove_connection,
                    patch(target, return_value=True),
                ):
                    launchpad.down(route.alias)
                stopped = store.get_route(route.alias)
                assert stopped is not None
                self.assertFalse(stopped.active)
                remove_connection.assert_called_once_with(route.app_name)

    def test_cli_down_does_not_mark_route_stopped_when_local_or_ssh_stop_fails(self) -> None:
        targets = {
            "local": "llm_launchpad.providers.local_host.stop_local_deployment",
            "ssh": "llm_launchpad.providers.ssh_host.stop_ssh_host_deployment",
        }
        for provider, target in targets.items():
            with self.subTest(provider=provider), tempfile.TemporaryDirectory() as tmp:
                store, route = self._store_with_route(tmp, provider)
                with (
                    patch("llm_launchpad.gateway.store.load_connection_entries", return_value={}),
                    patch("llm_launchpad.cli.up.GatewayStore", return_value=store),
                    patch("llm_launchpad.cli.up.remove_connection") as remove_connection,
                    patch(target, side_effect=RuntimeError("teardown failed")),
                ):
                    with self.assertRaises(typer.Exit) as failed_exit:
                        run_down_command(route.alias, yes=True)
                self.assertEqual(failed_exit.exception.exit_code, 1)
                still = store.get_route(route.alias)
                assert still is not None
                self.assertTrue(still.active)
                remove_connection.assert_not_called()

                with (
                    patch("llm_launchpad.gateway.store.load_connection_entries", return_value={}),
                    patch("llm_launchpad.cli.up.GatewayStore", return_value=store),
                    patch("llm_launchpad.cli.up.remove_connection") as remove_connection,
                    patch(target, return_value=False),
                ):
                    with self.assertRaises(typer.Exit) as missing_exit:
                        run_down_command(route.alias, yes=True)
                self.assertEqual(missing_exit.exception.exit_code, 1)
                still = store.get_route(route.alias)
                assert still is not None
                self.assertTrue(still.active)
                remove_connection.assert_not_called()

    def test_gateway_budget_teardown_fails_when_managed_stop_returns_false(self) -> None:
        route = GatewayRoute(
            alias="local-one",
            provider="local",
            upstream_url="http://127.0.0.1:18080",
            model_id="local-one",
        )
        with patch("llm_launchpad.providers.local_host.stop_local_deployment", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "Could not stop local"):
                asyncio.run(default_budget_exceeded_handler(route))
        ssh_route = GatewayRoute(
            alias="ssh-one",
            provider="ssh",
            upstream_url="http://127.0.0.1:18081",
            model_id="ssh-one",
        )
        with patch("llm_launchpad.providers.ssh_host.stop_ssh_host_deployment", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "Could not stop SSH"):
                asyncio.run(default_budget_exceeded_handler(ssh_route))


if __name__ == "__main__":
    unittest.main()
