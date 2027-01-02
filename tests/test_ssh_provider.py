"""Tests for shared SshContainerDriver and BYO-SSH GPU host provider."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from llm_launchpad.engines.parsers import ParserRecommendation
from llm_launchpad.engines.sizer import ModelInspection
from llm_launchpad.engines.spec import DeploySpec, SshHostConfig
from llm_launchpad.protocol.enums import BackendType
from llm_launchpad.protocol.models import GgufArtifact
from llm_launchpad.providers.ssh_driver import SshContainerDriver, SshDriverError, SshTarget
from llm_launchpad.providers.ssh_host import (
    SshDeploymentRecord,
    _ssh_container_failure,
    deploy_ssh_host,
    list_ssh_host_deployments,
    reconnect_ssh_host_tunnel,
    stop_ssh_host_deployment,
)


class SshDriverAndHostTests(unittest.TestCase):
    def test_start_container_sends_secrets_over_stdin_without_a_file(self) -> None:
        driver = SshContainerDriver(SshTarget(target="dev@gpu-box", port=2222))
        seen: list[tuple[list[str], str | None]] = []

        def _fake_run(cmd: list[str], *, input: str | None = None, **_kwargs: object) -> MagicMock:
            seen.append((cmd, input))
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("llm_launchpad.providers.ssh_driver.subprocess.run", side_effect=_fake_run):
            driver.start_container(
                container_name="test", image="test", environment={"VLLM_API_KEY": "top-secret-123"},
                volumes=[], remote_bind_port=8000,
            )

        self.assertEqual(len(seen), 1)
        cmd, stdin_data = seen[0]
        self.assertNotIn("top-secret-123", " ".join(cmd))
        self.assertIn("--env VLLM_API_KEY", cmd[-1])
        self.assertNotIn("runtime.env", cmd[-1])
        self.assertEqual(stdin_data, "top-secret-123\n")

    def test_deploy_reconnect_and_stop_byo_ssh_host(self) -> None:
        host_cfg = SshHostConfig(
            name="lab",
            target="dev@10.0.0.5",
            port=22,
            cache_dir="/data/cache",
        )
        spec = DeploySpec(
            repo_id="Qwen/Qwen3-Coder-30B-A3B-Instruct",
            alias="coder",
            engine="vllm",
            verify_tools=False,
        )
        inspection = ModelInspection(
            repo_id=spec.repo_id,
            engine=BackendType.VLLM,
            quant=None,
            weights_gib=20.0,
            kv_and_overhead_gib=6.0,
            vision_supported=False,
            vision_enabled=False,
            parsers=ParserRecommendation(tool_call_parser="qwen3_xml", family="qwen3-coder"),
            context_tokens=32768,
        )

        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "ssh_deployments.json"
            ctrl_root = Path(tmp) / "tunnels"
            fake_gpu = "0, NVIDIA GeForce RTX 5090, 32768, 128, 32640, 0000:01:00.0\n"

            def _fake_subproc(cmd: list[str], **_kwargs: object) -> MagicMock:
                joined = " ".join(cmd)
                if "nvidia-smi" in joined:
                    return MagicMock(returncode=0, stdout=fake_gpu, stderr="")
                return MagicMock(returncode=0, stdout="container123\n", stderr="")

            with (
                patch("llm_launchpad.providers.ssh_driver.subprocess.run", side_effect=_fake_subproc),
                patch("llm_launchpad.providers.ssh_host._wait_endpoint_ready", return_value=True),
                patch("llm_launchpad.providers.ssh_host.is_loopback_port_open", return_value=False),
            ):
                ep = deploy_ssh_host(
                    host_cfg,
                    spec=spec,
                    inspection=inspection,
                    state_path=state_path,
                    control_root=ctrl_root,
                )
                self.assertEqual(ep.instance_name, "coder")
                self.assertEqual(ep.hourly_cost_usd, 0.0)
                self.assertEqual(len(list_ssh_host_deployments(state_path)), 1)

                healed = reconnect_ssh_host_tunnel("coder", state_path=state_path, control_root=ctrl_root)
                self.assertEqual(healed, ep.web_url)

                stopped = stop_ssh_host_deployment("coder", state_path=state_path, control_root=ctrl_root)
                self.assertTrue(stopped)
                self.assertEqual(list_ssh_host_deployments(state_path), [])

    def _record(self, alias: str = "coder") -> SshDeploymentRecord:
        return SshDeploymentRecord(
            alias=alias,
            host_name="lab",
            target="dev@10.0.0.5",
            port=22,
            identity_file=None,
            cache_dir="/data/cache",
            docker_bin="docker",
            container_name=f"llm-launchpad-{alias}",
            local_port=18080,
            remote_port=8000,
            endpoint_api_key="key",
            model_id=alias,
            repo_id="Qwen/Qwen3-8B",
            backend="vllm",
            gpu_summary="1x RTX 4090",
            started_at=1.0,
        )

    def test_stop_ssh_deployment_retains_record_when_remote_stop_or_tunnel_close_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "ssh.json"
            ctrl_root = Path(tmp) / "tunnels"
            state_path.write_text(json.dumps({"entries": {"coder": self._record().to_dict()}}), encoding="utf-8")

            stop_failed = MagicMock()
            stop_failed.stop_container.side_effect = RuntimeError("remote stop failed")
            with patch("llm_launchpad.providers.ssh_host._driver_for", return_value=stop_failed):
                with self.assertRaisesRegex(RuntimeError, "remote stop failed"):
                    stop_ssh_host_deployment("coder", state_path=state_path, control_root=ctrl_root)
            self.assertEqual([rec.alias for rec in list_ssh_host_deployments(state_path)], ["coder"])
            stop_failed.close_tunnel.assert_called_once()

            tunnel_failed = MagicMock()
            tunnel_failed.close_tunnel.side_effect = RuntimeError("tunnel close failed")
            with patch("llm_launchpad.providers.ssh_host._driver_for", return_value=tunnel_failed):
                with self.assertRaisesRegex(RuntimeError, "tunnel close failed"):
                    stop_ssh_host_deployment("coder", state_path=state_path, control_root=ctrl_root)
            self.assertEqual([rec.alias for rec in list_ssh_host_deployments(state_path)], ["coder"])
            tunnel_failed.stop_container.assert_called_once_with("llm-launchpad-coder")

            succeeded = MagicMock()
            with patch("llm_launchpad.providers.ssh_host._driver_for", return_value=succeeded):
                self.assertTrue(stop_ssh_host_deployment("coder", state_path=state_path, control_root=ctrl_root))
            self.assertEqual(list_ssh_host_deployments(state_path), [])
            succeeded.stop_container.assert_called_once_with("llm-launchpad-coder")
            succeeded.close_tunnel.assert_called_once()

    def test_stop_container_propagates_failures_but_accepts_confirmed_absence(self) -> None:
        driver = SshContainerDriver(SshTarget(target="dev@gpu-box"))
        missing = MagicMock(
            returncode=1,
            stdout="",
            stderr="Error response from daemon: No such container: test\n",
        )
        with patch("llm_launchpad.providers.ssh_driver.subprocess.run", return_value=missing):
            driver.stop_container("test")

        failed = MagicMock(returncode=1, stdout="", stderr="permission denied\n")
        with patch("llm_launchpad.providers.ssh_driver.subprocess.run", return_value=failed):
            with self.assertRaises(SshDriverError):
                driver.stop_container("test")

    def test_ssh_readiness_fails_fast_with_logs_and_exit_status_when_container_exits(self) -> None:
        host_cfg = SshHostConfig(name="lab", target="dev@10.0.0.5", cache_dir="/data/cache")
        spec = DeploySpec(repo_id="Qwen/Qwen3-8B", alias="dead-ssh", engine="vllm", verify_tools=False)
        inspection = ModelInspection(
            repo_id=spec.repo_id,
            engine=BackendType.VLLM,
            quant=None,
            weights_gib=16.0,
            kv_and_overhead_gib=4.0,
            vision_supported=False,
            vision_enabled=False,
            parsers=ParserRecommendation(tool_call_parser="hermes", family="qwen3"),
            context_tokens=32768,
        )
        calls = {"stop": 0, "close": 0}

        class _DeadContainerDriver:
            target = SshTarget(target=host_cfg.target, docker_bin=host_cfg.docker_bin)

            def probe_gpus(self) -> tuple[SimpleNamespace, ...]:
                return (
                    SimpleNamespace(
                        index=0,
                        name="RTX 4090",
                        memory_total_mib=24576,
                        memory_free_mib=24000,
                        memory_free_gib=23.4,
                    ),
                )

            def run(self, command: str, *, timeout: int = 60, input_text: str | None = None) -> str:
                if "inspect" in command:
                    return "exited|137\n"
                return ""

            def start_container(self, **kwargs: object) -> str:
                return "cid"

            def open_tunnel(self, **kwargs: object) -> None:
                return None

            def close_tunnel(self) -> None:
                calls["close"] += 1

            def stop_container(self, name: str) -> None:
                calls["stop"] += 1

            def container_logs(self, name: str, *, tail: int = 80) -> str:
                return "CUDA error: out of memory\n"

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch("llm_launchpad.providers.ssh_host._driver_for", return_value=_DeadContainerDriver()),
                patch("llm_launchpad.providers.ssh_host.authenticated_endpoint_ready", return_value=False),
                patch("llm_launchpad.providers.ssh_host.pick_free_loopback_port", return_value=18080),
                patch(
                    "llm_launchpad.providers.ssh_host.time.sleep",
                    side_effect=AssertionError("readiness waited instead of failing fast"),
                ),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    deploy_ssh_host(
                        host_cfg,
                        spec=spec,
                        inspection=inspection,
                        state_path=Path(tmp) / "ssh.json",
                        control_root=Path(tmp) / "tunnels",
                        readiness_timeout_seconds=900,
                    )
            self.assertIn("exit code 137", str(ctx.exception))
            self.assertIn("CUDA error: out of memory", str(ctx.exception))
            self.assertEqual(list_ssh_host_deployments(Path(tmp) / "ssh.json"), [])
        self.assertEqual(calls, {"stop": 1, "close": 1})

    def test_ssh_liveness_ignores_transient_errors_but_fails_on_terminal_or_missing(self) -> None:
        driver = MagicMock()
        driver.target.docker_bin = "docker"
        driver.container_logs.return_value = "fatal: model load failed\n"

        driver.run.side_effect = SshDriverError("SSH command failed: Connection timed out")
        self.assertIsNone(_ssh_container_failure(driver, "c"))
        driver.run.side_effect = SshDriverError("SSH command failed: permission denied")
        self.assertIsNone(_ssh_container_failure(driver, "c"))
        driver.run.side_effect = SshDriverError(
            "SSH command failed: Error response from daemon: No such container: c"
        )
        missing = _ssh_container_failure(driver, "c")
        self.assertIsNotNone(missing)
        self.assertIn("fatal: model load failed", missing or "")

        driver.run.side_effect = None
        driver.run.return_value = "running|0|false\n"
        self.assertIsNone(_ssh_container_failure(driver, "c"))
        driver.run.return_value = "restarting|1|false\n"
        self.assertIsNone(_ssh_container_failure(driver, "c"))
        driver.run.return_value = ""
        self.assertIsNone(_ssh_container_failure(driver, "c"))
        driver.run.return_value = "exited|137|false\n"
        exited = _ssh_container_failure(driver, "c")
        self.assertIsNotNone(exited)
        self.assertIn("exit code 137", exited or "")
        driver.run.return_value = "dead|1|true\n"
        dead = _ssh_container_failure(driver, "c")
        self.assertIn("OOM killed", dead or "")

    def test_ssh_inspect_command_uses_single_docker_template_braces(self) -> None:
        driver = MagicMock()
        driver.target.docker_bin = "docker"
        driver.run.return_value = "running|0|false\n"
        self.assertIsNone(_ssh_container_failure(driver, "c"))
        command = driver.run.call_args.args[0]
        self.assertEqual(
            command,
            "docker inspect --format "
            "'{{.State.Status}}|{{.State.ExitCode}}|{{.State.OOMKilled}}' c",
        )
        self.assertIn("{{.State.Status}}", command)
        self.assertNotIn("{{{{", command)
        self.assertNotIn("2>&1", command)

    def test_ssh_missing_container_fails_fast_despite_local_stderr_warning(self) -> None:
        driver = SshContainerDriver(SshTarget(target="dev@gpu-box"))
        results = [
            MagicMock(
                returncode=1,
                stdout="Error response from daemon: No such container: c\n",
                stderr="Warning: Permanently added 'dev@gpu-box' (ED25519) to the list of known hosts.\n",
            ),
            MagicMock(returncode=0, stdout="fatal: model load failed\n", stderr=""),
        ]
        with patch("llm_launchpad.providers.ssh_driver.subprocess.run", side_effect=results):
            failure = _ssh_container_failure(driver, "c")
        self.assertIsNotNone(failure)
        self.assertIn("fatal: model load failed", failure or "")

    def test_ssh_readiness_continues_polling_after_transient_probe_errors(self) -> None:
        host_cfg = SshHostConfig(name="lab", target="dev@10.0.0.5", cache_dir="/data/cache")
        spec = DeploySpec(repo_id="Qwen/Qwen3-8B", alias="recovered-ssh", engine="vllm", verify_tools=False)
        inspection = ModelInspection(
            repo_id=spec.repo_id,
            engine=BackendType.VLLM,
            quant=None,
            weights_gib=16.0,
            kv_and_overhead_gib=4.0,
            vision_supported=False,
            vision_enabled=False,
            parsers=ParserRecommendation(tool_call_parser="hermes", family="qwen3"),
            context_tokens=32768,
        )
        inspect_calls = 0
        logs_calls = 0

        class _TransientDriver:
            target = SshTarget(target=host_cfg.target, docker_bin=host_cfg.docker_bin)

            def probe_gpus(self) -> tuple[SimpleNamespace, ...]:
                return (
                    SimpleNamespace(
                        index=0,
                        name="RTX 4090",
                        memory_total_mib=24576,
                        memory_free_mib=24000,
                        memory_free_gib=23.4,
                    ),
                )

            def run(self, command: str, *, timeout: int = 60, input_text: str | None = None) -> str:
                nonlocal inspect_calls
                if "inspect" in command:
                    inspect_calls += 1
                    if inspect_calls == 1:
                        raise SshDriverError("SSH command failed: Connection reset by peer")
                    raise SshDriverError(
                        "SSH command failed: Error response from daemon: "
                        "Cannot connect to the Docker daemon"
                    )
                return ""

            def start_container(self, **kwargs: object) -> str:
                return "cid"

            def open_tunnel(self, **kwargs: object) -> None:
                return None

            def close_tunnel(self) -> None:
                return None

            def stop_container(self, name: str) -> None:
                return None

            def container_logs(self, name: str, *, tail: int = 80) -> str:
                nonlocal logs_calls
                logs_calls += 1
                return "transient probe"

        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "ssh.json"
            with (
                patch("llm_launchpad.providers.ssh_host._driver_for", return_value=_TransientDriver()),
                patch(
                    "llm_launchpad.providers.ssh_host.authenticated_endpoint_ready",
                    side_effect=[False, False, True],
                ),
                patch("llm_launchpad.providers.ssh_host.pick_free_loopback_port", return_value=18080),
                patch("llm_launchpad.providers.ssh_host.time.sleep", return_value=None),
            ):
                endpoint = deploy_ssh_host(
                    host_cfg,
                    spec=spec,
                    inspection=inspection,
                    state_path=state_path,
                    control_root=Path(tmp) / "tunnels",
                    readiness_timeout_seconds=900,
                )
            self.assertEqual(endpoint.instance_name, "recovered-ssh")
            self.assertEqual(len(list_ssh_host_deployments(state_path)), 1)
        self.assertEqual(inspect_calls, 2)
        self.assertEqual(logs_calls, 0)

    def test_ssh_llamacpp_vision_stages_projector_and_passes_mmproj(self) -> None:
        host_cfg = SshHostConfig(name="lab", target="dev@10.0.0.5", cache_dir="/data/cache")
        revision = "a" * 40
        artifact = GgufArtifact(revision, (("model-Q4_K_M.gguf", 1024),))
        spec = DeploySpec(
            repo_id="acme/VL-GGUF", alias="vl", engine="llamacpp", quant="Q4_K_M", verify_tools=False
        )
        inspection = ModelInspection(
            repo_id=spec.repo_id,
            engine=BackendType.LLAMACPP,
            quant="Q4_K_M",
            weights_gib=4.0,
            kv_and_overhead_gib=1.0,
            vision_supported=True,
            vision_enabled=True,
            projector_file="mmproj-F16.gguf",
            gguf_artifact=artifact,
            context_tokens=8192,
        )
        captured: dict[str, object] = {}

        class _Driver:
            target = SshTarget(target=host_cfg.target, docker_bin=host_cfg.docker_bin)

            def probe_gpus(self) -> tuple[SimpleNamespace, ...]:
                return (
                    SimpleNamespace(
                        index=0,
                        name="RTX 4090",
                        memory_total_mib=24576,
                        memory_free_mib=24000,
                        memory_free_gib=23.4,
                    ),
                )

            def run(self, *args: object, **kwargs: object) -> str:
                return ""

            def start_container(self, **kwargs: object) -> str:
                captured.update(kwargs)
                return "cid"

            def open_tunnel(self, **kwargs: object) -> None:
                return None

            def close_tunnel(self) -> None:
                return None

            def stop_container(self, name: str) -> None:
                return None

            def container_logs(self, name: str, *, tail: int = 80) -> str:
                return ""

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch("llm_launchpad.providers.ssh_host._driver_for", return_value=_Driver()),
                patch("llm_launchpad.providers.ssh_host._wait_endpoint_ready", return_value=True),
                patch("llm_launchpad.providers.ssh_host.pick_free_loopback_port", return_value=18080),
            ):
                deploy_ssh_host(
                    host_cfg,
                    spec=spec,
                    inspection=inspection,
                    state_path=Path(tmp) / "ssh.json",
                    control_root=Path(tmp) / "tunnels",
                )
        self.assertEqual(captured["entrypoint"], "/bin/sh")
        shell_cmd = " ".join(captured["command"])  # ty: ignore[no-matching-overload]
        self.assertIn("--mmproj", shell_cmd)
        self.assertNotIn("--no-mmproj", shell_cmd)
        self.assertIn("/root/.cache/llama.cpp/projectors/", shell_cmd)
        self.assertIn("mmproj-F16.gguf", shell_cmd)
        self.assertIn(revision, shell_cmd)
        self.assertIn("curl --fail --location", shell_cmd)
        self.assertIn("--model", shell_cmd)

    def test_ssh_llamacpp_vision_plain_hf_stages_projector_via_shell(self) -> None:
        host_cfg = SshHostConfig(name="lab", target="dev@10.0.0.5", cache_dir="/data/cache")
        spec = DeploySpec(
            repo_id="acme/VL-GGUF",
            alias="vl-hf",
            engine="llamacpp",
            quant="Q4_K_M",
            revision="rev-123",
            verify_tools=False,
        )
        inspection = ModelInspection(
            repo_id=spec.repo_id,
            engine=BackendType.LLAMACPP,
            quant="Q4_K_M",
            weights_gib=4.0,
            kv_and_overhead_gib=1.0,
            vision_supported=True,
            vision_enabled=True,
            projector_file="mmproj-F16.gguf",
            context_tokens=8192,
        )
        captured: dict[str, object] = {}

        class _Driver:
            target = SshTarget(target=host_cfg.target, docker_bin=host_cfg.docker_bin)

            def probe_gpus(self) -> tuple[SimpleNamespace, ...]:
                return (
                    SimpleNamespace(
                        index=0,
                        name="RTX 4090",
                        memory_total_mib=24576,
                        memory_free_mib=24000,
                        memory_free_gib=23.4,
                    ),
                )

            def run(self, *args: object, **kwargs: object) -> str:
                return ""

            def start_container(self, **kwargs: object) -> str:
                captured.update(kwargs)
                return "cid"

            def open_tunnel(self, **kwargs: object) -> None:
                return None

            def close_tunnel(self) -> None:
                return None

            def stop_container(self, name: str) -> None:
                return None

            def container_logs(self, name: str, *, tail: int = 80) -> str:
                return ""

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch("llm_launchpad.providers.ssh_host._driver_for", return_value=_Driver()),
                patch("llm_launchpad.providers.ssh_host._wait_endpoint_ready", return_value=True),
                patch("llm_launchpad.providers.ssh_host.pick_free_loopback_port", return_value=18080),
            ):
                deploy_ssh_host(
                    host_cfg,
                    spec=spec,
                    inspection=inspection,
                    state_path=Path(tmp) / "ssh.json",
                    control_root=Path(tmp) / "tunnels",
                )
        self.assertEqual(captured["entrypoint"], "/bin/sh")
        shell_cmd = " ".join(captured["command"])  # ty: ignore[no-matching-overload]
        self.assertIn("--mmproj", shell_cmd)
        self.assertNotIn("--no-mmproj", shell_cmd)
        self.assertIn("/root/.cache/llama.cpp/projectors/", shell_cmd)
        self.assertIn("rev-123", shell_cmd)
        self.assertIn("-hf", shell_cmd)


if __name__ == "__main__":
    unittest.main()
