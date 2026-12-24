"""Tests for shared SshContainerDriver and BYO-SSH GPU host provider."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from llm_launchpad.engines.parsers import ParserRecommendation
from llm_launchpad.engines.sizer import ModelInspection
from llm_launchpad.engines.spec import DeploySpec, SshHostConfig
from llm_launchpad.protocol.enums import BackendType
from llm_launchpad.providers.ssh_driver import SshContainerDriver, SshTarget
from llm_launchpad.providers.ssh_host import (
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


if __name__ == "__main__":
    unittest.main()
