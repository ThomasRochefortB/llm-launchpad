"""Tests for the zero-account local provider, multi-GPU BYO-SSH, and doctor integration."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from llm_launchpad.core import doctor as doctor_module
from llm_launchpad.core.doctor import doctor_exit_code, run_doctor_checks
from llm_launchpad.core.hf_auth import HuggingFaceAuthStatus
from llm_launchpad.core.provider_readiness import ProviderReadiness, ProviderReadinessStage
from llm_launchpad.engines.parsers import ParserRecommendation
from llm_launchpad.engines.sizer import ModelInspection, rank_placements
from llm_launchpad.engines.spec import DeploySpec, SshHostConfig
from llm_launchpad.protocol.enums import BackendType, ComputeProvider
from llm_launchpad.providers.local_host import (
    LocalComputeInfo,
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
                stdout.write(b"llama-server ready\n")  # type: ignore[union-attr]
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
            ):
                checks = run_doctor_checks(settings_dir=Path(tmp))
            comp = next(c for c in checks if c.name == "Compute provider")
            self.assertTrue(comp.ok)
            self.assertIn("BYO-SSH", comp.detail)
            self.assertEqual(doctor_exit_code(checks), 0)


if __name__ == "__main__":
    unittest.main()
