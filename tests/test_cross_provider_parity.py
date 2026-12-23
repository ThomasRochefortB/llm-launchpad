"""Cross-provider parity tests across Modal, Prime, Vast, and BYO-SSH."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from llm_launchpad.cli.up import _build_deployment_config_for_placement
from llm_launchpad.core.compute_availability import (
    aggregate_compute_availability,
    assessed_plans_for_compute_profile,
)
from llm_launchpad.core.gguf_metadata import (
    GgufMtpCapability,
    GgufMtpStatus,
    GgufPleTensorInfo,
    GgufServingMetadata,
    PLE_TENSOR_NAME,
)
from llm_launchpad.core.hf_models import GgufQuantMetadata, ModelCandidate, _PINNED_PLE_SHARD_CACHE
from llm_launchpad.core.llamacpp_planner import predict_performance
from llm_launchpad.core.modal_gpu import ModalGpuSpec
from llm_launchpad.core.prime_backend import PrimeBackend, PrimeLaunchSpec
from llm_launchpad.core.quick_deploy import list_quick_deploy_models, model_for_context
from llm_launchpad.core.quick_deploy_refresh import _profiles_for_model
from llm_launchpad.core.vast_backend import parse_vast_offer
from llm_launchpad.core.vast_comparison import vast_gpu_capacity_gib, vast_offers_for_model, vast_plan_for_offer
from llm_launchpad.core.vast_runtime import vast_runtime_script
from llm_launchpad.engines.sizer import inspect_model, rank_placements
from llm_launchpad.engines.spec import DeploySpec, SshHostConfig
from llm_launchpad.protocol.enums import BackendType, ComputeProvider
from llm_launchpad.protocol.models import (
    ComputeOffer,
    DeploymentConfig,
    EngramTable,
    GgufArtifact,
    PrimeProviderOptions,
    RuntimeTuning,
    VastOfferQuery,
    VastProviderOptions,
)
from llm_launchpad.providers.ssh_host import deploy_ssh_host, probe_ssh_host_gpus
from tests.test_vast_backend import offer_payload

_REV = "a" * 40
_REPO = "unsloth/Qwen4-35B-A3B-GGUF"


def _qwen4_fixture() -> tuple[GgufArtifact, GgufServingMetadata, GgufQuantMetadata, GgufPleTensorInfo]:
    gpu_bytes = 23 * 1024**3
    ple_bytes = 11 * 1024**3
    artifact = GgufArtifact(
        _REV,
        (
            ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", gpu_bytes),
            ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", ple_bytes),
        ),
    )
    layout = GgufServingMetadata(
        architecture="qwen4exp",
        context_length=1_048_576,
        block_count=41,
        embedding_length=2048,
        attention_head_count=16,
        attention_head_count_kv=2,
        attention_key_length=256,
        attention_value_length=256,
        attention_head_count_kv_by_layer=tuple(
            2 if (idx + 1) % 4 == 0 or idx == 40 else 0 for idx in range(41)
        ),
        ssm_conv_kernel=4,
        ssm_inner_size=4096,
        ssm_state_size=128,
        ssm_group_count=16,
        indexer_key_length=128,
        indexer_kpool=16,
        nextn_predict_layers=1,
        expert_count=256,
        expert_used_count=8,
        source_file=artifact.entrypoint,
    )
    meta = GgufQuantMetadata(
        quantizations=["UD-Q4_K_XL"],
        vram_gb_by_quant={"UD-Q4_K_XL": artifact.size_bytes / 1e9},
        architecture="qwen4exp",
        mtp=GgufMtpCapability(GgufMtpStatus.SUPPORTED, nextn_predict_layers=1, source_file=artifact.entrypoint),
        context_length=1_048_576,
        block_count=41,
        serving_metadata=layout,
        artifacts_by_quant={"UD-Q4_K_XL": artifact},
    )
    ple_info = GgufPleTensorInfo(
        name=PLE_TENSOR_NAME,
        dims=(128, 160_003_584),
        type_id=20,
        source_file=artifact.files[1][0],
    )
    return artifact, layout, meta, ple_info


class CrossProviderParityTests(unittest.TestCase):
    def setUp(self) -> None:
        _PINNED_PLE_SHARD_CACHE.clear()

    def test_gpu_index_normalizes_prime_modal_and_vast_spellings(self) -> None:
        tuning = RuntimeTuning(parallel_slots=4)

        def _tps(gpu: str) -> float:
            pts = predict_performance(
                weights_gb=23.0, gpu_type=gpu, gpu_count=1,
                tuning=tuning, price_per_hour_usd=1.0, active_weights_gb=3.4,
            )
            return next(p.output_tokens_per_second for p in pts if p.concurrency == 1) or 0.0

        self.assertEqual(_tps("RTX4090_24GB"), _tps("RTX 4090"))
        self.assertEqual(_tps("RTX5090_32GB"), _tps("RTX 5090"))
        self.assertEqual(_tps("RTX4000Ada"), _tps("RTX 4000 Ada"))
        self.assertEqual(_tps("RTX6000Ada"), _tps("RTX 6000 Ada"))
        self.assertEqual(_tps("RTX_PRO_6000_96GB"), _tps("RTX-PRO-6000"))
        self.assertEqual(_tps("L40S_48GB"), _tps("L40S"))
        self.assertEqual(_tps("H100_80GB"), _tps("H100"))
        self.assertEqual(_tps("H200_141GB"), _tps("H200"))
        self.assertEqual(_tps("A100_80GB"), _tps("A100-80GB"))
        self.assertEqual(_tps("Q RTX 6000"), _tps("Quadro RTX 6000"))
        self.assertGreater(_tps("RTX5090_32GB"), _tps("RTX4090_24GB"))
        self.assertGreater(_tps("RTX4090_24GB"), _tps("L40S_48GB"))

    def test_qwen4exp_ple_and_q8_kv_apply_identically_across_modal_prime_vast_and_up(self) -> None:
        artifact, _layout, meta, ple_info = _qwen4_fixture()
        modal_catalog = [
            ModalGpuSpec("L40S", price_per_hour_usd=1.95),
            ModalGpuSpec("RTX-PRO-6000", price_per_hour_usd=3.03),
        ]
        prime_offers = [
            ComputeOffer(
                id="prime-rtx-pro-6000",
                cloud_id="cloud-1",
                provider_name="prime",
                gpu_type="RTX_PRO_6000_96GB",
                gpu_count=1,
                gpu_memory_gb=96.0,
                price_per_hour=1.60,
                security="secure_cloud",
                stock_status="available",
                images=("ubuntu_22_cuda_12",),
            ),
            ComputeOffer(
                id="prime-l40s",
                cloud_id="cloud-2",
                provider_name="prime",
                gpu_type="L40S_48GB",
                gpu_count=1,
                gpu_memory_gb=48.0,
                price_per_hour=1.10,
                security="secure_cloud",
                stock_status="available",
                images=("ubuntu_22_cuda_12",),
            ),
        ]
        vast_4090_48 = parse_vast_offer(
            offer_payload(id=5001, gpu_name="RTX 4090D", gpu_ram=49_152, dph_base=0.65, dph_total=0.69),
            VastOfferQuery(gpu_count=None),
        )
        vast_5090_32 = parse_vast_offer(
            offer_payload(id=5002, gpu_name="RTX 5090D", gpu_ram=32_607, compute_cap=1200, dph_base=0.55, dph_total=0.60),
            VastOfferQuery(gpu_count=None),
        )
        vast_cmp = parse_vast_offer(
            offer_payload(id=5003, gpu_name="CMP 170HX", gpu_ram=65_536, compute_cap=800, dph_base=0.25, dph_total=0.28),
            VastOfferQuery(gpu_count=None),
        )
        vast_cn = parse_vast_offer(
            offer_payload(id=5004, gpu_name="RTX 4090D", gpu_ram=49_152, geolocation="Sichuan, CN", dph_base=0.40, dph_total=0.42),
            VastOfferQuery(gpu_count=None),
        )
        assert vast_4090_48 and vast_5090_32 and vast_cmp and vast_cn

        # Consumer GPU driver overhead keeps 48 GiB -> 47.4 GiB and 31.8 GiB -> 31.2 GiB.
        self.assertAlmostEqual(vast_gpu_capacity_gib(vast_4090_48), 47.4, places=1)
        self.assertLess(vast_gpu_capacity_gib(vast_5090_32), 31.3)

        with patch("llm_launchpad.core.hf_models.fetch_gguf_ple_tensor_info", return_value=ple_info):
            profiles = _profiles_for_model(
                ModelCandidate(_REPO),
                modal_catalog,
                metadata=meta,
                prefer_mtp=False,
            )
            spec = DeploySpec(repo_id=_REPO, quant="UD-Q4_K_XL", context_tokens=1_048_576, concurrency=4)
            with patch("llm_launchpad.engines.sizer.fetch_gguf_quant_metadata", return_value=meta):
                inspection = inspect_model(spec, repo_files=[name for name, _ in artifact.files])

        # 1. Modal & Prime via compute_availability (1M ctx fits 1x RTX PRO 6000; 128K fits 1x L40S).
        (model,) = list_quick_deploy_models(profiles)
        snap = aggregate_compute_availability(modal_catalog=modal_catalog, prime_offers=prime_offers)
        modal_1m = [
            plan
            for cfg in snap.configurations
            for plan in assessed_plans_for_compute_profile(cfg, model.profiles[0])[0]
            if plan.quote.provider == ComputeProvider.MODAL and plan.quote.gpu_type == "RTX-PRO-6000"
        ]
        prime_1m = [
            plan
            for cfg in snap.configurations
            for plan in assessed_plans_for_compute_profile(cfg, model.profiles[0])[0]
            if plan.quote.provider == ComputeProvider.PRIME and plan.quote.gpu_type == "RTX_PRO_6000_96GB"
        ]
        self.assertTrue(modal_1m and modal_1m[0].quote.gpu_count == 1)
        self.assertTrue(prime_1m and prime_1m[0].quote.gpu_count == 1)
        self.assertIn("--cache-type-k", modal_1m[0].recipe.server_args)
        self.assertIn("q8_0", modal_1m[0].recipe.server_args)
        self.assertGreater(prime_1m[0].quote.estimated_output_tokens_per_second or 0.0, 200.0)
        self.assertAlmostEqual(
            prime_1m[0].quote.estimated_output_tokens_per_second or 0.0,
            modal_1m[0].quote.estimated_output_tokens_per_second or 0.0,
            places=1,
        )

        # 2. Vast via vast_comparison (1M fits single 48G RTX 4090D; CMP & CN filtered; 128K rejects 31.2G 5090D before rental).
        rows_1m = vast_offers_for_model(model, (vast_4090_48, vast_cmp, vast_cn))
        self.assertEqual([r.offer.id for r in rows_1m], ["5001"])
        vast_plan = vast_plan_for_offer(rows_1m[0], model.profiles[0])
        assert vast_plan is not None
        self.assertGreater(vast_plan.quote.estimated_output_tokens_per_second or 0.0, 150.0)
        self.assertGreater(vast_plan.estimated_cost_per_million_output_tokens_usd or 0.0, 0.0)

        model_128k = model_for_context(model, 131_072)
        assert model_128k is not None
        # With 0.6 GiB consumer driver overhead, 31.2 GiB usable catches the 31.36 GiB plan pre-rental.
        self.assertEqual(vast_offers_for_model(model_128k, (vast_5090_32,)), ())

        # 3. Universal `launchpad up` sizer matches the exact same GPU weights, disk size, and Vast filters.
        self.assertAlmostEqual(inspection.weights_gib, 23.0, places=1)
        self.assertAlmostEqual(inspection.disk_gib, 34.0, places=1)
        self.assertIsNotNone(inspection.memory_estimate)
        self.assertEqual(inspection.gguf_artifact, artifact)

        ranked = rank_placements(
            spec,
            inspection,
            ssh_host_gpus={"lab": ("RTX PRO 6000 WS", 1, 95.0)},
            vast_offers=[vast_4090_48, vast_cmp, vast_cn],
            prime_offers=prime_offers,
            modal_prices={"RTX-PRO-6000": 3.03},
        )
        providers = [p.provider for p in ranked]
        self.assertEqual(providers[0], "ssh://lab")
        self.assertIn("vast", providers)
        self.assertIn("prime", providers)
        self.assertIn("modal", providers)
        # CMP and CN offers were excluded by rank_placements too.
        vast_ranked = [p for p in ranked if p.provider == "vast"]
        self.assertEqual([p.offer_id for p in vast_ranked], ["5001"])
        # Paid cloud placements carry speed & $/1M and order by efficiency.
        paid = [p for p in ranked if p.hourly_cost_usd and p.hourly_cost_usd > 0]
        self.assertTrue(all((p.estimated_output_tokens_per_second or 0.0) > 100.0 for p in paid))
        self.assertTrue(all((p.estimated_cost_per_million_output_tokens_usd or 0.0) > 0.0 for p in paid))

        # `_build_deployment_config_for_placement` carries pinned artifact + q8_0 KV for Modal, Prime, Vast.
        for candidate in paid:
            cfg = _build_deployment_config_for_placement(spec, inspection, candidate)
            self.assertEqual(cfg.gguf_artifact, artifact)
            self.assertIn("--cache-type-k q8_0", cfg.server_args)
            self.assertIn("--kv-unified", cfg.server_args)

    def test_parallel_staging_covers_vast_prime_engram_and_byo_ssh(self) -> None:
        artifact, _layout, meta, ple_info = _qwen4_fixture()
        engram = EngramTable(
            repo_id="unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
            revision=_REV,
            filename="engram/DeepSeek-V4.1-Flash-1017-engram-Q6_K.gguf_file",
            size_bytes=161_300_000_000,
            replaced_shard="UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00008-of-00009.gguf",
        )

        # Vast & Prime both reuse parallel llp_stage_gguf for large Engram --ple tables.
        vast_cfg = DeploymentConfig(
            backend=BackendType.LLAMACPP,
            provider=ComputeProvider.VAST,
            repo_id=engram.repo_id,
            quant="UD-Q4_K_XL",
            gguf_architecture="deepseek41",
            app_name="llp-vast-llamacpp-ds41",
            gpu_type="RTX PRO 6000",
            gpu_count=4,
            provider_options=VastProviderOptions("1001", 600, 3.0, "42"),
            endpoint_api_key="key",
            engram_table=engram,
        )
        vast_script = vast_runtime_script(vast_cfg)
        self.assertIn("llp_stage_gguf", vast_script)
        self.assertIn("161300000000", vast_script)

        prime_cfg = DeploymentConfig(
            backend=BackendType.LLAMACPP,
            provider=ComputeProvider.PRIME,
            repo_id=engram.repo_id,
            quant="UD-Q4_K_XL",
            gguf_architecture="deepseek41",
            app_name="llp-prime-llamacpp-ds41",
            gpu_type="B200",
            gpu_count=4,
            provider_options=PrimeProviderOptions(disk_id="disk-1"),
            endpoint_api_key="key",
            engram_table=engram,
        )
        prime_cmd = PrimeBackend._bootstrap_docker_command(
            prime_cfg,
            PrimeLaunchSpec("ubuntu_22_cuda_12", "ghcr.io/ggml-org/llama.cpp:server-cuda-b13499"),
        )
        self.assertIn("llp_stage_gguf", prime_cmd[-1])
        self.assertIn("161300000000", prime_cmd[-1])

        # BYO-SSH stages pinned GGUF shards in parallel and passes q8_0 KV + --kv-unified.
        with patch("llm_launchpad.core.hf_models.fetch_gguf_ple_tensor_info", return_value=ple_info):
            with patch("llm_launchpad.engines.sizer.fetch_gguf_quant_metadata", return_value=meta):
                spec = DeploySpec(repo_id=_REPO, quant="UD-Q4_K_XL", context_tokens=131_072, concurrency=4, verify_tools=False)
                inspection = inspect_model(spec, repo_files=[name for name, _ in artifact.files])

        host_cfg = SshHostConfig(name="lab", target="dev@10.0.0.5", cache_dir="/data/cache")
        seen_cmds: list[str] = []

        def _fake_subproc(cmd: list[str], **_kwargs: object) -> MagicMock:
            joined = " ".join(cmd)
            seen_cmds.append(joined)
            if "nvidia-smi" in joined:
                return MagicMock(
                    returncode=0,
                    stdout="0, NVIDIA RTX PRO 6000, 97887, 500, 97387, 0000:01:00.0\n",
                    stderr="",
                )
            return MagicMock(returncode=0, stdout="cid123\n", stderr="")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("llm_launchpad.providers.ssh_driver.subprocess.run", side_effect=_fake_subproc),
            patch("llm_launchpad.providers.ssh_host._wait_endpoint_ready", return_value=True),
        ):
            probed = probe_ssh_host_gpus(host_cfg)
            assert probed is not None
            # Reports free GiB (97387 / 1024 = 95.1) rather than total GiB.
            self.assertAlmostEqual(probed[2], 95.1, places=1)

            deploy_ssh_host(
                host_cfg,
                spec=spec,
                inspection=inspection,
                state_path=Path(tmp) / "ssh.json",
                control_root=Path(tmp) / "tunnels",
            )

        docker_launch = next(c for c in seen_cmds if "docker run" in c)
        self.assertIn("llp_stage_gguf", docker_launch)
        self.assertIn("--cache-type-k q8_0", docker_launch)
        self.assertIn("--cache-type-v q8_0", docker_launch)
        self.assertIn("--kv-unified", docker_launch)
        self.assertIn("--model", docker_launch)

    def test_download_speed_maximizations_cover_modal_byo_ssh_vllm_and_vast_wan_floor(self) -> None:
        import os
        from llm_launchpad.backends import modal_llamacpp_app, modal_vllm_app
        from llm_launchpad.core.serving_runtime import _GGUF_STAGE_PROGRAM
        from llm_launchpad.engines.parsers import ParserRecommendation
        from llm_launchpad.engines.sizer import ModelInspection

        # 1. Modal download workers & CPU cores maximized for hf-xet.
        self.assertGreaterEqual(modal_llamacpp_app.DOWNLOAD_CPU, 8)
        self.assertGreaterEqual(modal_llamacpp_app.SNAPSHOT_MAX_WORKERS, 32)
        self.assertGreaterEqual(modal_vllm_app.DOWNLOAD_CPU, 8)
        self.assertGreaterEqual(modal_vllm_app.SNAPSHOT_MAX_WORKERS, 32)

        # 2. Unpinned GGUF staging program uses max_workers=32.
        self.assertIn("max_workers=32", _GGUF_STAGE_PROGRAM)

        # 3. BYO-SSH vLLM sets HF_XET_HIGH_PERFORMANCE=1 in container env file.
        host_cfg = SshHostConfig(name="lab", target="dev@10.0.0.5", cache_dir="/data/cache")
        vllm_spec = DeploySpec(repo_id="Qwen/Qwen3-32B-FP8", engine="vllm", verify_tools=False)
        vllm_insp = ModelInspection(
            repo_id=vllm_spec.repo_id,
            engine=BackendType.VLLM,
            quant=None,
            weights_gib=32.0,
            kv_and_overhead_gib=8.0,
            vision_supported=False,
            vision_enabled=False,
            parsers=ParserRecommendation(tool_call_parser="qwen3_xml"),
            context_tokens=32_768,
        )
        env_bodies: list[str] = []

        def _fake_subproc(cmd: list[str], *, input: str | None = None, **_kwargs: object) -> MagicMock:
            joined = " ".join(cmd)
            if "nvidia-smi" in joined:
                return MagicMock(returncode=0, stdout="0, NVIDIA RTX PRO 6000, 97887, 500, 97387, 0000:01:00.0\n", stderr="")
            if input:
                env_bodies.append(input)
            return MagicMock(returncode=0, stdout="cid123\n", stderr="")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("llm_launchpad.providers.ssh_driver.subprocess.run", side_effect=_fake_subproc),
            patch("llm_launchpad.providers.ssh_host._wait_endpoint_ready", return_value=True),
        ):
            deploy_ssh_host(
                host_cfg,
                spec=vllm_spec,
                inspection=vllm_insp,
                state_path=Path(tmp) / "ssh.json",
                control_root=Path(tmp) / "tunnels",
            )
        self.assertTrue(any("HF_XET_HIGH_PERFORMANCE=1" in body for body in env_bodies))

        # 4. Vast excludes snail WAN hosts (< 250 Mbps) by default and breaks ties toward faster links.
        artifact, _layout, meta, ple_info = _qwen4_fixture()
        slow_wan = parse_vast_offer(
            offer_payload(id=6001, gpu_name="RTX 4090D", gpu_ram=49_152, dph_base=0.50, dph_total=0.52, inet_down=120.0),
            VastOfferQuery(gpu_count=None),
        )
        fast_wan = parse_vast_offer(
            offer_payload(id=6002, gpu_name="RTX 4090D", gpu_ram=49_152, dph_base=0.65, dph_total=0.69, inet_down=4500.0),
            VastOfferQuery(gpu_count=None),
        )
        faster_tie = parse_vast_offer(
            offer_payload(id=6003, gpu_name="RTX 4090D", gpu_ram=49_152, dph_base=0.65, dph_total=0.69, inet_down=8500.0),
            VastOfferQuery(gpu_count=None),
        )
        assert slow_wan and fast_wan and faster_tie
        with patch("llm_launchpad.core.hf_models.fetch_gguf_ple_tensor_info", return_value=ple_info):
            profiles = _profiles_for_model(
                ModelCandidate(_REPO), [ModalGpuSpec("RTX-PRO-6000", 3.0)], metadata=meta, prefer_mtp=False,
            )
            (model,) = list_quick_deploy_models(profiles)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("LLM_LAUNCHPAD_VAST_MIN_MBPS", None)
                rows = vast_offers_for_model(model, (slow_wan, fast_wan, faster_tie))
                self.assertEqual([r.offer.id for r in rows], ["6003"])
            with patch.dict(os.environ, {"LLM_LAUNCHPAD_VAST_MIN_MBPS": "0"}):
                rows_all = vast_offers_for_model(model, (slow_wan, fast_wan))
                self.assertEqual([r.offer.id for r in rows_all], ["6001"])

            with patch("llm_launchpad.engines.sizer.fetch_gguf_quant_metadata", return_value=meta):
                spec = DeploySpec(repo_id=_REPO, quant="UD-Q4_K_XL", context_tokens=1_048_576, concurrency=4)
                insp = inspect_model(spec, repo_files=[name for name, _ in artifact.files])
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("LLM_LAUNCHPAD_VAST_MIN_MBPS", None)
                ranked = rank_placements(spec, insp, vast_offers=[slow_wan, fast_wan])
                self.assertEqual([p.offer_id for p in ranked if p.provider == "vast"], ["6002"])


if __name__ == "__main__":
    unittest.main()
