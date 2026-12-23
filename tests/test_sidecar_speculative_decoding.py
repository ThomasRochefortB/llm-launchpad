"""End-to-end tests for standalone MTP, DSpark, and DFlash sidecar drafts."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from llm_launchpad.core.backend import ModalBackend
from llm_launchpad.core.deploy_log_summary import is_preflight_decision_line
from llm_launchpad.core.gguf_metadata import (
    GgufMtpCapability,
    GgufMtpStatus,
    GgufServingMetadata,
    parse_gguf_serving_metadata,
)
from llm_launchpad.core.hf_models import (
    GgufQuantMetadata,
    ModelCandidate,
    _speculative_sidecar_drafts,
    resolve_sidecar_speculative_decoding,
)
from llm_launchpad.core.llamacpp_planner import (
    estimate_memory,
    serving_requirements,
    tuning_for_objective,
)
from llm_launchpad.core.modal_gpu import ModalGpuSpec
from llm_launchpad.core.orchestrator import Orchestrator
from llm_launchpad.core.prime_offers import PrimeLaunchSpec
from llm_launchpad.core.prime_runtime import (
    build_bootstrap_docker_command,
    expected_model_bytes,
)
from llm_launchpad.core.quick_deploy import QuickDeployCatalogInfo, list_quick_deploy_models
from llm_launchpad.core.quick_deploy_cache import (
    _read_quick_deploy_catalog_cache,
    _write_quick_deploy_catalog_cache,
)
from llm_launchpad.core.quick_deploy_refresh import _profiles_for_model
from llm_launchpad.core.runtime_support import (
    RuntimeCompatibility,
    evaluate_llamacpp_dflash,
    extract_llamacpp_dflash_architectures,
    extract_llamacpp_mtp_architectures,
    load_llamacpp_support_manifest,
)
from llm_launchpad.core.vast_backend import VastOffer, VastOfferQuery, parse_vast_offer
from llm_launchpad.core.vast_comparison import vast_offers_for_model
from llm_launchpad.core.vast_download import fetch_download_files
from llm_launchpad.core.vast_runtime import vast_runtime_script
from llm_launchpad.core.warmup import WarmupRequest, _WarmupSession
from llm_launchpad.engines.sizer import inspect_model
from llm_launchpad.engines.spec import DeploySpec, SshHostConfig
from llm_launchpad.gguf_files import (
    is_dflash_gguf,
    is_dspark_gguf,
    is_speculative_draft_gguf,
    is_standalone_mtp_gguf,
    is_target_gguf,
)
from llm_launchpad.protocol.enums import (
    BackendType,
    ComputeProvider,
    OperationType,
    SpeculativeDecodingMethod,
)
from llm_launchpad.protocol.events import LogEvent
from llm_launchpad.protocol.models import (
    DeploymentConfig,
    GgufArtifact,
    SpeculativeDecodingConfig,
    SpeculativeDraftArtifact,
    VastProviderOptions,
)
from llm_launchpad.providers.ssh_host import deploy_ssh_host
from llm_launchpad.tui.screens.fast_deploy import _model_detail, _model_row_gutter
from llm_launchpad.tui.screens.quick_deploy import _speculative_decoding_labels
from tests.test_vast_backend import offer_payload

_REV = "a" * 40


def _gguf_bytes(kv_entries: list[tuple[str, int, object]]) -> bytes:
    """Build a minimal valid GGUF v3 header containing the given KV entries."""
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, 0, len(kv_entries))
    for key, vtype, value in kv_entries:
        encoded = key.encode("utf-8")
        out += struct.pack("<Q", len(encoded)) + encoded + struct.pack("<I", vtype)
        if vtype == 8:  # string
            text = str(value).encode("utf-8")
            out += struct.pack("<Q", len(text)) + text
        elif vtype == 4:  # uint32
            assert isinstance(value, int)
            out += struct.pack("<I", value)
        else:
            raise AssertionError(f"Unsupported test value type {vtype}")
    return bytes(out)


class RuntimeManifestAndExtractionTests(unittest.TestCase):
    def test_bundled_manifest_includes_nemochonk_mellum_mtp_and_dflash_targets(self) -> None:
        manifest = load_llamacpp_support_manifest()
        self.assertIn("nemochonk", manifest.mtp_architectures)
        self.assertIn("mellum", manifest.mtp_architectures)
        self.assertNotIn("deepseek41", manifest.mtp_architectures)
        self.assertNotIn("hy_v4_flash", manifest.mtp_architectures)
        self.assertTrue(
            {"deepseek41", "inkling2", "inkling2_loop", "mimo2", "mistral-large4", "muse-glimmer", "qwen4exp"}
            <= manifest.dflash_architectures
        )

    def test_extractors_handle_templated_inline_throwing_and_dflash_sources(self) -> None:
        arch_src = """
        { LLM_ARCH_NEMOCHONK, "nemochonk" },
        { LLM_ARCH_MELLUM, "mellum" },
        { LLM_ARCH_DEEPSEEK41, "deepseek41" },
        { LLM_ARCH_MUSE_GLIMMER, "muse-glimmer" },
        """
        nemochonk = """
        llama_model_nemochonk::graph::graph(const llm_graph_params & params) {
            const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
            auto * x = draft ? build_mtp(inp) : build_trunk(inp);
        }
        """
        mellum = """
        std::unique_ptr<llm_graph_context> llama_model_mellum::build_arch_graph(const llm_graph_params & params) const {
            if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
                if (iswa) { return std::make_unique<graph_mtp<true>>(params); }
                return std::make_unique<graph_mtp<false>>(params);
            }
        }
        """
        deepseek41 = """
        llama_model_deepseek41::build_arch_graph(const llm_graph_params & params) {
            res->t_layer_inp[il] = inpL;
            if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
                throw std::runtime_error("no MTP");
            }
        }
        """
        muse = """
        llama_model_muse_glimmer::graph::graph() {
            res->t_layer_inp[il] = inpL;
        }
        """
        self.assertEqual(
            extract_llamacpp_mtp_architectures(arch_src, (nemochonk, mellum, deepseek41, muse)),
            ["mellum", "nemochonk"],
        )
        self.assertEqual(
            extract_llamacpp_dflash_architectures(arch_src, (nemochonk, mellum, deepseek41, muse)),
            ["deepseek41", "muse-glimmer"],
        )

    def test_evaluate_llamacpp_dflash_checks_target_and_draft_architecture(self) -> None:
        self.assertTrue(evaluate_llamacpp_dflash("deepseek41").is_supported)
        self.assertTrue(evaluate_llamacpp_dflash("muse-glimmer").is_supported)
        self.assertEqual(evaluate_llamacpp_dflash("beam").status, RuntimeCompatibility.UNSUPPORTED)
        self.assertEqual(
            evaluate_llamacpp_dflash("deepseek41", draft_architecture="llama").status,
            RuntimeCompatibility.UNSUPPORTED,
        )
        self.assertEqual(
            evaluate_llamacpp_dflash("deepseek41", image_ref="example.invalid/custom:latest").status,
            RuntimeCompatibility.UNKNOWN,
        )


class SidecarDiscoveryAndVerificationTests(unittest.TestCase):
    def test_sidecar_file_predicates_never_collide_with_target_ggufs(self) -> None:
        sidecars = (
            ("mtp-MiMo-V2.6-Pro-RL-Q8_0.gguf", is_standalone_mtp_gguf),
            ("mtp/mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", is_standalone_mtp_gguf),
            ("dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", is_dspark_gguf),
            ("DeepSeek-V4.1-Flash-1214-DSpark.gguf", is_dspark_gguf),
            ("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", is_dflash_gguf),
            ("MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", is_dflash_gguf),
        )
        for filename, predicate in sidecars:
            self.assertTrue(predicate(filename), filename)
            self.assertTrue(is_speculative_draft_gguf(filename), filename)
            self.assertFalse(is_target_gguf(filename), filename)
        self.assertFalse(is_speculative_draft_gguf("Qwen4-35B-A3B-UD-Q4_K_XL.gguf"))
        self.assertFalse(is_speculative_draft_gguf("mmproj-BF16.gguf"))

    def test_sidecar_ranking_prefers_root_q8_skips_old_and_orders_methods(self) -> None:
        mimo_siblings = [
            SimpleNamespace(rfilename="mtp-MiMo-V2.6-Pro-RL-BF16.gguf", size=8_000_000_000),
            SimpleNamespace(rfilename="mtp-MiMo-V2.6-Pro-RL-Q4_0.gguf", size=2_150_000_000),
            SimpleNamespace(rfilename="mtp-MiMo-V2.6-Pro-RL-Q8_0.gguf", size=4_050_000_000),
            SimpleNamespace(rfilename="dflash-MiMo-V2.6-Pro-RL-Q8_0.gguf", size=4_940_000_000),
        ]
        selected = _speculative_sidecar_drafts("ggml-org/MiMo-V2.6-Pro-RL-GGUF", mimo_siblings, _REV)
        self.assertEqual([method for method, _ in selected], [SpeculativeDecodingMethod.MTP, SpeculativeDecodingMethod.DFLASH])
        self.assertEqual(selected[0][1].filename, "mtp-MiMo-V2.6-Pro-RL-Q8_0.gguf")

        inkling_siblings = [
            SimpleNamespace(rfilename="dspark-Inkling-2-Mini-Q8_0_Old.gguf", size=490_000_000),
            SimpleNamespace(rfilename="dspark-Inkling-2-Mini-Q8_0.gguf", size=500_000_000),
            SimpleNamespace(rfilename="dspark/dspark-Inkling-2-Mini-BF16.gguf", size=1_000_000_000),
        ]
        inkling = _speculative_sidecar_drafts("unsloth/Inkling-2-Mini-GGUF", inkling_siblings, _REV)
        self.assertEqual(len(inkling), 1)
        self.assertEqual(inkling[0][0], SpeculativeDecodingMethod.DSPARK)
        self.assertEqual(inkling[0][1].filename, "dspark-Inkling-2-Mini-Q8_0.gguf")

        muse_siblings = [
            SimpleNamespace(rfilename="dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", size=1_880_000_000),
            SimpleNamespace(rfilename="dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf", size=1_200_000_000),
            SimpleNamespace(rfilename="dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf", size=2_960_000_000),
        ]
        muse = _speculative_sidecar_drafts("unsloth/Muse-Glimmer-1.5-30B-GGUF", muse_siblings, _REV)
        self.assertEqual(muse[0][0], SpeculativeDecodingMethod.DFLASH)
        self.assertEqual(muse[0][1].filename, "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")

    def test_parse_gguf_reads_dflash_block_size(self) -> None:
        raw = _gguf_bytes([
            ("general.architecture", 8, "dflash"),
            ("dflash.block_count", 4, 5),
            ("dflash.block_size", 4, 8),
        ])
        meta = parse_gguf_serving_metadata(raw, source_file="dspark-test.gguf")
        self.assertEqual(meta.architecture, "dflash")
        self.assertEqual(meta.dflash_block_size, 8)

    def test_resolve_sidecar_verifies_standalone_mtp_dspark_and_dflash(self) -> None:
        mtp_draft = SpeculativeDraftArtifact("ggml-org/MiMo-GGUF", _REV, "mtp-MiMo-Q8_0.gguf", 4_050_000_000)
        mimo_meta = GgufQuantMetadata(
            quantizations=["MXFP4"],
            vram_gb_by_quant={"MXFP4": 180.0},
            architecture="mimo2",
            sidecar_drafts=((SpeculativeDecodingMethod.MTP, mtp_draft),),
        )
        with patch(
            "llm_launchpad.core.hf_models._pinned_gguf_header",
            return_value=GgufServingMetadata(architecture="mimo2", nextn_predict_layers=3),
        ):
            resolved = resolve_sidecar_speculative_decoding("ggml-org/MiMo-GGUF", mimo_meta)
        self.assertIsNotNone(resolved)
        assert resolved is not None
        self.assertEqual(resolved.method, SpeculativeDecodingMethod.MTP)
        self.assertEqual(resolved.nextn_predict_layers, 3)
        self.assertEqual(resolved.draft_artifact, mtp_draft)

        dspark_draft = SpeculativeDraftArtifact("unsloth/DS41-GGUF", _REV, "dspark-DS41-Q8_0.gguf", 7_980_000_000)
        ds_meta = GgufQuantMetadata(
            quantizations=["UD-Q4_K_XL"],
            vram_gb_by_quant={"UD-Q4_K_XL": 200.0},
            architecture="deepseek41",
            sidecar_drafts=((SpeculativeDecodingMethod.DSPARK, dspark_draft),),
        )
        with patch(
            "llm_launchpad.core.hf_models._pinned_gguf_header",
            return_value=GgufServingMetadata(architecture="dflash", dflash_block_size=16),
        ):
            resolved_ds = resolve_sidecar_speculative_decoding("unsloth/DS41-GGUF", ds_meta)
        assert resolved_ds is not None
        self.assertEqual(resolved_ds.method, SpeculativeDecodingMethod.DSPARK)
        self.assertEqual(resolved_ds.num_speculative_tokens, 16)
        self.assertEqual(resolved_ds.draft_artifact, dspark_draft)


class CatalogSizingCacheAndTuiTests(unittest.TestCase):
    def test_catalog_attaches_sidecar_counts_vram_disk_and_roundtrips_cache(self) -> None:
        artifact = GgufArtifact(_REV, (("Muse-Glimmer-UD-Q4_K_XL.gguf", 18_000_000_000),))
        draft = SpeculativeDraftArtifact(
            "unsloth/Muse-Glimmer-1.5-30B-GGUF", _REV, "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", 1_880_000_000,
        )
        layout = GgufServingMetadata(
            architecture="muse-glimmer",
            context_length=131_072,
            block_count=32,
            embedding_length=4096,
            attention_head_count=32,
            attention_head_count_kv=8,
            attention_key_length=128,
            attention_value_length=128,
            source_file=artifact.entrypoint,
            nextn_predict_layers=0,
        )
        meta = GgufQuantMetadata(
            quantizations=["UD-Q4_K_XL"],
            vram_gb_by_quant={"UD-Q4_K_XL": 18.0},
            architecture="muse-glimmer",
            context_length=131_072,
            block_count=32,
            embedding_length=4096,
            attention_head_count=32,
            attention_head_count_kv=8,
            attention_key_length=128,
            attention_value_length=128,
            serving_metadata=layout,
            artifacts_by_quant={"UD-Q4_K_XL": artifact},
            sidecar_drafts=((SpeculativeDecodingMethod.DFLASH, draft),),
        )
        with patch(
            "llm_launchpad.core.hf_models._pinned_gguf_header",
            return_value=GgufServingMetadata(architecture="dflash", dflash_block_size=16),
        ):
            profiles = _profiles_for_model(
                ModelCandidate("unsloth/Muse-Glimmer-1.5-30B-GGUF"),
                [ModalGpuSpec("L40S", 1.95)],
                metadata=meta,
                prefer_mtp=False,
            )
        self.assertTrue(profiles)
        spec = profiles[0].speculative_decoding
        assert spec is not None
        self.assertEqual(spec.method, SpeculativeDecodingMethod.DFLASH)
        self.assertEqual(spec.draft_artifact, draft)

        # VRAM estimate includes the standalone draft weight bytes.
        req = serving_requirements(131_072)
        plain_mem = estimate_memory(meta, weights_gb=18.0, requirements=req, tuning=tuning_for_objective(req.objective))
        spec_mem = estimate_memory(
            meta, weights_gb=18.0, requirements=req, tuning=tuning_for_objective(req.objective, speculative_decoding=spec),
        )
        self.assertGreater(spec_mem.speculative_gb - plain_mem.speculative_gb, 2.5)

        # Disk cache round-trip preserves draft_artifact and method.
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "catalog.json"
            _write_quick_deploy_catalog_cache(QuickDeployCatalogInfo(source_label="test"), profiles, cache_path=cache_path)
            loaded = _read_quick_deploy_catalog_cache(cache_path)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            _, restored_profiles = loaded
            self.assertEqual(restored_profiles[0].speculative_decoding, spec)

        # Vast comparison accounts for draft bytes in disk allocation.
        (model,) = list_quick_deploy_models(profiles)
        offer = parse_vast_offer(
            offer_payload(id=77, gpu_name="L40S", gpu_ram=46_068, disk_space=150.0, dph_base=0.70, dph_total=0.75),
            VastOfferQuery(gpu_count=None),
        )
        assert isinstance(offer, VastOffer)
        rows = vast_offers_for_model(model, (offer,))
        self.assertTrue(rows)

        # TUI shows bolt marker and DFlash draft labels.
        self.assertEqual(_model_row_gutter(model), "↯ ")
        self.assertIn("DFlash draft", _model_detail(model))
        toggle_label, fact_detail, note_detail = _speculative_decoding_labels(spec)
        self.assertEqual(toggle_label, "Use DFlash speculative decoding")
        self.assertIn("DFlash draft", fact_detail)
        self.assertIn("1.9 GB", note_detail)

    def test_embedded_mtp_wins_over_sidecars_in_same_repo(self) -> None:
        artifact = GgufArtifact(_REV, (("Qwen4-UD-Q4_K_XL.gguf", 20_000_000_000),))
        sidecar = SpeculativeDraftArtifact("unsloth/Qwen4-GGUF", _REV, "MTP/dflash-Qwen4-Q8_0.gguf", 430_000_000)
        layout = GgufServingMetadata(
            architecture="qwen4exp",
            context_length=65_536,
            block_count=41,
            embedding_length=2048,
            attention_head_count=16,
            attention_head_count_kv=2,
            attention_key_length=256,
            attention_value_length=256,
            source_file=artifact.entrypoint,
            nextn_predict_layers=1,
        )
        meta = GgufQuantMetadata(
            quantizations=["UD-Q4_K_XL"],
            vram_gb_by_quant={"UD-Q4_K_XL": 20.0},
            architecture="qwen4exp",
            mtp=GgufMtpCapability(GgufMtpStatus.SUPPORTED, nextn_predict_layers=1, source_file=artifact.entrypoint),
            context_length=65_536,
            block_count=41,
            embedding_length=2048,
            attention_head_count=16,
            attention_head_count_kv=2,
            attention_key_length=256,
            attention_value_length=256,
            serving_metadata=layout,
            artifacts_by_quant={"UD-Q4_K_XL": artifact},
            sidecar_drafts=((SpeculativeDecodingMethod.DFLASH, sidecar),),
        )
        profiles = _profiles_for_model(
            ModelCandidate("unsloth/Qwen4-GGUF"),
            [ModalGpuSpec("L40S", 1.95)],
            metadata=meta,
            prefer_mtp=False,
        )
        self.assertTrue(profiles)
        spec = profiles[0].speculative_decoding
        assert spec is not None
        self.assertEqual(spec.method, SpeculativeDecodingMethod.MTP)
        self.assertIsNone(spec.draft_artifact)


class CrossProviderSidecarRuntimeTests(unittest.TestCase):
    def _config_with_sidecar(
        self,
        *,
        provider: ComputeProvider,
        method: SpeculativeDecodingMethod,
        arch: str,
        draft_filename: str,
        draft_size: int = 2_000_000_000,
    ) -> DeploymentConfig:
        artifact = GgufArtifact(_REV, (("model-UD-Q4_K_XL.gguf", 18_000_000_000),))
        draft = SpeculativeDraftArtifact("org/model-GGUF", _REV, draft_filename, draft_size)
        return DeploymentConfig(
            backend=BackendType.LLAMACPP,
            provider=provider,
            repo_id="org/model-GGUF",
            quant="UD-Q4_K_XL",
            revision=_REV,
            gguf_artifact=artifact,
            gguf_architecture=arch,
            endpoint_api_key="secret-key",
            served_model_name="model",
            provider_options=(
                VastProviderOptions(offer_id="123", disk_gb=120, max_hourly_cost_usd=1.0)
                if provider == ComputeProvider.VAST
                else None
            ),
            speculative_decoding=SpeculativeDecodingConfig(
                method=method,
                num_speculative_tokens=3 if method == SpeculativeDecodingMethod.MTP else 16,
                nextn_predict_layers=1 if method == SpeculativeDecodingMethod.MTP else None,
                draft_artifact=draft,
            ),
        )

    def test_modal_vast_prime_and_orchestrator_wire_standalone_mtp_and_dflash(self) -> None:
        # 1. Orchestrator validates sidecar MTP without duplicating --spec-type in server_args.
        orch = Orchestrator()
        mtp_cfg = self._config_with_sidecar(
            provider=ComputeProvider.VAST,
            method=SpeculativeDecodingMethod.MTP,
            arch="nemochonk",
            draft_filename="mtp-NemoChonk-Q8_0.gguf",
        )
        events = list(orch._prepare_llamacpp_speculative_decoding(mtp_cfg))
        self.assertIsNotNone(mtp_cfg.speculative_decoding)
        self.assertNotIn("--spec-type", mtp_cfg.server_args or "")
        preflight_lines = [e.line for e in events if isinstance(e, LogEvent)]
        self.assertTrue(any(is_preflight_decision_line(line) and "MTP sidecar draft" in line for line in preflight_lines))

        # 2. Vast stages sidecar draft with llp_stage_gguf and emits --spec-type draft-mtp + --spec-draft-model + --spec-draft-n-max.
        vast_script = vast_runtime_script(mtp_cfg)
        self.assertIn("llp_stage_gguf", vast_script)
        self.assertIn("--spec-type draft-mtp", vast_script)
        self.assertIn("--spec-draft-model /root/.llm-launchpad/drafts/", vast_script)
        self.assertIn("--spec-draft-ngl all", vast_script)
        self.assertIn("--spec-draft-n-max 3", vast_script)
        vast_files = fetch_download_files(mtp_cfg)
        self.assertTrue(any(f.path.startswith("drafts/") and f.size == 2_000_000_000 for f in vast_files))

        # 3. Prime stages sidecar DSpark draft and uses --spec-type draft-dflash (without --spec-draft-n-max).
        dspark_cfg = self._config_with_sidecar(
            provider=ComputeProvider.PRIME,
            method=SpeculativeDecodingMethod.DSPARK,
            arch="deepseek41",
            draft_filename="dspark-DeepSeek-V4.1-Q8_0.gguf",
        )
        prime_cmd = build_bootstrap_docker_command(
            dspark_cfg,
            PrimeLaunchSpec(
                offer_image="ubuntu_22_cuda_12",
                container_image="ghcr.io/ggml-org/llama.cpp:server-cuda-b13499",
            ),
        )
        joined_prime = " ".join(prime_cmd)
        self.assertIn("--spec-type draft-dflash", joined_prime)
        self.assertIn("--spec-draft-model /root/.cache/llama.cpp/drafts/", joined_prime)
        self.assertNotIn("--spec-draft-n-max", joined_prime)
        self.assertEqual(expected_model_bytes(dspark_cfg), 20_000_000_000)

        # 4. Modal emits --spec-draft-json for standalone drafts without disturbing --dspark-json.
        modal_cfg = self._config_with_sidecar(
            provider=ComputeProvider.MODAL,
            method=SpeculativeDecodingMethod.DFLASH,
            arch="muse-glimmer",
            draft_filename="dflash-Muse-Glimmer-Q4_K_M.gguf",
            draft_size=1_880_000_000,
        )
        modal_cmd = ModalBackend.build_run_command(modal_cfg)
        self.assertIn("--spec-draft-json", modal_cmd)
        self.assertNotIn("--dspark-json", modal_cmd)
        payload = json.loads(modal_cmd[modal_cmd.index("--spec-draft-json") + 1])
        self.assertEqual(payload["spec_type"], "draft-dflash")
        self.assertEqual(payload["filename"], "dflash-Muse-Glimmer-Q4_K_M.gguf")
        self.assertNotIn("draft_n_max", payload)

    def test_byo_ssh_and_sizer_stage_sidecar_draft(self) -> None:
        artifact = GgufArtifact(_REV, (("Muse-UD-Q4_K_XL.gguf", 18_000_000_000),))
        draft = SpeculativeDraftArtifact(
            "unsloth/Muse-Glimmer-1.5-30B-GGUF", _REV, "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", 1_880_000_000,
        )
        layout = GgufServingMetadata(
            architecture="muse-glimmer",
            context_length=65_536,
            block_count=32,
            embedding_length=4096,
            attention_head_count=32,
            attention_head_count_kv=8,
            attention_key_length=128,
            attention_value_length=128,
            source_file=artifact.entrypoint,
        )
        meta = GgufQuantMetadata(
            quantizations=["UD-Q4_K_XL"],
            vram_gb_by_quant={"UD-Q4_K_XL": 18.0},
            architecture="muse-glimmer",
            serving_metadata=layout,
            artifacts_by_quant={"UD-Q4_K_XL": artifact},
            sidecar_drafts=((SpeculativeDecodingMethod.DFLASH, draft),),
        )
        spec = DeploySpec(repo_id="unsloth/Muse-Glimmer-1.5-30B-GGUF", quant="UD-Q4_K_XL")
        with (
            patch("llm_launchpad.engines.sizer.fetch_gguf_quant_metadata", return_value=meta),
            patch(
                "llm_launchpad.core.hf_models._pinned_gguf_header",
                return_value=GgufServingMetadata(architecture="dflash", dflash_block_size=16),
            ),
        ):
            insp = inspect_model(spec, repo_files=["Muse-UD-Q4_K_XL.gguf", draft.filename])
        assert insp.speculative_decoding is not None
        self.assertEqual(insp.speculative_decoding.method, SpeculativeDecodingMethod.DFLASH)
        self.assertEqual(insp.speculative_decoding.draft_artifact, draft)

        captured: dict[str, object] = {}

        class _FakeDriver:
            def probe_gpus(self):
                return (SimpleNamespace(name="RTX PRO 6000", memory_total_mib=97_887, memory_free_mib=96_000, memory_free_gib=93.75),)

            def run(self, *_args, **_kwargs):
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            def write_secret_env_file(self, *_args, **_kwargs):
                return None

            def start_container(self, **kwargs):
                captured.update(kwargs)

            def open_tunnel(self, **_kwargs):
                return None

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("llm_launchpad.providers.ssh_host._driver_for", return_value=_FakeDriver()),
            patch("llm_launchpad.providers.ssh_host.pick_free_loopback_port", return_value=18080),
            patch("llm_launchpad.providers.ssh_host._wait_endpoint_ready", return_value=True),
        ):
            deploy_ssh_host(
                SshHostConfig(name="lab", target="me@lab"),
                spec=spec,
                inspection=insp,
                state_path=Path(tmp) / "ssh.json",
                control_root=Path(tmp) / "ctrl",
            )
        shell_cmd = " ".join(captured["command"])  # type: ignore[arg-type]
        self.assertIn("--spec-type draft-dflash", shell_cmd)
        self.assertIn("--spec-draft-model /root/.cache/llama.cpp/drafts/", shell_cmd)
        self.assertIn("--spec-draft-ngl all", shell_cmd)

    def test_warmup_recognizes_managed_dflash_and_sidecar_drafts(self) -> None:
        session = _WarmupSession(
            WarmupRequest(
                backend=BackendType.LLAMACPP,
                server_url="https://example.modal.run",
                timeout=30,
                app_name="test-app",
                provider=ComputeProvider.MODAL,
            ),
        )
        events = [
            LogEvent(line="🦙 using speculative draft file (draft-dflash): /models/dflash-test.gguf", operation=OperationType.WARMUP),
            LogEvent(line="dflash requires ctx_other to be set", operation=OperationType.WARMUP),
            LogEvent(line="exiting due to model loading error", operation=OperationType.WARMUP),
        ]
        list(session._drain_live_logs(events))
        self.assertTrue(session.managed_dspark)
        self.assertIsNone(session.unrecoverable)

    def test_modal_llamacpp_serve_enables_concurrent_http_inputs(self) -> None:
        source = (
            Path(__file__).resolve().parents[1]
            / "llm_launchpad"
            / "backends"
            / "modal_llamacpp_app.py"
        ).read_text(encoding="utf-8")
        self.assertRegex(source, r"@modal\.concurrent\(max_inputs=\d+\)\s*\n@modal\.web_server\(")


if __name__ == "__main__":
    unittest.main()
