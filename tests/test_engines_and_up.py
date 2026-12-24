"""Tests for universal engines, multi-family parsers, launchpad.toml, and `launchpad up`."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from typer.testing import CliRunner

from llm_launchpad.cli.main import app as cli_app
from llm_launchpad.core.hf_models import GgufQuantMetadata, VllmMemoryBreakdown
from llm_launchpad.engines.parsers import detect_vllm_parsers
from llm_launchpad.engines.sizer import detect_engine, inspect_model, rank_placements
from llm_launchpad.engines.spec import (
    DeploySpec,
    load_launchpad_manifest,
    parse_duration_seconds,
    resolve_spec_target,
)
from llm_launchpad.protocol.enums import BackendType
from llm_launchpad.protocol.models import OfferCostBreakdown, VastOffer, VisionMode


class MultiFamilyParserTests(unittest.TestCase):
    def test_detects_major_open_model_families(self) -> None:
        cases = [
            ("Qwen/Qwen3-Coder-30B-A3B-Instruct", "qwen3_xml", None),
            ("Qwen/Qwen3.8-27B", "qwen3_xml", "qwen3"),
            ("deepseek-ai/DeepSeek-R1", "deepseek_v3", "deepseek_r1"),
            ("deepseek-ai/DeepSeek-V3.1", "deepseek_v31", "deepseek_r1"),
            ("zai-org/GLM-5-Flash", "glm45", "glm45"),
            ("moonshotai/Kimi-K2-Instruct", "kimi_k2", None),
            ("MiniMaxAI/MiniMax-M2", "minimax_m2", None),
            ("mistralai/Devstral-Small-2505", "mistral", None),
            ("meta-llama/Llama-3.3-70B-Instruct", "llama3_json", None),
            ("meta-llama/Llama-4-Scout-17B-16E-Instruct", "llama4_pythonic", None),
            ("openai/gpt-oss-120b", "openai", "openai_gptoss"),
            ("ibm-granite/granite-3.3-8b-instruct", "granite", None),
            ("nvidia/Llama-3.3-Nemotron-Super-49B", "hermes", None),
        ]
        for model, expected_tool, expected_reasoning in cases:
            with self.subTest(model=model):
                rec = detect_vllm_parsers(model)
                self.assertEqual(rec.tool_call_parser, expected_tool)
                self.assertEqual(rec.reasoning_parser, expected_reasoning)

    def test_detects_template_think_tags_generically(self) -> None:
        rec = detect_vllm_parsers("acme/custom-model", chat_template="<tool_call> <think>")
        self.assertEqual(rec.tool_call_parser, "hermes")
        self.assertEqual(rec.reasoning_parser, "deepseek_r1")


class ManifestAndSpecTests(unittest.TestCase):
    def test_duration_parsing(self) -> None:
        self.assertEqual(parse_duration_seconds("45m"), 2700)
        self.assertEqual(parse_duration_seconds("2h"), 7200)
        self.assertEqual(parse_duration_seconds("off"), 0)
        with self.assertRaises(ValueError):
            parse_duration_seconds("10w")

    def test_loads_launchpad_toml_profiles_and_ssh_hosts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            toml_path = Path(tmp) / "launchpad.toml"
            toml_path.write_text(
                """
[defaults]
provider = ["ssh://gpu-box", "vast", "modal"]
idle_shutdown = "30m"
max_spend_usd = 4.0

[providers.ssh.gpu-box]
host = "dev@10.0.0.5"
port = 2222
cache_dir = "/data/hf"

[models.coder]
repo = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
engine = "vllm"
context = 32768
max_hourly_usd = 1.80
""",
                encoding="utf-8",
            )
            manifest = load_launchpad_manifest(cwd=Path(tmp), trust_local=True, global_path=Path(tmp) / "missing.toml")
            self.assertIn("gpu-box", manifest.ssh_hosts)
            self.assertEqual(manifest.ssh_hosts["gpu-box"].port, 2222)
            spec = resolve_spec_target("coder", manifest, max_spend_usd=2.50)
            self.assertEqual(spec.repo_id, "Qwen/Qwen3-Coder-30B-A3B-Instruct")
            self.assertEqual(spec.engine, "vllm")
            self.assertEqual(spec.context_tokens, 32768)
            self.assertEqual(spec.max_spend_usd, 2.50)
            self.assertEqual(spec.idle_shutdown_seconds, 1800)


class UniversalSizerAndUpCliTests(unittest.TestCase):
    def test_detect_engine_auto(self) -> None:
        self.assertEqual(detect_engine("bartowski/Llama-3.3-70B-GGUF"), BackendType.LLAMACPP)
        self.assertEqual(detect_engine("Qwen/Qwen3-32B-FP8"), BackendType.VLLM)

    def test_inspect_any_gguf_author_with_vision_and_day0_arch_warning(self) -> None:
        spec = DeploySpec(repo_id="bartowski/BrandNew-VL-GGUF", vision=VisionMode.AUTO)
        fake_meta = GgufQuantMetadata(
            quantizations=["Q4_K_M", "Q8_0"],
            vram_gb_by_quant={"Q4_K_M": 16.0, "Q8_0": 30.0},
            architecture="brand_new_day0_arch",
        )
        with patch("llm_launchpad.engines.sizer.fetch_gguf_quant_metadata", return_value=fake_meta):
            insp = inspect_model(
                spec,
                repo_files=["BrandNew-VL-Q4_K_M.gguf", "mmproj-BrandNew-F16.gguf"],
            )
        self.assertEqual(insp.engine, BackendType.LLAMACPP)
        self.assertEqual(insp.quant, "Q4_K_M")
        self.assertTrue(insp.vision_enabled)
        self.assertEqual(insp.projector_file, "mmproj-BrandNew-F16.gguf")
        self.assertIsNotNone(insp.architecture_warning)

    def test_rank_placements_prefers_byo_ssh_then_cheapest_first_hour(self) -> None:
        spec = DeploySpec(repo_id="Qwen/Qwen3-32B-FP8", engine="vllm", max_hourly_usd=3.0)
        with patch(
            "llm_launchpad.engines.sizer.fetch_vllm_memory_breakdown",
            return_value=VllmMemoryBreakdown(total_gb=40.0, weights_gb=32.0, kv_cache_gb=4.0, overhead_gb=4.0, context_tokens=65536),
        ):
            insp = inspect_model(spec, repo_files=["config.json"], model_config={"model_type": "qwen3"}, tokenizer_config={})

        vast_offer = VastOffer(
            id="999",
            machine_id="m-999",
            gpu_type="RTX PRO 6000",
            gpu_count=1,
            gpu_memory_gb=98.304,  # 96 GiB in Vast decimal GB (96 * 1024 / 1000)
            reliability=0.995,
            disk_gb=120,
            costs=OfferCostBreakdown(
                compute_per_hour_usd=1.15,
                disk_per_hour_usd=0.05,
                total_per_hour_usd=1.20,
                download_per_gb_usd=0.01,
            ),
            location="US",
        )
        ranked = rank_placements(
            spec,
            insp,
            ssh_host_gpus={"lab": ("RTX 5090", 2, 32.0)},
            vast_offers=[vast_offer],
            modal_prices={"A100-80GB": 2.50},
        )
        self.assertEqual(ranked[0].provider, "ssh://lab")
        self.assertEqual(ranked[0].hourly_cost_usd, 0.0)
        self.assertEqual(ranked[1].provider, "vast")
        self.assertEqual(ranked[2].provider, "modal")

    def test_cli_up_dry_run_json_works_for_arbitrary_model(self) -> None:
        runner = CliRunner()
        fake_meta = GgufQuantMetadata(
            quantizations=["Q4_K_M"],
            vram_gb_by_quant={"Q4_K_M": 8.0},
            architecture="qwen3",
        )
        with (
            patch("llm_launchpad.engines.sizer._list_hf_repo_files", return_value=["model-Q4_K_M.gguf"]),
            patch("llm_launchpad.engines.sizer.fetch_gguf_quant_metadata", return_value=fake_meta),
            patch(
                "llm_launchpad.cli.up._probe_live_provider_supply",
                return_value=({"home": ("RTX 4090", 1, 24.0)}, [], [], {"L4": 0.80}),
            ),
        ):
            result = runner.invoke(
                cli_app,
                ["up", "bartowski/Qwen3-8B-GGUF", "--dry-run", "--json"],
            )
        self.assertEqual(result.exit_code, 0, result.output)
        payload = json.loads(result.output)
        self.assertEqual(payload["engine"], "llamacpp")
        self.assertEqual(payload["placements"][0]["provider"], "ssh://home")


if __name__ == "__main__":
    unittest.main()
