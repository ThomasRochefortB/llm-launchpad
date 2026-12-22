from __future__ import annotations

import shlex
import unittest
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from llm_launchpad.core.gguf_metadata import GgufMtpCapability, GgufMtpStatus, GgufServingMetadata
from llm_launchpad.core.hf_models import GgufQuantMetadata, ModelCandidate
from llm_launchpad.core.llamacpp_planner import (
    assess_placement,
    bytes_to_gib,
    compile_server_args,
    estimate_memory,
    load_runtime_attestation,
    memory_fits_device,
    memory_on_topology,
    predict_performance,
    save_runtime_attestation,
    QUANTIZED_KV_ARCHITECTURES,
    default_cache_type,
    memory_for_cache_type,
    with_cache_type,
    serving_fingerprint,
    serving_requirements,
    tuning_for_gpu_memory,
    tuning_for_objective,
)
from llm_launchpad.core.modal_gpu import ModalGpuSpec, modal_gpu_capacity_gib
from llm_launchpad.core.quick_deploy import (
    build_quick_deploy_config,
    list_quick_deploy_models,
    model_for_context,
    resolve_quick_deploy_plans,
    retune_quick_deploy_plan,
)
from llm_launchpad.core.quick_deploy_refresh import _profiles_for_model
from llm_launchpad.protocol.enums import CertificationState, ServingObjective
from llm_launchpad.protocol.models import GgufArtifact, RuntimeAttestation, RuntimeTuning


class LlamaCppPlannerTests(unittest.TestCase):
    def test_objectives_scale_slots_only(self) -> None:
        # Tiers differ in capacity, never in model, quant or context. A
        # coding agent's parent and one background subagent need two
        # sequences; Balanced and Performance widen from there.
        self.assertEqual(
            {objective: tuning_for_objective(objective).parallel_slots
             for objective in ServingObjective},
            {
                ServingObjective.INTERACTIVE: 2,
                ServingObjective.GENERAL_PURPOSE: 4,
                ServingObjective.THROUGHPUT: 6,
                ServingObjective.BENCHMARK: 1,
            },
        )

    def test_canonical_args_preserve_full_context_with_parallel_slots(self) -> None:
        requirements = serving_requirements(131_072)
        tuning = tuning_for_objective(ServingObjective.GENERAL_PURPOSE)

        args = compile_server_args(
            requirements,
            tuning,
            extra_args=shlex.split(
                "--ctx-size 4096 --parallel 1 --no-kv-unified "
                "--n-gpu-layers 12 --temp 0.7"
            ),
        )

        self.assertEqual(args.count("--ctx-size"), 1)
        self.assertEqual(args[args.index("--ctx-size") + 1], "131072")
        self.assertEqual(args[args.index("--parallel") + 1], "4")
        self.assertIn("--kv-unified", args)
        self.assertNotIn("--no-kv-unified", args)
        self.assertEqual(
            args[args.index("--kv-unified-per-slot") + 1],
            "131072",
        )
        self.assertEqual(args[args.index("--n-gpu-layers") + 1], "all")
        self.assertEqual(args[args.index("--fit") + 1], "on")
        self.assertEqual(args[args.index("--fit-target") + 1], "2048")
        self.assertEqual(args[-2:], ("--temp", "0.7"))

    def test_exact_kv_estimate_uses_architecture_shape_and_full_context(self) -> None:
        metadata = GgufQuantMetadata(
            quantizations=["Q4_K_M"],
            vram_gb_by_quant={"Q4_K_M": 8.0},
            context_length=32_768,
            block_count=32,
            embedding_length=4096,
            attention_head_count=32,
            attention_head_count_kv=8,
            attention_key_length=128,
            attention_value_length=128,
        )
        requirements = serving_requirements(32_768)
        tuning = tuning_for_objective(ServingObjective.GENERAL_PURPOSE)

        memory = estimate_memory(
            metadata,
            weights_gb=8.0,
            requirements=requirements,
            tuning=tuning,
        )

        self.assertEqual(memory.kv_cache_gb, 4.0)
        self.assertEqual(memory.total_layer_count, 32)
        self.assertEqual(memory.source, "gguf-metadata")
        self.assertGreater(memory.total_gb, memory.weights_gb + memory.kv_cache_gb)

    def test_gpu_margin_is_maximum_of_two_gib_and_five_percent(self) -> None:
        tuning = tuning_for_objective(ServingObjective.THROUGHPUT)

        l4 = tuning_for_gpu_memory(tuning, 24.0)
        b200 = tuning_for_gpu_memory(tuning, 180.0)

        self.assertEqual(l4.fit_target_mib, 2048)
        self.assertEqual(b200.fit_target_mib, 9216)

    def test_assessment_rejects_weight_plus_kv_plan_that_does_not_fit(self) -> None:
        metadata = GgufQuantMetadata(
            quantizations=["Q4_K_M"],
            vram_gb_by_quant={"Q4_K_M": 20.0},
            block_count=32,
            embedding_length=4096,
            attention_head_count=32,
            attention_head_count_kv=8,
        )
        requirements = serving_requirements(131_072)
        tuning = tuning_for_objective(ServingObjective.GENERAL_PURPOSE)

        assessment = assess_placement(
            metadata,
            model_id="org/model",
            revision="abc",
            quant="Q4_K_M",
            runtime_id="llama.cpp-b10689-cuda12",
            weights_gb=20.0,
            requirements=requirements,
            tuning=tuning,
            gpu_type="L4",
            gpu_count=1,
            gpu_memory_gb=24.0,
        )

        self.assertFalse(assessment.fits)
        self.assertFalse(assessment.gpu_resident)
        self.assertEqual(assessment.certification, CertificationState.ESTIMATED)
        self.assertIn("per GPU", assessment.rejection_reason or "")

    def test_certificate_is_reused_only_for_the_exact_fingerprint(self) -> None:
        requirements = serving_requirements(32_768)
        tuning = tuning_for_objective(ServingObjective.INTERACTIVE)
        fingerprint = serving_fingerprint(
            model_id="org/model",
            revision="abc",
            quant="Q4_K_M",
            runtime_id="llama.cpp-b10689-cuda12",
            requirements=requirements,
            tuning=tuning,
            gpu_type="L4",
            gpu_count=1,
        )
        changed = serving_fingerprint(
            model_id="org/model",
            revision="abc",
            quant="Q4_K_M",
            runtime_id="llama.cpp-b10689-cuda12",
            requirements=replace(requirements, context_tokens=65_536),
            tuning=tuning,
            gpu_type="L4",
            gpu_count=1,
        )
        attestation = RuntimeAttestation(
            fingerprint=fingerprint,
            requested_context_tokens=32_768,
            effective_context_tokens=32_768,
            gpu_layers=32,
            total_layers=32,
            gpu_resident=True,
        )

        with TemporaryDirectory() as directory:
            path = Path(directory) / "certificates.json"
            save_runtime_attestation(attestation, path)

            self.assertEqual(load_runtime_attestation(fingerprint, path), attestation)
            self.assertIsNone(load_runtime_attestation(changed, path))
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_exact_attestation_overrides_a_conservative_estimate(self) -> None:
        from llm_launchpad.core.llamacpp_planner import assess_memory_placement
        from llm_launchpad.protocol.models import MemoryEstimate

        metadata = GgufQuantMetadata(
            quantizations=["Q4_K_M"],
            vram_gb_by_quant={"Q4_K_M": 20.0},
            block_count=32,
            embedding_length=4096,
            attention_head_count=32,
            attention_head_count_kv=8,
        )
        requirements = serving_requirements(131_072)
        tuning = tuning_for_objective(ServingObjective.GENERAL_PURPOSE)
        fingerprint = serving_fingerprint(
            model_id="org/model",
            revision="abc",
            quant="Q4_K_M",
            runtime_id="llama.cpp-b10689-cuda12",
            requirements=requirements,
            tuning=tuning,
            gpu_type="L4",
            gpu_count=1,
        )
        attestation = RuntimeAttestation(
            fingerprint=fingerprint,
            requested_context_tokens=131_072,
            effective_context_tokens=131_072,
            gpu_layers=32,
            total_layers=32,
            gpu_resident=True,
        )
        base = MemoryEstimate(
            weights_gb=10.0,
            kv_cache_gb=11.0,
            compute_gb=2.0,
            speculative_gb=0.0,
            reserve_gb=4.0,
            total_gb=27.0,
            per_device_required_gb=(27.0,),
            total_layer_count=32,
            source="gguf-metadata",
        )

        for assess in (
            lambda: assess_placement(
                metadata,
                model_id="org/model",
                revision="abc",
                quant="Q4_K_M",
                runtime_id="llama.cpp-b10689-cuda12",
                weights_gb=20.0,
                requirements=requirements,
                tuning=tuning,
                gpu_type="L4",
                gpu_count=1,
                gpu_memory_gb=24.0,
            ),
            lambda: assess_memory_placement(
                base,
                model_id="org/model",
                revision="abc",
                quant="Q4_K_M",
                runtime_id="llama.cpp-b10689-cuda12",
                requirements=requirements,
                tuning=tuning,
                gpu_type="L4",
                gpu_count=1,
                gpu_memory_gb=24.0,
            ),
        ):
            with TemporaryDirectory() as directory:
                path = Path(directory) / "certificates.json"
                with patch(
                    "llm_launchpad.core.llamacpp_planner.CERTIFICATE_CACHE_PATH", path
                ):
                    # The formula alone rejects this plan on an L4.
                    rejected = assess()
                    self.assertFalse(rejected.fits)
                    # An exact successful observation promotes the same
                    # configuration on both assessment paths.
                    save_runtime_attestation(attestation)
                    confirmed = assess()
                    self.assertTrue(confirmed.fits)
                    self.assertTrue(confirmed.gpu_resident)
                    self.assertEqual(confirmed.certification, CertificationState.CERTIFIED)

    def test_variant_search_labels_a_smaller_context_alternative(self) -> None:
        from llm_launchpad.core.llamacpp_planner import serving_variants

        metadata = GgufQuantMetadata(
            quantizations=["Q4_K_M"],
            vram_gb_by_quant={"Q4_K_M": 20.0},
            block_count=32,
            embedding_length=4096,
            attention_head_count=32,
            attention_head_count_kv=8,
            attention_key_length=128,
            attention_value_length=128,
        )
        variants = serving_variants(
            metadata,
            model_id="org/model",
            revision="abc",
            quant="Q4_K_M",
            runtime_id="llama.cpp-b10689-cuda12",
            weights_gb=20.0,
            context_tokens=131_072,
            gpu_type="L4",
            gpu_count=1,
            gpu_memory_gb=24.0,
        )
        self.assertTrue(variants)
        # The full-context default always leads, whatever fits behind it.
        self.assertEqual(variants[0].label, "full context")
        self.assertEqual(
            variants[0].requirements.context_tokens, 131_072
        )
        alternatives = variants[1:]
        self.assertTrue(alternatives)
        for variant in alternatives:
            self.assertLessEqual(
                variant.requirements.context_tokens, 131_072
            )
            self.assertTrue(variant.label)
            # Every variant is recomputed from metadata, never scaled.
            self.assertGreater(variant.memory.total_gb, 0)



class CatalogGgufLayoutTests(unittest.TestCase):
    def test_gemma4_uses_mixed_attention_and_shared_kv_at_native_context(self) -> None:
        # Public Gemma 4 headers and b12464 CUDA allocation projections.
        l40s = modal_gpu_capacity_gib("L40S")
        l4 = modal_gpu_capacity_gib("L4")
        assert l40s is not None and l4 is not None
        for block_count, shared, kv_heads, window, context, cache_mib in (
            (60, 0, (16, 16, 16, 16, 16, 4) * 10, 1024, 262_144, 24080),
            (42, 18, (2,) * 42, 512, 131_072, 2148),
        ):
            with self.subTest(block_count=block_count):
                layout = GgufServingMetadata(
                    architecture="gemma4", block_count=block_count,
                    attention_head_count_kv_by_layer=kv_heads, attention_key_length=512,
                    attention_value_length=512, attention_key_length_swa=256,
                    attention_value_length_swa=256, sliding_window=window, shared_kv_layers=shared,
                    sliding_window_pattern=(True, True, True, True, True, False) * (block_count // 6),
                )
                memory = estimate_memory(
                    GgufQuantMetadata([], {}, architecture="gemma4", serving_metadata=layout),
                    weights_gb=bytes_to_gib(18_822_970_304),
                    requirements=serving_requirements(context),
                    tuning=tuning_for_objective(ServingObjective.GENERAL_PURPOSE),
                )
                self.assertEqual(memory.kv_cache_gb, cache_mib / 1024)
                self.assertEqual(memory.layer_cache_bytes.count(0), shared)
                if block_count == 60:
                    self.assertTrue(memory_fits_device(memory_on_topology(memory, 1, l40s), l40s))
                    self.assertFalse(memory_fits_device(memory_on_topology(memory, 2, l4), l4))

    def test_qwen_hybrid_retuning_keeps_artifact_and_recomputes_recurrent_state(self) -> None:
        revision = "4af51b3542f775b0a8e4b310bfb3f17e01c306c9"
        quant = "UD-Q4_K_XL"
        filename = f"Qwen3.8-27B-{quant}.gguf"
        artifact = GgufArtifact(revision, ((filename, 17_659_407_264),))
        layout = GgufServingMetadata(
            architecture="qwen35", context_length=262_144, block_count=65, embedding_length=5120,
            attention_head_count=24, attention_head_count_kv=4, attention_key_length=256,
            attention_value_length=256, source_file=filename, nextn_predict_layers=1,
            full_attention_interval=4, ssm_conv_kernel=4, ssm_inner_size=6144,
            ssm_state_size=128, ssm_group_count=16,
        )
        metadata = GgufQuantMetadata(
            [quant], {quant: artifact.size_bytes / 1e9}, architecture=layout.architecture,
            context_length=layout.context_length, serving_metadata=layout,
            artifacts_by_quant={quant: artifact}, mtp=GgufMtpCapability(GgufMtpStatus.SUPPORTED, 1, filename),
        )
        (profile,) = _profiles_for_model(
            ModelCandidate(repo_id="unsloth/Qwen3.8-27B-GGUF"), [ModalGpuSpec("L40S", 1.95)],
            metadata=metadata, prefer_mtp=False,
        )
        (plan,) = resolve_quick_deploy_plans((profile,))
        assert plan.assessment is not None
        memory = plan.assessment.memory
        self.assertEqual(plan.quote.gpu_count, 1)
        self.assertEqual(memory.kv_cache_gb, bytes_to_gib(19_690_160_128 + 1_073_741_824))
        self.assertEqual(memory.layer_cache_bytes[-1], 1024**3)

        retuned = retune_quick_deploy_plan(profile, plan, ServingObjective.THROUGHPUT)
        assert retuned.assessment is not None
        # Performance reserves 6 slots against Balanced's 4, so the
        # per-slot recurrent state grows by half, not double.
        self.assertEqual(retuned.assessment.memory.recurrent_gb, memory.recurrent_gb * 1.5)
        self.assertEqual(retuned.assessment.memory.kv_cache_gb - memory.kv_cache_gb, memory.recurrent_gb / 2)
        config = build_quick_deploy_config(profile, plan=plan, enable_speculative_decoding=False)
        assert config.placement_assessment is not None
        self.assertEqual(config.placement_assessment.memory.layer_cache_bytes[-1], 0)
        self.assertEqual(config.placement_assessment.memory.recurrent_gb, memory.recurrent_gb / 4)
        self.assertEqual((config.gguf_artifact, config.quant, config.max_context_tokens), (artifact, quant, 262_144))

        (model,) = list_quick_deploy_models((profile,))
        shorter = model_for_context(model, 131_072)
        assert shorter is not None
        short_memory = shorter.profiles[0].memory_estimate
        assert short_memory is not None
        self.assertEqual(shorter.profiles[0].gguf_artifact, artifact)
        self.assertEqual(short_memory.recurrent_gb, memory.recurrent_gb)
        self.assertEqual(short_memory.kv_cache_gb - memory.recurrent_gb, (memory.kv_cache_gb - memory.recurrent_gb) / 2)


class KvCacheTypeTests(unittest.TestCase):
    """The planner may vary KV precision, but never silently."""

    def _tuning(self) -> RuntimeTuning:
        return tuning_for_objective(ServingObjective.GENERAL_PURPOSE)

    def _metadata(self) -> GgufQuantMetadata:
        return GgufQuantMetadata(
            quantizations=[],
            vram_gb_by_quant={},
            block_count=65,
            embedding_length=4096,
            attention_head_count=32,
            attention_head_count_kv=8,
            attention_key_length=128,
            attention_value_length=128,
        )

    def test_flash_attention_costs_a_mask_and_without_it_the_scores_too(self) -> None:
        requirements = serving_requirements(262144)
        metadata = self._metadata()
        with_fa = estimate_memory(
            metadata, weights_gb=9.83, requirements=requirements, tuning=self._tuning()
        )
        without_fa = estimate_memory(
            metadata,
            weights_gb=9.83,
            requirements=requirements,
            tuning=replace(self._tuning(), flash_attention=False),
        )

        # Flash attention still reserves one f16 mask over the whole context.
        self.assertAlmostEqual(
            with_fa.attention_scratch_gb, 262144 * 512 * 2 / 1024**3, places=3
        )
        # Without it the scores are materialized too: one f32 plane per query
        # head, and the mask widens to f32.
        self.assertAlmostEqual(
            without_fa.attention_scratch_gb,
            262144 * 512 * (32 + 1) * 4 / 1024**3,
            places=3,
        )
        self.assertGreater(without_fa.total_gb, with_fa.total_gb)

    def test_attention_scratch_grows_with_the_advertised_context(self) -> None:
        tuning = replace(self._tuning(), flash_attention=False)
        metadata = self._metadata()
        short = estimate_memory(
            metadata, weights_gb=9.83, requirements=serving_requirements(131072), tuning=tuning
        )
        long = estimate_memory(
            metadata, weights_gb=9.83, requirements=serving_requirements(262144), tuning=tuning
        )

        # Linear in context: it is why a long window without flash attention
        # needs a bigger device rather than more of them.
        self.assertAlmostEqual(long.attention_scratch_gb, short.attention_scratch_gb * 2, places=2)

    def test_graph_memory_is_not_divided_across_devices(self) -> None:
        requirements = serving_requirements(262144)
        metadata = self._metadata()
        tuning = replace(self._tuning(), flash_attention=False)
        one = estimate_memory(
            metadata, weights_gb=200.0, requirements=requirements, tuning=tuning, gpu_count=1
        )
        four = estimate_memory(
            metadata, weights_gb=200.0, requirements=requirements, tuning=tuning, gpu_count=4
        )

        per_device_graph = four.compute_gb + four.attention_scratch_gb
        # 65 repeating blocks plus output split 17/16/17/16. KV belongs to
        # the 65 repeating blocks alone.
        self.assertAlmostEqual(
            four.per_device_required_gb[0],
            four.weights_gb * 17 / 66 + four.kv_cache_gb * 17 / 65 + per_device_graph,
            places=1,
        )
        # Four devices cost four copies of the graph, not one shared between
        # them, so the total grows rather than staying put.
        self.assertAlmostEqual(
            four.total_gb - one.total_gb, per_device_graph * 3, places=1
        )

    def test_an_uneven_layer_split_is_sized_on_the_busiest_device(self) -> None:
        """llama.cpp assigns whole layers, so a remainder lands on one GPU.

        A measured GLM-5.3-Flash plan put 78,810 MiB on CUDA0 against 74,738
        on CUDA1 -- 23 layers against 22 -- and was refused for the difference
        while the two together had room to spare.
        """
        metadata = replace(self._metadata(), block_count=45)
        memory = estimate_memory(
            metadata,
            weights_gb=109.0,
            requirements=serving_requirements(262144),
            tuning=self._tuning(),
            gpu_count=2,
        )

        busiest, quietest = memory.per_device_required_gb
        self.assertGreater(busiest, quietest)
        shardable = memory.weights_gb + memory.kv_cache_gb + memory.speculative_gb
        graph = memory.compute_gb + memory.attention_scratch_gb
        self.assertAlmostEqual(busiest, memory.weights_gb / 2 + memory.kv_cache_gb * 23 / 45 + graph, places=1)
        # The total is unchanged by how it is split.
        self.assertAlmostEqual(memory.total_gb, shardable + graph * 2, places=1)

    def test_a_head_count_is_required_to_size_a_plan_without_flash_attention(self) -> None:
        metadata = replace(self._metadata(), attention_head_count=None)

        unsized = estimate_memory(
            metadata,
            weights_gb=9.83,
            requirements=serving_requirements(262144),
            tuning=replace(self._tuning(), flash_attention=False),
        )

        # Guessing would understate the requirement by an order of magnitude,
        # so the estimate is marked unverified instead.
        self.assertEqual(unsized.source, "conservative-fallback")
        self.assertLess(unsized.confidence, 0.8)

    def test_quantized_cache_halves_the_full_context_footprint(self) -> None:
        requirements = serving_requirements(262144)
        f16 = self._tuning()
        q8 = with_cache_type(f16, "q8_0")
        metadata = self._metadata()

        big = estimate_memory(
            metadata,
            weights_gb=9.83,
            requirements=requirements,
            tuning=f16,
            gpu_count=1,
        )
        small = estimate_memory(
            metadata,
            weights_gb=9.83,
            requirements=requirements,
            tuning=q8,
            gpu_count=1,
        )

        self.assertEqual((q8.cache_type_k, q8.cache_type_v), ("q8_0", "q8_0"))
        # q8_0 stores 1.0625 bytes per element against f16's 2.0.
        self.assertAlmostEqual(
            small.kv_cache_gb / big.kv_cache_gb,
            1.0625 / 2.0,
            places=4,
        )
        self.assertLess(small.total_gb, big.total_gb)
        # Weights are untouched by cache precision.
        self.assertEqual(small.weights_gb, big.weights_gb)

    def test_cache_precision_changes_the_serving_fingerprint(self) -> None:
        requirements = serving_requirements(262144)
        common = {
            "model_id": "org/model",
            "revision": None,
            "quant": "Q2_K_XL",
            "runtime_id": "runtime-1",
            "requirements": requirements,
            "gpu_type": "RTX-PRO-6000",
            "gpu_count": 1,
        }
        f16 = serving_fingerprint(tuning=self._tuning(), **common)
        q8 = serving_fingerprint(
            tuning=with_cache_type(self._tuning(), "q8_0"), **common
        )

        # A cached f16 certificate must never certify a q8_0 deployment.
        self.assertNotEqual(f16, q8)

    def test_quantized_cache_requires_flash_attention(self) -> None:
        without_fa = replace(self._tuning(), flash_attention=False)

        with self.assertRaisesRegex(ValueError, "flash attention"):
            with_cache_type(without_fa, "q8_0")

        # f16 has no such coupling.
        self.assertEqual(with_cache_type(without_fa, "f16").cache_type_k, "f16")

    def test_unknown_cache_type_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported KV cache type"):
            with_cache_type(self._tuning(), "q3_k_m")

    def test_rescaling_matches_a_full_recomputation(self) -> None:
        requirements = serving_requirements(262144)
        metadata = self._metadata()
        f16 = estimate_memory(
            metadata,
            weights_gb=9.83,
            requirements=requirements,
            tuning=self._tuning(),
            gpu_count=1,
        )
        recomputed = estimate_memory(
            metadata,
            weights_gb=9.83,
            requirements=requirements,
            tuning=with_cache_type(self._tuning(), "q8_0"),
            gpu_count=1,
        )

        rescaled = memory_for_cache_type(f16, from_cache_type="f16", to_cache_type="q8_0")

        # Rescaling must agree with re-reading the GGUF geometry.
        self.assertAlmostEqual(rescaled.kv_cache_gb, recomputed.kv_cache_gb, places=2)
        self.assertAlmostEqual(rescaled.total_gb, recomputed.total_gb, places=2)
        self.assertEqual(rescaled.weights_gb, recomputed.weights_gb)

    def test_rescaling_refuses_a_heuristic_estimate(self) -> None:
        bare = GgufQuantMetadata(quantizations=[], vram_gb_by_quant={})
        fallback = estimate_memory(
            bare,
            weights_gb=9.83,
            requirements=serving_requirements(262144),
            tuning=self._tuning(),
        )
        self.assertEqual(fallback.source, "conservative-fallback")

        # The fallback ignores cache precision, so rescaling it would invent a
        # saving that the runtime will not deliver.
        with self.assertRaisesRegex(ValueError, "fallback heuristic"):
            memory_for_cache_type(fallback, from_cache_type="f16", to_cache_type="q8_0")

    def test_an_unmeasured_architecture_plans_with_f16(self) -> None:
        # The safe default must win for anything not in the allowlist, including
        # an architecture string we have never seen.
        self.assertEqual(default_cache_type("glm-dsa"), "f16")
        self.assertEqual(default_cache_type("deepseek4"), "f16")
        self.assertEqual(default_cache_type("some-future-arch"), "f16")
        self.assertEqual(default_cache_type(None), "f16")
        self.assertEqual(default_cache_type(""), "f16")

    def test_mla_architectures_are_never_allowlisted(self) -> None:
        # These compress KV in the attention design itself; quantizing on top
        # is unmeasured, so they must not be added without a bake-off.
        for architecture in ("deepseek2", "deepseek32", "deepseek4", "glm-dsa"):
            self.assertNotIn(architecture, QUANTIZED_KV_ARCHITECTURES)
            self.assertEqual(default_cache_type(architecture), "f16")

    def test_an_allowlisted_architecture_plans_with_the_measured_type(self) -> None:
        with patch(
            "llm_launchpad.core.llamacpp_planner.QUANTIZED_KV_ARCHITECTURES",
            frozenset({"qwen35"}),
        ):
            self.assertEqual(default_cache_type("qwen35"), "q8_0")
            self.assertEqual(default_cache_type("QWEN35"), "q8_0")
            self.assertEqual(default_cache_type("qwen3next"), "f16")

    def test_compiled_args_carry_the_selected_cache_type(self) -> None:
        args = compile_server_args(
            serving_requirements(262144),
            with_cache_type(self._tuning(), "q8_0"),
        )

        self.assertIn("--cache-type-k", args)
        self.assertEqual(args[args.index("--cache-type-k") + 1], "q8_0")
        self.assertEqual(args[args.index("--cache-type-v") + 1], "q8_0")


if __name__ == "__main__":
    unittest.main()


class TopologyEstimateTests(unittest.TestCase):
    """A second GPU buys memory, not decode speed, under layer split."""

    def _single_stream_tps(self, gpu_count: int) -> float:
        points = predict_performance(
            weights_gb=40.0,
            gpu_type="RTX 4090",
            gpu_count=gpu_count,
            tuning=RuntimeTuning(parallel_slots=1),
            price_per_hour_usd=1.0,
        )
        return next(point.output_tokens_per_second for point in points if point.concurrency == 1)

    def test_layer_split_topology_does_not_inflate_single_stream_speed(self) -> None:
        single = self._single_stream_tps(1)
        for count in (2, 4, 8):
            self.assertEqual(
                self._single_stream_tps(count),
                single,
                f"{count} GPUs must not predict faster single-stream decode",
            )

    def test_estimates_are_never_marked_measured(self) -> None:
        points = predict_performance(
            weights_gb=10.0,
            gpu_type="RTX 4090",
            gpu_count=4,
            tuning=RuntimeTuning(parallel_slots=4),
            price_per_hour_usd=2.0,
        )
        self.assertTrue(points)
        self.assertFalse(any(point.measured for point in points))
