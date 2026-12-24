"""Hypothesis property tests for VRAM monotonicity and v1<->v2 placement parity."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from hypothesis import given, settings, strategies as st

from llm_launchpad.core.hf_models import GgufQuantMetadata
from llm_launchpad.core.llamacpp_planner import (
    estimate_memory,
    serving_requirements,
    tuning_for_objective,
)
from llm_launchpad.core.modal_gpu import MODAL_GPU_MEMORY_GB, modal_gpu_count_options
from llm_launchpad.core.quick_deploy import list_quick_deploy_models
from llm_launchpad.core.quick_deploy_refresh import _profiles_for_quant
from llm_launchpad.core.vast_comparison import vast_offers_for_model
from llm_launchpad.engines.sizer import ModelInspection, rank_placements
from llm_launchpad.engines.spec import DeploySpec
from llm_launchpad.protocol.enums import BackendType, ServingObjective
from llm_launchpad.protocol.models import NormalizedOffer, OfferCostBreakdown, VastOffer


def _gguf_meta(weights_gb: float, context_tokens: int, layers: int) -> GgufQuantMetadata:
    return GgufQuantMetadata(
        quantizations=["Q4_K_M"],
        vram_gb_by_quant={"Q4_K_M": weights_gb},
        architecture="llama",
        context_length=context_tokens,
        block_count=layers,
        embedding_length=4096,
        attention_head_count=32,
        attention_head_count_kv=8,
        attention_key_length=128,
        attention_value_length=128,
    )


class SizerMonotonicityAndParityPropertyTests(unittest.TestCase):
    @settings(max_examples=80, deadline=None)
    @given(
        base_weights=st.floats(min_value=2.0, max_value=180.0, allow_nan=False, allow_infinity=False),
        extra_weights=st.floats(min_value=0.0, max_value=80.0, allow_nan=False, allow_infinity=False),
        base_ctx=st.sampled_from([8_192, 16_384, 32_768, 65_536, 131_072]),
        ctx_mult=st.sampled_from([1, 2, 4]),
        layers=st.integers(min_value=16, max_value=80),
        gpu_count=st.sampled_from([1, 2, 4, 8]),
    )
    def test_memory_estimate_is_monotonic_in_weights_and_context(
        self,
        base_weights: float,
        extra_weights: float,
        base_ctx: int,
        ctx_mult: int,
        layers: int,
        gpu_count: int,
    ) -> None:
        tuning = tuning_for_objective(ServingObjective.GENERAL_PURPOSE)
        bigger_ctx = base_ctx * ctx_mult

        meta_small = _gguf_meta(base_weights, base_ctx, layers)
        est_small = estimate_memory(
            meta_small,
            weights_gb=base_weights,
            requirements=serving_requirements(base_ctx, objective=ServingObjective.GENERAL_PURPOSE),
            tuning=tuning,
            gpu_count=gpu_count,
        )

        meta_heavier = _gguf_meta(base_weights + extra_weights, base_ctx, layers)
        est_heavier = estimate_memory(
            meta_heavier,
            weights_gb=base_weights + extra_weights,
            requirements=serving_requirements(base_ctx, objective=ServingObjective.GENERAL_PURPOSE),
            tuning=tuning,
            gpu_count=gpu_count,
        )
        self.assertGreaterEqual(est_heavier.total_gb + 1e-6, est_small.total_gb)

        meta_longer = _gguf_meta(base_weights, bigger_ctx, layers)
        est_longer = estimate_memory(
            meta_longer,
            weights_gb=base_weights,
            requirements=serving_requirements(bigger_ctx, objective=ServingObjective.GENERAL_PURPOSE),
            tuning=tuning,
            gpu_count=gpu_count,
        )
        self.assertGreaterEqual(est_longer.total_gb + 1e-6, est_small.total_gb)

    @settings(max_examples=60, deadline=None)
    @given(
        gpu_type=st.sampled_from(["RTX 4090", "RTX 5090", "A100-80GB", "H100", "CMP 170HX"]),
        location=st.sampled_from(["US", "DE", "CN", "China, Beijing", "CA"]),
        cuda_ver=st.sampled_from([11.8, 12.2, 12.8, 13.0]),
        compute_cap=st.sampled_from([6.1, 7.5, 8.6, 8.9, 9.0]),
        down_mbps=st.sampled_from([80.0, 400.0, 2000.0]),
        hourly=st.floats(min_value=0.2, max_value=4.0, allow_nan=False, allow_infinity=False),
    )
    def test_v1_vast_comparison_and_v2_sizer_agree_on_vast_exclusion_rules(
        self,
        gpu_type: str,
        location: str,
        cuda_ver: float,
        compute_cap: float,
        down_mbps: float,
        hourly: float,
    ) -> None:
        weights_gb = 6.0
        context = 32_768
        meta = _gguf_meta(weights_gb, context, layers=32)
        offer = VastOffer(
            id="offer-prop",
            machine_id="m-prop",
            gpu_type=gpu_type,
            gpu_count=1,
            gpu_memory_gb=81.92,  # 80 GiB in Vast decimal GB
            reliability=0.995,
            disk_gb=120,
            costs=OfferCostBreakdown(
                compute_per_hour_usd=hourly,
                disk_per_hour_usd=0.02,
                total_per_hour_usd=hourly + 0.02,
                download_per_gb_usd=0.005,
            ),
            location=location,
            cuda_max_good=cuda_ver,
            compute_capability=compute_cap,
            inet_down_mbps=down_mbps,
        )
        # Verify NormalizedOffer preserves exact Vast fields without getattr.
        norm = NormalizedOffer.from_vast_offer(offer)
        self.assertEqual(norm.gpu_type, gpu_type)
        self.assertEqual(norm.offer_id, "offer-prop")

        profiles = tuple(
            _profiles_for_quant(
                repo_id="org/prop-GGUF",
                display_name="Prop",
                slug_hint="prop",
                context_tokens=context,
                quant="Q4_K_M",
                metadata=meta,
                modal_gpu_catalog=[],
                llamacpp_runtime_id="llama.cpp-b13499-cuda12",
            )
        )
        if not profiles:
            return
        (model,) = list_quick_deploy_models(profiles)
        req = serving_requirements(context, objective=ServingObjective.GENERAL_PURPOSE)
        tuning = tuning_for_objective(ServingObjective.GENERAL_PURPOSE)
        mem = estimate_memory(meta, weights_gb=weights_gb, requirements=req, tuning=tuning, gpu_count=1)
        inspection = ModelInspection(
            repo_id="org/prop-GGUF",
            engine=BackendType.LLAMACPP,
            quant="Q4_K_M",
            weights_gib=weights_gb,
            kv_and_overhead_gib=max(0.0, mem.total_gb - weights_gb),
            vision_supported=False,
            vision_enabled=False,
            architecture="llama",
            context_tokens=context,
            memory_estimate=mem,
            runtime_tuning=tuning,
        )
        spec = DeploySpec(repo_id="org/prop-GGUF", engine="llamacpp", providers=("vast",), context_tokens=context)

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LLM_LAUNCHPAD_ALLOW_CN_VAST", None)
            os.environ.pop("LLM_LAUNCHPAD_VAST_MIN_MBPS", None)
            v1_rows = vast_offers_for_model(model, (offer,))
            v2_rows = rank_placements(spec, inspection, vast_offers=[offer])

        # Whenever v2 admits an offer, v1 must not reject it on static exclusion gates (CMP/CN/CUDA/CC/WAN).
        self.assertEqual(bool(v1_rows), bool(v2_rows))

    @settings(max_examples=40, deadline=None)
    @given(
        weights_gb=st.floats(min_value=4.0, max_value=120.0, allow_nan=False, allow_infinity=False),
    )
    def test_v2_modal_placements_always_obey_modal_gpu_count_ladder(self, weights_gb: float) -> None:
        context = 32_768
        meta = _gguf_meta(weights_gb, context, layers=32)
        req = serving_requirements(context, objective=ServingObjective.GENERAL_PURPOSE)
        tuning = tuning_for_objective(ServingObjective.GENERAL_PURPOSE)
        mem = estimate_memory(meta, weights_gb=weights_gb, requirements=req, tuning=tuning, gpu_count=1)
        inspection = ModelInspection(
            repo_id="org/modal-prop-GGUF",
            engine=BackendType.LLAMACPP,
            quant="Q4_K_M",
            weights_gib=weights_gb,
            kv_and_overhead_gib=max(0.0, mem.total_gb - weights_gb),
            vision_supported=False,
            vision_enabled=False,
            architecture="llama",
            context_tokens=context,
            memory_estimate=mem,
            runtime_tuning=tuning,
        )
        spec = DeploySpec(repo_id="org/modal-prop-GGUF", engine="llamacpp", providers=("modal",), context_tokens=context)
        prices = dict.fromkeys(MODAL_GPU_MEMORY_GB, 2.0)
        ranked = rank_placements(spec, inspection, modal_prices=prices)
        for cand in ranked:
            self.assertEqual(cand.provider, "modal")
            self.assertIn(cand.gpu_count, modal_gpu_count_options(cand.gpu_type))


if __name__ == "__main__":
    unittest.main()
