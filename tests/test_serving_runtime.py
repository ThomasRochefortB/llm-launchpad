from __future__ import annotations

import unittest

from llm_launchpad.core.llamacpp_planner import serving_requirements, tuning_for_objective
from llm_launchpad.core.serving_runtime import vllm_max_num_seqs, vllm_serve_args
from llm_launchpad.protocol.enums import ServingObjective
from llm_launchpad.protocol.models import DeploymentConfig


class VllmConcurrencyTests(unittest.TestCase):
    def test_explicit_concurrency_wins(self) -> None:
        config = DeploymentConfig(max_concurrent_sequences=9)
        self.assertEqual(vllm_max_num_seqs(config), 9)

    def test_runtime_tuning_supplies_the_slot_count(self) -> None:
        config = DeploymentConfig(
            runtime_tuning=tuning_for_objective(ServingObjective.THROUGHPUT),
        )
        self.assertEqual(vllm_max_num_seqs(config), 6)

    def test_objective_supplies_the_slot_count(self) -> None:
        config = DeploymentConfig(
            serving_requirements=serving_requirements(65_536, objective=ServingObjective.INTERACTIVE),
        )
        self.assertEqual(vllm_max_num_seqs(config), 2)

    def test_default_is_balanced_capacity_not_vllm_default(self) -> None:
        self.assertEqual(vllm_max_num_seqs(DeploymentConfig()), 4)

    def test_serve_args_pin_concurrency_and_prefix_caching(self) -> None:
        args = vllm_serve_args(DeploymentConfig(model_name="Qwen/Qwen3-4B"), host="127.0.0.1", port=8000)
        self.assertEqual(args[args.index("--max-num-seqs") + 1], "4")
        self.assertIn("--enable-prefix-caching", args)


if __name__ == "__main__":
    unittest.main()
