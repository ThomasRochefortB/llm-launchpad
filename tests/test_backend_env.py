from __future__ import annotations

import unittest
from unittest import mock

from llm_launchpad.core.backend import ModalBackend
from llm_launchpad.protocol.enums import BackendType
from llm_launchpad.protocol.models import DeploymentConfig, LaunchpadSettings


class BackendEnvTests(unittest.TestCase):
    def test_vllm_reasoning_and_tool_fields_are_forwarded(self) -> None:
        config = DeploymentConfig(
            backend=BackendType.VLLM,
            model_name="Qwen/Qwen3-8B",
            trust_remote_code=True,
            reasoning_parser="qwen3",
            tool_call_parser="qwen3_xml",
            default_chat_template_kwargs='{"enable_thinking": false}',
        )

        env = ModalBackend.env_for_backend(config)
        self.assertEqual(env["MODEL_NAME"], "Qwen/Qwen3-8B")
        self.assertEqual(env["TRUST_REMOTE_CODE"], "true")
        self.assertEqual(env["REASONING_PARSER"], "qwen3")
        self.assertEqual(env["TOOL_CALL_PARSER"], "qwen3_xml")
        self.assertEqual(env["DEFAULT_CHAT_TEMPLATE_KWARGS"], '{"enable_thinking": false}')

    def test_vllm_concurrency_is_stated_rather_than_inherited(self) -> None:
        """The pinned images disagree on the default; the deployment decides."""
        env = ModalBackend.env_for_backend(
            DeploymentConfig(backend=BackendType.VLLM, model_name="Qwen/Qwen3-8B")
        )
        self.assertEqual(env["MAX_NUM_SEQS"], "256")
        chosen = ModalBackend.env_for_backend(
            DeploymentConfig(
                backend=BackendType.VLLM,
                model_name="Qwen/Qwen3-8B",
                max_concurrent_sequences=32,
            )
        )
        self.assertEqual(chosen["MAX_NUM_SEQS"], "32")

    def test_vllm_endpoint_key_is_passed_by_environment(self) -> None:
        """vLLM reads VLLM_API_KEY itself; argv would expose it to `ps`."""
        env = ModalBackend.env_for_backend(
            DeploymentConfig(
                backend=BackendType.VLLM,
                model_name="Qwen/Qwen3-8B",
                endpoint_api_key="minted-endpoint-key",
            )
        )
        self.assertEqual(env["VLLM_API_KEY"], "minted-endpoint-key")

    def test_llamacpp_endpoint_key_is_passed_by_environment(self) -> None:
        """llama.cpp reads LLAMA_ARG_API_KEY itself; the local entrypoint
        persists it into the volume config for the deployed web server."""
        env = ModalBackend.env_for_backend(
            DeploymentConfig(
                backend=BackendType.LLAMACPP,
                repo_id="unsloth/Qwen3-4B-GGUF",
                quant="Q4_K_M",
                endpoint_api_key="minted-endpoint-key",
            )
        )
        self.assertEqual(env["LLAMA_ARG_API_KEY"], "minted-endpoint-key")

    def test_llamacpp_endpoint_key_is_omitted_when_unset(self) -> None:
        env = ModalBackend.env_for_backend(
            DeploymentConfig(
                backend=BackendType.LLAMACPP,
                repo_id="unsloth/Qwen3-4B-GGUF",
                quant="Q4_K_M",
            )
        )
        self.assertNotIn("LLAMA_ARG_API_KEY", env)

    def test_vllm_context_cap_reaches_the_modal_app(self) -> None:
        """The served context has to cross into the app as an env var."""
        config = DeploymentConfig(
            backend=BackendType.VLLM,
            model_name="Qwen/Qwen3.8-27B",
            max_context_tokens=32768,
        )

        env = ModalBackend.env_for_backend(config)
        self.assertEqual(env["MAX_MODEL_LEN"], "32768")
        self.assertNotIn(
            "MAX_MODEL_LEN",
            ModalBackend.env_for_backend(
                DeploymentConfig(backend=BackendType.VLLM, model_name="Qwen/Qwen3-8B")
            ),
        )

    def test_vllm_reasoning_and_tool_fields_are_omitted_when_empty(self) -> None:
        config = DeploymentConfig(
            backend=BackendType.VLLM,
            model_name="Qwen/Qwen3-8B",
            trust_remote_code=None,
            reasoning_parser=None,
            tool_call_parser="",
            default_chat_template_kwargs="",
        )

        env = ModalBackend.env_for_backend(config)
        self.assertNotIn("TRUST_REMOTE_CODE", env)
        self.assertNotIn("REASONING_PARSER", env)
        self.assertNotIn("TOOL_CALL_PARSER", env)
        self.assertNotIn("DEFAULT_CHAT_TEMPLATE_KWARGS", env)

    def test_build_full_env_uses_deployment_gpu_config(self) -> None:
        settings = LaunchpadSettings(scaledown_window=900)
        config = DeploymentConfig(
            backend=BackendType.LLAMACPP,
            gpu_type="H100",
            gpu_count=2,
        )
        env = ModalBackend.build_full_env(settings, config)
        self.assertEqual(env["GPU_CONFIG"], "H100:2")
        self.assertEqual(env["SCALEDOWN_WINDOW"], "900")

    def test_build_full_env_ignores_blank_gpu_type(self) -> None:
        settings = LaunchpadSettings()
        config = DeploymentConfig(
            backend=BackendType.LLAMACPP,
            gpu_type="   ",
            gpu_count=2,
        )
        env = ModalBackend.build_full_env(settings, config)
        self.assertNotIn("GPU_CONFIG", env)

    def test_vllm_n_gpu_is_independent_from_deployment_gpu_count(self) -> None:
        settings = LaunchpadSettings()
        config = DeploymentConfig(
            backend=BackendType.VLLM,
            gpu_type="A100-80GB",
            gpu_count=2,
            n_gpu=4,
        )
        env = ModalBackend.build_full_env(settings, config)
        self.assertEqual(env["GPU_CONFIG"], "A100-80GB:2")
        self.assertEqual(env["N_GPU"], "4")

    def test_env_for_backend_includes_function_slug(self) -> None:
        config = DeploymentConfig(
            backend=BackendType.LLAMACPP,
            app_name="llamacpp-prod",
            function_slug="alpha-bravo",
        )
        env = ModalBackend.env_for_backend(config)
        self.assertEqual(env["MODAL_APP_NAME"], "llamacpp-prod")
        self.assertEqual(env["MODAL_FUNCTION_SLUG"], "alpha-bravo")


class ModalDeployMintingTests(unittest.TestCase):
    """deploy_modal mints an endpoint key for every public-URL deploy."""

    def _deploy(self, config: DeploymentConfig) -> dict[str, str]:
        from llm_launchpad.core.modal_deployment import deploy_modal

        captured: dict[str, str] = {}

        def capture(_config: DeploymentConfig, env: dict[str, str]):
            captured.update(env)
            return iter(())

        store = mock.MagicMock()
        store.load.return_value = LaunchpadSettings()
        with mock.patch("llm_launchpad.core.modal_deployment.ConfigStore", return_value=store):
            list(
                deploy_modal(
                    config,
                    config_store=store,
                    slug_factory=lambda: "test-slug",
                    llamacpp_deployer=capture,
                    vllm_deployer=capture,
                )
            )
        return captured

    def test_llamacpp_deploy_mints_key_into_env(self) -> None:
        config = DeploymentConfig(backend=BackendType.LLAMACPP, repo_id="x/y", do_deploy=True)
        env = self._deploy(config)
        self.assertTrue(config.endpoint_api_key)
        self.assertEqual(env["LLAMA_ARG_API_KEY"], config.endpoint_api_key)

    def test_llamacpp_prep_mints_key_so_switch_keeps_auth(self) -> None:
        config = DeploymentConfig(backend=BackendType.LLAMACPP, repo_id="x/y", do_deploy=False)
        env = self._deploy(config)
        self.assertTrue(config.endpoint_api_key)
        self.assertEqual(env["LLAMA_ARG_API_KEY"], config.endpoint_api_key)

    def test_caller_chosen_key_is_kept(self) -> None:
        config = DeploymentConfig(
            backend=BackendType.LLAMACPP, repo_id="x/y", do_deploy=True, endpoint_api_key="chosen",
        )
        env = self._deploy(config)
        self.assertEqual(config.endpoint_api_key, "chosen")
        self.assertEqual(env["LLAMA_ARG_API_KEY"], "chosen")

    def test_vllm_non_deploy_run_does_not_mint(self) -> None:
        config = DeploymentConfig(backend=BackendType.VLLM, model_name="x/y", do_deploy=False)
        self._deploy(config)
        self.assertIsNone(config.endpoint_api_key)


if __name__ == "__main__":
    unittest.main()
