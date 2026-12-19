from __future__ import annotations

import unittest
from unittest import mock

from llm_launchpad import Launchpad
from llm_launchpad.protocol.enums import BackendType, ComputeProvider
from llm_launchpad.protocol.events import LogEvent
from llm_launchpad.protocol.models import DeploymentConfig


def _stream(*lines: str):
    return iter(LogEvent(line=line) for line in lines)


class LaunchpadApiTests(unittest.TestCase):
    def _launchpad(self) -> tuple[Launchpad, mock.MagicMock]:
        orchestrator = mock.MagicMock()
        return Launchpad(orchestrator), orchestrator

    def test_deploy_drains_the_orchestrator_stream(self) -> None:
        launchpad, orchestrator = self._launchpad()
        orchestrator.deploy.return_value = _stream("preparing", "done")
        config = DeploymentConfig(backend=BackendType.LLAMACPP, repo_id="x/y", do_deploy=True)

        events = launchpad.deploy(config)

        orchestrator.deploy.assert_called_once_with(config)
        self.assertEqual([event.line for event in events], ["preparing", "done"])

    def test_status_forwards_provider_and_key(self) -> None:
        launchpad, orchestrator = self._launchpad()
        orchestrator.check_status.return_value = _stream("healthy")

        events = launchpad.status(
            BackendType.VLLM,
            "https://example.modal.run",
            provider=ComputeProvider.MODAL,
            api_key="secret",
        )

        self.assertEqual(
            orchestrator.check_status.call_args,
            mock.call(
                BackendType.VLLM,
                "https://example.modal.run",
                timeout=60,
                served_model_name=None,
                provider=ComputeProvider.MODAL,
                api_key="secret",
                pod_id=None,
            ),
        )
        self.assertEqual(len(events), 1)

    def test_stop_and_list_forward_identity(self) -> None:
        launchpad, orchestrator = self._launchpad()
        orchestrator.stop_app.return_value = _stream("stopped")
        orchestrator.list_deployments.return_value = _stream("one")

        launchpad.stop(BackendType.LLAMACPP, app_name="qwen3", provider=ComputeProvider.PRIME)
        launchpad.list_deployments(ComputeProvider.VAST)

        orchestrator.stop_app.assert_called_once_with(
            BackendType.LLAMACPP, app_name="qwen3", app_id=None, provider=ComputeProvider.PRIME
        )
        orchestrator.list_deployments.assert_called_once_with(ComputeProvider.VAST)

    def test_top_level_imports(self) -> None:
        import llm_launchpad

        self.assertIs(llm_launchpad.Launchpad, Launchpad)
        self.assertIs(llm_launchpad.DeploymentConfig, DeploymentConfig)


if __name__ == "__main__":
    unittest.main()
