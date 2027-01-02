from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from llm_launchpad.cli.main import app
from llm_launchpad.core import doctor as doctor_module
from llm_launchpad.core.doctor import (
    DoctorCheck,
    doctor_exit_code,
    run_doctor_checks,
)
from llm_launchpad.core.hf_auth import HuggingFaceAuthStatus
from llm_launchpad.core.provider_readiness import (
    ProviderReadiness,
    ProviderReadinessStage,
)
from llm_launchpad.protocol.enums import ComputeProvider


def _readiness(
    provider: ComputeProvider,
    stage: ProviderReadinessStage,
    detail: str = "",
    hint: str | None = None,
) -> ProviderReadiness:
    return ProviderReadiness(provider=provider, stage=stage, detail=detail, hint=hint)


def _ready(provider: ComputeProvider, detail: str = "verified") -> ProviderReadiness:
    return _readiness(provider, ProviderReadinessStage.READY, detail)


def _missing(provider: ComputeProvider) -> ProviderReadiness:
    return _readiness(
        provider,
        ProviderReadinessStage.MISSING_CREDENTIALS,
        "no API key configured",
        "authenticate to enable this provider",
    )


def _ok_checks() -> tuple[DoctorCheck, ...]:
    return (
        DoctorCheck(name="Local state directory", ok=True, detail="/tmp/state"),
        DoctorCheck(name="Modal auth", ok=True, detail="authenticated"),
        DoctorCheck(name="Prime Intellect auth", ok=True, detail="API key found"),
        DoctorCheck(name="Vast.ai auth", ok=True, required=False, detail="API key found (stored)"),
        DoctorCheck(name="Compute provider", ok=True, detail="Modal, Prime Intellect, Vast.ai"),
        DoctorCheck(name="Hugging Face auth", ok=True, detail="logged in"),
        DoctorCheck(name="Debug log", ok=True, detail="/tmp/log"),
    )


class DoctorCheckLogicTests(unittest.TestCase):
    def test_exit_code_zero_when_all_required_pass(self) -> None:
        self.assertEqual(doctor_exit_code(_ok_checks()), 0)

    def test_exit_code_one_when_required_check_fails(self) -> None:
        checks = (
            DoctorCheck(name="Modal auth", ok=False, hint="run: modal setup"),
            DoctorCheck(name="Hugging Face auth", ok=True),
        )
        self.assertEqual(doctor_exit_code(checks), 1)

    def test_optional_failure_does_not_change_exit_code(self) -> None:
        checks = (
            DoctorCheck(name="Hugging Face auth", ok=True),
            DoctorCheck(
                name="Vast.ai auth",
                ok=False,
                required=False,
                hint="optional",
            ),
        )
        self.assertEqual(doctor_exit_code(checks), 0)


class RunDoctorChecksTests(unittest.TestCase):
    def setUp(self) -> None:
        patchers = [
            mock.patch.object(
                doctor_module,
                "check_modal_readiness",
                return_value=_ready(ComputeProvider.MODAL, "authenticated (profile: default)"),
            ),
            mock.patch.object(
                doctor_module,
                "check_prime_readiness",
                return_value=_ready(ComputeProvider.PRIME, "API key verified"),
            ),
            mock.patch.object(
                doctor_module,
                "check_vast_readiness",
                return_value=_ready(ComputeProvider.VAST, "verified (stored)"),
            ),
            mock.patch.object(
                doctor_module,
                "get_huggingface_auth_status",
                return_value=HuggingFaceAuthStatus(authenticated=True, username="hf-user"),
            ),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_all_ok_when_every_service_is_authenticated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checks = run_doctor_checks(settings_dir=Path(tmp))

        self.assertTrue(all(check.ok for check in checks))
        by_name = {check.name for check in checks}
        self.assertIn("Modal auth", by_name)
        self.assertIn("Prime Intellect auth", by_name)
        self.assertIn("Vast.ai auth", by_name)
        self.assertIn("Compute provider", by_name)
        self.assertIn("Hugging Face auth", by_name)
        self.assertIn("Debug log", by_name)
        self.assertEqual(doctor_exit_code(checks), 0)

    def test_missing_vast_key_warns_without_contacting_the_api(self) -> None:
        with mock.patch.object(
            doctor_module,
            "check_vast_readiness",
            return_value=_readiness(
                ComputeProvider.VAST,
                ProviderReadinessStage.MISSING_CREDENTIALS,
                "no API key configured",
                "run: llm-launchpad vast-auth login (or set VAST_API_KEY)",
            ),
        ), mock.patch(
            "llm_launchpad.core.vast_backend.requests.request"
        ) as request:
            checks = run_doctor_checks(settings_dir=Path(tempfile.gettempdir()))
        vast = next(check for check in checks if check.name == "Vast.ai auth")
        self.assertFalse(vast.ok)
        self.assertFalse(vast.required)
        self.assertIn("vast-auth login", vast.hint or "")
        # Modal and Prime are authenticated here, so a provider nobody uses
        # must not fail the run.
        self.assertEqual(doctor_exit_code(checks), 0)
        # A missing key is reported from local state without any API call.
        request.assert_not_called()

    def test_missing_modal_cli_reports_hint(self) -> None:
        with mock.patch.object(
            doctor_module,
            "check_modal_readiness",
            return_value=_readiness(
                ComputeProvider.MODAL,
                ProviderReadinessStage.NOT_INSTALLED,
                "Modal CLI not found",
                "reinstall llm-launchpad, then run: modal setup",
            ),
        ):
            checks = run_doctor_checks(settings_dir=Path(tempfile.gettempdir()))

        modal_cli = next(check for check in checks if check.name == "Modal CLI")
        self.assertFalse(modal_cli.ok)
        self.assertIn("modal setup", modal_cli.hint or "")
        self.assertEqual(doctor_exit_code(checks), 0)

    def test_unauthenticated_modal_reports_hint(self) -> None:
        with mock.patch.object(
            doctor_module,
            "check_modal_readiness",
            return_value=_readiness(
                ComputeProvider.MODAL,
                ProviderReadinessStage.AUTH_FAILED,
                "not authenticated",
                "run: modal setup",
            ),
        ):
            checks = run_doctor_checks(settings_dir=Path(tempfile.gettempdir()))

        modal_auth = next(check for check in checks if check.name == "Modal auth")
        self.assertFalse(modal_auth.ok)
        self.assertIn("modal setup", modal_auth.hint or "")
        self.assertEqual(doctor_exit_code(checks), 0)

    def test_one_authenticated_provider_is_enough_and_none_is_a_failure(self) -> None:
        """Deploying needs one provider, which is what the TUI gates on."""
        providers = (ComputeProvider.MODAL, ComputeProvider.PRIME, ComputeProvider.VAST)
        check_names = {
            ComputeProvider.MODAL: "check_modal_readiness",
            ComputeProvider.PRIME: "check_prime_readiness",
            ComputeProvider.VAST: "check_vast_readiness",
        }
        for present in providers:
            with self.subTest(provider=present.value):
                patchers = [
                    mock.patch.object(
                        doctor_module,
                        name,
                        return_value=(
                            _ready(provider) if provider == present else _missing(provider)
                        ),
                    )
                    for provider, name in check_names.items()
                ]
                for patcher in patchers:
                    patcher.start()
                try:
                    checks = run_doctor_checks(settings_dir=Path(tempfile.gettempdir()))
                finally:
                    for patcher in patchers:
                        patcher.stop()
            provider = next(check for check in checks if check.name == "Compute provider")
            self.assertTrue(provider.ok)
            self.assertEqual(doctor_exit_code(checks), 0)

        with mock.patch.object(
            doctor_module, "check_modal_readiness",
            return_value=_missing(ComputeProvider.MODAL),
        ), mock.patch.object(
            doctor_module, "check_prime_readiness",
            return_value=_missing(ComputeProvider.PRIME),
        ), mock.patch.object(
            doctor_module, "check_vast_readiness",
            return_value=_missing(ComputeProvider.VAST),
        ), mock.patch(
            "llm_launchpad.providers.local_host.probe_local_compute",
            return_value=None,
        ), mock.patch(
            "llm_launchpad.engines.spec.GLOBAL_MANIFEST_PATH",
            Path(tempfile.gettempdir()) / "llm_launchpad_missing_manifest.toml",
        ):
            checks = run_doctor_checks(settings_dir=Path(tempfile.gettempdir()))
        provider = next(check for check in checks if check.name == "Compute provider")
        self.assertFalse(provider.ok)
        self.assertTrue(provider.required)
        self.assertEqual(doctor_exit_code(checks), 1)

    def test_local_only_workstation_passes_compute_provider_check(self) -> None:
        from llm_launchpad.providers.local_host import LocalComputeInfo

        local = LocalComputeInfo(
            accelerator="Apple Silicon",
            count=1,
            per_device_vram_gib=44.8,
            runner="llama-server",
            has_apple_silicon=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(
                    doctor_module,
                    "check_modal_readiness",
                    return_value=_missing(ComputeProvider.MODAL),
                ),
                mock.patch.object(
                    doctor_module,
                    "check_prime_readiness",
                    return_value=_missing(ComputeProvider.PRIME),
                ),
                mock.patch.object(
                    doctor_module,
                    "check_vast_readiness",
                    return_value=_missing(ComputeProvider.VAST),
                ),
                mock.patch(
                    "llm_launchpad.providers.local_host.probe_local_compute",
                    return_value=local,
                ),
                mock.patch(
                    "llm_launchpad.engines.spec.GLOBAL_MANIFEST_PATH",
                    Path(tmp) / "missing-launchpad.toml",
                ),
            ):
                checks = run_doctor_checks(settings_dir=Path(tmp))
        provider = next(check for check in checks if check.name == "Compute provider")
        self.assertTrue(provider.ok)
        self.assertTrue(provider.required)
        self.assertIn("Local", provider.detail)
        local_check = next(check for check in checks if check.name == "Local compute")
        self.assertTrue(local_check.ok)
        self.assertEqual(doctor_exit_code(checks), 0)

    def test_detected_but_unrunnable_local_compute_does_not_satisfy_provider_check(self) -> None:
        from llm_launchpad.providers.local_host import LocalComputeInfo

        local = LocalComputeInfo(
            accelerator="RTX 4090",
            count=1,
            per_device_vram_gib=24.0,
            runner="none",
            has_nvidia=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(
                    doctor_module,
                    "check_modal_readiness",
                    return_value=_missing(ComputeProvider.MODAL),
                ),
                mock.patch.object(
                    doctor_module,
                    "check_prime_readiness",
                    return_value=_missing(ComputeProvider.PRIME),
                ),
                mock.patch.object(
                    doctor_module,
                    "check_vast_readiness",
                    return_value=_missing(ComputeProvider.VAST),
                ),
                mock.patch(
                    "llm_launchpad.providers.local_host.probe_local_compute",
                    return_value=local,
                ),
                mock.patch(
                    "llm_launchpad.engines.spec.GLOBAL_MANIFEST_PATH",
                    Path(tmp) / "missing-launchpad.toml",
                ),
            ):
                checks = run_doctor_checks(settings_dir=Path(tmp))
        provider = next(check for check in checks if check.name == "Compute provider")
        self.assertFalse(provider.ok)
        self.assertEqual(doctor_exit_code(checks), 1)

    def test_mlx_lm_only_local_compute_does_not_satisfy_provider_check(self) -> None:
        from llm_launchpad.providers.local_host import LocalComputeInfo

        local = LocalComputeInfo(
            accelerator="Apple Silicon",
            count=1,
            per_device_vram_gib=44.8,
            runner="mlx-lm",
            has_apple_silicon=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(
                    doctor_module,
                    "check_modal_readiness",
                    return_value=_missing(ComputeProvider.MODAL),
                ),
                mock.patch.object(
                    doctor_module,
                    "check_prime_readiness",
                    return_value=_missing(ComputeProvider.PRIME),
                ),
                mock.patch.object(
                    doctor_module,
                    "check_vast_readiness",
                    return_value=_missing(ComputeProvider.VAST),
                ),
                mock.patch(
                    "llm_launchpad.providers.local_host.probe_local_compute",
                    return_value=local,
                ),
                mock.patch(
                    "llm_launchpad.engines.spec.GLOBAL_MANIFEST_PATH",
                    Path(tmp) / "missing-launchpad.toml",
                ),
            ):
                checks = run_doctor_checks(settings_dir=Path(tmp))
        provider = next(check for check in checks if check.name == "Compute provider")
        self.assertFalse(provider.ok)
        self.assertEqual(doctor_exit_code(checks), 1)

    def test_unwritable_state_dir_fails(self) -> None:
        blocker = Path(tempfile.gettempdir()) / "llm_launchpad_doctor_blocker"
        blocker.write_text("not a directory")
        self.addCleanup(blocker.unlink, missing_ok=True)

        checks = run_doctor_checks(settings_dir=blocker / "state")

        state_check = next(check for check in checks if check.name == "Local state directory")
        self.assertFalse(state_check.ok)
        self.assertEqual(doctor_exit_code(checks), 1)

class DoctorCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_cli_exits_zero_and_lists_checks_when_healthy(self) -> None:
        with mock.patch.object(
            doctor_module, "run_doctor_checks", return_value=_ok_checks()
        ):
            result = self.runner.invoke(app, ["doctor"])

        self.assertEqual(result.exit_code, 0)
        self.assertIn("[ok] Modal auth", result.output)
        self.assertIn("[ok] Hugging Face auth", result.output)
        self.assertIn("Debug log:", result.output)

    def test_cli_exits_nonzero_and_prints_hint_when_required_check_fails(self) -> None:
        checks = tuple(
            replace(
                check,
                ok=check.name != "Modal auth",
                detail="not authenticated"
                if check.name == "Modal auth"
                else check.detail,
                hint="run: modal setup" if check.name == "Modal auth" else check.hint,
            )
            for check in _ok_checks()
        )
        with mock.patch.object(
            doctor_module, "run_doctor_checks", return_value=checks
        ):
            result = self.runner.invoke(app, ["doctor"])

        self.assertEqual(result.exit_code, 1)
        self.assertIn("[FAIL] Modal auth", result.output)
        self.assertIn("fix: run: modal setup", result.output)

    def test_cli_marks_optional_failure_as_warn(self) -> None:
        checks = tuple(
            replace(
                check,
                ok=check.name != "Vast.ai auth",
                hint="optional: run: llm-launchpad vast-auth login"
                if check.name == "Vast.ai auth"
                else check.hint,
            )
            for check in _ok_checks()
        )
        with mock.patch.object(
            doctor_module, "run_doctor_checks", return_value=checks
        ):
            result = self.runner.invoke(app, ["doctor"])

        self.assertEqual(result.exit_code, 0)
        self.assertIn("[warn] Vast.ai auth", result.output)


if __name__ == "__main__":
    unittest.main()
