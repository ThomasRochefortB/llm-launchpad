from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest


def _load_drift_module():
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "check_llamacpp_drift.py"
    )
    spec = importlib.util.spec_from_file_location("check_llamacpp_drift", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_PINNED = {
    "runtime_build": "b12464",
    "source_revision": "d3c3e242c16b8cbf51400fad410cd69b22d64f35",
    "architectures": ["llama", "qwen35"],
}


class LlamaCppDriftTests(unittest.TestCase):
    def test_parse_build_number_accepts_only_build_tags(self) -> None:
        drift = _load_drift_module()

        self.assertEqual(drift.parse_build_number("b13525"), 13525)
        self.assertIsNone(drift.parse_build_number("v1.2.0"))
        self.assertIsNone(drift.parse_build_number("b"))
        self.assertIsNone(drift.parse_build_number(None))

    def test_same_build_is_not_drift(self) -> None:
        drift = _load_drift_module()

        report = drift.assess_drift(_PINNED, "b12464", "abc", ["llama", "qwen35"])

        self.assertFalse(report.drifted)
        self.assertEqual(report.new_architectures, ())

    def test_newer_build_is_drift_and_reports_new_architectures(self) -> None:
        drift = _load_drift_module()

        report = drift.assess_drift(
            _PINNED, "b13525", "a902b6a890", ["llama", "qwen35", "nemochonk"]
        )

        self.assertTrue(report.drifted)
        self.assertEqual(report.new_architectures, ("nemochonk",))
        self.assertTrue(report.architectures_checked)

    def test_build_only_check_still_detects_a_newer_build(self) -> None:
        drift = _load_drift_module()

        report = drift.assess_drift(_PINNED, "b13525", None)

        self.assertTrue(report.drifted)
        self.assertFalse(report.architectures_checked)

    def test_older_upstream_build_is_not_drift(self) -> None:
        drift = _load_drift_module()

        self.assertFalse(drift.assess_drift(_PINNED, "b12000", None).drifted)

    def test_max_server_cuda_build_ignores_other_tag_shapes(self) -> None:
        drift = _load_drift_module()

        self.assertEqual(
            drift._max_server_cuda_build(
                [
                    "server-cuda-b13409",
                    "server-cuda12-b13499",
                    "server-cuda-b13499",
                    "light-cuda-b13525",
                    "server-cuda-b9",
                    "latest",
                ]
            ),
            "b13499",
        )
        self.assertIsNone(drift._max_server_cuda_build(["latest", "server-cuda"]))


if __name__ == "__main__":
    unittest.main()
