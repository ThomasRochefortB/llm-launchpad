from __future__ import annotations

import unittest
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import tomllib

import llm_launchpad

from llm_launchpad._version import __version__ as source_version

REPO_ROOT = Path(__file__).resolve().parents[1]


class ReleaseMetadataTests(unittest.TestCase):
    def test_package_exports_single_source_version(self) -> None:
        self.assertEqual(llm_launchpad.__version__, source_version)

    def test_distribution_metadata_matches_package_version(self) -> None:
        try:
            dist_version = version("llm-launchpad")
        except PackageNotFoundError:
            self.skipTest("Package metadata is unavailable in this environment.")

        self.assertEqual(dist_version, llm_launchpad.__version__)

    def test_pyproject_exposes_required_console_scripts(self) -> None:
        """Guard against accidentally dropping the bundled `modal` CLI script."""
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        scripts = data["project"]["scripts"]
        self.assertEqual(scripts["llm-launchpad"], "llm_launchpad.cli.main:main")
        self.assertEqual(scripts["launchpad"], "llm_launchpad.cli.main:main")
        self.assertEqual(scripts["modal"], "modal.__main__:main")

    def test_pytest_disables_the_unused_anyio_plugin(self) -> None:
        """Keep anyio's pytest 10-incompatible plugin out of this unittest suite."""
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        addopts = data["tool"]["pytest"]["ini_options"]["addopts"]
        self.assertIn("-p", addopts)
        self.assertIn("no:anyio", addopts)
