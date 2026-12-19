from __future__ import annotations

import json
import os
import stat
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from typer.testing import CliRunner

from llm_launchpad.cli.main import app
from llm_launchpad.core.prime_auth import (
    clear_prime_api_key,
    get_prime_auth_status,
    load_prime_config,
    normalize_prime_api_key,
    save_prime_api_key,
)


class PrimeAuthStoreTests(unittest.TestCase):
    def test_save_merges_into_existing_config_and_restricts_permissions(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / ".prime" / "config.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"current_environment": "production", "team_id": "team-1"}))
            saved = save_prime_api_key("  prime-key-123  ", config_path=path)
            self.assertEqual(saved, path)
            payload = json.loads(path.read_text())
            self.assertEqual(payload["api_key"], "prime-key-123")
            self.assertEqual(payload["team_id"], "team-1")
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            with unittest.mock.patch.dict(os.environ, {}, clear=True):
                self.assertTrue(get_prime_auth_status(path).authenticated)
                self.assertEqual(load_prime_config(path).api_key, "prime-key-123")

    def test_save_rejects_empty_and_spaced_keys(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for bad in ("", "  ", "has space"):
                with self.assertRaisesRegex(ValueError, "non-empty"):
                    save_prime_api_key(bad, config_path=path)
            self.assertFalse(path.exists())

    def test_normalize_rejects_control_characters(self) -> None:
        with self.assertRaises(ValueError):
            normalize_prime_api_key("key\ninjected")

    def test_clear_removes_only_the_key(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            save_prime_api_key("prime-key-123", config_path=path)
            path.write_text(json.dumps({**json.loads(path.read_text()), "team_id": "team-1"}))
            self.assertTrue(clear_prime_api_key(config_path=path))
            self.assertEqual(json.loads(path.read_text()), {"team_id": "team-1"})
            self.assertFalse(clear_prime_api_key(config_path=path))

    def test_clear_removes_file_when_key_was_all_it_had(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            save_prime_api_key("prime-key-123", config_path=path)
            self.assertTrue(clear_prime_api_key(config_path=path))
            self.assertFalse(path.exists())


class PrimeAuthCliTests(unittest.TestCase):
    def test_login_from_stdin_and_status_local(self) -> None:
        import unittest.mock as mock

        runner = CliRunner()
        with TemporaryDirectory() as directory:
            path = Path(directory) / ".prime" / "config.json"
            with mock.patch("llm_launchpad.core.prime_auth.PRIME_CONFIG_PATH", path):
                result = runner.invoke(app, ["prime-auth", "login", "--key-stdin"], input="prime-key-123\n")
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(json.loads(path.read_text())["api_key"], "prime-key-123")
                local = runner.invoke(app, ["prime-auth", "status", "--local"])
                self.assertEqual(local.exit_code, 0, local.output)
                self.assertIn("not verified", local.output)


if __name__ == "__main__":
    unittest.main()
