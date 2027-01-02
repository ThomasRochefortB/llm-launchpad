"""Focused coverage for Vast's key management and SSH transport helpers."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import stat
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from llm_launchpad.core.vast_ssh import SSH_REJECTED, SSH_UNREACHABLE, VastSsh, VastSshError
from llm_launchpad.protocol.models import VastInstance


def _instance() -> VastInstance:
    return VastInstance("900", "label", "running", "42", "ssh12.vast.ai", 1234)


class VastSshKeyTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "saved" / "rental"
        self.ssh = VastSsh(self.directory)

    def test_public_key_creates_directory_and_key_then_reads_it(self) -> None:
        generated = Mock(stdout="")
        exported = Mock(stdout="ssh-ed25519 AAAA test\n")
        with patch.object(self.ssh, "_run", side_effect=[generated, exported]) as run:
            public_key = self.ssh.public_key()

        self.assertEqual(public_key, "ssh-ed25519 AAAA test")
        self.assertTrue(self.directory.is_dir())
        self.assertEqual(stat.S_IMODE(self.directory.stat().st_mode), 0o700)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(
            run.call_args_list[0].args[0],
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(self.ssh.key)],
        )
        self.assertEqual(
            run.call_args_list[1].args[0],
            ["ssh-keygen", "-y", "-f", str(self.ssh.key)],
        )

    def test_public_key_reuses_an_existing_key(self) -> None:
        self.directory.mkdir(parents=True)
        self.ssh.key.write_text("existing", encoding="utf-8")
        with patch.object(
            self.ssh, "_run", return_value=Mock(stdout="ssh-ed25519 EXISTING\n")
        ) as run:
            public_key = self.ssh.public_key()

        self.assertEqual(public_key, "ssh-ed25519 EXISTING")
        run.assert_called_once_with(["ssh-keygen", "-y", "-f", str(self.ssh.key)])

    def test_clear_host_key_removes_file_and_ignores_errors(self) -> None:
        self.directory.mkdir(parents=True)
        known_hosts = self.directory / "known_hosts"
        known_hosts.write_text("host key", encoding="utf-8")
        self.ssh.clear_host_key()
        self.assertFalse(known_hosts.exists())

        # A directory in its place cannot be unlinked; cleanup stays best effort.
        known_hosts.mkdir()
        self.ssh.clear_host_key()
        self.assertTrue(known_hosts.is_dir())


class VastSshTransportTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.ssh = VastSsh(self.directory)
        self.instance = _instance()

    def test_run_success_returns_stdout_and_forwards_input(self) -> None:
        result = subprocess.CompletedProcess(["ssh"], 0, "out", "")
        with patch("llm_launchpad.core.vast_ssh.subprocess.run", return_value=result) as run:
            returned = self.ssh._run(["ssh", "host"], input_text="input", timeout=7)

        self.assertIs(returned, result)
        run.assert_called_once_with(
            ["ssh", "host"],
            input="input",
            capture_output=True,
            text=True,
            timeout=7,
        )

    def test_run_wraps_os_errors_with_default_reason(self) -> None:
        with patch("llm_launchpad.core.vast_ssh.subprocess.run", side_effect=OSError("missing")):
            with self.assertRaises(VastSshError) as caught:
                self.ssh._run(["ssh"])
        self.assertEqual(caught.exception.reason, SSH_UNREACHABLE)
        self.assertIn("could not complete", str(caught.exception))

    def test_run_command_uses_control_socket_only_when_multiplexed_and_open(self) -> None:
        expected_args = [*self.ssh.args(self.instance), "root@ssh12.vast.ai", "echo hi"]
        with patch.object(self.ssh, "_run", return_value=Mock(stdout="hello\n")) as run:
            output = self.ssh.run(self.instance, "echo hi", input_text="stdin", multiplex=False)
        self.assertEqual(output, "hello\n")
        self.assertEqual(run.call_args.args[0], expected_args)
        self.assertEqual(run.call_args.kwargs, {"input_text": "stdin"})

        with patch.object(self.ssh, "_run", return_value=Mock(stdout="")) as run:
            self.ssh.run(self.instance, "echo hi", multiplex=True)
        self.assertNotIn("-S", run.call_args.args[0])

        self.ssh.control.write_text("", encoding="utf-8")
        with patch.object(self.ssh, "_run", return_value=Mock(stdout="")) as run:
            self.ssh.run(self.instance, "echo hi", multiplex=True)
        self.assertEqual(
            run.call_args.args[0],
            [*self.ssh.args(self.instance), "-S", str(self.ssh.control), "root@ssh12.vast.ai", "echo hi"],
        )

    def test_connected_checks_socket_and_treats_errors_as_disconnected(self) -> None:
        with patch.object(self.ssh, "_run") as run:
            self.assertFalse(self.ssh.connected(self.instance))
            run.assert_not_called()

        self.ssh.control.write_text("", encoding="utf-8")
        with patch.object(self.ssh, "_run", return_value=Mock(stdout="")) as run:
            self.assertTrue(self.ssh.connected(self.instance))
            self.assertEqual(
                run.call_args.args[0],
                [
                    *self.ssh.args(self.instance),
                    "-S",
                    str(self.ssh.control),
                    "-O",
                    "check",
                    "root@ssh12.vast.ai",
                ],
            )

        with patch.object(
            self.ssh,
            "_run",
            side_effect=VastSshError("refused", SSH_REJECTED),
        ):
            self.assertFalse(self.ssh.connected(self.instance))

        with patch.object(self.ssh, "_run", side_effect=ValueError("bad host")):
            self.assertFalse(self.ssh.connected(self.instance))

    def test_connect_reuses_connected_tunnel_with_known_port(self) -> None:
        self.ssh.control.write_text("", encoding="utf-8")
        with patch.object(self.ssh, "_run", return_value=Mock(stdout="")) as run:
            self.assertEqual(self.ssh.connect(self.instance, 48123), 48123)
        run.assert_called_once()

    def test_connect_rejects_connected_tunnel_without_recorded_port(self) -> None:
        self.ssh.control.write_text("", encoding="utf-8")
        with patch.object(self.ssh, "_run", return_value=Mock(stdout="")):
            with self.assertRaisesRegex(ValueError, "no recorded local port"):
                self.ssh.connect(self.instance)

    def test_connect_allocates_a_loopback_port_when_none_is_given(self) -> None:
        listener = Mock()
        listener.getsockname.return_value = ("127.0.0.1", 45678)
        with patch("llm_launchpad.core.vast_ssh.socket.socket") as socket_factory, patch.object(
            self.ssh, "_run", return_value=Mock(stdout="")
        ) as run:
            socket_factory.return_value.__enter__.return_value = listener
            port = self.ssh.connect(self.instance)

        self.assertEqual(port, 45678)
        listener.bind.assert_called_once_with(("127.0.0.1", 0))
        args = run.call_args.args[0]
        self.assertIn("-M", args)
        self.assertIn("127.0.0.1:45678:127.0.0.1:8000", args)
        self.assertIn("ExitOnForwardFailure=yes", args)

    def test_connect_restarts_a_stale_control_socket(self) -> None:
        self.ssh.control.write_text("stale", encoding="utf-8")
        with patch.object(
            self.ssh,
            "_run",
            side_effect=[VastSshError("gone", SSH_UNREACHABLE), Mock(stdout="")],
        ) as run:
            self.assertEqual(self.ssh.connect(self.instance, 5555), 5555)
        self.assertFalse(self.ssh.control.exists())
        self.assertEqual(run.call_count, 2)
        self.assertIn("127.0.0.1:5555:127.0.0.1:8000", run.call_args.args[0])

    def test_connect_rejects_out_of_range_port(self) -> None:
        with patch.object(self.ssh, "_run") as run:
            with self.assertRaisesRegex(ValueError, "Invalid local tunnel port"):
                self.ssh.connect(self.instance, 70000)
        run.assert_not_called()

    def test_disconnect_only_runs_when_control_socket_exists(self) -> None:
        with patch.object(self.ssh, "_run") as run:
            self.ssh.disconnect(self.instance)
            run.assert_not_called()

        self.ssh.control.write_text("", encoding="utf-8")
        with patch.object(self.ssh, "_run") as run:
            self.ssh.disconnect(self.instance)
        run.assert_called_once_with(
            [
                *self.ssh.args(self.instance),
                "-S",
                str(self.ssh.control),
                "-O",
                "exit",
                "root@ssh12.vast.ai",
            ]
        )

    def test_args_rejects_malformed_host_and_port(self) -> None:
        for instance in (
            replace(self.instance, ssh_host="ssh12.vast.ai;bad"),
            replace(self.instance, ssh_port=0),
            replace(self.instance, ssh_port=70000),
        ):
            with self.subTest(instance=instance):
                with self.assertRaises(ValueError):
                    self.ssh.args(instance)


if __name__ == "__main__":
    unittest.main()
