"""Regression tests for the autouse desktop-notification subprocess guard.

The guard lives in ``tests/conftest.py`` so every test in the suite, including
future ones, is protected from launching real OS notification helpers.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any
from unittest.mock import patch

import pytest

from llm_launchpad.core.notifications import send_desktop_notification


def test_guard_blocks_macos_osascript_dispatch(desktop_notification_guard: Any) -> None:
    desktop_notification_guard.permit_blocked_attempts()
    body = "plain-fail failed on Modal: Deployment failed."
    with (
        patch.dict(os.environ, {"LLM_LAUNCHPAD_NO_DESKTOP_NOTIFY": ""}),
        patch("llm_launchpad.core.notifications.sys.platform", "darwin"),
        patch(
            "llm_launchpad.core.notifications.shutil.which",
            return_value="/usr/bin/osascript",
        ),
    ):
        assert send_desktop_notification("LLM Launchpad", body) is False

    attempts = desktop_notification_guard.blocked_commands
    assert len(attempts) == 1
    assert attempts[0][0] == "osascript"
    assert attempts[0][1] == "-e"
    assert attempts[0][3:] == ("LLM Launchpad", body)


def test_guard_blocks_linux_notify_send_dispatch(desktop_notification_guard: Any) -> None:
    desktop_notification_guard.permit_blocked_attempts()
    env = {
        "LLM_LAUNCHPAD_NO_DESKTOP_NOTIFY": "",
        "DISPLAY": ":0",
        "WAYLAND_DISPLAY": "",
        "DBUS_SESSION_BUS_ADDRESS": "",
    }
    with (
        patch.dict(os.environ, env, clear=True),
        patch("llm_launchpad.core.notifications.sys.platform", "linux"),
        patch(
            "llm_launchpad.core.notifications.shutil.which",
            return_value="/usr/bin/notify-send",
        ),
    ):
        assert send_desktop_notification("LLM Launchpad", "Qwen3 ready") is False

    attempts = desktop_notification_guard.blocked_commands
    assert len(attempts) == 1
    assert attempts[0][0] == "notify-send"
    assert attempts[0][1:] == (
        "--app-name=LLM Launchpad",
        "--",
        "LLM Launchpad",
        "Qwen3 ready",
    )


def test_guard_blocks_notification_command_forms(desktop_notification_guard: Any) -> None:
    desktop_notification_guard.permit_blocked_attempts()
    commands: list[tuple[object, dict[str, object]]] = [
        (["osascript", "-e", 'display notification "hi"'], {}),
        ("/usr/bin/notify-send --app-name=LLM Launchpad -- title body", {}),
        (["/usr/bin/terminal-notifier", "-title", "LLM Launchpad", "-message", "hi"], {}),
        (
            [
                "gdbus",
                "call",
                "--session",
                "--dest",
                "org.freedesktop.Notifications",
                "--method",
                "org.freedesktop.Notifications.Notify",
            ],
            {},
        ),
        (["zenity", "--notification", "--text=hi"], {}),
        (["kdialog", "--passivepopup", "hi"], {}),
        (
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                "New-BurntToastNotification -Text 'hi'",
            ],
            {},
        ),
        (
            [
                "pwsh",
                "-NoProfile",
                "-Command",
                "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier()",
            ],
            {},
        ),
        (["/bin/sh", "-c", "osascript -e 'display notification hi'"], {}),
        ("echo hi; osascript -e 'display notification hi'", {"shell": True}),
        ("true\nosascript -e 'display notification hi'", {"shell": True}),
        ("true && osascript -e 'display notification hi'", {"shell": True}),
        ("env FOO=1 osascript -e 'display notification hi'", {"shell": True}),
        ("sudo osascript -e 'display notification hi'", {"shell": True}),
        # shell=True with a sequence tokenizes args[0] as the shell command.
        (["/usr/bin/osascript -e 'display notification hi'"], {"shell": True}),
        (["env FOO=1 notify-send hi"], {"shell": True}),
        # shell=False wrappers and combined shell flags.
        (["/usr/bin/env", "osascript", "-e", 'display notification "hi"'], {}),
        (["env", "FOO=1", "notify-send", "hi"], {}),
        (["sudo", "-u", "root", "osascript", "-e", 'display notification "hi"'], {}),
        (["nohup", "osascript", "-e", 'display notification "hi"'], {}),
        (["timeout", "-k", "1s", "5s", "osascript", "-e", 'display notification "hi"'], {}),
        (["sudo", "timeout", "5s", "env", "notify-send", "hi"], {}),
        (["bash", "-lc", "osascript -e 'display notification hi'"], {}),
        (["bash", "-ec", "notify-send hi"], {}),
        (["sh", "-xc", "osascript -e 'display notification hi'"], {}),
        (["zsh", "--command", "osascript -e 'display notification hi'"], {}),
        (["bash", "-lc", "env notify-send hi"], {}),
        # Backticks, $() substitutions and shell control-flow keywords.
        ("echo `osascript -e 'display notification hi'`", {"shell": True}),
        ('echo "$(osascript -e \'display notification hi\')"', {"shell": True}),
        ("VALUE=$(notify-send hi); echo done", {"shell": True}),
        ("echo $(echo $(osascript -e 'display notification hi'))", {"shell": True}),
        ("if true; then osascript -e 'display notification hi'; fi", {"shell": True}),
        ("for item in one two; do notify-send hi; done", {"shell": True}),
        ("while true; do osascript -e 'display notification hi'; done", {"shell": True}),
        ("if [ -n \"$DISPLAY\" ]; then\n  notify-send hi\nfi", {"shell": True}),
        (["helper", "-arg"], {"executable": "/usr/bin/osascript"}),
    ]
    for command, kwargs in commands:
        with pytest.raises(AssertionError, match="desktop notification"):
            subprocess.run(command, **kwargs)  # ty: ignore[no-matching-overload]

    assert len(desktop_notification_guard.blocked_commands) == len(commands)


def test_guard_inspects_positional_executable_and_shell_arguments(
    desktop_notification_guard: Any,
) -> None:
    desktop_notification_guard.permit_blocked_attempts()
    executable_calls = [
        lambda: subprocess.Popen(["helper"], -1, "/usr/bin/osascript"),
        lambda: subprocess.run(["helper"], -1, "/usr/bin/osascript"),
        lambda: subprocess.call(["helper"], -1, "/usr/bin/osascript"),
        lambda: subprocess.check_call(["helper"], -1, "/usr/bin/osascript"),
        lambda: subprocess.check_output(["helper"], -1, "/usr/bin/osascript"),
    ]
    for call in executable_calls:
        before = len(desktop_notification_guard.blocked_commands)
        with pytest.raises(AssertionError, match="desktop notification"):
            call()
        attempts = desktop_notification_guard.blocked_commands
        assert len(attempts) == before + 1
        assert attempts[-1][0] == "/usr/bin/osascript"

    shell_positional_calls = [
        lambda: subprocess.Popen(  # ty: ignore[no-matching-overload]
            "osascript -e 'display notification hi'",
            -1, None, None, None, None, None, None, True,
        ),
        lambda: subprocess.run(  # ty: ignore[no-matching-overload]
            "osascript -e 'display notification hi'",
            -1, None, None, None, None, None, None, True,
        ),
        lambda: subprocess.call(
            "osascript -e 'display notification hi'",
            -1, None, None, None, None, None, None, True,
        ),
        lambda: subprocess.check_call(
            "osascript -e 'display notification hi'",
            -1, None, None, None, None, None, None, True,
        ),
        lambda: subprocess.check_output(  # ty: ignore[no-matching-overload]
            "osascript -e 'display notification hi'",
            -1, None, None, None, None, None, None, True,
        ),
    ]
    for call in shell_positional_calls:
        before = len(desktop_notification_guard.blocked_commands)
        with pytest.raises(AssertionError, match="desktop notification"):
            call()
        attempts = desktop_notification_guard.blocked_commands
        assert len(attempts) == before + 1
        assert attempts[-1][0] == "osascript"


def test_guard_blocks_every_subprocess_entry_point(desktop_notification_guard: Any) -> None:
    desktop_notification_guard.permit_blocked_attempts()
    command = ["osascript", "-e", 'display notification "hi"']
    shell_command = "osascript -e 'display notification hi'"
    calls = [
        lambda: subprocess.Popen(command),
        lambda: subprocess.call(command),
        lambda: subprocess.check_call(command),
        lambda: subprocess.check_output(command),
        lambda: subprocess.getoutput(shell_command),
        lambda: subprocess.getstatusoutput(shell_command),
        lambda: os.system(shell_command),
        lambda: os.popen(shell_command),  # ty: ignore[deprecated]
    ]
    for call in calls:
        with pytest.raises(AssertionError, match="desktop notification"):
            call()
    assert len(desktop_notification_guard.blocked_commands) == len(calls)


def test_guard_blocks_substitutions_after_apostrophe_in_double_quotes(
    desktop_notification_guard: Any,
) -> None:
    desktop_notification_guard.permit_blocked_attempts()
    commands = [
        "echo \"it's $(osascript -e 'display notification hi')\"",
        "echo \"it's `osascript -e 'display notification hi'`\"",
    ]
    for command in commands:
        with pytest.raises(AssertionError, match="desktop notification"):
            subprocess.run(command, shell=True)
    assert len(desktop_notification_guard.blocked_commands) == len(commands)


def test_guard_blocks_env_split_string_payloads(
    desktop_notification_guard: Any,
) -> None:
    desktop_notification_guard.permit_blocked_attempts()
    commands: list[tuple[object, dict[str, object]]] = [
        ("env -S \"osascript -e 'display notification hi'\"", {"shell": True}),
        (["env", "-S", "osascript -e 'display notification hi'"], {}),
        (["env", "-S", "osascript", "-e", 'display notification "hi"'], {}),
        (["env", "--split-string", "osascript", "-e", 'display notification "hi"'], {}),
        (["env", "--split-string=osascript -e 'display notification hi'"], {}),
    ]
    for command, kwargs in commands:
        with pytest.raises(AssertionError, match="desktop notification"):
            subprocess.run(command, **kwargs)  # ty: ignore[no-matching-overload]
    assert len(desktop_notification_guard.blocked_commands) == len(commands)


def test_guard_blocks_eval_shell_builtin(desktop_notification_guard: Any) -> None:
    desktop_notification_guard.permit_blocked_attempts()
    commands = [
        "eval \"osascript -e 'display notification hi'\"",
        "eval \"echo hi; notify-send hi\"",
        "if true; then eval \"osascript -e 'display notification hi'\"; fi",
    ]
    for command in commands:
        with pytest.raises(AssertionError, match="desktop notification"):
            subprocess.run(command, shell=True)
    assert len(desktop_notification_guard.blocked_commands) == len(commands)


def test_guard_allows_normal_subprocesses_and_offline_provider_clis(
    desktop_notification_guard: Any,
) -> None:
    provider = subprocess.run(
        ["modal", "apps", "list", "--json"],
        capture_output=True,
        text=True,
    )
    assert provider.returncode == 0
    assert provider.stdout == "[]"

    local = subprocess.run(
        [sys.executable, "-c", "print('osascript')"],
        capture_output=True,
        text=True,
    )
    assert local.returncode == 0
    assert local.stdout.strip() == "osascript"

    shell = subprocess.run(
        "printf '%s' 'osascript toast'",
        shell=True,
        capture_output=True,
        text=True,
    )
    assert shell.returncode == 0
    assert shell.stdout == "osascript toast"

    substitutions = subprocess.run(
        'echo "$(printf sub)"; if true; then printf ok; fi; echo `printf tail`',
        shell=True,
        capture_output=True,
        text=True,
    )
    assert substitutions.returncode == 0
    assert "sub" in substitutions.stdout
    assert "ok" in substitutions.stdout
    assert "tail" in substitutions.stdout

    literal = subprocess.run(
        "printf '%s' '$(osascript -e \"ignored\")'",
        shell=True,
        capture_output=True,
        text=True,
    )
    assert literal.returncode == 0
    assert literal.stdout == '$(osascript -e "ignored")'

    wrapped = subprocess.run(
        ["bash", "-lc", "printf wrapped"],
        capture_output=True,
        text=True,
    )
    assert wrapped.returncode == 0
    assert wrapped.stdout == "wrapped"
    assert desktop_notification_guard.blocked_commands == ()
