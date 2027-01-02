"""Shared pytest fixtures that keep the unit suite hermetic and fast."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
import inspect
import os
from pathlib import Path
import re
import shlex
import subprocess
import unittest

import pytest

from llm_launchpad.core.hf_auth import HuggingFaceAuthStatus
from llm_launchpad.core.modal_auth import ModalAuthStatus
from llm_launchpad.core.modal_gpu import ModalGpuSpec
from llm_launchpad.core.prime_auth import PrimeAuthStatus
from llm_launchpad.core.hf_models import GgufQuantMetadata


@pytest.fixture(scope="session", autouse=True)
def _shorten_textual_idle_poll() -> Iterator[None]:
    """Poll for idle sooner while keeping Pilot's message and animation waits."""
    from textual import _wait

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_wait, "SLEEP_GRANULARITY", min(_wait.SLEEP_GRANULARITY, 0.005))
        yield


@pytest.fixture(autouse=True)
def _reset_runtime_health() -> object:
    """Start every test with no remembered health verdicts.

    The store is process-global. While the fleet panel's lookup was broken
    (an import one package too far up, swallowed by ``except``) nothing read
    it, so verdicts one test recorded never reached another. With the lookup
    fixed, a status check recorded by an app test turned a later test's
    "Not checked" into "Healthy", depending on test order.
    """
    from llm_launchpad.core.runtime_health import reset

    reset()
    yield
    reset()


@pytest.fixture(autouse=True)
def _reset_provider_offer_caches() -> Iterator[None]:
    """Keep Vast and Prime offer discovery caches and pacing isolated across tests."""
    from llm_launchpad.core.prime_backend import clear_prime_offer_cache
    from llm_launchpad.core.vast_backend import clear_vast_offer_cache

    clear_vast_offer_cache()
    clear_prime_offer_cache()
    yield
    clear_vast_offer_cache()
    clear_prime_offer_cache()


@pytest.fixture(autouse=True)
def _disable_isolated_asyncio_debug(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run async UI tests without asyncio's expensive debug instrumentation."""

    def setup_runner(case: unittest.IsolatedAsyncioTestCase) -> None:
        assert case._asyncioRunner is None
        case._asyncioRunner = asyncio.Runner(debug=False)

    monkeypatch.setattr(
        unittest.IsolatedAsyncioTestCase,
        "_setupAsyncioRunner",
        setup_runner,
    )


@pytest.fixture(autouse=True)
def _shutdown_asyncio_executors_directly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid the hanging helper-thread executor shutdown path in tests.

    Textual and its Log widget genuinely need their ``thread=True`` workers to
    execute off the app thread. At loop teardown, however, asyncio normally
    launches one more helper thread just to join the default executor. That
    helper path can stall isolated unittest loops even when all queued work is
    complete. Joining directly preserves real worker behavior and makes
    teardown immediate and deterministic.
    """

    async def shutdown_directly(
        loop: asyncio.BaseEventLoop,
        timeout: float | None = None,
    ) -> None:
        del timeout
        loop._executor_shutdown_called = True
        executor = loop._default_executor
        if executor is not None:
            executor.shutdown(wait=True)

    monkeypatch.setattr(
        asyncio.BaseEventLoop,
        "shutdown_default_executor",
        shutdown_directly,
    )


@pytest.fixture(autouse=True)
def _stub_deploy_screen_gpu_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent deploy-screen mounts from fetching live Modal documentation.

    The Modal GPU parser and HTTP behavior have focused tests of their own. UI
    tests only need a deterministic catalog result so Textual's worker can
    finish before ``Pilot.pause`` waits for the app to become idle.
    """
    monkeypatch.setattr(
        "llm_launchpad.tui.screens.deploy.fetch_modal_gpu_catalog",
        lambda: [ModalGpuSpec("A100-80GB", price_per_hour_usd=2.50)],
    )


@pytest.fixture(autouse=True)
def _stub_main_menu_catalog_build(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the live catalog build out of unrelated UI tests.

    ``MainMenuScreen.on_mount`` starts a worker running
    ``build_live_quick_deploy_catalog``: rankings parse plus up to 24
    concurrent HF lookups. Any UI test that mounts ``MainMenuScreen`` (or
    boots the full ``TuiApp``, whose ``on_mount`` enters the main menu)
    otherwise pays for that build and races with it. The catalog lifecycle
    has focused tests of its own, so stub the worker body here; the entry
    point (warm-snapshot activation + worker dispatch) stays real.
    """
    from llm_launchpad.tui.screens.main_menu import MainMenuScreen

    monkeypatch.setattr(
        MainMenuScreen,
        "_run_refresh_quick_deploy_catalog",
        lambda self: None,
    )


@pytest.fixture(autouse=True)
def _stub_provider_status_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep home-screen auth probes off the network in UI tests.

    ``MainMenuScreen`` fans out to three auth checks (Modal subprocess, HF
    ``whoami`` HTTPS, Prime config). Auth status has focused
    unit tests of its own; UI tests that mount the menu without patching all
    three paths otherwise serialize on real subprocess/HTTPS latency on every
    ``run_test()`` boot. Stub at the narrow helper boundary; tests that
    exercise a probe override the stub locally.
    """
    monkeypatch.setattr(
        "llm_launchpad.tui.screens.main_menu.get_modal_auth_status",
        lambda: ModalAuthStatus(authenticated=False),
    )
    monkeypatch.setattr(
        "llm_launchpad.tui.screens.main_menu.get_prime_auth_status",
        lambda: PrimeAuthStatus(authenticated=False),
    )
    monkeypatch.setattr(
        "llm_launchpad.tui.screens.main_menu.get_huggingface_auth_status",
        lambda: HuggingFaceAuthStatus(authenticated=False),
    )


@pytest.fixture(autouse=True)
def _stub_orchestrator_llamacpp_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep deployment unit tests from making Hugging Face preflight requests."""

    monkeypatch.setattr(
        "llm_launchpad.core.orchestrator.fetch_gguf_quant_metadata",
        lambda _repo_id, revision=None, **_kwargs: GgufQuantMetadata(
            quantizations=[],
            vram_gb_by_quant={},
            architecture="llama",
        ),
    )


@pytest.fixture(autouse=True)
def _stub_deploy_screen_vllm_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep typing in vLLM UI tests from starting live Hugging Face requests."""
    from llm_launchpad.core.hf_models import VllmMemoryBreakdown

    monkeypatch.setattr(
        "llm_launchpad.tui.screens.deploy.fetch_vllm_memory_breakdown",
        lambda **_kwargs: VllmMemoryBreakdown(
            total_gb=8.0,
            weights_gb=4.0,
            kv_cache_gb=2.0,
            overhead_gb=2.0,
            context_tokens=8192,
        ),
    )


@pytest.fixture(autouse=True)
def _stub_orchestrator_reasoning_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep deployment tests from inspecting live Hugging Face repositories."""

    monkeypatch.setattr(
        "llm_launchpad.core.orchestrator.discover_selected_model_reasoning",
        lambda config: config.reasoning,
    )
    monkeypatch.setattr(
        "llm_launchpad.tui.app.discover_reasoning_capabilities",
        lambda _backend, _repo_id, _revision=None: None,
    )
    monkeypatch.setattr(
        "llm_launchpad.tui.screens.deploy.discover_reasoning_capabilities",
        lambda _backend, _repo_id, _revision=None: None,
    )
    monkeypatch.setattr(
        "llm_launchpad.core.connection_store.discover_reasoning_capabilities",
        lambda _backend, _repo_id, _revision=None: None,
    )


@pytest.fixture(autouse=True)
def _isolation_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One temporary directory per test shared by all isolation fixtures."""
    return tmp_path_factory.mktemp("iso")


@pytest.fixture(autouse=True)
def _isolate_opencode_config(
    monkeypatch: pytest.MonkeyPatch,
    _isolation_root: Path,
) -> None:
    """Keep the suite out of the developer's own OpenCode configuration.

    Seven CLI tests drive ``deploy`` and ``switch`` end to end without
    stubbing the OpenCode sync, so the real one ran against
    ``~/.config/opencode/opencode.json`` -- which is how a provider pointing
    at ``https://alice--llamacpp-org-model-gguf-serve.modal.run`` came to sit
    in a real editor config, rewritten unchanged on every test run since.
    ``_resolve_config_path`` and the registry writer both read these module
    attributes when they are called, so redirecting them is enough.
    """

    from llm_launchpad.core import opencode as opencode_module

    root = _isolation_root / "opencode"
    monkeypatch.setattr(opencode_module, "OPENCODE_CONFIG_PATH", root / "opencode.json")
    monkeypatch.setattr(
        opencode_module, "OPENCODE_JSONC_CONFIG_PATH", root / "opencode.jsonc"
    )
    monkeypatch.setattr(
        opencode_module, "OPENCODE_REGISTRY_PATH", root / "opencode_registry.json"
    )


@pytest.fixture(autouse=True)
def _isolate_quick_deploy_catalog_cache(
    monkeypatch: pytest.MonkeyPatch,
    _isolation_root: Path,
) -> Iterator[None]:
    """Keep catalog warm-start snapshots out of the real user settings dir.

    ``quick_deploy._load_quick_deploy_catalog`` imports
    ``quick_deploy_refresh.load_cached_quick_deploy_catalog`` lazily, so
    stub the loader at its definition site plus the already-imported
    reference inside ``quick_deploy``'s module namespace.
    """

    from llm_launchpad.core import quick_deploy as quick_deploy_module
    from llm_launchpad.core import quick_deploy_refresh as quick_deploy_refresh_module

    quick_deploy_module._reset_quick_deploy_catalog_cache()

    # Catalog retention compares a rebuild against the snapshot on disk, so the
    # snapshot path itself has to be isolated or tests read the developer's own
    # catalog and inherit whatever state it happens to be in.
    monkeypatch.setattr(
        quick_deploy_refresh_module,
        "_quick_deploy_catalog_cache_path",
        lambda: _isolation_root / "quick-deploy-catalog" / "catalog.json",
    )

    def _no_warm_catalog(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(
        quick_deploy_refresh_module,
        "load_cached_quick_deploy_catalog",
        _no_warm_catalog,
    )
    monkeypatch.setattr(
        quick_deploy_module,
        "load_cached_quick_deploy_catalog",
        _no_warm_catalog,
        raising=False,
    )
    yield
    quick_deploy_module._reset_quick_deploy_catalog_cache()


_SETTINGS_PATH_MARKERS = (
    "SETTINGS_DIR",
    "LOG_DIR",
    "LOG_FILE",
    "AA_CACHE_PATH",
    "CONNECTIONS_PATH",
    "STORAGE_SNAPSHOT_PATH",
    ".llm_launchpad",
)


def _discover_settings_paths() -> tuple[tuple[str, str, Path], ...]:
    """Find every module attribute that resolves into the real settings dir.

    Constants like ``CONNECTIONS_PATH`` are computed from ``SETTINGS_DIR`` at
    import time, so redirecting ``SETTINGS_DIR`` alone comes too late. Rather
    than maintain a hand-written list -- which was already incomplete the first
    time it was written -- the package is scanned and every module that
    references a settings path is imported and rebased. Skipping unrelated
    modules (notably ``backends/`` and ``cli/main.py``) keeps worker startup
    fast while ``test_settings_isolation`` still audits the full package walk.
    """

    import importlib

    import llm_launchpad
    from llm_launchpad.core.config import SETTINGS_DIR

    pkg_root = Path(llm_launchpad.__file__).resolve().parent
    found: list[tuple[str, str, Path]] = []
    for py_file in sorted(pkg_root.rglob("*.py")):
        rel = py_file.relative_to(pkg_root)
        if rel.parts[0] == "backends":
            continue
        try:
            source = py_file.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not any(marker in source for marker in _SETTINGS_PATH_MARKERS):
            continue
        parts = list(rel.with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        module_name = ".".join(["llm_launchpad", *parts])
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        for name, value in vars(module).items():
            if not isinstance(value, Path):
                continue
            if value == SETTINGS_DIR:
                found.append((module_name, name, Path(".")))
            elif SETTINGS_DIR in value.parents:
                found.append((module_name, name, value.relative_to(SETTINGS_DIR)))
    return tuple(found)


_SETTINGS_PATHS = _discover_settings_paths()


@pytest.fixture(autouse=True)
def _isolate_user_settings(
    monkeypatch: pytest.MonkeyPatch,
    _isolation_root: Path,
) -> Path:
    """Redirect every ~/.llm_launchpad and home-derived config path the suite can reach.

    These caches hold real user state: OpenCode registrations, deployment
    connection summaries, saved settings, global launchpad.toml manifests,
    client configs (~/.claude, ~/.codex), and Prime SSH key material.
    """
    from llm_launchpad.engines import spec as spec_module

    fake_home = _isolation_root / "home"
    fake_xdg = fake_home / ".config"
    root = _isolation_root / "launchpad-settings"
    monkeypatch.setenv("LLM_LAUNCHPAD_HOME", str(fake_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(fake_xdg))
    monkeypatch.setenv("LLM_LAUNCHPAD_SETTINGS_DIR", str(root))
    monkeypatch.setattr(
        spec_module,
        "GLOBAL_MANIFEST_PATH",
        fake_xdg / "llm-launchpad" / "launchpad.toml",
    )
    for module_name, attribute, relative in _SETTINGS_PATHS:
        monkeypatch.setattr(f"{module_name}.{attribute}", root / relative)
    return root


@pytest.fixture(autouse=True)
def _reset_serving_metrics_tracker() -> None:
    """Keep one test's serving readings out of the next test's totals.

    The fleet probe accumulates into a process-wide tracker that caches the
    previous reading and the on-disk totals in memory, so redirecting
    ``USAGE_PATH`` alone leaves the earlier case's numbers loaded.
    """
    from llm_launchpad.core.serving_metrics import default_tracker

    default_tracker().reset()


@pytest.fixture(autouse=True)
def _stub_vision_hub_inspection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep existing deployment tests hermetic; vision tests override this boundary."""
    from llm_launchpad.protocol.models import VisionCapabilities
    monkeypatch.setattr(
        "llm_launchpad.core.vision.inspect_model_vision",
        lambda repo_id, revision=None: (VisionCapabilities(), {}),
    )


# The real implementations, captured before any fixture swaps them out so the
# interception wrappers below can delegate without recursing into themselves.
_REAL_SUBPROCESS_RUN = subprocess.run
_REAL_SUBPROCESS_POPEN = subprocess.Popen

_PROVIDER_CLI_NAMES = frozenset({"modal", "prime"})


def _provider_cli_command(command: object) -> list[str] | None:
    """Return ``command`` as argv when it invokes a provider CLI, else ``None``."""

    argv = command if isinstance(command, (list, tuple)) else [command]
    if not argv:
        return None
    try:
        decoded = [os.fsdecode(argument) for argument in argv]
    except TypeError:
        return None
    if Path(decoded[0]).name in _PROVIDER_CLI_NAMES:
        return decoded
    if len(decoded) >= 3 and decoded[1] == "-m" and decoded[2] in _PROVIDER_CLI_NAMES:
        return decoded
    return None


@pytest.fixture(autouse=True)
def _offline_provider_clis(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer provider CLI calls offline instead of spawning the real binary.

    Preserve local subprocesses such as the shell snippets used in SSH tests.
    Provider list commands and the recursive Modal SDK listing report an empty
    account, unless the test supplies its own result.
    """

    from llm_launchpad.core.backend import ModalBackend, ModalVolumeListResult

    def run(command: object, *args: object, **kwargs: object) -> object:
        argv = _provider_cli_command(command)
        if argv is None:
            return _REAL_SUBPROCESS_RUN(command, *args, **kwargs)  # ty: ignore[no-matching-overload]
        output: str | bytes = "[]" if "--json" in argv[1:] else ""
        if not (kwargs.get("text") or kwargs.get("universal_newlines")):
            output = output.encode()
        return subprocess.CompletedProcess(
            args=argv,
            returncode=0,
            stdout=output,
            stderr=output[:0],
        )

    # Modal also uses Popen as a type annotation when it is first imported.
    class OfflinePopen(_REAL_SUBPROCESS_POPEN):
        def __init__(self, args: object, *positional: object, **kwargs: object) -> None:
            argv = _provider_cli_command(args)
            if argv is not None:
                raise AssertionError(
                    "A test started the provider CLI for real: "
                    f"{' '.join(argv)}. Streaming CLI calls (deploy, logs) have to be "
                    "stubbed by the test; they cost a live deployment otherwise."
                )
            super().__init__(args, *positional, **kwargs)  # ty: ignore[no-matching-overload]

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", OfflinePopen)
    monkeypatch.setattr(
        ModalBackend, "list_volume_recursive_result",
        staticmethod(lambda volume_name, path="/": ModalVolumeListResult(entries=[])),
    )


@pytest.fixture(autouse=True)
def _isolate_prime_credentials(
    monkeypatch: pytest.MonkeyPatch,
    _isolation_root: Path,
) -> None:
    """Keep Prime's own CLI config -- real API credentials -- out of the suite.

    ``load_prime_config`` reads ``~/.prime/config.json`` and the ``PRIME_*``
    environment, neither of which ``_isolate_user_settings`` covers. With a key
    resolved from either, a fleet refresh in a UI test calls the live Prime API
    as the developer. Pointing the loader at an empty directory leaves
    ``api_key`` blank, and ``PrimeBackend._request`` then fails before it opens
    a socket.
    """

    from llm_launchpad.core import prime_auth

    root = _isolation_root / "prime-config"
    monkeypatch.setattr(prime_auth, "PRIME_CONFIG_DIR", root)
    monkeypatch.setattr(prime_auth, "PRIME_CONFIG_PATH", root / "config.json")
    for name in (
        "PRIME_API_KEY",
        "PRIME_TEAM_ID",
        "PRIME_USER_ID",
        "PRIME_API_BASE_URL",
        "PRIME_BASE_URL",
        "PRIME_CONTEXT",
        "PRIME_SSH_KEY_PATH",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _stub_modal_gpu_catalog_consumers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep catalog and availability builds off Modal's documentation site.

    ``fetch_modal_gpu_catalog`` scrapes two modal.com pages. The parser and its
    caching have focused tests that patch ``requests`` inside ``modal_gpu``, so
    stub the imported reference in each consumer instead of the fetcher itself,
    leaving those tests their seam.
    """

    catalog = [ModalGpuSpec("A100-80GB", price_per_hour_usd=2.50)]
    for module_name in (
        "llm_launchpad.core.compute_availability",
        "llm_launchpad.core.quick_deploy_refresh",
    ):
        monkeypatch.setattr(f"{module_name}.fetch_modal_gpu_catalog", lambda *_a, **_kw: list(catalog))


@pytest.fixture(autouse=True)
def _stub_tool_call_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the post-warmup tool-call probe off the network.

    Lifecycle tests point at fake endpoint URLs; a real probe would spend its
    timeout on DNS. ``None`` is the probe's "did not run" answer, so the
    config stays unmarked. ``test_tool_call_probe`` exercises the real one.
    """
    monkeypatch.setattr(
        "llm_launchpad.core.tool_call_probe.verify_tool_calling",
        lambda *args, **kwargs: None,
    )


_SLOW_TEST_FILES = frozenset(
    {
        "test_tui_feature_journey.py",
        "test_tui_interaction_regressions.py",
        "test_tui_responsive_layout.py",
        "test_tui_layout_regressions.py",
        "test_vllm_deploy_screen.py",
        "test_llamacpp_deploy_screen.py",
        "test_fast_deploy_screen.py",
        "test_monitor_screen.py",
        "test_quick_deploy_screen.py",
        "test_storage_screen.py",
        "test_tui_audit.py",
        "test_manage_screen_routing.py",
        "test_deployment_jobs.py",
        "test_operation_history.py",
        "test_operations_responsiveness.py",
    }
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Spread slow TUI tests evenly across collection order for xdist worksteal.

    Alphabetical collection clusters ``test_tui_*`` and ``test_vllm_*`` at the
    tail of the run, while moving all of them to the front clusters them onto
    the first few workers. Interleaving slow tests uniformly across ``items``
    gives every ``--dist worksteal`` worker a balanced initial slice.
    """
    slow = [item for item in items if item.path.name in _SLOW_TEST_FILES]
    fast = [item for item in items if item.path.name not in _SLOW_TEST_FILES]
    if not slow or not fast:
        return
    # Distribute slow items at evenly spaced slots across the combined sequence.
    total = len(slow) + len(fast)
    reordered: list[pytest.Item | None] = [None] * total
    step = total / len(slow)
    for idx, item in enumerate(slow):
        reordered[int(idx * step)] = item
    fast_iter = iter(fast)
    items[:] = [item if item is not None else next(fast_iter) for item in reordered]


@pytest.fixture(autouse=True)
def _fast_persistent_job_poll_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Poll inline durable deployment jobs quickly during UI tests."""
    from llm_launchpad.tui.app import TuiApp

    monkeypatch.setattr(TuiApp, "_PERSISTENT_JOB_POLL_INTERVAL_SECONDS", 0.1)


@pytest.fixture(autouse=True)
def _stub_local_idle_watchdog(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Never leave a detached watchdog process behind a Prime deploy test."""
    spawned: list[dict] = []
    monkeypatch.setattr(
        "llm_launchpad.core.local_watchdog.spawn_local_watchdog",
        lambda **kwargs: spawned.append(kwargs),
    )
    return spawned


# --- Desktop notification guard -------------------------------------------
#
# Tests must never launch a real OS desktop-notification helper (osascript on
# macOS, notify-send on Linux, PowerShell toasts on Windows, ...). Headless
# unit tests can complete deployments, which calls the best-effort
# ``send_desktop_notification`` sender; that sender swallows subprocess
# failures, so the leak was invisible. Intercept the subprocess boundary for
# every test and fail loudly on an unpermitted attempt. Focused notification
# unit tests still exercise dispatch by patching ``subprocess``/``shutil``
# inside their own scope, which temporarily replaces these wrappers, or by
# declaring the guard fixture and calling ``permit_blocked_attempts()``.

_BLOCKED_NOTIFICATION_BINARIES = frozenset(
    {"osascript", "notify-send", "terminal-notifier", "growlnotify", "toast", "burnttoast"}
)
_POWERSHELL_BINARIES = frozenset({"powershell", "pwsh"})
_POWERSHELL_TOAST_MARKERS = (
    "toastnotification", "burnttoast", "windows.ui.notifications",
    "system.windows.forms.notifyicon", "balloontip",
)
_DBUS_NOTIFICATION_BINARIES = frozenset({"gdbus", "dbus-send"})
_DBUS_NOTIFICATION_MARKERS = ("org.freedesktop.notifications",)
_SHELL_BINARIES = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish", "cmd"})
_SHELL_SEPARATORS = frozenset({";", ";;", "&", "&&", "|", "||", "(", ")", "`", "\n"})
_SHELL_CONTROL_KEYWORDS = frozenset(
    {"if", "then", "elif", "else", "fi", "while", "until", "do", "done", "case", "esac", "!", "{", "}"}
)
_SHELL_WRAPPERS = frozenset(
    {"env", "sudo", "nohup", "timeout", "exec", "command", "time", "nice", "ionice", "stdbuf"}
)
_WRAPPER_OPTIONS_WITH_VALUE = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}),
    "sudo": frozenset({
        "-u", "--user", "-g", "--group", "-h", "--host", "-p", "--prompt", "-C",
        "--close-from", "-T", "--command-timeout", "-R", "--chroot", "-D", "--chdir",
        "-r", "--role", "-t", "--type", "-U", "--other-user",
    }),
    "timeout": frozenset({"-k", "--kill-after", "-s", "--signal"}),
    "time": frozenset({"-f", "--format", "-o", "--output"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "ionice": frozenset(
        {"-c", "--class", "-n", "--classdata", "-p", "--pid", "-P", "--pgid", "-u", "--uid"}
    ),
    "exec": frozenset({"-a"}),
    "stdbuf": frozenset({"-i", "--input", "-o", "--output", "-e", "--error"}),
}
_POPEN_POSITIONAL_NAMES = tuple(
    name
    for name, parameter in inspect.signature(_REAL_SUBPROCESS_POPEN).parameters.items()
    if parameter.kind
    in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
)


class BlockedDesktopNotificationError(AssertionError):
    """Raised when test code tries to launch a real OS desktop notifier."""


class DesktopNotificationGuard:
    """Record and block real OS desktop-notification subprocess launches."""

    def __init__(self) -> None:
        self._blocked: list[tuple[str, ...]] = []
        self._permitted = False

    @property
    def blocked_commands(self) -> tuple[tuple[str, ...], ...]:
        """Argv tuples of notifier commands this test attempted to launch."""
        return tuple(self._blocked)

    def permit_blocked_attempts(self) -> None:
        """Let a guard regression test trigger and assert blocked attempts."""
        self._permitted = True

    @property
    def has_unpermitted_attempts(self) -> bool:
        """Whether the test launched a notifier without opting into a probe."""
        return bool(self._blocked) and not self._permitted

    def check(self, command: object, *, executable: object = None, shell: bool = False) -> None:
        """Raise if ``command`` would invoke a real desktop notifier binary."""
        binary = _desktop_notification_binary(command, executable=executable, shell=shell)
        if binary is None:
            return
        argv = _blocked_argv(command, executable=executable, shell=shell)
        self._blocked.append(tuple(argv))
        raise BlockedDesktopNotificationError(
            f"Tests must not launch real OS desktop notification binary {binary!r}: "
            f"{argv!r}. Mock llm_launchpad.core.notifications.send_desktop_notification, "
            "or patch subprocess/shutil in a focused notification test, instead."
        )


def _decode_argument(value: object) -> str | None:
    if isinstance(value, bytes):
        return os.fsdecode(value)
    if isinstance(value, os.PathLike):
        return os.fsdecode(os.fspath(value))
    if isinstance(value, str):
        return value
    return None


def _find_backtick_end(text: str, start: int) -> int | None:
    index = start
    while index < len(text):
        if text[index] == "\\":
            index += 2
            continue
        if text[index] == "`":
            return index
        index += 1
    return None


def _find_dollar_paren_end(text: str, start: int) -> int | None:
    depth = 1
    index = start
    in_single = False
    in_double = False
    while index < len(text):
        char = text[index]
        if in_single:
            if char == "'":
                in_single = False
            index += 1
            continue
        if char == "\\":
            index += 2
            continue
        if char == "'" and not in_double:
            in_single = True
            index += 1
            continue
        if char == '"':
            in_double = not in_double
            index += 1
            continue
        if not in_double:
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    return index
        index += 1
    return None


def _extract_command_substitutions(text: str) -> list[str]:
    """Return bodies of unquoted backtick and ``$(...)`` command substitutions."""
    bodies: list[str] = []
    index = 0
    in_single = False
    in_double = False
    while index < len(text):
        char = text[index]
        if in_single:
            if char == "'":
                in_single = False
            index += 1
            continue
        if char == "\\":
            index += 2
            continue
        if char == "'" and not in_double:
            in_single = True
            index += 1
            continue
        if char == '"':
            in_double = not in_double
            index += 1
            continue
        if char == "`":
            end = _find_backtick_end(text, index + 1)
            if end is not None:
                bodies.append(text[index + 1:end])
                index = end + 1
                continue
        elif char == "$" and index + 1 < len(text) and text[index + 1] == "(":
            end = _find_dollar_paren_end(text, index + 2)
            if end is not None:
                bodies.append(text[index + 2:end])
                index = end + 1
                continue
        index += 1
    return bodies


def _shell_command_text(command: object) -> str:
    """Return the command string passed to ``/bin/sh -c`` for ``shell=True``."""
    if isinstance(command, (str, bytes, os.PathLike)):
        return _decode_argument(command) or ""
    if isinstance(command, (list, tuple)) and command:
        return _decode_argument(command[0]) or ""
    return ""


def _argv_tokens(command: object) -> list[str]:
    """Decode an argv sequence (or shlex-split a raw command string)."""
    if isinstance(command, (str, bytes, os.PathLike)):
        text = _decode_argument(command)
        if not text or not text.strip():
            return []
        try:
            return shlex.split(text)
        except ValueError:
            return text.split()
    if isinstance(command, (list, tuple)):
        tokens: list[str] = []
        for item in command:
            decoded = _decode_argument(item)
            if decoded is not None:
                tokens.append(decoded)
        return tokens
    return []


def _shell_tokens(text: str) -> list[str]:
    """Tokenize a shell script while keeping operators as separate tokens."""
    normalized = re.sub(r"(?<!\\)\r?\n", " ; ", text)
    try:
        lexer = shlex.shlex(normalized, posix=True, punctuation_chars=";&|()`")
        lexer.whitespace_split = True
        return list(lexer)
    except ValueError:
        return normalized.split()


def _blocked_argv(
    command: object,
    *,
    executable: object = None,
    shell: bool = False,
) -> list[str]:
    argv = _shell_tokens(_shell_command_text(command)) if shell else _argv_tokens(command)
    if executable is not None:
        decoded_executable = _decode_argument(executable)
        if decoded_executable is not None:
            if argv:
                argv[0] = decoded_executable
            else:
                argv = [decoded_executable]
    return argv


def _executable_stem(token: str) -> str:
    name = token.replace("\\", "/").rsplit("/", 1)[-1].strip("\"'").lower()
    return name[:-4] if name.endswith(".exe") else name


def _is_env_assignment(token: str) -> bool:
    name, separator, _value = token.partition("=")
    return bool(
        separator
        and name
        and (name[0].isalpha() or name[0] == "_")
        and all(char.isalnum() or char == "_" for char in name)
    )


def _skip_wrapper_options(
    tokens: list[str],
    index: int,
    options_with_value: frozenset[str],
) -> int:
    while index < len(tokens):
        token = tokens[index]
        if token == "--":
            return index + 1
        if not token.startswith("-") or token == "-":
            break
        option = token.split("=", 1)[0]
        if option in options_with_value and "=" not in token and len(token) == len(option):
            index += 2
        else:
            index += 1
    return index


def _advance_wrapper(tokens: list[str], index: int, stem: str) -> int:
    options = _WRAPPER_OPTIONS_WITH_VALUE.get(stem, frozenset())
    cursor = index + 1
    if stem == "env":
        while cursor < len(tokens):
            token = tokens[cursor]
            if token == "--":
                return cursor + 1
            if token.startswith("-") and token != "-":
                option = token.split("=", 1)[0]
                if option in options and "=" not in token and len(token) == len(option):
                    cursor += 2
                else:
                    cursor += 1
                continue
            if _is_env_assignment(token):
                cursor += 1
                continue
            break
        return cursor
    cursor = _skip_wrapper_options(tokens, cursor, options)
    if stem == "timeout" and cursor < len(tokens):
        # ``timeout [OPTIONS] DURATION COMMAND...``; skip the duration operand.
        cursor += 1
    return cursor


def _command_index(tokens: list[str]) -> int:
    """Find the executable token after assignments, keywords and wrappers."""
    index = 0
    while index < len(tokens):
        token = tokens[index]
        stem = _executable_stem(token)
        if _is_env_assignment(token):
            index += 1
            continue
        if stem in {"for", "select"}:
            # The rest of a loop header names variables/words, not commands.
            return len(tokens)
        if stem in _SHELL_CONTROL_KEYWORDS:
            index += 1
            continue
        if stem in _SHELL_WRAPPERS:
            index = _advance_wrapper(tokens, index, stem)
            continue
        return index
    return len(tokens)


def _match_notification_binary(tokens: list[str]) -> str | None:
    if not tokens:
        return None
    stem = _executable_stem(tokens[0])
    lower_tokens = [token.lower() for token in tokens]
    joined = " ".join(lower_tokens)
    if stem in _BLOCKED_NOTIFICATION_BINARIES:
        return stem
    if stem in _POWERSHELL_BINARIES and any(
        marker in joined for marker in _POWERSHELL_TOAST_MARKERS
    ):
        return stem
    if stem in _DBUS_NOTIFICATION_BINARIES and any(
        marker in joined for marker in _DBUS_NOTIFICATION_MARKERS
    ):
        return stem
    if stem == "zenity" and "--notification" in lower_tokens:
        return stem
    if stem == "kdialog" and any(
        flag in lower_tokens for flag in ("--passivepopup", "--notify")
    ):
        return stem
    return None


def _shell_command_payload(tokens: list[str]) -> str | None:
    """Return the command string after ``-c``/``-lc``/``--command``/``/c``."""
    for index in range(1, len(tokens) - 1):
        token = tokens[index]
        lower = token.lower()
        if lower == "--":
            return None
        if lower in {"-c", "/c", "--command"}:
            return tokens[index + 1]
        if (
            token.startswith("-")
            and not token.startswith("--")
            and "c" in lower[1:]
            and lower[1:].isalpha()
        ):
            return tokens[index + 1]
    return None


def _shell_segments(tokens: list[str]) -> list[list[str]]:
    segments: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token in _SHELL_SEPARATORS or token.lower() in _SHELL_SEPARATORS:
            if current:
                segments.append(current)
                current = []
            continue
        current.append(token)
    if current:
        segments.append(current)
    return segments


def _env_split_string_tokens(tokens: list[str]) -> list[str] | None:
    """Expand an ``env -S/--split-string`` operand into argv tokens to scan."""
    index = 0
    while index < len(tokens):
        token = tokens[index]
        stem = _executable_stem(token)
        if _is_env_assignment(token) or stem in _SHELL_CONTROL_KEYWORDS:
            index += 1
            continue
        if stem == "env":
            cursor = index + 1
            while cursor < len(tokens):
                operand = tokens[cursor]
                if operand == "--":
                    return None
                if operand.startswith("-") and operand != "-":
                    option, equals, inline = operand.partition("=")
                    if option in {"-S", "--split-string"}:
                        if equals:
                            payload = inline
                            remainder = tokens[cursor + 1:]
                        elif cursor + 1 < len(tokens):
                            payload = tokens[cursor + 1]
                            remainder = tokens[cursor + 2:]
                        else:
                            return None
                        return [*_shell_tokens(payload), *remainder]
                    if (
                        option in _WRAPPER_OPTIONS_WITH_VALUE["env"]
                        and not equals
                        and len(operand) == len(option)
                    ):
                        cursor += 2
                    else:
                        cursor += 1
                    continue
                if _is_env_assignment(operand):
                    cursor += 1
                    continue
                return None
            return None
        if stem in _SHELL_WRAPPERS:
            index = _advance_wrapper(tokens, index, stem)
            continue
        return None
    return None


def _scan_argv_segment(tokens: list[str], *, depth: int = 0) -> str | None:
    if not tokens or depth > 5:
        return None
    env_split = _env_split_string_tokens(tokens)
    if env_split is not None:
        hit = _scan_argv_segment(env_split, depth=depth + 1)
        if hit is not None:
            return hit
    index = _command_index(tokens)
    if index >= len(tokens):
        return None
    command_tokens = tokens[index:]
    hit = _match_notification_binary(command_tokens)
    if hit is not None:
        return hit
    stem = _executable_stem(command_tokens[0])
    if stem == "eval":
        return _scan_shell_text(" ".join(command_tokens[1:]), depth=depth + 1)
    if stem in _SHELL_BINARIES:
        payload = _shell_command_payload(command_tokens)
        if payload is not None:
            return _scan_shell_text(payload, depth=depth + 1)
    return None


def _scan_shell_text(text: str, *, depth: int = 0) -> str | None:
    if not text or depth > 5:
        return None
    for substitution in _extract_command_substitutions(text):
        hit = _scan_shell_text(substitution, depth=depth + 1)
        if hit is not None:
            return hit
    for segment in _shell_segments(_shell_tokens(text)):
        hit = _scan_argv_segment(segment, depth=depth)
        if hit is not None:
            return hit
    return None


def _desktop_notification_binary(
    command: object,
    *,
    executable: object = None,
    shell: bool = False,
) -> str | None:
    if shell:
        text = _shell_command_text(command)
        hit = _scan_shell_text(text)
        if hit is not None:
            return hit
        if executable is None:
            return None
        decoded_executable = _decode_argument(executable)
        if decoded_executable is None:
            return None
        return _scan_argv_segment([decoded_executable, *_shell_tokens(text)])
    tokens = _argv_tokens(command)
    if executable is not None:
        decoded_executable = _decode_argument(executable)
        if decoded_executable is not None:
            tokens = [decoded_executable, *tokens[1:]] if tokens else [decoded_executable]
    return _scan_argv_segment(tokens)


def _popen_argument(
    popenargs: tuple[object, ...],
    kwargs: dict[str, object],
    name: str,
) -> object:
    """Read a Popen parameter supplied positionally or by keyword."""
    index = _POPEN_POSITIONAL_NAMES.index(name)
    if index < len(popenargs):
        return popenargs[index]
    return kwargs.get(name)


def _check_subprocess_call(
    guard: DesktopNotificationGuard,
    popenargs: tuple[object, ...],
    kwargs: dict[str, object],
) -> None:
    guard.check(
        _popen_argument(popenargs, kwargs, "args"),
        executable=_popen_argument(popenargs, kwargs, "executable"),
        shell=bool(_popen_argument(popenargs, kwargs, "shell") or False),
    )


@pytest.fixture(autouse=True)
def desktop_notification_guard(
    monkeypatch: pytest.MonkeyPatch,
    _offline_provider_clis: None,
) -> Iterator[DesktopNotificationGuard]:
    """Never let a test launch a real OS desktop notification subprocess.

    Declared to run after ``_offline_provider_clis`` so normal provider CLI
    calls still pass through the offline wrapper while notification binaries
    are stopped before any process can spawn. Focused notification tests that
    patch ``subprocess`` or ``shutil`` replace these wrappers for their scope.
    """
    guard = DesktopNotificationGuard()
    previous_popen = subprocess.Popen
    previous_getoutput = subprocess.getoutput
    previous_getstatusoutput = subprocess.getstatusoutput
    previous_os_system = os.system
    previous_os_popen = os.popen  # ty: ignore[deprecated]

    class GuardedPopen(previous_popen):  # type: ignore[valid-type, misc]
        def __init__(self, args: object, *positional: object, **kwargs: object) -> None:
            _check_subprocess_call(guard, (args, *positional), kwargs)
            super().__init__(args, *positional, **kwargs)  # ty: ignore[no-matching-overload]

    def guarded_popen_family(previous: Callable[..., object]) -> Callable[..., object]:
        def guarded(*popenargs: object, **kwargs: object) -> object:
            _check_subprocess_call(guard, popenargs, kwargs)
            return previous(*popenargs, **kwargs)

        return guarded

    def guarded_getoutput(command: object) -> str:
        guard.check(command, shell=True)
        return previous_getoutput(command)

    def guarded_getstatusoutput(command: object) -> tuple[int, str]:
        guard.check(command, shell=True)
        return previous_getstatusoutput(command)

    def guarded_os_system(command: object) -> int:
        guard.check(command, shell=True)
        return previous_os_system(command)  # type: ignore[arg-type]

    def guarded_os_popen(command: object, mode: str = "r", buffering: int = -1) -> object:
        guard.check(command, shell=True)
        return previous_os_popen(command, mode, buffering)  # ty: ignore[deprecated]

    monkeypatch.setattr(subprocess, "Popen", GuardedPopen)
    for name in ("run", "call", "check_call", "check_output"):
        monkeypatch.setattr(subprocess, name, guarded_popen_family(getattr(subprocess, name)))
    monkeypatch.setattr(subprocess, "getoutput", guarded_getoutput)
    monkeypatch.setattr(subprocess, "getstatusoutput", guarded_getstatusoutput)
    monkeypatch.setattr(os, "system", guarded_os_system)
    monkeypatch.setattr(os, "popen", guarded_os_popen)
    yield guard
    if guard.has_unpermitted_attempts:
        attempts = ", ".join(repr(argv) for argv in guard.blocked_commands)
        pytest.fail(
            "Test tried to launch a real OS desktop notification process "
            f"({attempts}). Mock the notification sender or subprocess/shutil "
            "instead; see desktop_notification_guard in tests/conftest.py."
        )
