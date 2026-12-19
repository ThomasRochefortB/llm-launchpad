"""Modal provider deployment execution runner."""

from __future__ import annotations

from collections.abc import Callable, Generator
from dataclasses import replace
import secrets
from typing import Any

from ..protocol.enums import BackendType, DeploymentState, OperationType
from ..protocol.events import (
    BaseEvent,
    ErrorEvent,
    LogEvent,
    OperationCompleteEvent,
    StateChangeEvent,
)
from ..protocol.models import DeploymentConfig, ModalProviderOptions
from .backend import ModalBackend
from .config import ConfigStore
from .deployment_preflight import price_cap_finding
from .modal_gpu import fetch_modal_gpu_catalog
from .naming import random_function_slug
from .operation_events import fail_operation, tag_operation

EventStream = Generator[BaseEvent, None, None]


_SENSITIVE_ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD")


def _format_env_for_log(env: dict[str, str]) -> str:
    """Format environment key/value pairs for logs with secrets redacted."""
    formatted: list[str] = []
    for key, value in env.items():
        upper = key.upper()
        display = "[redacted]" if any(marker in upper for marker in _SENSITIVE_ENV_MARKERS) else value
        formatted.append(f"{key}={display}")
    return ", ".join(formatted)


def _announce_command(
    command: list[str],
    state: DeploymentState,
    operation: OperationType,
    env: dict[str, str] | None,
) -> EventStream:
    detail = " ".join(command)
    yield StateChangeEvent(current=state, operation=operation, detail=detail)
    yield LogEvent(line=f"Running: {detail}")
    if env:
        yield LogEvent(line=f"  env: {_format_env_for_log(env)}")


def _deploy_vllm(config: DeploymentConfig, env: dict[str, str]) -> EventStream:
    operation = OperationType.DEPLOY
    if config.do_deploy:
        cmd = ModalBackend.build_deploy_command(config.backend, app_name=config.app_name)
        state = DeploymentState.DEPLOYING
    elif config.run_smoke or config.preload:
        cmd = ModalBackend.build_run_command(config)
        state = DeploymentState.RUNNING
        if config.run_smoke:
            operation = OperationType.SMOKE_TEST
        else:
            cmd = [*cmd, "--preload"]
    else:
        yield from fail_operation(
            OperationType.DEPLOY,
            "Modal vLLM deployment requires deploy, smoke test, or preload intent.",
        )
        return
    yield from _announce_command(cmd, state, operation, env)
    yield from tag_operation(ModalBackend.run_streaming(cmd, env=env), operation)


def _deploy_llamacpp(config: DeploymentConfig, env: dict[str, str]) -> EventStream:
    def _run_step(
        cmd: list[str],
        *,
        state: DeploymentState,
        emit_env: bool,
    ) -> Generator[BaseEvent, None, tuple[bool, int, str]]:
        yield from _announce_command(cmd, state, OperationType.DEPLOY, env if emit_env else None)

        completion: OperationCompleteEvent | None = None
        for event in ModalBackend.run_streaming(cmd, env=env):
            if isinstance(event, OperationCompleteEvent):
                completion = event
                continue
            if isinstance(event, ErrorEvent):
                yield ErrorEvent(
                    message=event.message,
                    operation=OperationType.DEPLOY,
                    exit_code=event.exit_code,
                    recoverable=event.recoverable,
                )
                return False, event.exit_code or 1, event.message
            if isinstance(event, LogEvent):
                yield LogEvent(line=event.line, stream=event.stream, operation=OperationType.DEPLOY)
                continue
            yield event

        if completion is None:
            return False, 1, "Command finished without completion event."
        return completion.success, completion.exit_code, completion.detail

    if not config.do_deploy:
        cmd = ModalBackend.build_run_command(config)
        ok, exit_code, detail = yield from _run_step(cmd, state=DeploymentState.RUNNING, emit_env=True)
        yield OperationCompleteEvent(operation=OperationType.DEPLOY, success=ok, exit_code=exit_code, detail=detail)
        return

    # Split llama.cpp flow into:
    # 1) configure + optional preload (`modal run ...::main` without nested deploy)
    # 2) explicit `modal deploy`
    prep_config = replace(config, do_deploy=False)
    prep_cmd = ModalBackend.build_run_command(prep_config)
    prep_ok, prep_exit_code, prep_detail = yield from _run_step(
        prep_cmd,
        state=DeploymentState.DEPLOYING,
        emit_env=True,
    )
    if not prep_ok:
        yield OperationCompleteEvent(
            operation=OperationType.DEPLOY,
            success=False,
            exit_code=prep_exit_code,
            detail=prep_detail or "llama.cpp preparation step failed",
        )
        return

    deploy_cmd = ModalBackend.build_deploy_command(config.backend, app_name=config.app_name)
    deploy_ok, deploy_exit_code, deploy_detail = yield from _run_step(
        deploy_cmd,
        state=DeploymentState.DEPLOYING,
        emit_env=False,
    )
    yield OperationCompleteEvent(
        operation=OperationType.DEPLOY,
        success=deploy_ok,
        exit_code=deploy_exit_code,
        detail=deploy_detail,
    )


def deploy_modal(
    config: DeploymentConfig,
    *,
    config_store: ConfigStore | None = None,
    slug_factory: Callable[[], str] = random_function_slug,
    gpu_catalog_fetcher: Callable[..., Any] = fetch_modal_gpu_catalog,
    vllm_deployer: Callable[[DeploymentConfig, dict[str, str]], EventStream] = _deploy_vllm,
    llamacpp_deployer: Callable[[DeploymentConfig, dict[str, str]], EventStream] = _deploy_llamacpp,
) -> EventStream:
    """Execute the Modal-specific deploy step for a prepared config."""
    options = config.provider_options
    if (
        config.do_deploy
        and isinstance(options, ModalProviderOptions)
        and options.max_hourly_cost_usd is not None
    ):
        try:
            rates = gpu_catalog_fetcher(force_refresh=True)
            target_gpu = (config.gpu_type or "").strip().upper()
            unit = next(
                (
                    r.price_per_hour_usd
                    for r in rates
                    if r.value.upper() == target_gpu and r.stale_since is None
                ),
                None,
            )
            current = unit * (config.gpu_count or 1) if unit is not None else None
            finding = price_cap_finding(options.max_hourly_cost_usd, current)
        except Exception as exc:
            yield from fail_operation(OperationType.DEPLOY, f"Could not verify the Modal GPU rate: {exc}")
            return
        if finding:
            yield from fail_operation(OperationType.DEPLOY, finding.message)
            return
        config.price_per_hour_usd = current

    if config.do_deploy and config.backend != BackendType.VLLM and not config.function_slug:
        config.function_slug = slug_factory()
    if config.do_deploy or config.backend == BackendType.LLAMACPP:
        # Both backends publish a public URL, so both need a key. llama.cpp
        # mints even for non-deploy runs because the local entrypoint
        # persists the key into the volume config, and a `switch` prep must
        # not overwrite a keyed config with an unkeyed one. vLLM keeps the
        # do_deploy-only mint: its key travels by env at deploy time.
        config.endpoint_api_key = config.endpoint_api_key or secrets.token_urlsafe(32)

    store = config_store or ConfigStore()
    settings = store.load()
    env = ModalBackend.build_full_env(settings, config)

    if config.backend == BackendType.VLLM:
        yield from vllm_deployer(config, env)
    else:
        yield from llamacpp_deployer(config, env)
