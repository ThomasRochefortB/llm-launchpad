"""Offline Prime API fixtures; no live provisioning or provider credentials."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import json
from pathlib import Path
import re
import subprocess
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

from llm_launchpad.api import Launchpad
from llm_launchpad.cli.main import app
from llm_launchpad.core.hf_models import GgufQuantMetadata
from llm_launchpad.core.orchestrator import Orchestrator
from llm_launchpad.core.prime_auth import PrimeConfig
from llm_launchpad.core.prime_backend import PrimeApiError, PrimeBackend, clear_prime_offer_cache
from llm_launchpad.core.prime_deployment import PrimeDeploymentRunner
from llm_launchpad.core.prime_disks import StoredPrimeDisk
from llm_launchpad.core.prime_inference import INFERENCE_ROOT, PrimeInference
from llm_launchpad.core.prime_offers import resolve_prime_launch_spec
from llm_launchpad.core.prime_sandbox import sandbox_minutes, sandbox_offer, sandbox_runtime, sandbox_url
from llm_launchpad.gateway.config import GatewayConfig
from llm_launchpad.gateway.server import GatewayServer
from llm_launchpad.gateway.store import GatewayRoute, GatewayStore
from llm_launchpad.protocol.enums import BackendType, ComputeProvider
from llm_launchpad.protocol.events import ErrorEvent, OperationCompleteEvent, ResourceAllocatedEvent
from llm_launchpad.protocol.models import DeploymentConfig, PrimeProviderOptions


@pytest.fixture
def backend() -> PrimeBackend:
    clear_prime_offer_cache()
    return PrimeBackend(PrimeConfig(api_key="account-secret", team_id="team-one"))


def config(**kwargs: Any) -> DeploymentConfig:
    return DeploymentConfig(
        backend=BackendType.VLLM, provider=ComputeProvider.PRIME, model_name="Qwen/Qwen3-4B",
        app_name="llp-prime-vllm-coder", instance_name="coder", served_model_name="coder",
        gpu_count=1, idle_shutdown_seconds=0, provider_options=PrimeProviderOptions(**kwargs),
    )


CAPACITY = {"gpus": [
    {"gpu_type": "H100_80GB", "available": True, "sxm": True},
    {"gpu_type": "H200_141GB", "available": False},
    {"gpu_type": "UNKNOWN_32GB", "available": True},
]}


def test_capacity_scope_filter_price_and_cache(backend: PrimeBackend) -> None:
    with patch.object(backend, "_request", return_value=CAPACITY) as request:
        rows = backend.list_offers(gpu_type="H100", gpu_count=2, spot=True)
        assert rows == [sandbox_offer("H100_80GB", 2, True)]
        assert rows[0].price_per_hour == pytest.approx(2 * (2.145 + 8 * .02 + 32 * .0125 + 160 * .0002))
        request.assert_called_once_with("GET", "/sandbox/gpu-availability", params={
            "gpu_count": 2, "spot": True, "team_id": "team-one",
        })
        assert backend.list_offers(gpu_type="H100", gpu_count=2, spot=True) == rows
        assert not backend.list_offers(gpu_type="H100", gpu_count=2)[0].is_spot
        assert request.call_count == 2
        assert not backend.list_offers(gpu_type="A100", gpu_count=1)
        with pytest.raises(ValueError):
            backend.list_offers(gpu_count=9)
        with pytest.raises(PrimeApiError):
            backend.list_offers(disk_id="legacy")


def test_sandbox_lifetime() -> None:
    assert sandbox_minutes(2.0, 1.01) == 30
    assert sandbox_minutes(2.0, None) == 60
    for budget in (0.01, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            sandbox_minutes(2, budget)


def test_llama_script_and_credential_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_LAUNCHPAD_PRIME_LLAMACPP_CONTAINER_IMAGE", raising=False)
    cfg = replace(config(), backend=BackendType.LLAMACPP, repo_id="org/test-GGUF",
                  quant="Q4_K_M", endpoint_api_key="inference-secret")
    with patch("huggingface_hub.get_token", return_value="hf-secret"):
        runtime = sandbox_runtime(cfg, resolve_prime_launch_spec(cfg))
    assert runtime["docker_image"].startswith("nvidia/cuda:")
    script = runtime["start_command"]["args"][-1]
    subprocess.run(["sh", "-n", "-c", script], check=True)
    assert "sha256sum -c" in script and "/app/llama-server" in script
    assert "inference-secret" not in script and "hf-secret" not in script
    assert runtime["secrets"] == {"LLAMA_API_KEY": "inference-secret", "HF_TOKEN": "hf-secret"}
    assert "--api-key" not in script
    assert "secret" not in json.dumps(runtime["environment_vars"])
    assert "huggingface.co" in runtime["network_allowlist"]


@pytest.mark.parametrize("override", ["flag", "environment"])
def test_prebuilt_llama_skips_installation_and_keeps_staging(override: str, monkeypatch: pytest.MonkeyPatch) -> None:
    ref = "example/llm-launchpad-llamacpp:b13880-cu128"
    monkeypatch.setenv("LLM_LAUNCHPAD_PRIME_LLAMACPP_CONTAINER_IMAGE", ref if override == "environment" else "")
    cfg = replace(config(runtime_image=ref if override == "flag" else None), backend=BackendType.LLAMACPP,
                  repo_id="org/test-GGUF", quant="Q4_K_M", endpoint_api_key="inference-secret")
    with patch("huggingface_hub.get_token", return_value="hf-secret"):
        runtime = sandbox_runtime(cfg, resolve_prime_launch_spec(cfg))
    assert runtime["docker_image"] == ref
    assert runtime["start_command"]["executable"] == "/bin/sh"
    script = runtime["start_command"]["args"][-1]
    subprocess.run(["sh", "-n", "-c", script], check=True)
    assert "apt-get" not in script and "llama.tgz" not in script
    assert "/app/llama-server" in script and "snapshot_download" in script
    assert "github.com" not in runtime["network_allowlist"]
    assert "archive.ubuntu.com" not in runtime["network_allowlist"]
    assert "*.xethub.hf.co" in runtime["network_allowlist"]
    assert runtime.pop("secrets") == {"LLAMA_API_KEY": "inference-secret", "HF_TOKEN": "hf-secret"}
    assert "-secret" not in json.dumps(runtime)


def test_sandbox_deploy_volume_gateway_and_cleanup(backend: PrimeBackend) -> None:
    cfg = config(spot=True, volume="models")
    cfg.max_spend_usd = 2.0
    responses = [
        CAPACITY, {"visibility": "private"}, {"id": "sb-1"}, {"status": "RUNNING"},
        {"id": "net-1"}, {}, {"id": "cp-1", "state": "DURABLE"},
        {"logs": "one\nVLLM_API_KEY=secret"}, {"success": True},
        {"networks": [{"name": "llp-sb-1", "id": "net-1"}, {"name": "unrelated", "id": "net-2"}]}, {},
    ]
    with (
        patch.object(backend, "_request", side_effect=responses) as request,
        patch.object(backend, "public_endpoint_ready", return_value=(True, "")) as probe,
        patch("llm_launchpad.core.prime_sandbox.requests.post", return_value=MagicMock(status_code=401)) as unauth,
        patch("huggingface_hub.get_token", return_value=None),
    ):
        events = list(PrimeDeploymentRunner(backend).deploy(cfg))
        assert isinstance(events[-1], OperationCompleteEvent) and events[-1].success, events
        assert events[-1].data.web_url == sandbox_url("sandbox:sb-1")
        assert events[-1].data.app_id == "sandbox:sb-1"
        assert cfg.endpoint_api_key
        probe.assert_called_once_with(sandbox_url("sandbox:sb-1"), cfg.endpoint_api_key)
        assert "headers" not in unauth.call_args.kwargs
        assert any(isinstance(e, ResourceAllocatedEvent) and e.app_id == "sandbox:sb-1" for e in events)
        create = request.call_args_list[2]
        assert create.args == ("POST", "/sandbox")
        body = create.kwargs["json_payload"]
        assert body["spot"] and body["gpu_count"] == 1 and body["team_id"] == "team-one"
        assert body["start_command"]["args"][0] == "serve"
        assert body["secrets"]["VLLM_API_KEY"] == cfg.endpoint_api_key
        assert "VLLM_API_KEY" not in body["environment_vars"]
        assert body["volumes"] == [{"name": "models", "mount_path": "/data"}]
        assert body["timeout_minutes"] == int(120 / 2.737)
        assert "account-secret" not in json.dumps(body)
        assert request.call_args_list[4].kwargs["json_payload"]["rules"] == [
            {"from": "internet", "to": "tag:inference", "ports": [8000]},
        ]
        assert request.call_args_list[5].args == ("PUT", "/sandbox/networks/net-1/members/sb-1")
        assert request.call_args_list[6].args == ("POST", "/sandbox/sb-1/volumes/models/publish")
        assert backend.get_pod_logs("sandbox:sb-1", tail=1) == ["VLLM_API_KEY=[redacted]"]
        backend.delete_pod("sandbox:sb-1")
        assert request.call_args_list[-3].args == ("DELETE", "/sandbox/sb-1")
        assert request.call_args_list[-1].args == ("DELETE", "/sandbox/networks/net-1")


def test_rejects_price_before_create(backend: PrimeBackend) -> None:
    with patch.object(backend, "_request", return_value=CAPACITY) as request:
        events = list(PrimeDeploymentRunner(backend).deploy(config(max_hourly_cost_usd=1)))
        assert any(isinstance(e, ErrorEvent) for e in events)
        assert request.call_count == 1 and request.call_args.args[0] == "GET"


def test_create_replays_only_same_request_and_reports_unknown_allocation(backend: PrimeBackend) -> None:
    client = backend.sandboxes
    assert client
    cfg = config(spot=True)
    cfg.endpoint_api_key = "key"
    with (
        patch("huggingface_hub.get_token", return_value=None),
        patch.object(backend, "_request", side_effect=[
            PrimeApiError("lost response"), {"id": "same-sandbox"},
            CAPACITY, PrimeApiError("server error", 503), PrimeApiError("lost response"),
        ]) as request,
    ):
        assert client.create(cfg, sandbox_offer("A100_80GB", 1, True), resolve_prime_launch_spec(cfg), 10) == "sandbox:same-sandbox"
        assert request.call_args_list[0] == request.call_args_list[1]
        assert request.call_args.kwargs["json_payload"]["idempotency_key"]
        events = list(PrimeDeploymentRunner(backend).deploy(cfg))
        assert request.call_args_list[-2] == request.call_args_list[-1]
        completion = events[-1]
        assert isinstance(completion, OperationCompleteEvent)
        assert completion.data is not None
        assert completion.data["rollback"]["confirmed"] is False
        assert any(isinstance(e, ErrorEvent) and "billing may continue" in e.message for e in events)


def test_public_volume_is_rejected_before_renting(backend: PrimeBackend) -> None:
    with (
        patch("huggingface_hub.get_token", return_value=None),
        patch.object(backend, "_request", side_effect=[CAPACITY, {"visibility": "public"}]) as request,
    ):
        events = list(PrimeDeploymentRunner(backend).deploy(config(volume="shared")))
        assert any(isinstance(e, ErrorEvent) and "private volume" in e.message for e in events)
        assert all(call.args[0] == "GET" for call in request.call_args_list)


def test_checkpoint_waits_for_durable_publication(backend: PrimeBackend) -> None:
    assert backend.sandboxes
    with (
        patch.object(backend, "_request", side_effect=[
            {"id": "cp_1", "state": "PENDING"}, {"state": "DURABLE"}, {"id": "cp_2", "state": "FAILED"},
        ]) as request,
        patch("llm_launchpad.core.prime_sandbox.time.sleep") as sleep,
    ):
        backend.sandboxes.publish_cache("sandbox:sb-1", "models")
        assert request.call_args.args == ("GET", "/sandbox/checkpoints/cp_1")
        sleep.assert_called_once()
        with pytest.raises(PrimeApiError, match="did not become durable"):
            backend.sandboxes.publish_cache("sandbox:sb-1", "models")


def test_anonymous_chat_aborts_and_removes_public_access(backend: PrimeBackend) -> None:
    with (
        patch.object(backend, "_request", side_effect=[
            CAPACITY, {"id": "sb-1"}, {"status": "RUNNING"}, {"id": "n-1"}, {}, {"logs": ""},
            {"success": True}, {"networks": [{"id": "n-1", "name": "llp-sb-1"}]}, {},
        ]) as request,
        patch.object(backend, "public_endpoint_ready", return_value=(True, "")),
        patch("llm_launchpad.core.prime_sandbox.requests.post", return_value=MagicMock(status_code=200)),
        patch("huggingface_hub.get_token", return_value=None),
    ):
        events = list(PrimeDeploymentRunner(backend).deploy(config()))
        assert any(isinstance(e, ErrorEvent) and "unauthenticated" in e.message for e in events)
        assert request.call_args_list[-3].args == ("DELETE", "/sandbox/sb-1")
        assert request.call_args.args == ("DELETE", "/sandbox/networks/n-1")
        completion = events[-1]
        assert isinstance(completion, OperationCompleteEvent)
        assert completion.data is not None
        assert completion.data["rollback"]["confirmed"]


def test_expired_sandbox_still_cleans_its_network(backend: PrimeBackend) -> None:
    with patch.object(backend, "_request", side_effect=[
        PrimeApiError("terminated", 410), {"networks": [{"name": "llp-sb-1", "id": "net-1"}]},
        PrimeApiError("gone", 404),
    ]) as request:
        backend.delete_pod("sandbox:sb-1")
        assert request.call_args.args == ("DELETE", "/sandbox/networks/net-1")


def test_delete_disk_limited_to_verified_managed_attachment() -> None:
    orch = Orchestrator()
    with (
        patch.object(orch.prime_backend, "get_pod", return_value={"diskIds": ["mine", "unmanaged"]}),
        patch.object(orch.prime_backend, "delete_pod"),
        patch("llm_launchpad.core.prime_disks.load_stored_prime_disks",
              return_value=[StoredPrimeDisk("mine"), StoredPrimeDisk("other")]),
        patch("llm_launchpad.core.prime_disks.delete_retained_prime_disk", return_value="deleted") as delete,
    ):
        for resource_id in ("pod-1", "sandbox:sb-1"):
            list(orch.stop_app(BackendType.VLLM, app_id=resource_id, provider=ComputeProvider.PRIME, delete_disk=True))
        delete.assert_called_once_with(orch.prime_backend, "mine")


def test_preemption_and_failed_cleanup_are_visible(backend: PrimeBackend) -> None:
    with (
        patch.object(backend, "_request", side_effect=[
            CAPACITY, {"id": "sb-2"}, {"status": "TERMINATED", "errorType": "PREEMPTED"},
            {"logs": ""}, {"success": False},
        ]),
        patch("huggingface_hub.get_token", return_value=None),
    ):
        events = list(PrimeDeploymentRunner(backend).deploy(config(spot=True)))
        assert any(isinstance(e, ErrorEvent) and "PREEMPTED" in e.message for e in events)
        completion = events[-1]
        assert isinstance(completion, OperationCompleteEvent) and not completion.success
        assert completion.data is not None
        assert completion.data["rollback"]["confirmed"] is False


def test_abrupt_close_deletes_gpu(backend: PrimeBackend) -> None:
    with (
        patch.object(backend, "_request", side_effect=[CAPACITY, {"id": "sb-2"}, {"success": True}, {"networks": []}]) as request,
        patch("huggingface_hub.get_token", return_value=None),
    ):
        stream = PrimeDeploymentRunner(backend).deploy(config())
        for event in stream:
            if isinstance(event, ResourceAllocatedEvent):
                break
        stream.close()
        assert request.call_args_list[-2].args == ("DELETE", "/sandbox/sb-2")


def test_existing_pods_and_sandboxes_are_distinct(backend: PrimeBackend) -> None:
    with patch.object(backend, "_request", side_effect=[
        {"sandboxes": [{"name": "llp-prime-vllm-new", "id": "sb-1", "status": "RUNNING"}]},
        {"data": [{"name": "llp-prime-vllm-old", "id": "pod-1", "status": "ACTIVE"}]},
        {"status": "RUNNING"}, {"status": "ACTIVE"},
    ]) as request:
        assert [row.app_id for row in backend.list_deployments()] == ["sandbox:sb-1", "pod-1"]
        backend.get_pod("sandbox:sb-1")
        backend.get_pod("pod-1")
        assert request.call_args_list[-2].args == ("GET", "/sandbox/sb-1")
        assert request.call_args_list[-1].args == ("GET", "/pods/pod-1")


def test_cli_and_sdk_spot_dry_run() -> None:
    meta = GgufQuantMetadata(quantizations=["Q4_K_M"], vram_gb_by_quant={"Q4_K_M": 8.0}, architecture="qwen3")
    with (
        patch("llm_launchpad.engines.sizer._list_hf_repo_files", return_value=["model-Q4_K_M.gguf"]),
        patch("llm_launchpad.engines.sizer.fetch_gguf_quant_metadata", return_value=meta),
        patch.object(PrimeBackend, "list_offers", return_value=[sandbox_offer("A100_80GB", 1, True)]) as offers,
    ):
        result = CliRunner().invoke(app, ["up", "org/test-GGUF", "--provider", "prime", "--spot", "--dry-run", "--json"])
        assert result.exit_code == 0, (result.output, result.exception)
        assert "interruptible" in json.loads(result.output)["placements"][0]["notes"]
        assert offers.call_args.kwargs["spot"]
        plan = Launchpad().plan("org/test-GGUF", providers="prime", spot=True)
        assert plan.placements[0].hourly_cost_usd == pytest.approx(1.842)
        assert not Launchpad().plan("org/test-GGUF", providers="prime").placements


def test_spot_requires_prime_and_cannot_silently_reuse_a_route(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["up", "example", "--spot", "--dry-run"])
    # Rich wraps the error panel at narrow terminal widths and styles
    # option names with ANSI codes, so compare stripped, normalized output.
    stripped = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", result.output)
    normalized = " ".join(re.sub(r"[│╭╮╰╯─]", " ", stripped).split())
    assert result.exit_code == 2 and "require --provider prime" in normalized
    store = GatewayStore(tmp_path / "gateway.db")
    store.upsert_route(GatewayRoute(alias="example", upstream_url="http://localhost:8000", model_id="foo"))
    with pytest.raises(ValueError, match="active alias"), Launchpad(gateway_store=store).serve("example", spot=True):
        pytest.fail("reused an unrelated route")


def test_managed_wait_reports_progress_and_checks_destination(backend: PrimeBackend) -> None:
    client = PrimeInference(backend)
    messages: list[str] = []
    with (
        patch.object(client, "get", side_effect=[
            {"status": "DEPLOYING"}, {"status": "RUNNING", "endpointUrl": "https://example.org", "servedModelAlias": "m"},
        ]),
        patch("llm_launchpad.core.prime_inference.time.sleep"),
        pytest.raises(PrimeApiError, match="Unexpected Prime inference endpoint"),
    ):
        client.wait("d-1", messages.append)
    assert "DEPLOYING" in messages[0]


def test_expired_sandbox_gateway_uses_configured_fallback(tmp_path: Path) -> None:
    store = GatewayStore(tmp_path / "gateway.db")
    primary = store.upsert_route(GatewayRoute(
        alias="spot", provider="prime", upstream_url=sandbox_url("sb-1"), resource_id="sandbox:sb-1",
        model_id="primary", fallback_aliases=("backup",),
    ))
    backup = store.upsert_route(GatewayRoute(alias="backup", upstream_url="http://localhost:8000", model_id="fallback"))
    server = GatewayServer(GatewayConfig(), store)
    gone = MagicMock(status=404, text=AsyncMock(return_value="Port not exposed"))
    ok = MagicMock(status=200)
    with patch.object(server, "_post_upstream_with_heal", side_effect=[(gone, primary), (ok, backup)]):
        response, route, error = asyncio.run(server._post_chain_with_failover(
            store.resolve_route_chain("spot"), "/v1/chat/completions", lambda r: {"model": r.model_id}, protocol="openai",
        ))
    assert response is ok and route == backup and not error
    gone.close.assert_called_once()


def test_managed_catalog_deploy_and_teardown(tmp_path: Path, backend: PrimeBackend) -> None:
    store = GatewayStore(tmp_path / "gateway.db")
    catalog = {"models": [{"id": "model-1", "enabled": True, "onDemandOffered": True, "repo": "org/model"}]}
    client = PrimeInference(backend)
    with (
        patch("llm_launchpad.core.prime_inference.PrimeInference", return_value=client),
        patch("llm_launchpad.cli.up.GatewayStore", return_value=store),
        patch("llm_launchpad.cli.up.start_gateway_daemon", return_value=GatewayConfig()),
        patch.object(backend, "_request", side_effect=[
            catalog, {"id": "endpoint-1"},
            {"status": "RUNNING", "endpointUrl": INFERENCE_ROOT + "/v1", "servedModelAlias": "hosted-1"},
            {"status": "TERMINATING"}, {"status": "STOPPED"},
        ]) as request,
        patch("llm_launchpad.core.prime_inference.time.sleep"),
    ):
        runner = CliRunner()
        args = ["up", "org/model", "--provider", "prime-inference", "--yes"]
        assert runner.invoke(app, [*args, "--max-spend", "5"]).exit_code != 0
        request.assert_not_called()
        result = runner.invoke(app, args)
        assert result.exit_code == 0, (result.output, result.exception)
        assert request.call_args_list[1].kwargs["json_payload"]["teamId"] == "team-one"
        route = store.get_route("model")
        assert route and route.model_id == "hosted-1" and not route.upstream_api_key
        result = runner.invoke(app, ["down", "model", "--yes"])
        assert result.exit_code == 0, result.output
        assert not store.list_routes()
        assert request.call_args_list[-2].args == ("DELETE", "/inference/deployments/endpoint-1")


def test_gateway_only_sends_management_credential_to_prime(tmp_path: Path, backend: PrimeBackend) -> None:
    server = GatewayServer(GatewayConfig(), GatewayStore(tmp_path / "gateway.db"))
    route = GatewayRoute(alias="test", provider="prime-inference", upstream_url=INFERENCE_ROOT, model_id="hosted-1")
    session = MagicMock(post=AsyncMock())
    server._session = session
    with patch("llm_launchpad.core.prime_auth.load_prime_config", return_value=backend.config):
        asyncio.run(server._post_upstream_with_heal(route, "/v1/chat/completions", {}))
        headers = session.post.call_args.kwargs["headers"]
        assert headers["X-Prime-Team-ID"] == "team-one" and headers["Authorization"] == "Bearer account-secret"
        assert not session.post.call_args.kwargs["allow_redirects"]
        with pytest.raises(ValueError):
            asyncio.run(server._post_upstream_with_heal(replace(route, upstream_url="https://example.org"), "/v1/chat/completions", {}))
        session.post.assert_awaited_once()
