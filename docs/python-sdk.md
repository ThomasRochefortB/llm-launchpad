# Python SDK

The supported Python API is available from the package root:

```python
import llm_launchpad as lp
```

Top-level exports include `Launchpad`, `DeploymentPlan`, `Endpoint`, `plan`,
`up`, `serve`, `down`, `endpoints`, `DeploySpec`, `DeploymentConfig`,
`BackendType`, `ComputeProvider`, and `__version__`. Exports are resolved
lazily so `import llm_launchpad` stays lightweight.

The same operations can be called as module-level shortcuts (which construct a
default `Launchpad()`) or on a `Launchpad` instance. `Launchpad` also accepts a
`gateway_store=` override, useful in tests and custom tooling.

## Planning without spending

`plan()` inspects a model and ranks live placements without allocating GPUs:

```python
import llm_launchpad as lp

plan = lp.plan(
    "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    providers=["local", "ssh://gpu-box", "vast", "prime", "modal"],
    max_spend_usd=5.00,
)
print(plan.alias)                     # resolved alias slug
print(plan.estimated_vram_gib)        # inspected VRAM requirement
print(plan.recommended)               # top PlacementCandidate, or None
print(plan.estimated_first_hour_usd)  # top placement's first-hour cost, if any
for placement in plan.placements:
    print(placement.provider, placement.gpu_type, placement.hourly_cost_usd)
```

`DeploymentPlan` fields:

| Member | Meaning |
| --- | --- |
| `spec` | Resolved `DeploySpec` (`repo_id`, engine, quant, context, providers, limits, etc.) |
| `inspection` | `ModelInspection` (VRAM estimate, context, vision, parsers, GGUF artifact) |
| `placements` | Ranked tuple of `PlacementCandidate` for every fitting provider |
| `alias` | Resolved alias (`spec.resolved_alias()`) |
| `recommended` | First placement, or `None` when nothing fits |
| `estimated_vram_gib` | Model's estimated total VRAM requirement |
| `estimated_first_hour_usd` | Recommended placement's first-hour cost, or `None` |

`plan()` accepts the shared deploy options: `alias`, `engine`, `quant`,
`revision`, `context_tokens`, `concurrency`, `vision` (`"auto"`, `"on"`,
`"off"`, or `VisionMode`), `providers` (sequence or comma-separated string),
`gpu_type`, `gpu_count`, `spot`, `prime_volume`, `max_hourly_usd`,
`max_spend_usd`, `idle_shutdown` (duration string or seconds), `runtime_image`,
`strict_arch`, `gpu_ids`, and `manifest_path`.

## Deploying an endpoint

`up()` plans, provisions, warms up, verifies, and attaches an endpoint to the
local gateway, returning an `Endpoint`:

```python
ep = lp.up(
    "unsloth/Qwen3-8B-GGUF",
    alias="fast",
    providers="local",
    max_spend_usd=3.00,
)
print(ep.openai_base_url)
print(ep.chat("Explain KV prefix caching in two sentences."))
print(f"spend: ${ep.spend_usd or 0.0:.3f}")
```

`up()` accepts the same options as `plan()` plus:

- `start_gateway=True`: start the local gateway daemon if needed. If the
  gateway config is corrupt or the daemon cannot start, `up()` continues and
  returns an endpoint with `via_gateway=False` and direct upstream URLs.
- `on_log`: optional callback receiving deployment log lines.
- `manifest_path=Path("launchpad.toml")`: load an explicitly trusted project
  manifest in addition to the global manifest.

It raises `RuntimeError` when no placement fits or the deployment lifecycle
fails. Local and BYO-SSH deployments never require a cloud account; cloud
deployments try the top ranked fallback placements through the lifecycle.

### Context manager with guaranteed teardown

`serve()` wraps `up()` and tears the endpoint down in a `finally` block:

```python
import llm_launchpad as lp

with lp.serve(
    "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    alias="coder",
    max_spend_usd=3.00,
    delete_disk=False,
) as ep:
    with_this = ep.chat("Write a quick benchmark in Python")
```

`serve()` arguments:

- `reuse_existing=True`: if an active gateway route already matches `alias`
  (or the target string), yield it without deploying or tearing it down.
  Reusing an active alias with `spot=True` or a `prime_volume` raises
  `ValueError` because capacity/volume cannot be re-verified for an existing
  endpoint.
- `teardown_on_exit=True`: call `down()` when leaving the `with` block, even
  on exceptions. Set `False` to leave the deployment running.
- `delete_disk=False`: forwarded to `down()` for legacy Prime pod disks.
- Remaining keyword arguments are passed to `up()`.

`launchpad run <target> -- <command>` uses this context manager internally and
exports `ep.env()` into the child process.

### Stopping and listing endpoints

```python
lp.down("coder", delete_disk=False)  # -> RouteTelemetry | None
for ep in lp.endpoints():            # active routes only by default
    print(ep.alias, ep.provider, ep.backend, ep.verified_tools)

lp.endpoints(active_only=False)      # include stopped routes
```

`down()` resolves a route or logical alias, stops it according to its provider
(Local, SSH, Vast, Prime, Modal, Prime inference, or external), marks it
stopped, removes its saved connection, and returns final session telemetry. It
raises `RuntimeError` if a Local or BYO-SSH record is missing or teardown
fails. `endpoints()` and `endpoint()` sync the connection store first and fall
back to direct URLs if `gateway.json` is corrupt.

`launchpad` (CLI) has a `down` alias command with the same semantics; the
Python API exposes `Launchpad.down(alias, delete_disk=False)` and the
module-level `lp.down(...)`.

## Endpoint handles

`Endpoint` is a frozen dataclass returned by `up()`, `serve()`, `endpoints()`,
and `endpoint()`:

| Field | Meaning |
| --- | --- |
| `alias` | Gateway alias / route name |
| `model` | Model name to pass to clients (route alias via gateway; upstream `model_id` when direct) |
| `base_url` | Gateway base URL when `via_gateway`, otherwise upstream root |
| `openai_base_url` | OpenAI-compatible base URL (ends with `/v1`) |
| `anthropic_base_url` | Anthropic-compatible base URL |
| `api_key` | Gateway key or upstream key (may be empty) |
| `upstream_url` | Direct upstream URL |
| `provider`, `backend` | Route provider/backend strings |
| `hourly_cost_usd`, `context_limit` | Cost and context metadata when known |
| `verified_tools`, `verified_vision`, `reasoning_enabled` | Capability flags recorded on the route |
| `via_gateway` | Whether the handle routes through the running local gateway |

Methods:

```python
# Client keyword arguments
openai_client = OpenAI(**ep.openai_kwargs())       # {"base_url": ..., "api_key": ...}
anthropic_client = Anthropic(**ep.anthropic_kwargs())

# Environment variables for child processes / SDKs
env = ep.env()
# OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL,
# ANTHROPIC_BASE_URL, ANTHROPIC_AUTH_TOKEN, ANTHROPIC_MODEL,
# LAUNCHPAD_API_KEY

# One chat turn over /v1/chat/completions (returns assistant text content)
reply = ep.chat(
    "Summarize this.",
    system="Be concise.",
    max_tokens=256,
    temperature=0.2,
    timeout=180,
)

# Telemetry and lifecycle
telemetry = ep.telemetry()       # RouteTelemetry from the gateway ledger
spent = ep.spend_usd             # convenience property: telemetry().accrued_usd
final = ep.stop(delete_disk=False)  # calls Launchpad().down(self.alias, ...)
```

`ep.chat()` returns only the assistant `content` string; it does not surface
reasoning blocks or tool calls. Use `openai_kwargs()` / `anthropic_kwargs()`
for full client functionality. If the gateway is not running, `openai_base_url`
and `anthropic_base_url` are built from the upstream URL.

## Gateway management on `Launchpad`

```python
from llm_launchpad import Launchpad

lp = Launchpad()

# Typed endpoint handles
ep = lp.endpoint("coder")            # active route or logical alias; None if unknown/stopped
ep = lp.endpoint()                   # "default" (resolves a sole active route)

# Logical aliases (hot-swap without reconnecting clients)
lp.set_alias("coder", "qwen3-32b", fallbacks=["fast", "backup"])
lp.list_aliases()
lp.remove_alias("coder")

# Built-in streaming benchmark against an alias or Endpoint
summary = lp.benchmark(
    "coder",
    concurrency=(1, 2, 4),
    request_count=10,
    input_tokens=550,
    output_tokens=128,
    timeout_seconds=300,
)
```

`Launchpad.plan()` and `Launchpad.up()` mirror the module-level functions.
`Launchpad.benchmark()` resolves the endpoint's URL, key, and hourly cost,
runs the built-in concurrent streaming benchmark, and returns a
`BenchmarkRunSummary`. `fallback_aliases` on a route can be set with
`aliases`/manifests or the CLI `up --fallback`; for SDK-created routes, use a
manifest `[aliases]` entry or call `set_alias()` for role-level fallbacks.

### Low-level Orchestrator event streams

For compatibility with the earlier API, `Launchpad` also drains the
`Orchestrator` event streams into lists:

```python
from llm_launchpad import BackendType, ComputeProvider

lp = Launchpad()
events = lp.deploy(config)  # DeploymentConfig -> list[BaseEvent]

lp.warmup(BackendType.LLAMACPP, "https://endpoint", timeout=1800, api_key="...")
lp.status(BackendType.LLAMACPP, "https://endpoint")
lp.logs(BackendType.LLAMACPP, app_name="my-app", follow=False)
lp.list_deployments(ComputeProvider.MODAL)
lp.stop(BackendType.LLAMACPP, app_name="my-app", provider=ComputeProvider.MODAL)
```

These methods accept optional `provider`, `api_key`, `app_name`, `app_id`,
`served_model_name`, and `pod_id` arguments matching the CLI probes and return
`list[BaseEvent]`. High-level `up()` / `serve()` / `down()` are preferred for
new code because they also manage gateway routes, budgets, and teardown.

## Manifests and configuration in the SDK

Pass `manifest_path=Path("launchpad.toml")` to `plan()`, `up()`, or `serve()`
to load a trusted project manifest. The global manifest at
`~/.config/llm-launchpad/launchpad.toml` is loaded automatically. Project
manifests are never auto-discovered from the working directory; see
[launchpad.toml and headless workflows](manifests-and-headless.md) for the
schema and security model.

## Related guides

- [Local gateway, aliases, failover, and connectors](gateway.md)
- [Local and BYO-SSH providers](local-and-ssh.md)
- [launchpad.toml and headless workflows](manifests-and-headless.md)
- [Full CLI reference](cli.md)
