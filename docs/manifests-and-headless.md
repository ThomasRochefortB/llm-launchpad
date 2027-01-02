# launchpad.toml and headless workflows

Launchpad can be driven entirely from the terminal: declare recurring model
profiles, BYO-SSH hosts, external upstreams, and logical aliases in
`launchpad.toml`, then deploy, verify, compare, benchmark, and tear down from
scripts or CI.

## Manifest locations and trust

- **Global manifest:** `~/.config/llm-launchpad/launchpad.toml` (or
  `$XDG_CONFIG_HOME/llm-launchpad/launchpad.toml`). Loaded automatically by
  the CLI, gateway daemon, and SDK.
- **Project manifest:** any file passed explicitly with `--manifest path` /
  `-f` on `launchpad up` and `launchpad run`, or `manifest_path=Path(...)` in
  the SDK. A `./launchpad.toml` in the current directory is **not** loaded
  implicitly.
- When both are loaded, the explicit project manifest is merged over the
  global one (later values replace earlier ones).

Project manifests can name environment credentials (`api_key_env`), select
runtime images, start paid deployments, and send environment credentials to
configured upstreams. Review a project file before passing it, and keep
secrets in environment variables rather than committed values.

## Schema

```toml
[defaults]
provider = ["local", "ssh://gpu-box", "vast", "prime", "modal"]
idle_shutdown = "30m"
max_spend_usd = 4.0
max_hourly_usd = 1.80
context = 32768
concurrency = 4

[providers.ssh.gpu-box]
host = "dev@10.0.0.5"
port = 2222
identity_file = "~/.ssh/id_ed25519"
cache_dir = "/data/hf"
docker_bin = "docker"
remote_port = 8000
gpu_ids = "0"

[upstreams.ollama-fast]
base_url = "http://127.0.0.1:11434"
model = "qwen3:8b"
api_key_env = "OLLAMA_API_KEY"
display_name = "Ollama fast"
context = 32768
tools = true
vision = false
reasoning = false

[aliases]
fast = { target = "ollama-fast", fallback = ["backup"] }

[models.coder]
repo = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
engine = "vllm"
context = 32768
concurrency = 4
vision = "auto"
tool_call_parser = "qwen3_xml"
reasoning_parser = "qwen3"
provider = ["local", "ssh://gpu-box", "vast"]
gpu = "H100"
gpu_count = 1
max_hourly_usd = 1.80
max_spend_usd = 4.0
idle_shutdown = "30m"
gpu_ids = "0,1"
fallback = ["backup"]
```

### `[defaults]`

| Key | Meaning |
| --- | --- |
| `provider` / `providers` | Default provider preference: string or list; values include `any`, `local`, `ssh://host`, `vast`, `prime`, `modal`, `prime-inference` |
| `idle_shutdown` | Default idle shutdown duration (`45m`, `1h`, `off`; seconds also accepted) |
| `max_spend_usd` | Default hard spend cap |
| `max_hourly_usd` | Default hourly price ceiling |
| `context` | Default served context tokens (built-in default 65536) |
| `concurrency` | Default concurrent request slots (built-in default 4) |

### `[providers.ssh.<name>]`

Named BYO-SSH host settings: `host`/`target`, `port` (22), `identity_file`,
`cache_dir` (`/var/cache/llm-launchpad`), `docker_bin` (`docker`),
`remote_port` (8000), `gpu_ids`. Use `--provider ssh://<name>` to select a
named host; see [Local and BYO-SSH providers](local-and-ssh.md).

### `[upstreams.<name>]`

External OpenAI-compatible upstreams such as Ollama, a LAN server, or a hosted
API:

| Key | Meaning |
| --- | --- |
| `base_url` / `url` | Required upstream base URL |
| `model` | Upstream model ID (defaults to the table name) |
| `api_key` / `api_key_env` | Literal key or the name of an environment variable; `api_key_env` is read when the manifest is synced |
| `display_name` | Display name (defaults to `model`) |
| `context` | Context limit advertised to clients |
| `tools` | Whether tool calling is verified (default `true`) |
| `vision` | Whether image input is supported (default `false`) |
| `reasoning` | Whether reasoning output is expected (default `false`) |

Each upstream becomes an active gateway route (`provider="external"`,
backend `openai`, hourly cost `$0`). Routes are upserted when the manifest is
synced by `launchpad up`, `launchpad run`, `launchpad alias list`, `launchpad
proxy status`, `proxy start`, or the SDK. Re-syncing preserves operator-managed
budget, idle window, fallback aliases, one-time cost, and registration metadata
on an existing route. Older databases are migrated once to disable manifest
upstreams imported before explicit trust existed; sync again with a trusted
manifest to re-enable them.

### `[aliases]`

Each alias maps a role name to a target alias, route, or external upstream.
Use a string for a simple target or a table with `fallback`/`fallbacks`:

```toml
[aliases]
coder = "qwen3-32b"
fast = { target = "ollama-fast", fallback = ["backup"] }
```

Aliases declared in a manifest are created only if an alias with that name does
not already exist in `gateway.db`; an existing database alias is not
overwritten. Use `launchpad alias set` / `launchpad alias rm` to change it.
See [Local gateway, aliases, failover, and connectors](gateway.md) for
resolution and fallback rules.

### `[models.<name>]`

Model profiles are reusable targets for `launchpad up <name>`, `launchpad run
<name>`, `lp.plan("<name>")`, `lp.up("<name>")`, and wake-on-request. Keys:

| Key | Meaning |
| --- | --- |
| `repo` / `repo_id` / `model` | Required Hugging Face repo ID |
| `engine` | `auto` (default), `llamacpp`, or `vllm` |
| `quant` | GGUF quantization (llama.cpp) |
| `revision` | Hugging Face commit/branch revision |
| `context`, `concurrency` | Per-profile overrides for the defaults |
| `vision` | `auto` (default), `on`, or `off` |
| `tool_call_parser`, `reasoning_parser` | vLLM parser overrides |
| `provider` / `providers` | Provider restriction or preference list |
| `gpu`, `gpu_count` | GPU type/count filters |
| `spot`, `prime_volume` | Prime sandbox options (`--spot`/volume require `provider = ["prime"]`) |
| `max_hourly_usd`, `max_spend_usd`, `idle_shutdown` | Per-profile cost and lifetime limits |
| `runtime_image` | Custom runtime image or `:latest` tag |
| `strict_arch` | Refuse GGUF architectures outside the bundled manifest |
| `server_args` | Extra llama-server/vLLM arguments (string) |
| `trust_remote_code` | Allow model custom code on vLLM |
| `fallback` / `fallbacks` | Fallback aliases stored on the route |
| `gpu_ids` | Comma-separated GPU indices for local/BYO-SSH |

Only **global** `[models.<name>]` profiles wake on demand through the gateway;
project manifests can be deployed explicitly with `launchpad up --manifest
./launchpad.toml <name>`.

## Headless commands

The commands below are the automation surface. `launchpad` and
`llm-launchpad` are the same entrypoint.

### `up` — plan, deploy, verify, attach

```bash
launchpad up Qwen/Qwen3-Coder-30B-A3B-Instruct --alias coder --max-spend 5.00
launchpad up unsloth/Qwen3-8B-GGUF --provider local --alias fast
launchpad up coder --manifest ./launchpad.toml --dry-run --json
launchpad up unsloth/Qwen3-8B-GGUF --provider local --alias fast --yes --json
```

Behavior: resolves the target (repo ID, built-in preset, or manifest model
profile), inspects the model, ranks placements, and either shows the placement
table (`--dry-run`) or deploys the top placement (local/BYO-SSH directly;
cloud placements through the bounded fallback lifecycle). After a successful
deployment it starts the gateway unless `--no-proxy`, registers the route,
and prints a ready summary. Useful flags: `--provider`, `--engine`, `--quant`,
`--revision`, `--ctx`, `--concurrency`, `--vision`, `--gpu`, `--gpu-count`,
`--gpu-ids`, `--spot`, `--prime-volume`, `--fallback`, `--max-hourly`,
`--max-spend`, `--idle`, `--runtime-image`, `--strict-arch`, `--manifest`,
`--dry-run`, `--yes`, `--no-proxy`, `--json`, `--debug-logs`.

`--dry-run --json` emits the inspected model, alias, and up to ten ranked
placements. A real `--json` run suppresses progress output and prints the
ready payload (`alias`, `upstream_url`, `gateway_openai_url`,
`gateway_anthropic_url`, `max_spend_usd`). Paid placements ask for
confirmation unless `--yes`.

### `down` — stop by alias

```bash
launchpad down coder
launchpad down coder --delete-disk --yes
```

Stops a deployment by gateway alias across Local, BYO-SSH, Vast, Prime, Modal,
Prime inference, or external upstreams. It reports session spend, token
counts, and effective cost per million tokens. `--delete-disk` only affects
legacy Prime pod cache disks verified as attached to that pod; local/BYO-SSH
caches, Prime sandbox volumes, and Vast disks follow their provider rules (see
[Storage and costs](storage-and-costs.md)). `--yes` skips confirmation.

### `run` — ephemeral command with a model

```bash
launchpad run coder -- pytest tests/evals/
launchpad run --max-spend 2.00 Qwen/Qwen3-Coder-30B-A3B-Instruct -- python eval.py
launchpad run --keep coder -- bash   # leave the deployment running
```

`run` reuses an active alias/route when one exists; otherwise it deploys
ephemerally via `lp.serve()`. It injects `ep.env()` (`OPENAI_*`,
`ANTHROPIC_*`, `LAUNCHPAD_API_KEY`) into the child process, streams its
output, prints session spend/tokens to stderr, and exits with the child's exit
code. The deployment is torn down on exit unless `--keep` is passed. Options
must precede the target (`launchpad run [OPTIONS] TARGET -- COMMAND...`)
because argument parsing stops at the first positional argument; `--` is
optional but recommended. Supported options: `--alias`, `--engine`, `--quant`,
`--provider`, `--spot`, `--prime-volume`, `--max-hourly`, `--max-spend`,
`--keep`, `--delete-disk`, `--manifest`.

### `smoke` — end-to-end verification

```bash
launchpad smoke coder
launchpad smoke coder --json
```

Sends real requests to an active route (or `--server-url`/`--api-key`):

1. `GET /v1/models`
2. OpenAI streaming chat (`/v1/chat/completions`)
3. Anthropic `count_tokens` and streaming `/v1/messages`
4. OpenAI Responses API (`/v1/responses`)
5. Tool-calling probe

`--server-url` sends all of the checks directly to that URL (the command
still treats it as a gateway endpoint, so the Anthropic and Responses checks
run too). When an active route resolves to a direct upstream because the local
gateway is not running, only the model list, streaming chat, and tool-calling
checks run. Exit code is non-zero if any check fails. `--timeout` sets the
per-check timeout (default 60 s); `--json` prints structured results.

### `compare` — side-by-side output and speed

```bash
launchpad compare coder fast --prompt "Write a binary search in Python"
launchpad compare coder fast --json
```

Requires at least two active gateway aliases. Sends the same prompt (and
optional `--system`) to each with streaming, then prints TTFT, tok/s, output
tokens, estimated `$/1M` tokens, status, and replies. `--json` emits the same
fields per model.

### `chat`, `bench`, and `ps`

```bash
launchpad chat coder --prompt "Hello" --show-thinking
launchpad bench coder
launchpad bench --server-url http://127.0.0.1:4100 --model coder --api-key "$KEY"
launchpad ps
launchpad proxy status --json
```

`bench`/`benchmark` runs the built-in concurrent streaming benchmark against
an alias or direct `--server-url`; `--concurrency` (default `1,2,4,8`),
`--request-count`, `--input-tokens`, `--output-tokens`, `--tokenizer`,
`--request-timeout-seconds`, `--output-dir`, `--api-key`, and `--hourly-cost`
are available. An alias target resolves the URL, key, and hourly cost
automatically. See [Gateway](gateway.md) for `chat`, `ps`, and telemetry.

### Durable jobs (`jobs`)

The TUI runs deployments as detached background workers that survive closing
the app. The `jobs` subcommands inspect and control those durable jobs (the CLI
`up` and `run` commands are foreground and do not create jobs):

```bash
launchpad jobs list                # all jobs (default); --active for pending/running only
launchpad jobs show <job-id>       # state, target, outcome, resource, recent events
launchpad jobs follow <job-id>     # stream retained log until terminal
launchpad jobs cancel <job-id>     # cooperative cancel after the current provider call
```

Jobs are stored in `~/.llm_launchpad/deployment_jobs.db` (override with
`LLM_LAUNCHPAD_JOB_DB`). Statuses are `pending`, `running`, `succeeded`,
`failed`, `cancelled`, and `interrupted`; a failed cleanup is reported next to
the status and in `cleanup-error`. `follow` exits on terminal status (and can
emit a desktop notification when enabled in Settings); cancelling works only
while the job is still active.

### Management commands

| Command | Purpose |
| --- | --- |
| `launchpad doctor` | Check local prerequisites, providers, HF auth, gateway, and log path |
| `launchpad ps` / `launchpad proxy status [--json]` | Active gateway routes, throughput, cache rate, spend |
| `launchpad alias list\|set\|rm` | Manage logical aliases and fallbacks |
| `launchpad connect <client> [--apply]` / `launchpad env` | Configure coding agents or export environment variables |
| `launchpad discover [--limit N] [--json]` | Browse top open-weight models ranked by the Artificial Analysis index |
| `launchpad offers --provider prime\|vast [--json]` | Browse marketplace offers |
| `launchpad list --provider modal\|prime\|vast` | List cloud provider deployments |
| `launchpad status [target_alias]` / `launchpad logs [target_alias]` | Probe readiness or read logs; aliases cover local/SSH/Vast/Prime/Modal |
| `launchpad stop --provider ... --backend ... --instance-name ...` | Stop a cloud app by provider-native name |
| `launchpad deploy ...` / `launchpad switch ...` / `launchpad warmup ...` | Low-level cloud deploy, model switch, and explicit warmup (including `--image-test`) |
| `launchpad opencode sync [--dry-run]` | Sync deployments into OpenCode config |
| `launchpad prime-auth ...`, `launchpad prime-disks ...`, `launchpad prime-inference ...`, `launchpad vast-auth ...`, `launchpad vast connect ...` | Provider credential, storage, and connection helpers |

The full option list for every command is in the
[CLI reference](cli.md), which is generated from the live Typer app.

## Automation recipe

```bash
#!/usr/bin/env bash
set -euo pipefail

launchpad doctor
alias_name=coder

launchpad up Qwen/Qwen3-Coder-30B-A3B-Instruct \
  --alias "$alias_name" --max-spend 5.00 --yes --json > ready.json

launchpad smoke "$alias_name" --json > smoke.json
launchpad run "$alias_name" -- pytest tests/evals/
launchpad down "$alias_name" --yes
```

Options for `run` go before the target, for example
`launchpad run --max-spend 2.00 "$alias_name" -- pytest tests/evals/`.

Notes for scripts:

- `--json` is available on `up`, `smoke`, `compare`, `ps`, `proxy status`,
  `alias list`, `discover`, `offers`, and `llamacpp-support`.
- Use `--yes` to skip interactive confirmation (paid placements still require
  an explicit `--max-spend`/`--max-hourly` policy from you).
- `launchpad run` propagates the child command's exit code; `smoke` exits
  non-zero when any check fails; `compare` requires at least two models.
- `launchpad down` is the alias-aware stop for all providers; `launchpad stop`
  is the provider-native cloud stop command.
- The gateway is loopback-only by default. `proxy start --allow-remote` sends
  credentials and prompts over plaintext HTTP and is intended only for trusted
  networks or SSH tunnels.

## Related guides

- [Local gateway, aliases, failover, and connectors](gateway.md)
- [Local and BYO-SSH providers](local-and-ssh.md)
- [Python SDK](python-sdk.md)
- [Verification harnesses](verification.md)
- [Full CLI reference](cli.md)
