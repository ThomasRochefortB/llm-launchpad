# Local gateway, aliases, failover, and client connectors

Every Launchpad deployment can sit behind one permanent loopback gateway
(`http://127.0.0.1:4100` by default). It speaks the OpenAI API
(`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`,
`/v1/responses`) and the Anthropic Messages API (`/v1/messages`,
`/v1/messages/count_tokens`), so coding agents and SDKs can be configured once
and keep working while deployments come and go.

## Start, stop, and status

```bash
launchpad proxy start                  # detached daemon on 127.0.0.1:4100
launchpad proxy start --foreground     # run in the current process
launchpad proxy status                 # routes, tok/s, TTFT, cache hit rate, spend
launchpad proxy status --json          # machine-readable status
launchpad ps                           # alias for `proxy status`
launchpad proxy stop
```

`launchpad up`, `launchpad run`, and the Python SDK start the daemon
automatically unless you pass `--no-proxy` (CLI) or `start_gateway=False`
(SDK). `launchpad proxy service --format systemd|launchd` prints a user-level
service file for keeping the gateway running permanently; the service templates
are only allowed for a loopback bind address.

Binding rules:

- The default host is `127.0.0.1`; `--port` defaults to `4100`.
- Non-loopback hosts require `proxy start --allow-remote`. Traffic is plaintext
  HTTP, so use `--allow-remote` only on a trusted network or through an SSH
  tunnel.
- The host must be `localhost` or an IP literal (no hostnames or zone IDs).

### Gateway state and corrupt `gateway.json`

| Path | Purpose |
| --- | --- |
| `~/.llm_launchpad/gateway.json` | Host, port, bearer key (`llp-…`), optional `client_max_size`; mode `0600` |
| `~/.llm_launchpad/gateway.db` | SQLite route registry, aliases, request ledger, and telemetry (WAL, mode `0600`) |
| `~/.llm_launchpad/logs/gateway.log` | Detached daemon stdout/stderr |
| `~/.llm_launchpad/logs/llm_launchpad.log` | Rotating Launchpad debug log |

The key in `gateway.json` is stable across restarts. If `gateway.json` is
present but unreadable, invalid JSON, not a JSON object, or missing `api_key`,
Launchpad refuses to treat it as absent: the file is **never overwritten or
silently rotated**. `proxy start|stop|status|service`, `connect`, `env`,
`chat`, and `doctor` report the configuration error. `launchpad up` prints a
warning and falls back to direct upstream URLs; `launchpad run` (through the
SDK) and the Python SDK log the error to the debug log and continue silently
with direct upstream URLs. Repair the file or remove it manually to mint a new
key — removing it rotates the key, so every configured client must be
reconnected with `launchpad connect` or `eval "$(launchpad env)"`.

`proxy stop` verifies that the recorded PID's command line belongs to a
Launchpad gateway before signalling it. It refuses to kill an unrelated
process that recycled the PID, treats zombies as exited, sends `SIGTERM`,
escalates to `SIGKILL` after the grace period if needed, and clears the PID
record only after confirmed exit.

## Endpoints

All endpoints except the health probes require the gateway key, sent as
`Authorization: Bearer <key>` or `x-api-key: <key>`. An empty or non-ASCII key
is rejected. `/v1/messages*` errors use the Anthropic error envelope; other
routes use the OpenAI error envelope.

| Endpoint | Method | Behavior |
| --- | --- | --- |
| `/health`, `/_launchpad/health` | GET | Unauthenticated health JSON (`status`, `version`, `active_routes`, `base_url`) |
| `/v1/models` | GET | Active routes plus logical aliases that resolve to a route, with `launchpad` metadata |
| `/v1/chat/completions` | POST | OpenAI chat completions; streaming SSE is passed through while telemetry is recorded |
| `/v1/completions` | POST | OpenAI completions passthrough |
| `/v1/embeddings` | POST | OpenAI embeddings passthrough |
| `/v1/responses` | POST | OpenAI Responses API translated to upstream `/v1/chat/completions` (streaming and non-streaming) |
| `/v1/messages` | POST | Anthropic Messages API translated to upstream `/v1/chat/completions` (streaming SSE with thinking and tools) |
| `/v1/messages/count_tokens` | POST | Local input-token estimate; no upstream request |
| `/_launchpad/status` | GET | Full route and telemetry JSON (requires auth) |
| `/_launchpad/routes` | POST/DELETE | Register or remove a route programmatically (requires auth) |
| `/_launchpad/aliases` | GET/POST/DELETE | List, set, or remove logical aliases (requires auth) |

Request bodies may be up to **64 MiB** by default (`DEFAULT_CLIENT_MAX_SIZE`).
A positive `client_max_size` stored in `gateway.json` overrides the default;
invalid values fall back to 64 MiB.

Streaming responses decode each upstream chunk with an incremental UTF-8
decoder, so a multibyte character or SSE `data:` line split across network
chunks is reassembled instead of being replaced. Request telemetry is written
in a `finally` block: a client disconnect or upstream abort still records the
partial token counts and error text. Cleanup of in-flight budget teardown tasks
and the upstream HTTP session is bounded during shutdown.

## Routes, aliases, and hot-swapping

A **route** is one active or historical model endpoint (`alias`, upstream URL,
upstream key, served model ID, provider, backend, context limit, hourly cost,
budget/idle fields, tool/vision/reasoning flags, and fallback aliases). `up`,
`run`, the SDK, the connection store, and `[upstreams.*]` manifests register
routes in `gateway.db`.

A **logical alias** is a role name (`coder`, `fast`, `vision`) that points at a
target alias, a deployed route, or an external upstream, optionally with
fallbacks. Re-pointing a logical alias is a hot swap: clients keep the same
gateway URL and key while the target changes.

```bash
launchpad alias set coder qwen3-32b --fallback fast,backup
launchpad alias list
launchpad alias list --json
launchpad alias rm coder
```

Aliases can also be declared in `launchpad.toml`:

```toml
[aliases]
coder = { target = "qwen3-32b", fallback = ["fast", "backup"] }
```

See [launchpad.toml and headless workflows](manifests-and-headless.md) for the
manifest schema. An alias cannot point to itself. Alias chains are followed
with cycle protection; fallback aliases are expanded one level. `launchpad up
--fallback fast,backup` stores fallbacks on the deployed route itself.

### Model matching and wake-on-request

The gateway resolves the request's `model` field in this order:

1. Case-insensitive route alias.
2. Route `model_id` or `app_name`.
3. For values containing `/`, the suffix after the final `/`.
4. `default` or `auto` selects the only active route, if there is exactly one.

A logical alias is resolved before its target. If no chain resolves and the
requested name matches a global `[models.<name>]` profile in
`~/.config/llm-launchpad/launchpad.toml`, the gateway **wakes it on demand**
by deploying that profile (`launchpad.toml` global profiles only; project
manifests and their profiles are not used for wake-up). Concurrent requests for
the same sleeping profile share one wake lock, so only one deployment starts.
A wake failure is logged to the debug log and returns `404` with the list of
active models.

## Failover and tunnel healing

Fallback order for a request is: primary route, then the primary route's
`fallback_aliases`, then fallbacks declared on logical aliases (in chain
order). Duplicate routes are skipped.

For each request the gateway tries the resolved chain in order:

- A candidate over its `max_spend_usd` budget is skipped and its teardown is
  scheduled.
- A connection error, upstream `5xx`, or a `404` from a Prime sandbox route
  fails over to the next candidate.
- A `4xx` response (other than the Prime sandbox case) is returned to the
  client without failover.
- If every candidate is over budget, the gateway returns `402` (`insufficient_quota`
  for OpenAI routes, `rate_limit_error` for Anthropic routes).
- If every upstream is unreachable, the gateway returns `502`.
- Once a streaming response has started it is no longer retried mid-stream;
  any stream error is recorded in the telemetry ledger.

When an upstream connection fails, the gateway runs one coalesced tunnel heal
per alias: Vast rentals reconnect their SSH tunnel, and BYO-SSH hosts call the
host tunnel reconnector. Concurrent requests share the same heal lock; a
successful heal updates the route's upstream URL and retries the request once
with refreshed upstream credentials.

## Budgets and idle shutdown

On cloud deployments, `--max-spend` on `launchpad up` (or `max_spend_usd` in
a manifest / SDK call) is stored on the route as a **hard spend cap**. Accrued
spend is estimated as `hourly_cost_usd × elapsed_hours + one_time_cost_usd`
(where `elapsed_hours` ends at stop time or now). The gateway checks the budget
before every request and runs a background sweep every 30 seconds; when a
route reaches its cap:

1. Requests for that route receive `402` with an explanatory message.
2. Teardown is scheduled in the background and retried until the provider
   confirms the stop. A failed teardown stays active and is retried by the next
   sweep; a confirmed stop marks the route stopped.
3. Remaining fallback candidates can still serve the request if they are
   within budget.

Budget accounting uses the configured hourly listing rate and one-time charges,
not the provider's final invoice. `proxy status` / `ps` show accrued spend and
effective `$/1M` tokens. Prime sandbox lifetimes are also derived from
`--max-spend` and the estimated hourly rate (see
[Prime Intellect](prime.md)).

**Local and BYO-SSH caveat:** the Local and BYO-SSH route constructions in
`launchpad up`/`run` and the Python SDK currently omit `max_spend_usd` and
`idle_shutdown_seconds`, so `--max-spend`/`--idle` are not automatically wired
to those routes. Their hourly cost is `$0`, and there is no Local/BYO-SSH idle
watchdog. A route created explicitly through the gateway control API
(`POST /_launchpad/routes`) can set `max_spend_usd` and
`idle_shutdown_seconds`; the gateway reports both, checks the cap against that
route's accrued spend, and only cloud provider watchdogs enforce idle shutdown
(for example, `idle_shutdown_seconds` on a Local/BYO-SSH route does not stop it
automatically).

`--idle` / `idle_shutdown_seconds` controls provider-side idle shutdown for
rentals (`45m`, `1h`, or `off`; default 1 hour). The gateway stores the window
on the route and reports it in status, but the rental watchdog enforces it;
see [Storage and costs](storage-and-costs.md#idle-shutdown-for-rentals).

## Telemetry

Every proxied request writes one row to the SQLite ledger with alias,
timestamp, protocol, status, prompt/completion/cached tokens, TTFT, latency,
tok/s, and any error. Aggregated per-route telemetry includes request and
failure counts, token totals, cache hit rate, average TTFT, average tok/s,
accrued spend, and effective cost per million tokens. Read it with:

```bash
launchpad proxy status
launchpad proxy status --json
launchpad ps
```

`GET /_launchpad/status` exposes the same data for authenticated callers.

## Client connectors

Configure a coding agent once; it keeps pointing at the permanent gateway while
you hot-swap aliases and redeploy models behind it.

| Client | `--apply` target | Notes |
| --- | --- | --- |
| `claude-code` | `~/.claude/settings.json` | Sets `env.ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL`; preserves existing settings and accepts JSONC input |
| `opencode` | `~/.config/opencode/opencode.json` or existing `.jsonc` | Merges provider `llm-launchpad` with active models, tool/vision/reasoning metadata, and context limits |
| `codex` | `~/.codex/config.toml` | Marker-bounded `[model_providers.launchpad]` block using `wire_api = "responses"` and `LAUNCHPAD_API_KEY` |
| `aider` | `~/.aider.conf.yml` | Marker-bounded `openai-api-base`, `openai-api-key`, and `model: openai/<alias>` |
| `cursor`, `cline` | none (prints settings) | OpenAI-compatible base URL, key, and model instructions |
| `env` | shell output | Prints the same `OPENAI_*`/`ANTHROPIC_*` exports as `launchpad env` |

```bash
launchpad connect                              # print URLs and supported clients
launchpad connect claude-code --model coder    # preview changes
launchpad connect claude-code --model coder --apply
launchpad connect opencode --apply
launchpad connect codex --apply
launchpad connect aider --apply
launchpad connect cursor                       # copy/paste instructions
eval "$(launchpad env --model coder)"          # POSIX shells
eval "$(launchpad env --fish)"                 # fish (prints set -gx syntax)
```

`--apply` writes atomically through a shared JSONC/text helper, creates a
`.bak` backup, and uses owner-only permissions on written files. JSONC input
is accepted on read and existing settings are preserved, but the rewritten
JSON files are normalized JSON (the prior file, including comments, remains in
the `.bak`). If an existing config is corrupt and has no valid backup, the
connector refuses and leaves the file untouched instead of wiping it. `cursor`
and `cline` never write files. `launchpad connect` uses the gateway key from
`gateway.json`; a corrupt config is reported rather than replaced.

### `launchpad env` and `launchpad chat`

`launchpad env` prints:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:4100/v1
export OPENAI_API_KEY=llp-...
export ANTHROPIC_BASE_URL=http://127.0.0.1:4100
export ANTHROPIC_AUTH_TOKEN=llp-...
export LAUNCHPAD_API_KEY=llp-...
```

Passing `--model coder` also exports `OPENAI_MODEL` and `ANTHROPIC_MODEL`.
`--fish` switches to `set -gx`.

`launchpad chat` talks to the gateway when it is running and falls back to the
route's direct upstream URL/key when it is stopped:

```bash
launchpad chat coder --prompt "Write a binary search in Python"
launchpad chat coder --image diagram.png --prompt "What is in this diagram?"
launchpad chat coder --show-thinking --max-tokens 512
launchpad chat                       # interactive REPL; /clear and /quit
```

It supports `--prompt/-p`, `--system/-s`, `--image`, `--server-url`,
`--api-key`, `--stream/--no-stream`, `--show-thinking`, and `--max-tokens`.
`--server-url` bypasses the gateway and requires the model name (or uses
`default`).

## Related guides

- [Local and BYO-SSH providers](local-and-ssh.md)
- [launchpad.toml and headless workflows](manifests-and-headless.md)
- [Python SDK](python-sdk.md)
- [Storage and costs](storage-and-costs.md)
- [Troubleshooting and debug log](troubleshooting.md)
