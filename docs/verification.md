# Verification harnesses

Launchpad ships two zero-cost, offline verification harnesses:

- `scripts/verify_gateway_e2e.py` — cold-start gateway, SSE protocol,
  failover/tunnel-heal, budget teardown, client connector, and benchmark-ledger
  checks against local mock servers and temporary state.
- `scripts/capture_tui_screen.py` — deterministic SVG snapshots and
  screen-region records for every demo TUI screen at standard terminal sizes.

Both harnesses are offline at runtime: they need no cloud credentials, GPUs,
display server, or network access beyond loopback. They are wired into CI by
[`.github/workflows/verification-smoke.yml`](../.github/workflows/verification-smoke.yml)
on every pull request and push to `main`, with a 15-minute job timeout.

## Gateway and connector E2E

```bash
uv run --no-sync python scripts/verify_gateway_e2e.py --scenario all --out /tmp/gw-evidence
uv run --no-sync python scripts/verify_gateway_e2e.py --list
```

The verifier starts a real `GatewayServer` on `127.0.0.1:0` backed by a
temporary SQLite `GatewayStore` and a programmable mock OpenAI upstream. It
writes structured evidence to `--out` and exits non-zero if any invariant
fails.

| Scenario | What it proves | Evidence file(s) |
| --- | --- | --- |
| `sse-anthropic` | `/v1/messages` streams thinking, text, and interleaved parallel tool calls; a strict Anthropic SSE state-machine oracle validates ordering, block indices, delta types, and reconstructed tool JSON | `sse_anthropic.transcript.sse` |
| `tunnel-heal` | Five concurrent requests against a dead tunnel trigger exactly one coalesced healer call and all succeed on retry | `tunnel_heal.json` |
| `budget-kill` | An over-budget route returns `402`, a transient teardown failure is retried by the background sweeper, the route stops once teardown succeeds, and a subsequent request returns `404` | `budget_kill.json` |
| `connect-roundtrip` | Claude Code JSONC, OpenCode JSONC, and Codex TOML existing settings survive `--apply` with backups preserved, and a corrupt config without a backup is refused instead of wiped | `connect_roundtrip.json` |
| `bench-ps` | The built-in streaming benchmark runs against the mock gateway and the SQLite ledger records requests and tokens | `bench_ps.json`, `bench_artifacts/` |

`summary.json` aggregates pass/fail state and evidence. Exit codes: `0` all
selected scenarios passed, `1` at least one failed, `2` unknown scenario name.
All work happens in `tempfile.TemporaryDirectory()` directories; the verifier
does not read or write `~/.llm_launchpad`, `~/.claude`, `~/.codex`,
`~/.config/opencode`, or real provider credentials.

## TUI screen snapshots

```bash
uv run --no-sync python scripts/capture_tui_screen.py --screen all --out /tmp/tui-evidence
uv run --no-sync python scripts/capture_tui_screen.py --screen fast-deploy,manage --sizes 60x20,140x45
```

- `--screen`: comma-separated names or `all`. Supported screens: `home`,
  `manage`, `fast-deploy`, `monitor`, `storage`, `settings`.
- `--sizes`: comma-separated `WIDTHxHEIGHT` values; default
  `60x20,80x24,140x45`; minimum supported terminal size is `40x12`.
- `--out`: output directory (default `/tmp/launchpad-tui-evidence`).

For each screen and size the script boots `DemoTuiApp` (synthetic demo
deployments, no provider calls) through Textual Pilot in headless mode,
asserts the active screen is the expected class, validates the exported SVG,
and records the screen region in `summary.json`. SVG files are named
`<screen>-<width>x<height>.svg`. The script sets isolated temporary
`LLM_LAUNCHPAD_HOME`, `XDG_CONFIG_HOME`, and `LLM_LAUNCHPAD_SETTINGS_DIR`
values and exits `0` on success, `1` if any capture fails, `2` for an unknown
screen.

Both harnesses are fully offline. No part of either script requires live
credentials or a real display; live TUI sessions and real terminal
copy/paste behavior are not exercised by `capture_tui_screen.py` (that
remains a manual or interactive check — see
[TUI feature audit](tui-audit.md)).

## Formal and property suites

The durable deployment lifecycle and the Anthropic SSE translator also have
Hypothesis property/stateful tests and TLA+/statechart documentation:

- [Layered verification: statecharts & formal models](verification/deployment_lifecycle.md)
- `tests/test_lifecycle_state_machine.py`
- `tests/test_gateway_properties.py`
- `tests/test_gateway_hardening.py`

## Live-only validation (not in CI)

The following scripts deploy real resources, bill providers, and require
explicit authorization before running. They are never executed in CI:

- `scripts/canary_live.py`
- `scripts/validate_modal_fast_deploy_live.py`
- `scripts/validate_prime_live.py`
- `scripts/validate_vast_live.py`
- `scripts/validate_vast_custom_live.py`
- `scripts/validate_vast_tui_live.py`
- `scripts/validate_vllm_multiprovider_live.py`
- `scripts/bakeoff_kv_cache.py`

The rest of the test suite (including the TUI journey and viewport tests in
`tests/test_tui_*.py`, `tests/test_*_provider.py`, and the repository guards)
runs offline via `uv run --no-sync pytest` and in the normal CI workflow.

## Related guides

- [Local gateway, aliases, failover, and connectors](gateway.md)
- [TUI feature audit](tui-audit.md)
- [Troubleshooting and debug log](troubleshooting.md)
