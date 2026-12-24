# llm-launchpad

Python 3.12+ project managed with uv. Before finishing any change run:

```bash
uv run ruff check . && uv run ty check && uv run pytest
```

If running offline/sandboxed with an already-synced `.venv`, pass `--no-sync` (`uv run --no-sync ...`).

## Judgment calls not enforced by CI
- Never run billable live validation scripts (`scripts/canary_live.py`, `scripts/validate_*_live.py`, `scripts/bakeoff_kv_cache.py`) without explicit user approval.
- Runtime verification harnesses (zero-cost, offline):
  - Gateway, SSE protocol, tunnel heal, budget kill-switch, client connectors: `uv run --no-sync python scripts/verify_gateway_e2e.py --scenario all --out /tmp/gw-evidence`
  - TUI screen snapshots (SVG + overflow checks): `uv run --no-sync python scripts/capture_tui_screen.py --screen all --out /tmp/tui-evidence`
  - Regenerate CLI reference after changing any command: `uv run --no-sync python scripts/generate_cli_reference.py`
