# Layered Verification: Statecharts & Formal Models

These statecharts document the two state-heavy flows covered by layered
verification (formal specification + Hypothesis property/stateful testing +
runtime E2E evidence):

1. **Durable Deployment Lifecycle & Billing Safety** ([deployment_lifecycle.tla](deployment_lifecycle.tla), `tests/test_lifecycle_state_machine.py`)
2. **Local Gateway Anthropic SSE Stream Translator** (`llm_launchpad/gateway/anthropic.py`, `tests/test_gateway_properties.py`, `scripts/verify_gateway_e2e.py`)

## 1. Durable Deployment Lifecycle (User Perspective)

```mermaid
stateDiagram-v2
    [*] --> Queued: Create job (unique active target)
    Queued --> Cancelled: Cancel before worker claims
    Queued --> Allocating: Detached worker claims job (PID recorded)

    Allocating --> WarmingUp: Provider allocates resource (app_id persisted)
    Allocating --> CleaningUp: Deploy fails or user cancels
    Allocating --> RecoveryRequired: Worker SIGKILL (reconciled on next inspect)

    WarmingUp --> Serving: Warmup + tool-call probe pass
    WarmingUp --> CleaningUp: Warmup fails or user cancels
    WarmingUp --> RecoveryRequired: Worker SIGKILL (resource may still bill)

    CleaningUp --> Allocating: Stop confirmed AND fallback placement remains
    CleaningUp --> Stopped: Stop confirmed (final attempt or cancelled)
    CleaningUp --> RecoveryRequired: Stop failed (fallback blocked, recovery visible)

    Serving --> BudgetStopping: Hard --max-spend reached (HTTP 402 + sweeper)
    BudgetStopping --> BudgetStopping: Teardown failed (retry on next sweep)
    BudgetStopping --> Stopped: Teardown confirmed
```

**Verified invariants:**
- **Single active owner:** At most one active (`pending`/`running`) job exists per `(provider, backend, app_name)`.
- **No silent billing orphan:** Every allocated resource that does not become `Serving` is either confirmed `Stopped` or surfaces explicitly as `RecoveryRequired` (`cleanup_error` or `interrupted`).
- **Failed cleanup blocks fallback:** A failed provider teardown strictly prevents advancing to the next fallback placement.
- **Retry-safe budget kill-switch:** Failing `--max-spend` teardowns remain unconfirmed and retry automatically on the gateway's background sweeper while returning `402` to clients.

## 2. Anthropic Messages SSE Stream Translator FSM

```mermaid
stateDiagram-v2
    [*] --> Init
    Init --> Idle: message_start (emitted once)

    Idle --> InThinking: reasoning_content / reasoning delta -> content_block_start(i, thinking)
    Idle --> InText: content delta -> content_block_start(i, text)
    Idle --> InTool: first named tool_call -> content_block_start(i, tool_use)

    InThinking --> InThinking: thinking_delta(i)
    InThinking --> InText: content_block_stop(i) then start(i+1, text)
    InThinking --> InTool: content_block_stop(i) then start(i+1, tool_use)

    InText --> InText: text_delta(i)
    InText --> InThinking: content_block_stop(i) then start(i+1, thinking)
    InText --> InTool: content_block_stop(i) then start(i+1, tool_use)

    InTool --> InTool: active tool input_json_delta(i) (parallel tools & late text buffered)

    Idle --> Flushing: finish_events()
    InThinking --> Flushing: finish_events() -> close active block
    InText --> Flushing: finish_events() -> close active block
    InTool --> Flushing: finish_events() -> close active block

    Flushing --> Finished: emit buffered tools & tail sequentially, message_delta, message_stop
    Finished --> Finished: idempotent no-op
```

**Verified invariants (`tests/test_gateway_properties.py`):**
- Strictly one `message_start` first, one `message_delta`, and one `message_stop` last.
- Strictly one open content block at any instant; monotonic block indices `0, 1, 2, ...`; zero interleaved/overlapping `content_block_start`/`stop`.
- Zero content loss across arbitrary OpenAI chunk permutations and JSON fragment splits.
