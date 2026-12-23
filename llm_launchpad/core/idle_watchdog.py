"""An on-machine watchdog that destroys an idle rental.

Vast rentals and Prime pods bill until they are destroyed, and the moment
people forget one is when the laptop that started it is closed. So the
watchdog runs on the rented machine itself, not here: it reads the serving
runtime's own ``/metrics`` and, once no tokens have moved for the idle window,
asks the provider to delete the machine it runs on.

Activity is what the runtime counted, not what reached the port. Launchpad's
fleet probe reads ``/metrics`` too, and reading counters does not change them,
so watching an endpoint never keeps it alive; serving a request always does.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass

# Written next to the runtime on the machine; ``watchdog.state`` is what
# ``vast connect``/logs can read to see when the endpoint was last busy.
WATCHDOG_SCRIPT_NAME = "idle-watchdog.sh"
WATCHDOG_LOG_NAME = "idle-watchdog.log"
WATCHDOG_STATE_NAME = "idle-watchdog.state"

DEFAULT_IDLE_SHUTDOWN_SECONDS = 3600
# A runtime that never answers is billing for nothing too, but first starts
# legitimately download tens of GB; this only ends a rental that has shown no
# sign of serving for far longer than any certified startup took.
STARTUP_GRACE_SECONDS = 3 * 3600
POLL_SECONDS = 60

# Counters that move whenever the runtime serves anything, and gauges that are
# nonzero while a request is in flight (a long prefill moves no counter).
ACTIVITY_COUNTERS = (
    "llamacpp:prompt_tokens_total",
    "llamacpp:tokens_predicted_total",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
)
IN_FLIGHT_GAUGES = (
    "llamacpp:requests_processing",
    "llamacpp:requests_deferred",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
)


@dataclass(frozen=True)
class WatchdogSpec:
    """Everything the on-machine script needs, rendered into it at deploy."""

    metrics_url: str
    endpoint_api_key: str
    idle_seconds: int
    # Shell that deletes this machine; runs with ``set -e`` semantics off so a
    # failed attempt is retried rather than ending the watchdog.
    destroy_command: str
    runtime_dir: str
    startup_grace_seconds: int = STARTUP_GRACE_SECONDS
    poll_seconds: int = POLL_SECONDS
    # Hard maximum wall-clock runtime derived from --max-spend / hourly_rate.
    # Runs on the rented host so even a closed laptop cannot exceed the cap.
    max_runtime_seconds: int | None = None


def max_runtime_for_spend_cap(
    max_spend_usd: float | None,
    hourly_cost_usd: float | None,
    *,
    one_time_cost_usd: float = 0.0,
    safety_margin_seconds: int = 60,
) -> int | None:
    """Convert a dollar spend cap and hourly rate into an on-machine runtime limit."""
    if max_spend_usd is None or max_spend_usd <= 0:
        return None
    if hourly_cost_usd is None or hourly_cost_usd <= 0:
        return None
    remaining_compute_usd = max(0.0, float(max_spend_usd) - max(0.0, float(one_time_cost_usd)))
    raw_seconds = int((remaining_compute_usd / float(hourly_cost_usd)) * 3600.0)
    return max(60, raw_seconds - max(0, int(safety_margin_seconds)))


def _pattern(names: tuple[str, ...]) -> str:
    return "^(" + "|".join(name.replace(".", "\\.") for name in names) + ")([{ ])"


def watchdog_script(spec: WatchdogSpec) -> str:
    """POSIX sh + curl: both runtime images and Prime's host carry them."""
    max_runtime = max(0, int(spec.max_runtime_seconds or 0))
    if spec.idle_seconds <= 0 and max_runtime <= 0:
        raise ValueError("An idle watchdog needs a positive idle window or max runtime.")
    state = f"{spec.runtime_dir}/{WATCHDOG_STATE_NAME}"
    return "\n".join(
        [
            "#!/bin/sh",
            "# llm-launchpad idle + budget watchdog: destroys this machine once its model",
            "# has served nothing for the idle window or hits its hard spend cap.",
            "# Delete this file and kill the process to keep the machine running.",
            "umask 077",
            f"METRICS_URL={shlex.quote(spec.metrics_url)}",
            f"ENDPOINT_KEY={shlex.quote(spec.endpoint_api_key)}",
            f"IDLE={max(0, int(spec.idle_seconds))}",
            f"MAX_RUNTIME={max_runtime}",
            f"GRACE={int(spec.startup_grace_seconds)}",
            f"POLL={int(spec.poll_seconds)}",
            f"STATE={shlex.quote(state)}",
            f"COUNTERS={shlex.quote(_pattern(ACTIVITY_COUNTERS))}",
            f"GAUGES={shlex.quote(_pattern(IN_FLIGHT_GAUGES))}",
            "destroy() {",
            '  echo "$(date -u +%FT%TZ) destroying: $1"',
            "  attempt=0",
            "  while [ $attempt -lt 30 ]; do",
            "    attempt=$((attempt + 1))",
            f"    if {spec.destroy_command}; then",
            '      echo "$(date -u +%FT%TZ) destroy requested"',
            "      exit 0",
            "    fi",
            '    echo "$(date -u +%FT%TZ) destroy attempt $attempt failed"',
            "    sleep 60",
            "  done",
            '  echo "$(date -u +%FT%TZ) giving up; the machine is still billing"',
            "  exit 1",
            "}",
            "started=$(date +%s)",
            "last_active=$started",
            "last_counters=''",
            "healthy=0",
            'echo "$(date -u +%FT%TZ) watching $METRICS_URL; idle=${IDLE}s max_runtime=${MAX_RUNTIME}s"',
            "while :; do",
            "  now=$(date +%s)",
            "  if [ $MAX_RUNTIME -gt 0 ] && [ $((now - started)) -ge $MAX_RUNTIME ]; then",
            '    destroy "hard spend cap reached after $((now - started))s"',
            "  fi",
            '  if body=$(curl -fsS -m 10 -H "Authorization: Bearer $ENDPOINT_KEY" "$METRICS_URL" 2>/dev/null); then',
            "    if [ $healthy -eq 0 ]; then",
            '      echo "$(date -u +%FT%TZ) runtime is serving; idle clock started"',
            "      healthy=1",
            "      last_active=$now",
            "    fi",
            '    counters=$(printf "%s\\n" "$body" | grep -E "$COUNTERS" | sort)',
            '    in_flight=$(printf "%s\\n" "$body" | grep -E "$GAUGES" '
            "| awk '{ s += $NF } END { print (s > 0) ? 1 : 0 }')",
            '    if [ "$counters" != "$last_counters" ] || [ "$in_flight" = 1 ]; then',
            "      last_active=$now",
            '      last_counters="$counters"',
            "    fi",
            "  fi",
            '  printf "%s %s %s\\n" "$healthy" "$last_active" "$IDLE" > "$STATE"',
            "  if [ $IDLE -gt 0 ] && [ $healthy -eq 0 ] && [ $((now - started)) -ge $GRACE ]; then",
            '    destroy "the model never started serving"',
            "  fi",
            "  if [ $IDLE -gt 0 ] && [ $healthy -eq 1 ] && [ $((now - last_active)) -ge $IDLE ]; then",
            '    destroy "idle for $((now - last_active))s"',
            "  fi",
            "  sleep $POLL",
            "done",
            "",
        ]
    )


def vast_destroy_command() -> str:
    """Delete this Vast instance with the key Vast scopes to it.

    Vast gives every instance ``CONTAINER_ID`` and a ``CONTAINER_API_KEY``
    limited to managing itself, so the user's account key never leaves their
    computer. SSH sessions do not inherit the container environment, so the
    values are read from PID 1's.
    """
    lookup = (
        "tr '\\0' '\\n' < /proc/1/environ 2>/dev/null | sed -n \"s/^$1=//p\" | head -n 1"
    )
    return (
        "{ "
        f'id="${{CONTAINER_ID:-$(set -- CONTAINER_ID; {lookup})}}"; '
        f'key="${{CONTAINER_API_KEY:-$(set -- CONTAINER_API_KEY; {lookup})}}"; '
        '[ -n "$id" ] && [ -n "$key" ] && '
        'curl -fsS -m 30 -X DELETE -H "Authorization: Bearer $key" '
        '"https://console.vast.ai/api/v0/instances/$id/" >/dev/null; }'
    )


def prime_destroy_command(
    api_base_url: str, pod_id: str, key_path: str, tunnel_id_path: str
) -> str:
    """Delete this Prime pod and its tunnel with the key the user opted to place here.

    Mirrors ``PrimeBackend.delete_pod``: the tunnel goes first, best effort,
    because deleting only the pod leaves the tunnel registered. Its id is read
    at destroy time, so a tunnel replaced after the watchdog started is found.
    """
    base = api_base_url.rstrip("/")
    return (
        "{ "
        f'key="$(cat {shlex.quote(key_path)} 2>/dev/null)"; '
        '[ -n "$key" ] && { '
        f'tunnel="$(cat {shlex.quote(tunnel_id_path)} 2>/dev/null)"; '
        '[ -z "$tunnel" ] || curl -sS -m 30 -o /dev/null -X DELETE '
        f'-H "Authorization: Bearer $key" {shlex.quote(base + "/tunnel/")}"$tunnel" || :; '
        'curl -fsS -m 30 -X DELETE -H "Authorization: Bearer $key" '
        f"{shlex.quote(f'{base}/pods/{pod_id}')} >/dev/null; }}; }}"
    )


def start_command(runtime_dir: str) -> str:
    """Detach the watchdog from the SSH session that starts it."""
    script = f"{runtime_dir}/{WATCHDOG_SCRIPT_NAME}"
    log = f"{runtime_dir}/{WATCHDOG_LOG_NAME}"
    return f"nohup sh {shlex.quote(script)} >> {shlex.quote(log)} 2>&1 < /dev/null &"


def resolve_idle_shutdown(config: object, settings: object | None = None) -> int:
    """The deployment's own window, else the user's setting."""
    explicit = getattr(config, "idle_shutdown_seconds", None)
    if explicit is not None:
        return max(0, int(explicit))
    if settings is None:
        from .config import ConfigStore

        try:
            settings = ConfigStore().load()
        except Exception:
            return DEFAULT_IDLE_SHUTDOWN_SECONDS
    return max(0, int(getattr(settings, "rental_idle_shutdown", DEFAULT_IDLE_SHUTDOWN_SECONDS)))


def describe_idle_shutdown(seconds: int | None) -> str:
    """Plain wording for the confirm screen and logs."""
    if not seconds or seconds <= 0:
        return "off; bills until you stop it"
    if seconds % 3600 == 0:
        window = f"{seconds // 3600}h"
    elif seconds % 60 == 0:
        window = f"{seconds // 60}m"
    else:
        window = f"{seconds}s"
    return f"deleted after {window} with no requests"
