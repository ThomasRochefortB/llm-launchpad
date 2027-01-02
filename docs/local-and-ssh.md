# Local and BYO-SSH providers

Launchpad can serve models without any cloud account: on this workstation
(`--provider local`) or on an SSH-accessible Linux GPU host you own
(`--provider ssh://host`). Both providers plug into the same planning,
gateway, telemetry, and lifecycle as Modal, Prime Intellect, and Vast.ai, and
both register a loopback route on the local gateway.

The current local and BYO-SSH deployment paths are `launchpad up`,
`launchpad run`, and the Python SDK (`lp.plan`, `lp.up`, `lp.serve`). The TUI
deploy screens remain cloud-provider focused; see
[Local gateway](gateway.md) and [Python SDK](python-sdk.md).

## Local provider (`--provider local`)

### Hardware and runner detection

`launchpad doctor` and `--provider local` probe the local machine:

| Platform | Detection | Usable runner |
| --- | --- | --- |
| Linux with NVIDIA GPUs | `nvidia-smi` GPU inventory | `llama-server` if on `PATH`, otherwise Docker if on `PATH` |
| macOS Apple Silicon | `sysctl hw.memsize`; usable memory is 70% of total unified memory | `llama-server` if on `PATH` |

- For NVIDIA GPUs, the planner records the GPU name, count, and the smallest
  free/total per-device VRAM.
- `llama-server` can serve llama.cpp GGUF models natively. Docker is required
  for local vLLM (NVIDIA GPU runtime) and can also run the pinned llama.cpp
  image when `llama-server` is not installed.
- `mlx_lm.server` is detected for display, but it is **not** a Launchpad local
  runner yet. `doctor` does not count it, and local Apple Silicon runs require
  `llama-server`.
- `launchpad doctor` counts Local as an available compute provider only when
  the detected runner is `llama-server` or `docker` (and the machine has a
  usable accelerator). No Modal, Prime, or Vast account is required. Hugging
  Face login is still a required `doctor` check.

### Deploy a local model

```bash
# Preview placement and fit without allocating anything
launchpad up unsloth/Qwen3-8B-GGUF --provider local --alias fast --dry-run

# Native llama-server on this machine (zero cloud account)
launchpad up unsloth/Qwen3-8B-GGUF --provider local --alias fast

# Local vLLM requires Docker with the NVIDIA runtime
launchpad up Qwen/Qwen3-4B --provider local --engine vllm --alias qwen

# Pin GPU devices (CUDA_VISIBLE_DEVICES natively; Docker --gpus device=...)
launchpad up unsloth/Qwen3-8B-GGUF --provider local --gpu-ids 0 --alias fast

# Burst to the local GPU when it fits, otherwise rank cloud/SSH placements
launchpad up Qwen/Qwen3-Coder-30B-A3B-Instruct --alias coder
```

The default provider preference is `any`. Local and BYO-SSH placements have a
zero hourly rate, so when a model fits on the local machine it ranks first;
larger models fall through to configured BYO-SSH hosts, Vast.ai, Prime
Intellect, and Modal under the usual cost and fit rules.

### What local deployment launches

- **Native llama.cpp:** `llama-server -hf <repo>:<quant> ... --host 127.0.0.1
  --port <free> --alias <alias> --metrics`, with `LLAMA_API_KEY` generated for
  the deployment and `CUDA_VISIBLE_DEVICES` set from `--gpu-ids` when given.
  The server is started in a new session with output appended to
  `~/.llm_launchpad/logs/local-<alias>.log`.
- **Local Docker llama.cpp / vLLM:** `docker run -d --rm --gpus ... --ipc=host
  --name llm-launchpad-local-<alias> -p 127.0.0.1:<free>:8000`, with environment
  variables passed on the command line (no credential files are written) and
  cache volumes under `~/.llm_launchpad/local_cache/{huggingface,llama.cpp,vllm}`.
  Local vLLM uses the version/tag-pinned upstream `vllm/vllm-openai:v0.35.0`
  image (`runtimes.json` `image_reference`) unless `--runtime-image` or
  `LLM_LAUNCHPAD_RUNTIME_IMAGE` overrides it.
- **Readiness:** Launchpad requires authenticated `GET /v1/models` and an
  anonymous `POST /v1/chat/completions` that is rejected (`401`/`403`). A dead
  native process fails readiness; a Docker container that is confirmed
  exited/removed fails fast with its exit code and recent logs. Transient
  Docker probe errors (timeout, daemon socket unavailable) keep polling until
  the 600-second readiness deadline.
- **Post-launch check:** Launchpad runs the tool-calling probe and logs the
  result. The internal `DeploySpec.verify_tools` flag defaults to `True`; it
  is not exposed as an `up`/`run`/SDK/manifest option.
- **State:** `~/.llm_launchpad/local_deployments.json` (mode `0600`) records
  the alias, runner, PID or container, loopback port, endpoint key, model, and
  log path. The gateway route uses `provider="local"` and hourly cost `$0`.

### Lifecycle

```bash
launchpad ps                         # active routes and telemetry
launchpad status fast                # readiness probe through the gateway route
launchpad logs fast --tail 100       # local log file or docker logs
launchpad down fast                  # stop and remove the local record
launchpad doctor                     # Local compute + Local gateway checks
```

`launchpad down <alias>` stops a local deployment:

- Docker: `docker rm -f <container>`; "No such container" confirms removal.
- Native: verifies the recorded PID still belongs to the recorded runner
  (argv/binary identity), sends `SIGTERM`, waits briefly, then escalates to
  `SIGKILL`. Zombies are treated as exited, and a PID that was recycled by an
  unrelated process is not signalled.
- The persisted record is removed only after teardown succeeds (or absence is
  confirmed). A failed stop keeps the record so `launchpad down` can be
  retried later.

`--delete-disk` applies only to legacy Prime pod disks; local caches under
`~/.llm_launchpad/local_cache/` are not removed automatically.

### Local vision notes

`--vision auto|on|off` is accepted on `launchpad up` before inspection
completes. Local Docker vLLM runs `vllm_serve_args`, which passes
`--limit-mm-per-prompt` with image `1` when `--vision` is not `off` (default
`auto`) and `0` when `off`, with video/audio `0`; `--mm-processor-kwargs` is
not passed because `up`/`run`/the manifest do not expose it. Local native
llama-server and local Docker llama.cpp omit `--no-mmproj` when images are
enabled but do not stage an explicit `--mmproj` path, so they rely on
llama.cpp's own `-hf` projector resolution. Local deployments do not run the
warmup image-verification probe. See [Image input (vision)](vision.md) for the
full matrix.

## BYO-SSH provider (`--provider ssh://host`)

### Requirements

- A Linux host with NVIDIA GPUs, the NVIDIA container runtime, and Docker
  (`docker` on the remote `PATH`, or a custom `docker_bin`).
- Non-interactive SSH access from the machine running Launchpad. Launchpad
  invokes `ssh -o BatchMode=yes -o ConnectTimeout=10` with
  `StrictHostKeyChecking=accept-new`; password prompts are not supported, so
  use a key or SSH agent. An `~/.ssh/config` alias works as the host target.
- The remote user must be able to run `nvidia-smi` and `docker` without an
  interactive prompt. GPU containers are launched with `--gpus all` or
  `--gpus device=<ids>` and `--ipc=host`.

### Configure the host

Declare hosts in the global manifest `~/.config/llm-launchpad/launchpad.toml`
or pass an explicit project manifest with `--manifest`:

```toml
[providers.ssh.gpu-box]
host = "dev@10.0.0.5"          # or an ~/.ssh/config alias
port = 22
identity_file = "~/.ssh/id_ed25519"   # optional
cache_dir = "/var/cache/llm-launchpad"
docker_bin = "docker"
remote_port = 8000
gpu_ids = "0"                   # optional default GPU selection
```

| Key | Default | Meaning |
| --- | --- | --- |
| `host` / `target` | host table name | SSH target (`user@host`, IP, or SSH config alias) |
| `port` | `22` | SSH port |
| `identity_file` | none | Private key passed as `-i` with `IdentitiesOnly=yes`; `~` is expanded |
| `cache_dir` | `/var/cache/llm-launchpad` | Remote parent directory for persistent Hugging Face / llama.cpp / vLLM caches |
| `docker_bin` | `docker` | Docker executable on the remote host |
| `remote_port` | `8000` | Remote loopback bind port; automatically incremented per alias if already used on the same host |
| `gpu_ids` | none | Default comma-separated GPU indices for this host |

You can also pass an ad-hoc host without a manifest entry:

```bash
launchpad up unsloth/Qwen3-32B-GGUF --provider ssh://dev@10.0.0.5 --alias coder
launchpad up unsloth/Qwen3-32B-GGUF --provider ssh://dev@10.0.0.5:2222 --alias coder
launchpad up unsloth/Qwen3-32B-GGUF --provider ssh://gpu-box --alias coder
```

`--provider ssh` selects any configured SSH host; `--provider any` considers
configured hosts alongside Local and cloud providers. `--dry-run` probes the
host and shows placements without starting a container.

### Deploy and lifecycle

```bash
launchpad up unsloth/Qwen3-32B-GGUF --provider ssh://gpu-box \
  --gpu-ids 0,1 --alias coder --max-spend 5

launchpad ps
launchpad status coder
launchpad logs coder --tail 100
launchpad down coder
```

Deployment behavior:

1. Probes remote GPUs with `nvidia-smi`; refuses to proceed if none are found.
   `--gpu-ids` (or the host `gpu_ids`) narrows the selected devices and passes
   `--gpus device=<ids>`.
2. Chooses a non-colliding remote port (starting at `remote_port`) and starts
   the container named `llm-launchpad-<alias>` with persistent cache mounts:
   `<cache_dir>/huggingface`, `<cache_dir>/llama.cpp`, and
   `<cache_dir>/vllm`.
3. Mounts the tag-pinned upstream image (or `--runtime-image`); credentials
   are passed through SSH stdin as container environment variables, not written
   to remote credential files. `LLAMA_API_KEY`/`VLLM_API_KEY` is generated per
   deployment.
4. For pinned llama.cpp GGUFs, stages the exact revision files into the host
   cache with parallel curl/dd before `llama-server` starts, so later launches
   reuse the cache. Speculative draft files and the vision projector are staged
   the same way.
5. Opens a loopback SSH tunnel on a free local port (`127.0.0.1:<local> ->
   <host>:<remote_port>`) using an SSH control master under
   `~/.llm_launchpad/ssh_tunnels/<alias>/control.sock`, then waits for the
   authenticated readiness check (900-second default deadline). If the remote
   container is confirmed exited/removed before becoming ready, deployment
   fails fast with the remote exit code and recent container logs; transient
   SSH/inspect failures keep polling.
6. Runs the tool-calling probe and registers a gateway route with
   `provider="ssh"`, the host name as `resource_id`, and hourly cost `$0`.
   State is stored in `~/.llm_launchpad/ssh_deployments.json` (mode `0600`).

`launchpad down <alias>` stops the remote container with `docker rm -f` and
closes the SSH tunnel while preserving the host weight cache. Both steps must
succeed (or confirm the container is already absent) before the local record
is removed; a failed stop keeps the record for retry. The host cache directory
is not deleted by `down`.

If the loopback tunnel drops while the gateway is serving, the gateway's
tunnel healer calls the BYO-SSH reconnector once per alias, reusing the
recorded local and remote ports. Because SSH authentication is
non-interactive, healing only works while your key/agent access to the host is
available. The cache directory and remote container are otherwise untouched.

### BYO-SSH vision

Since #189, BYO-SSH llama.cpp deployments support `--vision` with explicit
projector staging: Launchpad resolves the revision-pinned `mmproj` GGUF,
downloads it into `/root/.cache/llama.cpp/projectors/`, and passes
`--mmproj <path>` to `llama-server` for both pinned-GGUF and plain `-hf`
launches. Vision-off deployments pass `--no-mmproj`. vLLM runs
`vllm_serve_args`, passing `--limit-mm-per-prompt` with image `1` when
`--vision` is not `off` (default `auto`) and `0` when `off`, with video/audio
`0`; it does not pass `--mm-processor-kwargs` on this path. (`launchpad
up`/`run` do not expose `--projector-*` overrides; those flags exist on the
cloud `deploy`/`switch` commands.) BYO-SSH deployments do not run the warmup
image-verification probe; see [Image input (vision)](vision.md) for details
and current limits.

## Doctor and troubleshooting

`launchpad doctor` reports:

- **Compute provider** — passes if any of Modal, Prime Intellect, Vast.ai,
  Local (with a `llama-server` or Docker runner), or configured `[providers.ssh.*]`
  hosts are available; a local-only or SSH-only setup needs no cloud account.
- **Local compute** — accelerator count/VRAM and runner when a local
  accelerator is detected. `mlx-lm` is detected and shown as a runner
  (`LocalComputeInfo.runnable` is true for it), but the **Compute provider**
  check only counts `llama-server` or `docker`, so a local-only machine with
  only `mlx-lm` is not treated as deployable.
- **BYO-SSH hosts** — names from `[providers.ssh.*]` in the **global** manifest
  (`~/.config/llm-launchpad/launchpad.toml`). Project manifests are only read
  when passed with `--manifest`, so a host declared only in a project file is
  not listed by `doctor`.
- **Local gateway** — configured/running address, or a warning when
  `gateway.json` is corrupt.
- **Hugging Face auth** — required; run `hf auth login`.

Common fixes:

- `No runnable local GPU/Metal runtime found`: install `llama-server` (macOS
  Apple Silicon or Linux) or Docker with the NVIDIA runtime (Linux), or choose
  another provider.
- Local Docker start fails: verify `docker run --gpus all nvidia-smi` works and
  the image can be pulled.
- BYO-SSH fails before serving: confirm `ssh -o BatchMode=yes <host> nvidia-smi`
  and `ssh <host> docker ps` work from this machine, and that
  `<cache_dir>` is writable by the remote user.
- SSH tunnel drops: ensure the host is reachable and non-interactive SSH
  succeeds; the gateway reconnects on the next request.
- Local/SSH logs: `launchpad logs <alias> --tail 100`, or inspect
  `~/.llm_launchpad/logs/local-<alias>.log` and
  `~/.llm_launchpad/logs/llm_launchpad.log`.

## Related guides

- [Local gateway, aliases, failover, and connectors](gateway.md)
- [launchpad.toml and headless workflows](manifests-and-headless.md)
- [Python SDK](python-sdk.md)
- [Image input (vision)](vision.md)
- [Runtime images](runtime-images.md)
