<h1 align="center">LLM-Launchpad</h1>

<p align="center">Spin up personal LLM endpoints locally, on SSH GPU hosts, Vast.ai, Prime Intellect, or Modal — routed through one local OpenAI, Responses &amp; Anthropic gateway</p>
<p align="center">
  <img src="docs/assets/llm_launchpad_header.png" alt="LLM Launchpad header" width="900" />
</p>

- Deploy **any** open-source model from Hugging Face (GGUF from any author via llama.cpp, or safetensors/FP8/AWQ/BF16 via vLLM, text or vision).
- **Local-first, burst to cloud**: run free on your own **local GPU / Apple Silicon Mac** (`--provider local`, zero cloud account needed), **BYO-SSH GPU boxes** (with `--gpu-ids` multi-model sharing), **Vast.ai**, **Prime Intellect**, or **Modal** — ranked automatically by first-hour cost and reliability.
- Route every deployment (plus external upstreams like Ollama/OpenRouter) through **one permanent local gateway** (`http://127.0.0.1:4100`) speaking the **OpenAI API (`/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`)** and the **Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`)**, with logical hot-swap aliases, failover chains, wake-on-request, auto-healing SSH tunnels, live KV-cache/token/spend telemetry, and hard `--max-spend` kill switches.
- Connect **Claude Code, OpenCode, Codex, Aider, Cursor, Cline**, or any SDK **once** (`launchpad connect <client> --apply` / `eval "$(launchpad env)"`).
- Run ephemeral GPU jobs from the CLI (`launchpad run <model> -- pytest`) or Python (`with lp.serve(...) as ep:`), verify end-to-end (`launchpad smoke`), compare models (`launchpad compare`), chat (`launchpad chat`), and benchmark (`launchpad bench <alias>`).

## Developer quick workflow

```bash
# 1. Plan & deploy ANY Hugging Face model (auto-picks local GPU/Mac, SSH, or cheapest cloud GPU)
launchpad up Qwen/Qwen3-Coder-30B-A3B-Instruct --alias coder --max-spend 5.00

# Zero-account local run on your workstation GPU or Apple Silicon Mac
launchpad up unsloth/Qwen3-8B-GGUF --provider local --alias fast

# Or pin specific GPUs on your own SSH GPU machine
launchpad up unsloth/Qwen3-32B-GGUF --provider ssh://gpu-box --gpu-ids 0,1 --alias coder

# 2. Connect your coding agents ONCE to the permanent local gateway (127.0.0.1:4100)
launchpad connect claude-code --apply
launchpad connect opencode --apply
launchpad connect codex --apply
launchpad connect aider --apply
eval "$(launchpad env)"

# 3. Hot-swap logical aliases, run ephemeral jobs, smoke-test, compare, benchmark, or tear down
launchpad alias set coder qwen3-32b --fallback fast
launchpad ps
launchpad smoke coder
launchpad compare coder fast --prompt "Write a binary search in Python"
launchpad run --max-spend 2.00 Qwen/Qwen3-Coder-30B -- pytest tests/evals/
launchpad chat coder --prompt "Write a quick benchmark in Python"
launchpad bench coder
launchpad logs coder
launchpad down coder --delete-disk
```

### Python SDK

```python
import llm_launchpad as lp

# Zero-GPU sizing & cross-provider cost ranking
plan = lp.plan("Qwen/Qwen3-Coder-30B-A3B-Instruct")
print(plan.recommended)

# Ephemeral GPU context manager with guaranteed teardown + hard spend cap
with lp.serve("Qwen/Qwen3-Coder-30B-A3B-Instruct", max_spend_usd=3.00) as ep:
    # Works directly with OpenAI(**ep.openai_kwargs()) or Anthropic(**ep.anthropic_kwargs())
    print(ep.chat("Explain KV prefix caching in two sentences."))
    print(f"Session spend: ${ep.spend_usd or 0.0:.3f}")
```

Declare recurring profiles, SSH hosts, external upstreams (`[upstreams.*]`), and `[aliases]` in `~/.config/llm-launchpad/launchpad.toml`. Only global `[models.<name>]` profiles can wake on demand through the gateway.

To use a project file, review it first and pass `--manifest ./launchpad.toml` to `up` or `run` (SDK: `manifest_path=Path("launchpad.toml")`). Manifests can select runtime images, start paid deployments and send environment credentials to configured upstreams. Explicitly registered routes persist in the gateway database. Keep the gateway on loopback; `proxy start --allow-remote` permits a non-loopback bind and sends credentials and prompts over plaintext HTTP.

## Prerequisites
- **uv** for Python, environment, and CLI tool management (install with `curl -LsSf https://astral.sh/uv/install.sh | sh`)
- At least one compute path:
  - **Local (zero cloud account):** an NVIDIA GPU with `llama-server` or Docker, or an Apple Silicon Mac with `llama-server` (llama.cpp). Local vLLM requires Docker with the NVIDIA runtime.
  - **BYO-SSH:** an SSH-reachable Linux host with Docker and NVIDIA GPUs (`ssh` on this computer; Docker on the host).
  - **Cloud:** a **Modal**, **Prime Intellect**, or **Vast.ai** account, or any combination.
- A **Hugging Face** login (`hf auth login`) for gated models and `llm-launchpad doctor`; public models can download without a token.
- Optional: [OpenCode](https://github.com/anomalyco/opencode) (install with `curl -fsSL https://opencode.ai/install | bash`)

## Quickstart

Get up and running in a few steps:

1. Install the CLI so `llm-launchpad` is available in your shell:
   ```bash
   uv tool install llm-launchpad
   llm-launchpad --help
   ```

2. Choose a compute path (the zero-account local path needs no cloud login):
   - **Local:** install `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp) or Docker with NVIDIA GPU support. On Apple Silicon, `llama-server` is required for local runs.
   - **BYO-SSH:** add `[providers.ssh.<name>]` to `~/.config/llm-launchpad/launchpad.toml` (see the [Local and BYO-SSH guide](docs/local-and-ssh.md)).
   - **Cloud:** authenticate at least one provider:
     ```bash
     modal setup
     # or
     llm-launchpad prime-auth login
     # or
     llm-launchpad vast-auth login
     ```

3. Authenticate Hugging Face:
   ```bash
   hf auth login
   ```

4. Verify your setup:
   ```bash
   llm-launchpad doctor
   ```

5. Launch the TUI, or start a zero-account local deployment:
   ```bash
   llm-launchpad
   # or
   launchpad up unsloth/Qwen3-8B-GGUF --provider local --alias fast
   ```

## Why a TUI?

Setting up LLM endpoints usually means juggling model names, container images, GPU choices, warmup checks, logs, and endpoint details across several commands. The TUI keeps that flow in one place.

From the TUI you can:
- Deploy a popular model by picking it, choosing live GPU placement, and confirming
- Relaunch the last model you deployed with `r` from the home screen, priced live
- Use Custom deploy for arbitrary Hugging Face llama.cpp or vLLM setups
- Manage multiple deployed instances and inspect their status
- Reopen deployment logs and results from Operations (Ctrl+O), or cancel a deployment
- Copy the OpenAI-compatible base URL, model ID, and API key after a successful deploy,
  with a check that the endpoint can make the tool calls coding agents rely on

Back leaves a deployment running. Operations keeps its monitor available across
sessions: deployments run in detached background workers, so closing the TUI
detaches without interrupting them. Reopen logs and results from Operations
(Ctrl+O) or `llm-launchpad jobs`. Cancellation is separate and stops that
deployment's resource after the current provider call returns. Failed cleanup
stays visible for recovery on the next launch.

Fast Deploy opens with up to ten deployable models ranked by the Artificial
Analysis Intelligence Index. Scores come from OpenRouter’s public model list
without an API key. Press **b** to switch to Hugging Face Trending, which is
also the fallback when scores are unavailable. See the [deploy catalog guide](docs/catalog.md).

## Headless CLI examples

The TUI is the recommended path for interactive use, but the same workflows are available from the command line for scripts and repeatable operations. See the [full CLI reference](docs/cli.md) for every command and option.

Before anything else, verify your local setup:

```bash
llm-launchpad doctor
```

Deploy a vLLM endpoint and wait until it is ready:
```bash
llm-launchpad deploy \
  --backend vllm \
  --model-name Qwen/Qwen3-4B \
  --instance-name qwen3 \
  --do-warmup
```

Switch a llama.cpp instance to a Hugging Face GGUF model, redeploy it, and warm it up:
```bash
llm-launchpad switch \
  --backend llamacpp \
  --repo-id unsloth/Qwen3-4B-GGUF \
  --quant '*Q4_K_M.gguf' \
  --instance-name qwen3
```

Inspect and manage deployed apps:
```bash
llm-launchpad list
llm-launchpad status --backend llamacpp --instance-name qwen3
llm-launchpad logs --backend llamacpp --instance-name qwen3
llm-launchpad stop --backend llamacpp --instance-name qwen3 --yes
```

## Prime Intellect

`--provider prime` runs llama.cpp and vLLM in Prime GPU Sandboxes. On-demand
requires beta access. Add `--spot` to opt into interruptible capacity, available
to all accounts. Preview a placement without renting a GPU:

```bash
launchpad prime-auth login
launchpad offers --gpu-type H100 --gpu-count 1 --spot
launchpad up Qwen/Qwen3-4B --provider prime --spot --dry-run
```

Remove `--dry-run` to deploy. Sandboxes expire after 60 minutes by default.
See the [Prime guide](docs/prime.md) for spend limits, private cache volumes,
HTTPS access, legacy pods, and the separate `prime-inference` catalog.

## Vast.ai

Vast rents a specific marketplace offer, inventories its GPUs over SSH before
serving, and publishes the endpoint through a loopback SSH tunnel that works on
the machine running Launchpad:

```bash
llm-launchpad vast-auth login
llm-launchpad offers --provider vast --gpu-type RTX_4090
llm-launchpad deploy \
  --provider vast \
  --backend llamacpp \
  --repo-id Qwen/Qwen3-0.6B-GGUF \
  --quant Q4_K_M \
  --vast-offer-id 123456 \
  --max-hourly-cost 0.50 \
  --instance-name qwen3-vast
```

A rental bills continuously until it is destroyed, and `stop` deletes its disk
along with any cached models. Launchpad deletes a rental that has served
nothing for an hour, even with this computer asleep; see
[idle shutdown](docs/storage-and-costs.md#idle-shutdown-for-rentals). See the [Vast.ai provider guide](docs/vast.md) for
pricing, recovery records, and the SSH transport.

## OpenCode integration

LLM-Launchpad automatically detects a local OpenCode installation and syncs
your deployments into its config. Preview a sync without changing files:
```bash
llm-launchpad opencode sync --dry-run
```

## Documentation

- [Documentation index](docs/index.md)
- [Local gateway, aliases, failover, and client connectors](docs/gateway.md)
- [Local and BYO-SSH providers](docs/local-and-ssh.md)
- [Python SDK](docs/python-sdk.md)
- [launchpad.toml and headless workflows](docs/manifests-and-headless.md)
- [Deploy catalog and recommendations](docs/catalog.md)
- [Fast Deploy hybrid model support](docs/fast-deploy-model-support.md)
- [Image input (vision)](docs/vision.md)
- [Runtime images](docs/runtime-images.md)
- [Prime Intellect provider](docs/prime.md)
- [Vast.ai provider](docs/vast.md)
- [Storage and costs](docs/storage-and-costs.md)
- [OpenCode integration](docs/opencode.md)
- [Troubleshooting and debug log](docs/troubleshooting.md)
- [Verification harnesses](docs/verification.md)
- [Full CLI reference](docs/cli.md)
- [TUI feature audit](docs/tui-audit.md)

## Development setup

If you are working from a clone and want the command available directly while editing the source:
```bash
git clone https://github.com/ThomasRochefortB/llm-launchpad.git
cd llm-launchpad
uv tool install --editable .
llm-launchpad --help
```

If you need the full project environment for tests or local development workflows:
```bash
uv sync
uv run pytest
```
