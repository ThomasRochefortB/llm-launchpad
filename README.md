<h1 align="center">LLM-Launchpad</h1>

<p align="center">Spin up personal LLM endpoints on SSH GPU hosts, Vast.ai, Prime Intellect, or Modal — routed through one local OpenAI &amp; Anthropic gateway</p>
<p align="center">
  <img src="docs/assets/llm_launchpad_header.png" alt="LLM Launchpad header" width="900" />
</p>

- Deploy **any** open-source model from Hugging Face (GGUF from any author via llama.cpp, or safetensors/FP8/AWQ/BF16 via vLLM, text or vision).
- Run on **BYO-SSH GPU boxes** (home rigs, lab servers, cloud VMs), **Vast.ai**, **Prime Intellect**, or **Modal** — ranked automatically by first-hour cost and reliability.
- Route every deployment through **one permanent local gateway** (`http://127.0.0.1:4100`) speaking both the **OpenAI API (`/v1`)** and the **Anthropic Messages API (`/v1/messages`)**, with auto-healing SSH tunnels, live token/spend telemetry, and hard `--max-spend` kill switches.
- Connect **Claude Code, OpenCode, Codex, Aider, Cursor, Cline**, or any SDK **once** (`launchpad connect <client>` / `eval "$(launchpad env)"`).
- Built-in terminal chat (`launchpad chat`) and pure-Python async streaming benchmarks (`launchpad bench`) with `$/1M tokens` reporting.

## Developer quick workflow

```bash
# 1. Plan & deploy ANY Hugging Face model (auto-picks engine, parsers, and cheapest GPU)
launchpad up Qwen/Qwen3-Coder-30B-A3B-Instruct --alias coder --max-spend 5.00

# Or deploy instantly (<15s cached) onto your own SSH GPU machine
launchpad up unsloth/Qwen3-32B-GGUF --provider ssh://gpu-box --alias coder

# 2. Connect your coding agents ONCE to the permanent local gateway (127.0.0.1:4100)
launchpad connect claude-code --apply
launchpad connect opencode --apply
launchpad connect codex --apply
eval "$(launchpad env)"

# 3. Inspect live tok/s & spend, chat, benchmark, or tear down cleanly
launchpad ps
launchpad chat coder --prompt "Write a quick benchmark in Python"
launchpad bench --server-url http://127.0.0.1:4100 --model coder
launchpad down coder --delete-disk
```

You can also declare recurring profiles and named SSH hosts in `launchpad.toml` (global `~/.config/llm-launchpad/launchpad.toml` or project-local `./launchpad.toml`).

## Prerequisites
- **uv** for Python, environment, and CLI tool management (install with `curl -LsSf https://astral.sh/uv/install.sh | sh`)
- A **Modal account**, a **Prime Intellect account**, a **Vast.ai account**, or any combination
- **Hugging Face account**
- Optional: [OpenCode](https://github.com/anomalyco/opencode) (install with `curl -fsSL https://opencode.ai/install | bash`)

## Quickstart

Get up and running in five steps:

1. Install the CLI so `llm-launchpad` is available in your shell:
   ```bash
   uv tool install llm-launchpad
   llm-launchpad --help
   ```

2. Authenticate at least one compute provider:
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

5. Launch the TUI:
   ```bash
   llm-launchpad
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

Prime deploys use the cheapest matching fixed-price, secure on-demand offer,
provision a portable Ubuntu runtime over SSH, and publish the endpoint through
an HTTPS tunnel with bearer authentication:

```bash
llm-launchpad offers --gpu-type H100_80GB --gpu-count 1
llm-launchpad deploy \
  --provider prime \
  --backend vllm \
  --model-name Qwen/Qwen3-4B \
  --gpu-type H100_80GB \
  --gpu-count 1 \
  --do-warmup
```

See the [Prime Intellect provider guide](docs/prime.md) for the tunnel and
security model, persistent cache disks, and maintainer certification.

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

- [Deploy catalog and recommendations](docs/catalog.md)
- [Fast Deploy hybrid model support](docs/fast-deploy-model-support.md)
- [Image input (vision)](docs/vision.md)
- [Prime Intellect provider](docs/prime.md)
- [Vast.ai provider](docs/vast.md)
- [Storage and costs](docs/storage-and-costs.md)
- [OpenCode integration](docs/opencode.md)
- [Troubleshooting and debug log](docs/troubleshooting.md)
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
