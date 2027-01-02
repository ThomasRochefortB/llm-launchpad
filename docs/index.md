# LLM-Launchpad documentation

Start with the [README](../README.md) for installation and the quickstart.
These guides cover the v1.4 release and the v2 platform (local gateway,
zero-account Local and BYO-SSH providers, Python SDK, and `launchpad.toml`
manifests).

## Platform guides

- [Local gateway, aliases, failover, and client connectors](gateway.md) —
  proxy daemon, OpenAI/Responses/Anthropic endpoints, aliases and fallback
  chains, `--max-spend` budgets, idle shutdown, tunnel healing, corrupt
  `gateway.json` safety, and `connect`/`env`/`chat`.
- [Local and BYO-SSH providers](local-and-ssh.md) — zero-account local
  Docker/native deployments, BYO-SSH hosts, SSH tunnels, vision `--mmproj`
  staging, `doctor` checks, and lifecycle/stop behavior.
- [Python SDK](python-sdk.md) — `llm_launchpad.api` functions, `Launchpad`,
  `Endpoint`, `DeploymentPlan`, `plan`/`up`/`serve`/`down`/`endpoints`, and
  low-level event streams.
- [launchpad.toml and headless workflows](manifests-and-headless.md) —
  manifest schema (defaults, SSH hosts, upstreams, aliases, model profiles),
  `up`, `down`, `run`, `smoke`, `compare`, `chat`, `bench`, durable `jobs`,
  and automation recipes.
- [Verification harnesses](verification.md) — offline gateway E2E and TUI
  snapshot scripts, CI wiring, and live-only validation scripts.

## Providers and runtimes

- [Deploy catalog and recommendations](catalog.md)
- [Fast Deploy hybrid model support](fast-deploy-model-support.md)
- [Runtime images](runtime-images.md)
- [Image input (vision)](vision.md)
- [Prime Intellect provider](prime.md)
- [Vast.ai provider](vast.md)
- [Vast.ai certification matrix](vast-certification.md)
- [vLLM multiprovider certification](vllm-multiprovider-certification.md)

## Operations and reference

- [Storage and costs](storage-and-costs.md)
- [OpenCode integration](opencode.md)
- [Troubleshooting and debug log](troubleshooting.md)
- [Full CLI reference](cli.md)
- [TUI feature audit](tui-audit.md)
- [Layered verification: statecharts and formal models](verification/deployment_lifecycle.md)
