# Prime Intellect

Use `--provider prime` to run a Hugging Face model with llama.cpp or vLLM in
a [GPU Sandbox](https://docs.primeintellect.ai/sandboxes/gpus.md). Use
[`--provider prime-inference`](#dedicated-inference) for a model in Prime's
managed catalog. The two services have different permissions and billing.

## Check access and capacity

```bash
launchpad prime-auth login
launchpad prime-auth status
launchpad offers --gpu-count 1 --spot
launchpad up Qwen/Qwen3-4B --provider prime --spot --dry-run
```

`PRIME_API_KEY` overrides the key in `~/.prime/config.json`. Set `PRIME_TEAM_ID`
to use a team workspace. Enable sandbox read and write permissions for deployment.
The commands above do not rent a GPU. A successful status check verifies
credentials; it cannot establish GPU quota or on-demand eligibility.

- **On-demand** is the default and requires Prime beta access. Fast Deploy
  considers on-demand capacity only.
- **Spot** is available to all accounts. Pass `--spot` or select **Spot
  sandbox (interruptible)** in the manual TUI deploy form. Prime can reclaim
  capacity with five minutes' notice. An interrupted startup reports
  `PREEMPTED`. For an active endpoint, configure `--fallback other-alias` to
  route failed requests to an existing endpoint. Replacing a lost sandbox
  requires a new deployment.

Availability is a snapshot. Launchpad checks 1, 2, 4 and 8 GPUs by default;
use `--gpu-count` for a particular count from 1 to 8. The default account
quota is two active GPUs. Key limits, CPU, RAM and storage can also constrain
allocation. Launchpad checks capacity again before creating the sandbox.

## Deploy and stop

The following examples **rent GPUs**. Choose one, and run `down` when finished.

```bash
launchpad up Qwen/Qwen3-4B --alias qwen --provider prime --spot \
  --engine vllm --gpu-count 1 --max-hourly 3.10 --max-spend 2
launchpad smoke qwen
launchpad down qwen
```

```bash
launchpad up unsloth/Qwen3-4B-GGUF --alias gguf --provider prime --spot \
  --engine llamacpp --quant Q4_K_M --max-spend 2
launchpad logs gguf
launchpad down gguf
```

The Python SDK accepts `providers="prime"`, `spot=True` and
`prime_volume="models"` in `Launchpad.plan`, `up` and `serve`. Manifest model
entries use `providers = ["prime"]`, `spot = true` and `prime_volume = "models"`.
Omit the volume option for temporary storage.

### Price estimates and lifetime

Launchpad estimates GPU, CPU, memory and root disk costs from Prime's
[published rates](https://docs.primeintellect.ai/sandboxes/overview.md#pricing).
For example, one spot H100 with 8 vCPUs, 32 GiB RAM and 160 GiB disk is
estimated at $2.737/hour. Persistent storage is separate. Check Prime's
dashboard for current charges.

Prime enforces a **60-minute lifetime by default**, including model loading.
`--max-spend` replaces that lifetime with the whole minutes the estimated
compute budget buys, rounded down. At $2.737/hour, $2 buys 43 minutes. A
larger budget can extend the lifetime beyond an hour. The timer applies even
if your computer sleeps, requests are active or `--idle off` is set. It
cannot guarantee a particular invoice. An optional local idle watchdog can
stop the sandbox sooner while your computer is awake.

### Networking and credentials

Launchpad exposes only port 8000 through a
[Prime HTTPS network](https://docs.primeintellect.ai/sandboxes/networks.md).
Anyone with the URL can reach the runtime. Launchpad generates a bearer key,
checks authenticated model discovery and verifies that anonymous chat is
rejected. Treat the URL and key as sensitive. Runtime health or metrics
paths may be public. The local gateway uses the saved inference credentials.

Launchpad passes the inference key and any available Hugging Face token as
Prime sandbox secrets. The Prime account key stays off the sandbox. Only use
trusted runtime images and model code. The outbound allowlist covers Hugging
Face and the dependencies used by the default bootstrap.

### Runtime images

Launchpad publishes no custom runtime images. vLLM uses the
version/tag-pinned upstream Docker Hub image (`vllm/vllm-openai:v0.35.0`, the
`image_reference` in `runtimes.json`; the catalog also records the digest
scanned weekly). By default, llama.cpp
sandboxes start from `nvidia/cuda:12.8.1-runtime-ubuntu24.04` and run
`llm_launchpad/data/prime_llamacpp_install.sh` during startup. The script
installs the checksum-verified `b13880` CUDA 12.8 release tarball into `/app`,
including `/app/llama-server` and `/app/llama-fit-params`. No GHCR access is
needed.

To skip the startup install, pass `launchpad up --runtime-image` with a
trusted public Docker Hub image or an accessible `prime/` image. Set
`LLM_LAUNCHPAD_PRIME_LLAMACPP_CONTAINER_IMAGE` to reuse the same image across
launches. Prime sandboxes cannot pull a `ghcr.io/` reference directly, and a
custom llama.cpp image must provide `/app/llama-server` and
`/app/llama-fit-params`. See [runtime images](runtime-images.md) for the
pinned upstream digests and the weekly security scan.

Weights still download at launch unless cached. Architectures requiring a
custom llama.cpp build need a compatible image supplied with
`--runtime-image`.

## Persistent cache disks

Sandbox root disks disappear at termination. To retain weights, pass
`--prime-volume models` with the name of an **existing private**
[Prime volume](https://docs.primeintellect.ai/sandboxes/volumes.md). Launchpad
mounts it at `/data`, publishes the cache after the runtime is ready, and
waits for the checkpoint to become `DURABLE`. Each attachment works on a
private copy. Avoid concurrent publishers to the same volume. Stopping a
sandbox leaves the named volume intact and separately billable. Manage
volume creation and deletion through Prime.

## Dedicated inference

The managed service needs `factory:read` and `factory:write` for management
and Inference permission for model requests. Use the same Prime credentials
and team in the gateway daemon and CLI. Choose a catalog ID:

```bash
launchpad prime-inference catalog
launchpad up <catalog-id> --provider prime-inference --alias hosted --dry-run
```

Removing `--dry-run` reserves one replica. **Dedicated replicas keep billing
while idle until deleted.** The catalog supplies no hourly quote, so Launchpad
excludes this service from automatic placement and refuses spend caps. Use
the local gateway: it sends Prime's returned model alias and loads the Prime
key locally for requests to `https://api.pinference.ai/api/v1`.

```bash
launchpad prime-inference list
launchpad prime-inference scale <deployment-id> 2
launchpad down hosted
```

Scaling up adds GPU charges. If the local alias is lost, use
`launchpad prime-inference delete <deployment-id>`. See
[Prime's deployment API](https://docs.primeintellect.ai/api-reference/inference-deployments.md).

## Legacy pods and recovery

`launchpad list --provider prime` includes Launchpad sandboxes and existing
pods. Sandbox IDs have the `sandbox:` prefix locally. Use `launchpad stop
--provider prime --backend vllm --instance-name NAME` to stop a deployment
without a gateway alias. If creation or teardown is interrupted, check the
Prime dashboard for remaining compute and networks.

Compatible private API bases retain pod discovery, SSH bootstrap, Prime Tunnel
and cache disks. The pod self-termination setting places a Prime account key
on the pod when explicitly enabled. Use `launchpad prime-disks list` and
`launchpad prime-disks delete ID` for retained pod disks. `down --delete-disk`
only attempts to remove managed disks attached to that pod.

The historical `scripts/validate_prime_live.py` stages exercise legacy pods.
The sandbox and dedicated paths have offline API tests in
`tests/test_prime_sandbox.py`; live validation requires a funded account.
