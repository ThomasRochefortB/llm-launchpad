# Image input (vision)

LLM-Launchpad enables image input automatically for models that prove they
support it, on both backends and every provider: Modal, Prime Intellect,
Vast.ai, local, and BYO-SSH. Image input means images in, text out; audio,
video, and image generation are out of scope.

## Modes

`--vision` (and the *Image input* control on the deploy screens) accepts:

| Mode | Behavior |
| --- | --- |
| `auto` (default) | Enable images when the pinned model revision shows an image encoder, an image processor, or a projector. Unknown models stay text-only. |
| `on` | Require images. Fails before provisioning if the model is known to be text-only, or if a required projector cannot be resolved. |
| `off` | Text-only. llama.cpp is launched with `--no-mmproj`, and vLLM's multimodal limits are set to zero. |

Capability is read from revision-pinned Hugging Face metadata — `config.json`,
`preprocessor_config.json`, GGUF headers, and the repository file list. A model's
name or pipeline tag alone never establishes support.

Three states are tracked separately, and the TUI's *Connection Info* screen
shows all of them:

- whether the **model** supports images,
- whether images are **enabled** for this deployment,
- whether an image request has actually been **verified** against it.

## Verification

When warmup runs for a vision-enabled deployment, Launchpad sends a bundled
64×64 PNG to `/v1/chat/completions` after the ordinary readiness probe. A
failure fails deployment validation and returns a non-zero exit code.

Because the server already answered the readiness probe, an image-probe
failure is reported distinctly from a failed rollout: the deployment is left
running so you can inspect it, across providers and from both the TUI and the
CLI. Every other warmup failure still tears the deployment down as before.
The probe runs on deployments that go through warmup (Modal, Prime Intellect,
and Vast.ai); local and BYO-SSH deployments skip it (see
[Local and BYO-SSH](#local-and-byo-ssh)).

This verifies that the request path accepts an image and returns assistant
text — `content`, content parts, or a thinking model's `reasoning_content`. It
is not a benchmark of visual accuracy.

```bash
# Verify an already-running deployment on demand, and republish the result.
llm-launchpad warmup --instance-name my-vl-model --image-test
```

`--image-test` only works on a deployment that already enabled image input; it
will not invent a capability for a text-only or pre-vision endpoint. On success
it re-syncs OpenCode, so a verified deployment starts advertising image input
immediately. Interrupting a probe leaves verification untouched rather than
recording a failure.

*Connection Info* offers **Copy image request**, which yields the same request
as a `curl` command with the API key left as `$LLM_LAUNCHPAD_API_KEY`.

Skipping warmup leaves vision `untested`. Verification is bound to the
deployment's identity (model, revision, quant, projector, runtime, and vision
settings) and resets whenever any of those change.

## llama.cpp projectors

llama.cpp needs a separate `mmproj` GGUF alongside the model weights. Launchpad
resolves it from the selected repository and revision, downloads it
independently of the model's quantization filter, and passes it explicitly with
`--mmproj` on Modal, Prime Intellect, Vast.ai, and BYO-SSH rather than relying
on automatic discovery. Local llama.cpp does not stage an explicit projector
(see [Local and BYO-SSH](#local-and-byo-ssh)).

The automatic choice depends on the command path:

- **`launchpad up`, `launchpad run`, and the SDK:** `inspect_model` lists
  `mmproj` GGUFs in the repository and selects `projectors[0]` when vision is
  enabled. If no projector is present, `--vision on` fails before provisioning
  and `--vision auto` stays text-only. `up`/`run` do not expose projector
  override flags.
- **`launchpad deploy`, `launchpad switch`, and the TUI deploy forms:**
  `prepare_vision`/`select_projector` selects the projector automatically when
  the repository has exactly one, and stops with a request to choose when it
  has more than one. Use `--projector-file` to choose explicitly; if a
  repository ships more than one projector, deployment stops and asks you to
  choose:

```bash
llm-launchpad deploy \
  --repo-id unsloth/Qwen3-VL-8B-Instruct-GGUF \
  --quant Q4_K_M \
  --projector-file mmproj-F16.gguf
```

`--projector-repo` and `--projector-revision` pull the projector from a
different repository or pin it to a different commit. Pass projector settings
through these flags only — raw `--mmproj` arguments inside `--server-args` are
rejected before any compute is allocated, so that planning and serving cannot
diverge.

Projector files are never selected as the main model, and are excluded from the
quantization lists shown in the model pickers.

## Local and BYO-SSH

`--vision auto|on|off` and model-side capability and projector resolution
apply to the local and BYO-SSH providers, but their launch paths differ:

- **BYO-SSH:** since #189, llama.cpp deployments stage the revision-pinned
  projector into the host cache under
  `/root/.cache/llama.cpp/projectors/` and pass `--mmproj <path>` explicitly,
  on both the pinned-GGUF staging path and the plain `-hf` path. Vision-off
  deployments pass `--no-mmproj`. vLLM uses its native multimodal path via
  `vllm_serve_args`: on the `up`/`run` path it passes
  `--limit-mm-per-prompt` with image `1` when `--vision` is not `off`
  (default `auto`) and `0` when `off`, and does not pass
  `--mm-processor-kwargs`.
- **Local:** native `llama-server` and local Docker llama.cpp omit
  `--no-mmproj` when images are enabled, but do not stage an explicit
  `--mmproj` path, so the runtime's `-hf` resolution must locate the
  projector. Local Docker vLLM uses the same `vllm_serve_args` multimodal
  flags as BYO-SSH (`--limit-mm-per-prompt` image `1` vs `0`, no
  `--mm-processor-kwargs`). Local vLLM requires Docker with an NVIDIA GPU;
  Apple Silicon supports llama.cpp only.

Local and BYO-SSH deployments do not run the warmup image-verification probe
(their post-launch check is the tool-calling probe). The gateway route records
`verified_vision` from the resolved model capability. Use a Modal, Prime
Intellect, or Vast.ai deployment when you want the image request path verified
during warmup.

## vLLM

Modal, Prime Intellect, Vast.ai, local Docker, and BYO-SSH serve the CUDA
13.2 upstream vLLM image from `llm_launchpad/data/runtimes.json` (see
[runtime images](runtime-images.md)). Modal, Prime Intellect, local Docker,
and BYO-SSH use its version/tag-pinned `image_reference`
(`vllm/vllm-openai:v0.35.0`); Vast.ai uses the digest-pinned
`digest_reference` (`vllm/vllm-openai@sha256:...`).
Image requests use vLLM's native multimodal path. On `deploy`/`switch` and
the TUI it is controlled by two vLLM-specific options:

- `--image-limit` — maximum images per prompt (default `1`).
- `--mm-processor-kwargs` — a JSON object forwarded to the image processor.

`launchpad up` and `run` do not expose those options; on the local and
BYO-SSH vLLM paths they pass `--limit-mm-per-prompt` with image `1` when
`--vision` is not `off` (default `auto`) and `0` when `off`, and omit
`--mm-processor-kwargs`. Video and audio are always disabled.

## Limitations

- **Fast Deploy serves text only.** A guaranteed fit certifies a placement that
  models text decoding, and image working memory is not part of it. Vision-capable
  models still appear in the catalog and deploy normally there, with image input
  off; use the manual deploy screens or the CLI when you want images.
- **Manual vLLM estimates exclude image working memory.** The estimate line says
  so when the model is multimodal; leave headroom accordingly.
- **OpenCode advertises `image` input from the gateway route's
  `verified_vision` flag.** On Modal, Prime Intellect, and Vast.ai that flag is
  set only after verification passes; until then the model is registered as
  text-only, so an unverified deployment refuses attachments in OpenCode rather
  than failing mid-request. Local and BYO-SSH routes set it from model
  capability, so they can advertise image input without the probe.
- **Local and BYO-SSH skip the image verification probe.** Their routes record
  capability from inspection rather than an exercised image request.
- **Existing deployments are untouched** until redeployed. Records saved before
  image support load with unknown vision status and text-only advertising.
