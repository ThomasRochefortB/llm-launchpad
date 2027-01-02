# Runtime images

Launchpad does **not** build or publish runtime images. Deployments use the
official upstream images pinned by digest in
[`llm_launchpad/data/runtimes.json`](../llm_launchpad/data/runtimes.json):

| Engine | Image | CUDA floor |
| --- | --- | --- |
| llama.cpp | `ghcr.io/ggml-org/llama.cpp:server-cuda-b13880` | 12.8 |
| vLLM | `vllm/vllm-openai:v0.35.0` | 13.2 |

`llm_launchpad/core/runtime_resolver.py` is the single source of truth for
these references. Providers resolve images through it; do not copy version
strings into provider modules. The llama.cpp architecture support manifest
(`llm_launchpad/data/llamacpp_runtime_support.json`) must agree with the
catalog, and `runtime_support.py` rejects a mismatch.

## Security

The weekly `Upstream runtime images` workflow
(`.github/workflows/upstream-runtime-images.yml`) scans the exact pinned
digests with Trivy. It fails only on fixable critical vulnerabilities;
unfixed and high-severity findings stay visible in the job log. There is no
registry hosting cost and no publishing step.

## Provider-specific startup

- **Modal, local and BYO SSH** pull the upstream image directly, installing
  only the small extras each runtime needs (for example `hf-xet` and a
  Python interpreter for Modal's predownload step).
- **Prime Sandboxes** cannot pull GHCR references directly, so Prime launches
  start a CUDA base image and bootstrap the verified upstream release
  (`llm_launchpad/data/prime_llamacpp_install.sh`); vLLM uses its Docker Hub
  image. Use `--runtime-image` to supply a compatible custom image instead.
- **Vast.ai** SSH rentals bootstrap `sshd` and the Hugging Face client at
  launch on top of the upstream image.

## Updating a runtime

1. Verify the new upstream release (CLI compatibility, CUDA and compute
   capability floors from the image's OCI config).
2. Run `scripts/refresh_llamacpp_runtime_support.py` for llama.cpp, or edit
   `runtimes.json` for vLLM; the refresh script syncs both llama.cpp files and
   the Prime bootstrap script (`prime_llamacpp_install.sh`) using the published
   release tarball checksum.
3. Run the Trivy scan locally or via the workflow before merging.

Custom images are only worth building if measured deployment benchmarks show
they save enough billed GPU time to justify maintaining them.
