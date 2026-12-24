# Runtime images

The [GitHub Actions workflow](../.github/workflows/runtime-images.yml) builds
Linux x86-64 images on standard runners. It checks each image with networking
disabled and no GPU or model. Pull requests run these checks without publishing.
Relevant changes on `main`, weekly builds and manual runs on `main` with
**Publish tested images** enabled push successful builds to GHCR. Trivy scans
the local image before publication. Scan errors and critical vulnerabilities
with available fixes block that image. High and unfixed findings remain visible
in the job log.

| Build argument | Example GHCR image under `ghcr.io/thomasrochefortb/` | Intended use |
| --- | --- | --- |
| `prime-llamacpp` | `llm-launchpad-llamacpp:b13501-cu128` | Prime GPU Sandboxes, CUDA 12.8 |
| `llamacpp` | `llm-launchpad-llamacpp:b13499` | SSH rentals |
| `vllm` | `llm-launchpad-vllm:v0.35.0` | SSH rentals, CUDA 13.2 |

The `latest` tags refer to the SSH variants. Version tags can be rebuilt;
record the digest to identify an exact build. GHCR packages start private.
To allow anonymous pulls, open each package's **Package settings → Change
visibility** and select **Public**. This affects every tag in the package.

The three images default to UID 10001 with home `/home/inference`. Give that
user write access to mounted model caches. SSH providers that generate host
keys and start `sshd` must run their initialization as root. Provider defaults
that pull upstream images directly do not inherit these image customizations.

## Build locally

From the repository root, with Bash, `jq` and Docker or Podman installed:

```bash
bash scripts/build_runtime_image.sh prime-llamacpp
# Or:
CONTAINER_ENGINE=podman bash scripts/build_runtime_image.sh prime-llamacpp
```

The build downloads the checksum-verified llama.cpp CUDA release and installs
the Hugging Face client and `hf-xet` with high-performance mode enabled.
Model weights and deployment credentials stay outside the image. To update
the Prime build, change the build number and SHA-256 together in
[`prime_llamacpp_install.sh`](../llm_launchpad/data/prime_llamacpp_install.sh).
The SSH variants use the versions in `llamacpp_runtime_support.json` and
`vast_runtime.json`; update the corresponding Dockerfile digest with each pin.

## Optional Docker Hub mirror for Prime

Prime Sandboxes accept Docker Hub and Prime Images. The workflow never
creates or stores an image on Prime. To enable direct Docker Hub pulls:

1. Create a public `llm-launchpad-llamacpp` repository on Docker Hub.
2. In GitHub **Settings → Secrets and variables → Actions**, add the repository
   variable `DOCKERHUB_USERNAME` and repository secret `DOCKERHUB_TOKEN` with
   read and write access. Leave both unset to skip mirroring.
3. Run the workflow on `main` with publishing enabled. The Prime job pushes
   the tested image, pulls it anonymously and compares the image ID. Use the
   `--runtime-image <username>/llm-launchpad-llamacpp:<build>-cu128` value
   printed in the job summary once that check passes.

Mirroring does not change the default deployment image. Only select an image
you trust with the runtime's Hugging Face and inference credentials.
