# Pre-baked vLLM server for SSH rentals. Generate host keys on the rental.
#
# Adds openssh-server and hf-xet on top of the pinned upstream vLLM digest so
# rentals start SSH immediately and stage weights over Hugging Face Xet.
#
# Base digest matches llm_launchpad/data/vast_runtime.json.
FROM docker.io/vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56

RUN rm -f /etc/apt/sources.list.d/cuda*.list \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends \
       openssh-server \
       curl \
       ca-certificates \
    && rm -f /etc/ssh/ssh_host_* \
    && mkdir -p /run/sshd \
    && python3 -m pip install --no-cache-dir --only-binary=:all: --break-system-packages urllib3==2.8.1 \
    && useradd --create-home --uid 10001 inference \
    && rm -rf /var/lib/apt/lists/*
ENV HOME=/home/inference
USER 10001
