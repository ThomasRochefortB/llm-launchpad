# Pre-baked llama.cpp server for SSH rentals. Generate host keys on the rental.
#
# Adds openssh-server and huggingface_hub[hf_xet] on top of the exact pinned
# upstream server-cuda digest so marketplace rentals skip the 5-15 minute
# runtime `apt-get install openssh-server` and `pip install hf-xet` steps.
#
# Base digest matches llm_launchpad/data/llamacpp_runtime_support.json (b13499).
FROM ghcr.io/ggml-org/llama.cpp@sha256:be3d4d956db624268f4d5cbe265b699a2b24c0c23e3fb24e578dcae5b06c89d5

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       openssh-server \
       curl \
       ca-certificates \
       python3 \
       python3-pip \
    && rm -f /etc/ssh/ssh_host_* \
    && mkdir -p /run/sshd \
    && python3 -m pip install --no-cache-dir --break-system-packages "huggingface_hub>=0.26.2" "hf-xet>=1.0.0" \
    && rm -rf /var/lib/apt/lists/*
