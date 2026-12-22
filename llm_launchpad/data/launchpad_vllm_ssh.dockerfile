# Pre-baked vLLM OpenAI server image for Vast.ai, Prime Intellect, and BYO-SSH.
#
# Adds openssh-server and hf-xet on top of the pinned upstream vLLM digest so
# rentals start SSH immediately and stage weights over Hugging Face Xet.
#
# Base digest matches llm_launchpad/data/vast_runtime.json.
FROM vllm/vllm-openai@sha256:c2914767605584b6d8f45686b82de173ecc99e781897aa3d0a66dacd72c51ae1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       openssh-server \
       curl \
       ca-certificates \
    && mkdir -p /run/sshd \
    && python3 -m pip install --no-cache-dir --break-system-packages "huggingface_hub>=0.26.2" "hf-xet>=1.0.0" \
    && rm -rf /var/lib/apt/lists/*
