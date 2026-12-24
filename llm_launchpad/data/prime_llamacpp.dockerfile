# NVIDIA CUDA 12.8.1 runtime, Ubuntu 24.04, linux/amd64.
FROM docker.io/nvidia/cuda@sha256:ebef3c171eeef0298e4eb2e4be843105edf3b8b0ac45e0b43acee358e8046867

COPY prime_llamacpp_install.sh /tmp/install.sh
RUN sh /tmp/install.sh python3-venv \
    && rm /tmp/install.sh \
    && python3 -m venv /opt/hf \
    && /opt/hf/bin/python -m pip install --no-cache-dir --only-binary=:all: \
       huggingface_hub==2.8.0 hf-xet==1.8.2 \
    && /opt/hf/bin/python -m pip check \
    && useradd --create-home --uid 10001 inference

ENV PATH="/opt/hf/bin:${PATH}" \
    LD_LIBRARY_PATH="/app:${LD_LIBRARY_PATH}" \
    HF_XET_HIGH_PERFORMANCE=1 HOME=/home/inference
WORKDIR /app
USER 10001
ENTRYPOINT ["/app/llama-server"]
