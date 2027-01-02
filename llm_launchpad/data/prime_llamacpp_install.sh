#!/bin/sh
set -eu

build=b13880
sha256=dfeb2fefaca387a269491794b9226ec448275d13bebbb88bb4e9210805f28491
rm -f /etc/apt/sources.list.d/cuda.list
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get upgrade -y -qq --no-install-recommends
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    curl ca-certificates libgomp1 "$@"
rm -rf /var/lib/apt/lists/*
curl -fsSL --retry 3 "https://github.com/ggml-org/llama.cpp/releases/download/$build/llama-$build-bin-ubuntu-cuda-12.8-x64.tar.gz" -o /tmp/llama.tgz
echo "$sha256  /tmp/llama.tgz" | sha256sum -c -
mkdir -p /app
tar -xzf /tmp/llama.tgz -C /app --strip-components=1
rm /tmp/llama.tgz
export LD_LIBRARY_PATH="/app:${LD_LIBRARY_PATH:-}"
