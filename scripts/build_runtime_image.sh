#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
data=llm_launchpad/data
engine=${CONTAINER_ENGINE:-docker}
repo=${GITHUB_REPOSITORY:-ThomasRochefortB/llm-launchpad}
owner=${repo%%/*}
runtime=${1:?Expected prime-llamacpp, llamacpp or vllm}
case "$runtime" in
    prime-llamacpp)
        file=prime_llamacpp.dockerfile
        build=$(sed -n 's/^build=\(b[0-9]*\)$/\1/p' "$data/prime_llamacpp_install.sh")
        tag="${build:?Missing Prime llama.cpp build}-cu128"
        image=llm-launchpad-llamacpp
        ;;
    llamacpp)
        file=vast_llamacpp_ssh.dockerfile
        tag=$(jq -er .runtime_build "$data/llamacpp_runtime_support.json")
        image=llm-launchpad-llamacpp
        ;;
    vllm)
        file=launchpad_vllm_ssh.dockerfile
        version=$(jq -er .runtimes.vllm.runtime_id "$data/vast_runtime.json")
        tag="v${version#vllm-}"
        image=llm-launchpad-vllm
        ;;
    *) echo "Unknown runtime: $runtime" >&2; exit 2 ;;
esac

ref="ghcr.io/${owner,,}/$image:$tag"
"$engine" build --platform linux/amd64 --pull \
    --label "org.opencontainers.image.source=https://github.com/$repo" \
    --label "org.opencontainers.image.version=$tag" \
    -t "$ref" -f "$data/$file" "$data"

"$engine" run --rm --network none --entrypoint /bin/sh "$ref" -ec '
    test "$(id -u)" != 0
    test -w "$HOME"
    python3 -c "import hf_xet; from huggingface_hub import HfApi, snapshot_download"
    command -v curl
    for key in /etc/ssh/ssh_host_*_key; do test ! -e "$key"; done
    if [ "$1" != prime-llamacpp ]; then test -x /usr/sbin/sshd; fi
    if [ "$1" = vllm ]; then
        command -v vllm
        python3 -c "import importlib.metadata; print(importlib.metadata.version(\"vllm\"))" | grep -Fx "${2#v}"
        VLLM_TARGET_DEVICE=cpu vllm serve --help >/dev/null
    else
        version=${2%%-*}
        /app/llama-server --version 2>&1 | grep -F "build ${version#b},"
        mkdir /tmp/models
        export LLAMA_API_KEY=offline-smoke-test
        /app/llama-server --models-dir /tmp/models --host 127.0.0.1 --port 8137 &
        url=http://127.0.0.1:8137/v1
        curl -fsS --retry 5 --retry-connrefused -H "Authorization: Bearer $LLAMA_API_KEY" "$url/models" >/dev/null
        test "$(curl -sS -o /dev/null -w "%{http_code}" -H "Content-Type: application/json" \
            -d "{}" "$url/chat/completions")" = 401
        kill "$!"
        if [ "$1" = prime-llamacpp ]; then
            test -f /app/libggml-cuda.so
            /app/llama-fit-params --version
            test "$HF_XET_HIGH_PERFORMANCE" = 1
        fi
    fi
' sh "$runtime" "$tag"

echo "Tested $ref"
if [[ -n "${GITHUB_OUTPUT:-}" ]]; then echo "image=$ref" >> "$GITHUB_OUTPUT"; fi
