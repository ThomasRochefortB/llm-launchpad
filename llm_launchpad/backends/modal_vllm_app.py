import json
import os
from pathlib import Path
from typing import Any

import modal

from llm_launchpad.backends.modal_env import read_bool_env as _read_bool_env
from llm_launchpad.backends.modal_env import read_int_env as _read_int_env
from llm_launchpad.backends.modal_env import read_optional_bool_env as _read_optional_bool_env
from llm_launchpad.core.hf_download import describe_transport, download_path_with_fallback, download_worker_code, hf_download_env
from llm_launchpad.core.runtime_resolver import runtime_definition as _runtime_definition
from llm_launchpad.protocol.enums import BackendType
from llm_launchpad.core.naming import default_served_model_name


APP_NAME = os.environ.get("MODAL_APP_NAME", "vllm-server").strip() or "vllm-server"
app = modal.App(APP_NAME)

MINUTES = 60
VLLM_PORT = 8000
HF_CACHE_DIR = "/root/.cache/huggingface"
HF_HUB_DIR = Path(HF_CACHE_DIR) / "hub"


def _read_str_env(name: str, default: str) -> str:
    raw = os.environ.get(name, "").strip()
    return raw or default


def tool_call_flags(
    *,
    tool_call_parser: str | None = None,
    enable_auto_tool_choice: bool | None = None,
) -> tuple[list[str], str | None, bool]:
    """Return vLLM tool-calling CLI flags plus resolved parser/enable values.

    Default behavior:
    - do not infer parser from model name
    - enable auto tool choice whenever a parser is explicitly configured
    """
    parser = (tool_call_parser or "").strip() or None
    enabled = enable_auto_tool_choice if enable_auto_tool_choice is not None else bool(parser)

    if not parser:
        return [], None, enabled

    flags = ["--tool-call-parser", parser]
    if enabled:
        flags.insert(0, "--enable-auto-tool-choice")
    return flags, parser, enabled


def _gpu_count_from_config(gpu_config: str) -> int:
    """Extract positive `:N` GPU count from Modal `GPU_CONFIG`, defaulting to 1."""
    _, sep, suffix = (gpu_config or "").rpartition(":")
    if sep and suffix.strip().isdigit():
        count = int(suffix.strip())
        if count > 0:
            return count
    return 1


# These values are captured at deploy/run time by the Modal CLI process.
DEPLOY_GPU_CONFIG = _read_str_env("GPU_CONFIG", "A100-80GB:1")
DEPLOY_N_GPU = _read_int_env("N_GPU", _gpu_count_from_config(DEPLOY_GPU_CONFIG))
DEPLOY_MODEL_NAME = _read_str_env("MODEL_NAME", "Qwen/Qwen3-4B-Thinking-2507-FP8")
DEPLOY_MODEL_REVISION = os.environ.get("MODEL_REVISION", "").strip() or None
DEPLOY_SERVED_MODEL_NAME = _read_str_env("SERVED_MODEL_NAME", default_served_model_name(DEPLOY_MODEL_NAME))
DEPLOY_FAST_BOOT = _read_bool_env("FAST_BOOT", False)
DEPLOY_TRUST_REMOTE_CODE = _read_bool_env("TRUST_REMOTE_CODE", False)
DEPLOY_REASONING_PARSER = os.environ.get("REASONING_PARSER", "").strip() or None
DEPLOY_DEFAULT_CHAT_TEMPLATE_KWARGS = os.environ.get("DEFAULT_CHAT_TEMPLATE_KWARGS", "").strip() or None
DEPLOY_TOOL_CALL_PARSER = os.environ.get("TOOL_CALL_PARSER", "").strip() or None
DEPLOY_ENABLE_AUTO_TOOL_CHOICE = _read_optional_bool_env("ENABLE_AUTO_TOOL_CHOICE")
DEPLOY_MAX_MODEL_LEN = _read_int_env("MAX_MODEL_LEN", 0)
DEPLOY_MAX_NUM_SEQS = _read_int_env("MAX_NUM_SEQS", 0)
# vLLM reads this itself and rejects every request without it. Passing it by
# environment rather than on the command line keeps it out of `ps`.
DEPLOY_VLLM_API_KEY = os.environ.get("VLLM_API_KEY", "").strip()
PREDOWNLOAD_TIMEOUT_MINUTES = _read_int_env("PREDOWNLOAD_TIMEOUT_MINUTES", 6 * 60)
SNAPSHOT_MAX_WORKERS = _read_int_env("HF_SNAPSHOT_MAX_WORKERS", 32)
DOWNLOAD_CPU = _read_int_env("HF_DOWNLOAD_CPU", 8)
HF_HUB_DISABLE_XET = _read_bool_env("HF_HUB_DISABLE_XET", False)
HF_XET_HIGH_PERFORMANCE = _read_bool_env("HF_XET_HIGH_PERFORMANCE", True)

RUNTIME_ENV: dict[str, str | None] = {
    "LIMIT_MM_PER_PROMPT": os.environ.get("LIMIT_MM_PER_PROMPT", '{"image":1,"video":0,"audio":0}'),
    "MM_PROCESSOR_KWARGS": os.environ.get("MM_PROCESSOR_KWARGS", ""),
    "MODEL_NAME": DEPLOY_MODEL_NAME,
    "SERVED_MODEL_NAME": DEPLOY_SERVED_MODEL_NAME,
    "FAST_BOOT": "true" if DEPLOY_FAST_BOOT else "false",
    "N_GPU": str(DEPLOY_N_GPU),
    "TRUST_REMOTE_CODE": "true" if DEPLOY_TRUST_REMOTE_CODE else "false",
}
if DEPLOY_MODEL_REVISION:
    RUNTIME_ENV["MODEL_REVISION"] = DEPLOY_MODEL_REVISION
if DEPLOY_REASONING_PARSER:
    RUNTIME_ENV["REASONING_PARSER"] = DEPLOY_REASONING_PARSER
if DEPLOY_DEFAULT_CHAT_TEMPLATE_KWARGS:
    RUNTIME_ENV["DEFAULT_CHAT_TEMPLATE_KWARGS"] = DEPLOY_DEFAULT_CHAT_TEMPLATE_KWARGS
if DEPLOY_TOOL_CALL_PARSER:
    RUNTIME_ENV["TOOL_CALL_PARSER"] = DEPLOY_TOOL_CALL_PARSER
if DEPLOY_ENABLE_AUTO_TOOL_CHOICE is not None:
    RUNTIME_ENV["ENABLE_AUTO_TOOL_CHOICE"] = "true" if DEPLOY_ENABLE_AUTO_TOOL_CHOICE else "false"
if DEPLOY_MAX_MODEL_LEN > 0:
    RUNTIME_ENV["MAX_MODEL_LEN"] = str(DEPLOY_MAX_MODEL_LEN)
if DEPLOY_MAX_NUM_SEQS > 0:
    RUNTIME_ENV["MAX_NUM_SEQS"] = str(DEPLOY_MAX_NUM_SEQS)
if DEPLOY_VLLM_API_KEY:
    RUNTIME_ENV["VLLM_API_KEY"] = DEPLOY_VLLM_API_KEY


hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

def _download_image_env() -> dict[str, str]:
    return hf_download_env(disable_xet=HF_HUB_DISABLE_XET, high_performance=HF_XET_HIGH_PERFORMANCE, environ={})


# The official image already ships a CUDA-built vLLM, and ``serve`` execs that
# image's own ``vllm`` binary, so vLLM is deliberately not reinstalled here.
# Modal still needs its own interpreter (the image exposes ``python3`` but not
# ``python``, which fails the image build), and ``predownload_model`` runs under
# that interpreter, so huggingface-hub is installed for it alone.
vllm_image = (
    modal.Image.from_registry(
        _runtime_definition(BackendType.VLLM).image_reference, add_python="3.12"
    )
    .entrypoint([])
    .uv_pip_install("huggingface-hub", "hf-xet>=1.0.0")
    .env(_download_image_env())
    .add_local_python_source(
        "llm_launchpad.backends.modal_env",
        "llm_launchpad.core.hf_download",
        "llm_launchpad.core.naming",
        "llm_launchpad.core.runtime_resolver",
        "llm_launchpad.gguf_files",
        "llm_launchpad.protocol",
    )
)


@app.function(
    image=vllm_image,
    timeout=PREDOWNLOAD_TIMEOUT_MINUTES * MINUTES,
    cpu=DOWNLOAD_CPU,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
def predownload_model(
    repo_id: str,
    revision: str | None = None,
) -> dict[str, Any]:
    """Download model weights into the shared HF cache volume.

    Runs each attempt in a subprocess so the Xet transport flags, which the
    library reads at import time, apply reliably. Retryable transport errors
    fall back once to plain HTTP; auth/missing-repo/disk errors fail fast.
    """
    import subprocess
    import sys

    payload = {
        "repo_id": repo_id,
        "revision": revision,
        "cache_dir": str(HF_HUB_DIR),
        "allow_patterns": None,
        "max_workers": SNAPSHOT_MAX_WORKERS,
    }
    worker_code = download_worker_code("snapshot_download", "LLM_LAUNCHPAD_SNAPSHOT_CFG")

    env = {**os.environ, "LLM_LAUNCHPAD_SNAPSHOT_CFG": json.dumps(payload)}
    if _read_bool_env("HF_HUB_DISABLE_XET", HF_HUB_DISABLE_XET):
        env["HF_HUB_DISABLE_XET"] = "1"
        env.pop("HF_XET_HIGH_PERFORMANCE", None)
    else:
        env.pop("HF_HUB_DISABLE_XET", None)
        perf = _read_bool_env("HF_XET_HIGH_PERFORMANCE", HF_XET_HIGH_PERFORMANCE)
        current = (env.get("HF_XET_HIGH_PERFORMANCE") or "").strip().lower()
        if perf and current not in {"1", "true", "yes", "on"}:
            env["HF_XET_HIGH_PERFORMANCE"] = "1"
        elif not perf:
            env.pop("HF_XET_HIGH_PERFORMANCE", None)

    def _run(env: dict[str, str]) -> tuple[int, str, str]:
        print(f"⬇️ downloading {repo_id} with transport={describe_transport(env)}")
        completed = subprocess.run([sys.executable, "-c", worker_code], env=env, capture_output=True, text=True)
        return completed.returncode, (completed.stdout or "").strip(), completed.stderr or ""

    path = download_path_with_fallback(_run, env, label="snapshot_download", marker="⬇️")
    hf_cache_vol.commit()
    return {"repo_id": repo_id, "revision": revision, "path": path}


try:
    _SCALEDOWN_WINDOW = int(os.environ.get("SCALEDOWN_WINDOW", str(30 * MINUTES)))
except Exception:
    _SCALEDOWN_WINDOW = 30 * MINUTES


@app.function(
    image=vllm_image,
    gpu=DEPLOY_GPU_CONFIG,
    scaledown_window=_SCALEDOWN_WINDOW,
    timeout=10 * MINUTES,
    secrets=[modal.Secret.from_dict(RUNTIME_ENV)],
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES)
def serve() -> None:
    import subprocess

    model_name = os.environ.get("MODEL_NAME", DEPLOY_MODEL_NAME).strip() or DEPLOY_MODEL_NAME
    model_revision = os.environ.get("MODEL_REVISION", "").strip() or None
    served_model_name = os.environ.get("SERVED_MODEL_NAME", DEPLOY_SERVED_MODEL_NAME).strip() or DEPLOY_SERVED_MODEL_NAME
    fast_boot = _read_bool_env("FAST_BOOT", DEPLOY_FAST_BOOT)
    n_gpu = _read_int_env("N_GPU", DEPLOY_N_GPU)
    max_model_len = _read_int_env("MAX_MODEL_LEN", DEPLOY_MAX_MODEL_LEN)
    max_num_seqs = _read_int_env("MAX_NUM_SEQS", DEPLOY_MAX_NUM_SEQS)
    trust_remote_code = _read_bool_env("TRUST_REMOTE_CODE", DEPLOY_TRUST_REMOTE_CODE)
    reasoning_parser = os.environ.get("REASONING_PARSER", "").strip() or DEPLOY_REASONING_PARSER
    default_chat_template_kwargs = (
        os.environ.get("DEFAULT_CHAT_TEMPLATE_KWARGS", "").strip() or DEPLOY_DEFAULT_CHAT_TEMPLATE_KWARGS
    )
    tool_call_parser = os.environ.get("TOOL_CALL_PARSER", "").strip() or DEPLOY_TOOL_CALL_PARSER
    runtime_enable_auto_tool_choice = _read_optional_bool_env("ENABLE_AUTO_TOOL_CHOICE")
    if runtime_enable_auto_tool_choice is None:
        runtime_enable_auto_tool_choice = DEPLOY_ENABLE_AUTO_TOOL_CHOICE

    cmd = [
        "vllm",
        "serve",
        model_name,
        "--uvicorn-log-level=info",
        "--served-model-name",
        served_model_name,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--tensor-parallel-size",
        str(n_gpu),
    ]

    if max_num_seqs > 0:
        # Stated rather than inherited: the images the providers pin disagree
        # on the default, and on a hybrid model too high a value refuses to
        # start rather than merely decoding wider.
        cmd += ["--max-num-seqs", str(max_num_seqs)]
    if max_model_len > 0:
        # Left unset, vLLM serves the model's own maximum position count and
        # refuses to start when that KV cache does not fit the attached GPUs.
        cmd += ["--max-model-len", str(max_model_len)]
    cmd += ["--limit-mm-per-prompt", str(os.environ.get("LIMIT_MM_PER_PROMPT", RUNTIME_ENV["LIMIT_MM_PER_PROMPT"] or ""))]
    processor_kwargs = os.environ.get("MM_PROCESSOR_KWARGS", RUNTIME_ENV["MM_PROCESSOR_KWARGS"])
    if processor_kwargs:
        cmd += ["--mm-processor-kwargs", processor_kwargs]
    if model_revision:
        cmd += ["--revision", model_revision]
    if reasoning_parser:
        cmd += ["--reasoning-parser", reasoning_parser]
    if default_chat_template_kwargs:
        cmd += ["--default-chat-template-kwargs", default_chat_template_kwargs]
    if trust_remote_code:
        cmd += ["--trust-remote-code"]
    tool_flags, resolved_tool_parser, auto_tool_enabled = tool_call_flags(
        tool_call_parser=tool_call_parser,
        enable_auto_tool_choice=runtime_enable_auto_tool_choice,
    )
    if tool_flags:
        cmd += tool_flags
        print(
            "vLLM tool calling config:",
            json.dumps(
                {
                    "enabled": auto_tool_enabled,
                    "tool_call_parser": resolved_tool_parser,
                },
                separators=(",", ":"),
            ),
        )
    elif auto_tool_enabled:
        print(
            "Warning: ENABLE_AUTO_TOOL_CHOICE requested but no tool-call parser is configured. "
            "Set TOOL_CALL_PARSER explicitly for your model."
        )
    cmd += ["--enforce-eager" if fast_boot else "--no-enforce-eager"]

    print("Starting vLLM command:")
    subprocess.Popen(cmd)


@app.local_entrypoint()
def main(preload: bool = False) -> None:
    """Pre-download / smoke-verify model weights in the shared Modal HF cache."""
    result = predownload_model.remote(DEPLOY_MODEL_NAME, DEPLOY_MODEL_REVISION)
    action = "Preloaded" if preload else "Smoke-verified"
    print(f"{action} {result.get('repo_id', DEPLOY_MODEL_NAME)} at {result.get('path', '')}")
