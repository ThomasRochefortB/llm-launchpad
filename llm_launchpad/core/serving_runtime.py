"""Shared runtime command construction and model staging."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
from pathlib import PurePosixPath
import shlex

from ..protocol.enums import SpeculativeDecodingMethod
from ..protocol.models import (
    LLAMACPP_FIT_START_MARKER,
    DeploymentConfig,
    EngramTable,
    GgufArtifact,
    ProjectorArtifact,
    SpeculativeDraftArtifact,
)
from .coerce import positive_int
from .hf_download import hf_download_env


# vLLM's own default has moved between the versions the providers pin -- 256
# in the image Modal and Prime run, 1024 in Vast's newer one -- so the same
# deployment decoded at four times the concurrency depending on where it
# landed. On a hybrid model that is not a tuning difference: each decode
# sequence holds a recurrent-state block, and a default above the blocks the
# GPU can hold refuses to start, which is how Qwen3.8 27B served on two
# providers and could not start on the third. Launchpad therefore serves
# the tier's slot count instead (``ServingObjective.parallel_slots``),
# falling back to the Balanced tier's four when no objective is set.
# ``max_num_seqs`` is a cap, not a KV reservation: the available KV blocks
# still bind how many long contexts actually run at once.
DEFAULT_VLLM_MAX_NUM_SEQS = 4


def vllm_max_num_seqs(config: DeploymentConfig) -> int:
    """Return the concurrency this deployment serves, defaulted portably."""
    if explicit := positive_int(config.max_concurrent_sequences):
        return explicit
    if config.runtime_tuning is not None:
        return positive_int(config.runtime_tuning.parallel_slots) or DEFAULT_VLLM_MAX_NUM_SEQS
    if config.serving_requirements is not None:
        return config.serving_requirements.objective.parallel_slots
    return DEFAULT_VLLM_MAX_NUM_SEQS


def vllm_serve_args(config: DeploymentConfig, *, host: str, port: int) -> tuple[str, ...]:
    """Build the `vllm serve` command line for one deployment.

    The API key is deliberately absent: vLLM reads ``VLLM_API_KEY`` from the
    environment, and a key in argv is readable by anything that can list
    processes on the host. Callers that need it on the command line append it
    themselves.
    """

    from .vision import vllm_vision_limits

    model_name = str(config.model_name or "").strip()
    served_name = str(config.served_model_name or model_name.rsplit("/", 1)[-1])
    args = [
        "vllm", "serve", model_name,
        "--host", host,
        "--port", str(port),
        "--uvicorn-log-level", "info",
        "--served-model-name", served_name,
        "--tensor-parallel-size", str(config.n_gpu or config.gpu_count or 1),
        "--limit-mm-per-prompt", vllm_vision_limits(config),
    ]
    # Without this, vLLM serves at the model's own maximum position count and
    # refuses to start when the KV cache for it does not fit -- a 262k-context
    # model then cannot be served on any GPU the weights alone fit on.
    context_tokens = positive_int(config.max_context_tokens)
    if context_tokens:
        args.extend(["--max-model-len", str(context_tokens)])
    args.extend(["--max-num-seqs", str(vllm_max_num_seqs(config))])
    # Coding agents resend long shared histories; prefix caching reuses
    # their KV instead of re-prefilling. It is on by default for generative
    # models, but say so explicitly so every pinned vLLM version behaves
    # the same.
    args.append("--enable-prefix-caching")
    if config.mm_processor_kwargs:
        args.extend(["--mm-processor-kwargs", config.mm_processor_kwargs])
    if config.model_revision:
        args.extend(["--revision", config.model_revision])
    if config.trust_remote_code:
        args.append("--trust-remote-code")
    if config.fast_boot:
        args.append("--enforce-eager")
    if config.reasoning_parser:
        args.extend(["--reasoning-parser", config.reasoning_parser])
    if config.tool_call_parser:
        args.extend(["--enable-auto-tool-choice", "--tool-call-parser", config.tool_call_parser])
    if config.default_chat_template_kwargs:
        args.extend(["--default-chat-template-kwargs", config.default_chat_template_kwargs])
    return tuple(args)


def gguf_stage_command(
    *,
    repo_id: str,
    revision: str | None,
    quant: str,
    dest_dir: str,
    cache_dir: str | None = None,
    exclude_files: Sequence[str] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Build the shell prelude that stages exact GGUF weights with hf-xet.

    Returns the setup fragment and the repeated ``--hf-file`` flags llama.cpp
    should open. The pinned ``huggingface_hub`` inside the runtime images
    already depends on ``hf-xet``; when the interpreter lacks it, the script
    installs the accelerator before downloading.

    llama.cpp's ``--hf-repo`` reimplements the download over plain HTTP with
    one task per file, so staging through ``huggingface_hub`` first is the
    accelerated replacement. It resolves every shard of the matched quant
    (mirroring Modal's own allow-pattern selection), then passes each cached
    file back to llama.cpp via ``--hf-file``. The file still has to exist in
    the repo listing for llama.cpp to accept it; staging guarantees that
    because both sides list the same Hub repo.
    """
    repo = repo_id.strip()
    quant_text = quant.strip()
    if not repo or "/" not in repo:
        raise ValueError("Staged GGUF downloads require a 'owner/repo' id.")
    if not quant_text:
        raise ValueError("Staged GGUF downloads require a quant name.")
    dest = dest_dir.rstrip("/") or dest_dir
    cache = (cache_dir or f"{dest}/hf-hub").rstrip("/") or dest
    quoted_dest = shlex.quote(dest)
    quoted_cache = shlex.quote(cache)
    setup = (
        f"mkdir -p {quoted_dest} {quoted_cache} || exit $?; "
        f"export LLM_LAUNCHPAD_GGUF_REPO={shlex.quote(repo)}; "
        f"export LLM_LAUNCHPAD_GGUF_QUANT={shlex.quote(quant_text)}; "
        f"export LLM_LAUNCHPAD_GGUF_DEST={quoted_dest}; "
        f"export LLM_LAUNCHPAD_GGUF_CACHE={quoted_cache}; "
        + (
            f"export LLM_LAUNCHPAD_GGUF_REVISION={shlex.quote(str(revision).strip())}; "
            if (revision or "").strip()
            else "export LLM_LAUNCHPAD_GGUF_REVISION=; "
        )
        + (
            "export LLM_LAUNCHPAD_GGUF_EXCLUDE="
            + shlex.quote("\n".join(str(item).strip() for item in (exclude_files or ()) if str(item).strip()))
            + "; "
            if exclude_files
            else "export LLM_LAUNCHPAD_GGUF_EXCLUDE=; "
        )
        + "export HF_HUB_CACHE=\"$LLM_LAUNCHPAD_GGUF_CACHE\"; "
        # Separated like every other export here. Joined on a bare space these
        # read as one `export` command taking the next `export`, then `python3`
        # and its `-`, as variable names -- so the rental died on
        # "export: -: bad variable name" before staging a byte, and the deploy
        # sat waiting for a server that had already exited.
        + "".join(
            f"export {name}={shlex.quote(value)}; "
            for name, value in sorted(hf_download_env().items())
            if name.startswith(("HF_HUB_", "HF_XET_"))
        )
        # Shares one downloader across two shells (Prime runs sh, Vast runs it
        # too) without heredoc quoting fights: the program is a single quoted
        # argument, so neither shell interprets its text.
        #
        # ``-c``, emphatically not ``-`` -- and the program comes first.
        # ``python3 -`` reads the program from *standard input*, which under
        # ``nohup … < /dev/null`` is empty: the interpreter ran nothing, exited
        # 0, and left the real program sitting in argv. Staging silently wrote
        # no ``weights.args``, and llama.cpp was then handed an empty
        # ``--hf-file`` and reported ``failed to load model ''`` -- a sentence
        # about the model, for a downloader that never ran.
        + "python3 -c "
        + shlex.quote(_GGUF_STAGE_PROGRAM)
        + " \"$LLM_LAUNCHPAD_GGUF_REPO\" \"$LLM_LAUNCHPAD_GGUF_QUANT\" "
        "\"$LLM_LAUNCHPAD_GGUF_DEST\" \"$LLM_LAUNCHPAD_GGUF_CACHE\" "
        "\"$LLM_LAUNCHPAD_GGUF_REVISION\""
        # Best effort, not a precondition. Staging is an *accelerated*
        # replacement for a download llama.cpp can do itself, and the pinned
        # llama.cpp server image carries no huggingface_hub, no hf-xet and no
        # pip at all -- so insisting on it turned the fast path into a hard
        # requirement the runtime cannot meet, and every Vast rental died
        # before serving. A staging run that cannot happen leaves no
        # weights.args, and the exec below falls back accordingly.
        + " || true; "
    )
    return setup, ("--hf-file", f"{dest}/weights.args")


def pinned_gguf_directory(repo_id: str, artifact: GgufArtifact) -> PurePosixPath:
    """A cache directory shared by launches of the same immutable artifact."""
    identity = hashlib.sha256(f"{repo_id}@{artifact.revision}/{artifact.entrypoint}".encode()).hexdigest()
    return PurePosixPath("pinned") / identity


# GNU stat and BSD/macOS stat disagree on the flag for a numeric format, so
# generated scripts probe once per call. Runtime containers are GNU, while the
# full-script tests also execute them under macOS's BSD userland.
_LLP_FILE_SIZE_FUNC = r"""
llp_file_size() {
    if stat -c %s / >/dev/null 2>&1; then
        stat -c %s "$1" 2>/dev/null
    else
        stat -f %z "$1" 2>/dev/null
    fi
}
"""

# Shared POSIX sh GGUF staging helper. Uses curl + dd (available in minimal
# CUDA runtime images without python3 or hf-xet). Large shards (>= 64 MiB)
# pre-resolve the signed CDN URL once and run 24 dynamic work-stealing workers
# over 32-128 MiB chunks written directly to disjoint offsets of "$tmp" via
# dd conv=notrunc: 1x disk usage, zero straggler tail, fast per-chunk retries,
# real-time block progress, and transparent fallback to single-stream curl.
_LLP_STAGE_GGUF_FUNC = _LLP_FILE_SIZE_FUNC + r"""
llp_stage_gguf() (
    path=$1 size=$2 url=$3
    if [ "$(llp_file_size "$path")" = "$size" ] && [ "$(head -c 4 "$path")" = GGUF ]; then exit 0; fi
    mkdir -p "$(dirname "$path")" || exit $?
    # BSD mktemp has no --suffix; create a unique sibling and rename it so the
    # download still carries the .incomplete suffix the progress probe reads.
    tmp_base=$(mktemp "$path.XXXXXX") || exit $?
    tmp="$tmp_base.incomplete"
    mv -f "$tmp_base" "$tmp" || { rm -f "$tmp_base"; exit 1; }
    wdir=""
    pids=""
    trap 'if [ -n "$pids" ]; then kill $pids 2>/dev/null || true; fi; rm -rf "$tmp" "$wdir"' EXIT
    set -- --fail --location --connect-timeout 20 --silent --show-error
    if [ -n "${HF_TOKEN:-}" ]; then set -- "$@" --header "Authorization: Bearer $HF_TOKEN"; fi
    min_parallel=${LLM_LAUNCHPAD_PARALLEL_MIN_BYTES:-67108864}
    workers=${LLM_LAUNCHPAD_PARALLEL_WORKERS:-24}
    staged=0
    if [ "$size" -ge "$min_parallel" ] && [ "$workers" -ge 2 ]; then
        if [ "$size" -ge 1073741824 ]; then
            bs=1048576
            chunk_blks=128
        elif [ "$size" -ge 67108864 ]; then
            bs=1048576
            chunk_blks=32
        else
            bs=4096
            chunk_blks=4
        fi
        chunk_bytes=$(( bs * chunk_blks ))
        total_chunks=$(( (size + chunk_bytes - 1) / chunk_bytes ))
        if [ "$total_chunks" -ge 2 ]; then
            probe=$(curl "$@" --range 0-0 -o /dev/null -w '%{http_code} %{url_effective}' "$url" 2>/dev/null || true)
            probe_code=${probe%% *}
            cdn_url=${probe#* }
            if [ "$probe_code" = 206 ]; then
                if [ -z "$cdn_url" ] || [ "$cdn_url" = "$probe_code" ]; then cdn_url=$url; fi
                orig_host=$(printf '%s' "$url" | awk -F/ '{print $3}')
                cdn_host=$(printf '%s' "$cdn_url" | awk -F/ '{print $3}')
                same_origin=0
                if [ "$orig_host" = "$cdn_host" ]; then same_origin=1; fi
                n=$workers
                if [ "$n" -gt "$total_chunks" ]; then n=$total_chunks; fi
                wdir=$(mktemp -d "${TMPDIR:-/tmp}/llp-stage.XXXXXX") || wdir=""
                if [ -n "$wdir" ]; then
                    printf 'Staging %s (%s bytes, %s parallel streams, %s chunks)\n' "$(basename "$path")" "$size" "$n" "$total_chunks"
                    w=0
                    while [ "$w" -lt "$n" ]; do
                        (
                            trap - EXIT
                            idx=0
                            while [ "$idx" -lt "$total_chunks" ]; do
                                if [ -f "$wdir/abort" ]; then exit 1; fi
                                if mkdir "$wdir/c.$idx" 2>/dev/null; then
                                    seek_blk=$(( idx * chunk_blks ))
                                    start=$(( seek_blk * bs ))
                                    end=$(( start + chunk_bytes - 1 ))
                                    if [ "$end" -ge "$size" ]; then end=$(( size - 1 )); fi
                                    expected=$(( end - start + 1 ))
                                    ok=0
                                    for attempt in 1 2 3 4; do
                                        if [ -f "$wdir/abort" ]; then exit 1; fi
                                        rm -f "$wdir/w$w.rc" "$wdir/w$w.dd"
                                        if [ "$attempt" -le 2 ] && [ "$same_origin" = 0 ]; then
                                            {
                                                curl --fail --location --connect-timeout 20 --silent --show-error \
                                                    --speed-time 30 --speed-limit 1024 \
                                                    --range "${start}-${end}" "$cdn_url"
                                                printf '%s' "$?" >"$wdir/w$w.rc"
                                            } | LC_ALL=C dd of="$tmp" bs="$bs" seek="$seek_blk" iflag=fullblock conv=notrunc 2>"$wdir/w$w.dd"
                                        else
                                            {
                                                curl "$@" --speed-time 30 --speed-limit 1024 \
                                                    --range "${start}-${end}" "$url"
                                                printf '%s' "$?" >"$wdir/w$w.rc"
                                            } | LC_ALL=C dd of="$tmp" bs="$bs" seek="$seek_blk" iflag=fullblock conv=notrunc 2>"$wdir/w$w.dd"
                                        fi
                                        dd_rc=$?
                                        curl_rc=$(cat "$wdir/w$w.rc" 2>/dev/null)
                                        copied=$(awk '/ bytes/{print $1; exit}' "$wdir/w$w.dd" 2>/dev/null)
                                        if [ "$dd_rc" = 0 ] && [ "$curl_rc" = 0 ] && [ "$copied" = "$expected" ]; then
                                            ok=1
                                            break
                                        fi
                                        sleep "$attempt"
                                    done
                                    if [ "$ok" != 1 ]; then
                                        : >"$wdir/abort"
                                        exit 1
                                    fi
                                fi
                                idx=$(( idx + 1 ))
                            done
                        ) &
                        pids="$pids $!"
                        w=$(( w + 1 ))
                    done
                    fail=0
                    for pid in $pids; do
                        wait "$pid" || fail=1
                    done
                    pids=""
                    if [ "$fail" = 0 ] && [ ! -f "$wdir/abort" ] && [ "$(llp_file_size "$tmp")" = "$size" ] && [ "$(head -c 4 "$tmp")" = GGUF ]; then
                        staged=1
                    else
                        printf 'Parallel staging incomplete for %s; falling back to single-stream curl.\n' "$(basename "$path")" >&2
                        : >"$tmp"
                    fi
                fi
            fi
        fi
    fi
    if [ "$staged" = 0 ]; then
        curl "$@" --retry 3 "$url" -o "$tmp" || exit $?
    fi
    if [ "$(llp_file_size "$tmp")" != "$size" ] || [ "$(head -c 4 "$tmp")" != GGUF ]; then
        printf 'Downloaded GGUF did not match the planned artifact: %s\n' "$path" >&2
        exit 1
    fi
    mv -f "$tmp" "$path"
)
"""


def stage_pinned_gguf(
    repo_id: str, artifact: GgufArtifact, *, root: str, excluded_shard: str | None = None,
) -> tuple[str, str]:
    """Stage a complete immutable artifact for llama.cpp's local model loader."""
    from huggingface_hub import hf_hub_url

    directory = PurePosixPath(root) / pinned_gguf_directory(repo_id, artifact)
    setup = _LLP_STAGE_GGUF_FUNC
    for filename, size in artifact.files:
        if filename == excluded_shard:
            continue
        url = hf_hub_url(repo_id, filename, revision=artifact.revision)
        setup += shlex.join(["llp_stage_gguf", str(directory / filename), str(size), url]) + " || exit $?;\n"
    return setup, str(directory / artifact.entrypoint)


def stage_llamacpp_model(
    config: DeploymentConfig, *, repo: str, quant: str, pinned_root: str, staging_dir: str,
) -> tuple[str, list[str], str | None]:
    """Stage pinned or quant-selected weights and return the server's model arguments."""
    excluded_shard = config.engram_table.replaced_shard if config.engram_table else None
    if config.gguf_artifact is not None:
        setup, model_path = stage_pinned_gguf(
            repo, config.gguf_artifact, root=pinned_root, excluded_shard=excluded_shard,
        )
        return setup, ["--model", model_path], None
    setup, (_, weights_args_path) = gguf_stage_command(
        repo_id=repo,
        revision=None,
        quant=quant,
        dest_dir=staging_dir,
        cache_dir=f"{staging_dir}/hf-hub",
        exclude_files=[excluded_shard] if excluded_shard else None,
    )
    return setup, ["--hf-repo", f"{repo}:{quant}", "--hf-file", GGUF_FILE_PLACEHOLDER], weights_args_path


def llamacpp_fit_relevant_args(arguments: Sequence[str]) -> list[str]:
    """Keep memory-affecting server flags that llama-fit-params understands."""
    supported = {
        "-c", "--ctx-size", "-b", "--batch-size", "-ub", "--ubatch-size",
        "-ctk", "--cache-type-k", "-ctv", "--cache-type-v",
        "-ngl", "--n-gpu-layers", "--gpu-layers", "-fa", "--flash-attn",
        "-fitt", "--fit-target",
    }
    result: list[str] = []
    index = 0
    while index < len(arguments):
        token = arguments[index]
        flag, equals, _value = token.partition("=")
        index += 1
        if flag in supported:
            result.append(token)
            if not equals and index < len(arguments):
                result.append(arguments[index])
                index += 1
    return result


def llamacpp_fit_marker(config: DeploymentConfig) -> str:
    """Bind the native server's projection to the selected placement."""
    assessment = config.placement_assessment
    if config.gguf_artifact is None or assessment is None or not assessment.calibration_key:
        return ""
    return shlex.join(["echo", f"{LLAMACPP_FIT_START_MARKER} {assessment.fingerprint}"]) + "\n"


_GGUF_STAGE_PROGRAM = r"""
import sys
from pathlib import Path

repo_id, quant, dest_dir, cache_dir, revision = sys.argv[1:6]
revision = revision or None
dest = Path(dest_dir)
dest.mkdir(parents=True, exist_ok=True)

try:
    import hf_xet  # noqa: F401
except ImportError:
    # An accelerator, not a requirement: snapshot_download works without it,
    # only slower. The runtime images are llama.cpp servers, not Python
    # environments -- pip is missing or externally managed on them -- so
    # insisting on the install turned a speed optimisation into a hard
    # dependency that aborted the whole rental.
    import subprocess
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "hf-xet"], check=True
        )
    except Exception as exc:
        print(f"hf-xet unavailable ({exc}); staging without the Xet accelerator")

try:
    from huggingface_hub import HfApi, snapshot_download
except ImportError:
    raise SystemExit(
        "huggingface_hub is not installed in this runtime image, so weights "
        "cannot be staged. Deploy with llama.cpp's own --hf-repo download."
    )

info = HfApi().model_info(repo_id, revision=revision, files_metadata=True, timeout=30)
folded = quant.casefold()
import os
excluded = {line.strip().casefold() for line in os.environ.get("LLM_LAUNCHPAD_GGUF_EXCLUDE", "").splitlines() if line.strip()}
names = [
    s.rfilename for s in (info.siblings or [])
    if s.rfilename.lower().endswith(".gguf")
    and folded in s.rfilename.casefold()
    and s.rfilename.casefold() not in excluded
    and s.rfilename.rsplit("/", 1)[-1].casefold() not in excluded
    and all(m not in s.rfilename.casefold() for m in ("mmproj", "imatrix", "draft", "eagle"))
]
if not names:
    raise SystemExit(f"No GGUF files match quant {quant!r} in {repo_id!r}.")
patterns = sorted({f"*{n.rsplit('/', 1)[-1]}*" for n in names})
snapshot = Path(snapshot_download(
    repo_id=repo_id, revision=revision or info.sha,
    cache_dir=cache_dir, allow_patterns=patterns,
    max_workers=32,
))
files = sorted(p for n in names for p in [snapshot / n] if p.is_file())
missing = sorted(set(names) - {str(p.relative_to(snapshot)) for p in files})
if missing:
    raise SystemExit(f"Downloaded snapshot is missing {len(missing)} file(s): {missing[0]} ...")
# llama-server accepts one --hf-file plus sibling shards resolved from the
# same repo listing, so emit the first shard's repo-relative path and keep the
# full manifest alongside for operators. Every shard is already on disk.
first = sorted(files)[0].relative_to(snapshot).as_posix()
(dest / "weights.args").write_text(first + "\n", encoding="utf-8")
(dest / "weights.list").write_text("\n".join(str(p) for p in files) + "\n", encoding="utf-8")
print(f"staged {len(files)} GGUF file(s) from {repo_id}")
""".strip()


# Where the staged shard's name is read into before the server is started.
GGUF_FILE_VARIABLE = "LLM_LAUNCHPAD_GGUF_FILE"
# Only characters shlex.quote leaves alone, so the placeholder survives the join
# as itself and can be spliced back out by name.
GGUF_FILE_PLACEHOLDER = "@@llm-launchpad-staged-gguf@@"


def gguf_exec_command(
    arguments: Sequence[str],
    *,
    weights_args_path: str | None,
    file_flag: str = "--hf-file",
) -> str:
    """Build the llama-server exec line, pinned to the staged shard if there is one.

    ``shlex.join`` quotes every argument -- that is what it is for -- so writing
    ``$(cat …)`` into the argument list does not run a command substitution: it
    starts the server with that text as its file name. Both providers did
    exactly that, and llama.cpp reported ``failed to load model ''`` after
    resolving the nonsense against the repo listing, which reads as a bad model
    rather than as a bad command line.

    The name is read into a shell variable and referenced as one quoted word, so
    a shard path containing a space stays a single argument. When staging did
    not run -- the pinned llama.cpp image has no huggingface_hub to run it with
    -- the flag is dropped entirely and ``--hf-repo <repo>:<quant>`` resolves the
    quant itself. That is llama.cpp's own downloader: slower than the staged
    path, and the path this provider was certified on before staging existed.
    """

    if weights_args_path is None:
        return "exec " + shlex.join(arguments)
    quoted_path = shlex.quote(weights_args_path)
    arg_list = list(arguments)
    joined = shlex.join(arg_list)
    pinned = joined.replace(shlex.quote(GGUF_FILE_PLACEHOLDER), f'"${GGUF_FILE_VARIABLE}"')
    # Dropping the value alone would leave a dangling flag for llama.cpp to
    # read the next argument as, so the pair goes together regardless of position.
    unpinned_args: list[str] = []
    idx = 0
    while idx < len(arg_list):
        if (
            arg_list[idx] == file_flag
            and idx + 1 < len(arg_list)
            and arg_list[idx + 1] == GGUF_FILE_PLACEHOLDER
        ):
            idx += 2
            continue
        unpinned_args.append(arg_list[idx])
        idx += 1
    unpinned = shlex.join(unpinned_args)
    # Newline-separated so each exec stays the first word of its own line: both
    # providers hand this to a shell as one script, and a reader (or a test)
    # looking for the server invocation should find it where it is.
    return (
        f"{GGUF_FILE_VARIABLE}=$(cat {quoted_path} 2>/dev/null || true)\n"
        f'if [ -n "${GGUF_FILE_VARIABLE}" ]; then\n'
        f"exec {pinned}\n"
        "else\n"
        "echo 'No staged GGUF file name; letting llama.cpp resolve the quant.' >&2\n"
        f"exec {unpinned}\n"
        "fi"
    )


def gguf_stage_args(
    *,
    repo_id: str,
    revision: str | None,
    quant: str,
    dest_dir: str,
    cache_dir: str | None = None,
    extra_args: tuple[str, ...] = (),
) -> tuple[list[str], str]:
    """Stage weights, then serve them via ``--hf-repo`` + ``--hf-file``.

    Returns the server argv prefix (ending before caller flags) and the setup
    prelude that must run first. The repo flag keeps llama.cpp's listing,
    cache layout, and sibling-shard resolution intact; the file flag pins the
    exact quant instead of its quant-guessing fallback. Split shards stay
    complete because staging resolves every shard of the matched quant first.
    """
    setup, flag = gguf_stage_command(
        repo_id=repo_id, revision=revision, quant=quant,
        dest_dir=dest_dir, cache_dir=cache_dir,
    )
    args = ["/app/llama-server", "--hf-repo", repo_id.strip(), flag[0], flag[1], *extra_args]
    return args, setup


def projector_setup(config: DeploymentConfig, *, root: str) -> tuple[str, str]:
    """Return the setup prelude and local path for the exact vision projector."""
    artifact = config.vision.projector if config.vision else None
    if artifact is None:
        raise ValueError("Vision enabled without a resolved projector.")
    return _gguf_sidecar_setup(artifact, directory=f"{root}/projectors", extension=".gguf")


def engram_setup(config: DeploymentConfig, *, root: str) -> tuple[str, str]:
    """Stage a revision-pinned external Engram (--ple) GGUF atomically under ``root``."""
    artifact = config.engram_table
    if artifact is None:
        raise ValueError("External Engram table requested without a resolved artifact.")
    return _gguf_sidecar_setup(artifact, directory=f"{root}/engrams", extension=".gguf_file")


def speculative_draft_binding(
    config: DeploymentConfig,
) -> tuple[str, SpeculativeDraftArtifact, int | None] | None:
    """Return (spec_type, artifact, draft_n_max) when a sidecar draft is configured."""
    if config.dspark_draft is not None:
        return ("draft-dspark", config.dspark_draft, None)
    spec = config.speculative_decoding
    if spec is None or spec.draft_artifact is None:
        return None
    draft_n_max = (
        spec.num_speculative_tokens
        if spec.method == SpeculativeDecodingMethod.MTP and spec.num_speculative_tokens > 0
        else None
    )
    return (spec.method.llamacpp_spec_type, spec.draft_artifact, draft_n_max)


def speculative_draft_setup(artifact: SpeculativeDraftArtifact, *, root: str) -> tuple[str, str]:
    """Stage a revision-pinned speculative draft GGUF atomically under ``root``."""
    return _gguf_sidecar_setup(artifact, directory=f"{root}/drafts", extension=".gguf")


def speculative_draft_server_args(
    spec_type: str,
    draft_path: str,
    *,
    draft_n_max: int | None = None,
) -> list[str]:
    """Build llama-server flags for a staged standalone speculative draft GGUF."""
    args = ["--spec-type", spec_type, "--spec-draft-model", draft_path, "--spec-draft-ngl", "all"]
    if draft_n_max is not None and draft_n_max > 0:
        args.extend(["--spec-draft-n-max", str(draft_n_max)])
    return args


def _gguf_sidecar_setup(
    artifact: ProjectorArtifact | EngramTable | SpeculativeDraftArtifact,
    *,
    directory: str,
    extension: str,
) -> tuple[str, str]:
    from huggingface_hub import hf_hub_url

    identity = hashlib.sha256(f"{artifact.repo_id}@{artifact.revision}/{artifact.filename}".encode()).hexdigest()
    path = f"{directory}/{identity}{extension}"
    url = hf_hub_url(artifact.repo_id, artifact.filename, revision=artifact.revision)
    if artifact.size_bytes and artifact.size_bytes >= 67_108_864:
        # Reuse llp_stage_gguf so large external Engram (--ple) tables (100-190 GB)
        # and vision projectors (>= 64 MiB) download across 16 parallel streams on
        # both Vast and Prime.
        setup = (
            _LLP_STAGE_GGUF_FUNC
            + shlex.join(["llp_stage_gguf", path, str(artifact.size_bytes), url])
            + " || exit $?;\n"
        )
        return setup, path
    quoted = shlex.quote(path)
    size_check = (
        f'[ "$(llp_file_size {quoted})" = {artifact.size_bytes} ]'
        if artifact.size_bytes
        else f"[ -s {quoted} ]"
    )
    # Expand the token inside the container. Omit the header for public
    # downloads; Hugging Face rejects an empty Bearer.
    setup = (
        _LLP_FILE_SIZE_FUNC
        + f"mkdir -p {shlex.quote(directory)} || exit $?; "
        f"if ! {size_check}; then "
        f"curl --fail --location --retry 3 --connect-timeout 20 "
        '${HF_TOKEN:+--header "Authorization: Bearer $HF_TOKEN"} '
        f'{shlex.quote(url)} -o {quoted}.tmp '
        f"&& mv {quoted}.tmp {quoted} || exit $?; fi; "
        f"{size_check} || exit 1; "
        f'[ "$(head -c 4 {quoted})" = GGUF ] || exit 1; '
    )
    return setup, path
