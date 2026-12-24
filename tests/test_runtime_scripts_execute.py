"""Run the whole generated Prime and Vast startup scripts in a real shell.

Every defect 623ba8b shipped lived in a generated shell script, and every one
passed the suite: substring assertions cannot see statement boundaries,
argument order, quoting, or which stream an interpreter reads its program
from. ``test_gguf_staging`` executes the staging helpers one at a time; this
module executes each provider's *complete* script end to end -- prelude,
staging, fit guard and exec line -- with the binaries a rental would run
replaced by stubs that record the argv and environment they were handed.

Only absolute paths are remapped into a scratch directory. The shell text,
the staging interpreter and the quoting are the ones a real host runs.
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from typing import Any
import unittest
from unittest.mock import patch

from llm_launchpad.core.prime_backend import (
    PRIME_RUNTIME_ROOT,
    PrimeBackend,
    resolve_prime_launch_spec,
)
from llm_launchpad.core.vast_runtime import VAST_RUNTIME_DIR, vast_runtime_script
from llm_launchpad.protocol.enums import (
    BackendType,
    CertificationState,
    ComputeProvider,
    ServingObjective,
)
from llm_launchpad.protocol.models import (
    DeploymentConfig,
    GgufArtifact,
    LLAMACPP_FIT_START_MARKER,
    MemoryEstimate,
    PlacementAssessment,
    PrimeProviderOptions,
    RuntimeTuning,
    ServingRequirements,
    VastProviderOptions,
)

ENDPOINT_KEY = "endpoint-secret"
REPO = "acme/model-GGUF"
QUANT = "UD-Q2_K_XL"
# A space is the case a shell splits when the variable is referenced unquoted.
SHARD = f"{QUANT}/Model One-00001-of-00002.gguf"
SECOND_SHARD = SHARD.replace("00001", "00002")
PINNED = GgufArtifact("f" * 40, ((SHARD, 4), (SECOND_SHARD, 4)))


def _vast_llamacpp(**overrides: Any) -> DeploymentConfig:
    base = DeploymentConfig(
        backend=BackendType.LLAMACPP,
        provider=ComputeProvider.VAST,
        app_name="llp-vast-llamacpp-test",
        repo_id=REPO,
        quant=QUANT,
        gpu_type="RTX 4090",
        gpu_count=1,
        do_deploy=True,
        provider_options=VastProviderOptions("1001", 100, 0.42, "42"),
        gguf_architecture="llama",
        endpoint_api_key=ENDPOINT_KEY,
        served_model_name="acme-model",
    )
    return replace(base, **overrides)


def _vast_vllm(**overrides: Any) -> DeploymentConfig:
    return _vast_llamacpp(
        backend=BackendType.VLLM, model_name="acme/model", n_gpu=1, **overrides
    )


def _prime_llamacpp() -> DeploymentConfig:
    tuning = RuntimeTuning(
        parallel_slots=4, batch_size=2048, ubatch_size=64,
        cache_type_k="f16", cache_type_v="f16", flash_attention=False,
        gpu_layers="all", fit_target_mib=2048,
    )
    return DeploymentConfig(
        backend=BackendType.LLAMACPP,
        provider=ComputeProvider.PRIME,
        repo_id=REPO,
        quant=QUANT,
        served_model_name="acme-model",
        endpoint_api_key=ENDPOINT_KEY,
        gpu_type="H100",
        provider_options=PrimeProviderOptions(),
        runtime_tuning=tuning,
        serving_requirements=ServingRequirements(
            context_tokens=32768, objective=ServingObjective.GENERAL_PURPOSE,
            full_context_per_request=True, gpu_only=True,
        ),
        # Present so the fit guard is part of the script under test.
        placement_assessment=PlacementAssessment(
            fits=True, gpu_resident=True, tuning=tuning,
            certification=CertificationState.ESTIMATED,
            fingerprint="fingerprint-under-test",
            memory=MemoryEstimate(
                weights_gb=20.0, kv_cache_gb=8.0, compute_gb=2.0,
                attention_scratch_gb=1.0, speculative_gb=0.0,
                reserve_gb=0.0, total_gb=31.0,
                per_device_required_gb=(31.0,), confidence=0.82,
                source="gguf-metadata", total_layer_count=32,
            ),
        ),
    )


def _prime_vllm(**overrides: Any) -> DeploymentConfig:
    base = DeploymentConfig(
        backend=BackendType.VLLM,
        provider=ComputeProvider.PRIME,
        model_name="acme/model",
        served_model_name="acme-model",
        endpoint_api_key=ENDPOINT_KEY,
        provider_options=PrimeProviderOptions(),
    )
    return replace(base, **overrides)


class _Host:
    """A scratch directory standing in for the rented machine."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.bin = root / "bin"
        self.bin.mkdir()
        self.records = root / "records"
        self.records.mkdir()
        self.stubs = root / "pystubs"
        self.stubs.mkdir()
        self._python = shutil.which("python3")
        if self._python is None:  # pragma: no cover - the suite runs on python3
            raise unittest.SkipTest("no python3 on PATH")

    def recorder(self, name: str, *, exit_code: int = 0) -> Path:
        """Install ``name`` on PATH as a stub that appends its argv and env."""

        log = self.records / f"{name}.jsonl"
        stub = self.bin / name
        stub.write_text(
            "#!/bin/sh\n"
            f"{self._python} -c \"import json,os,sys;"
            f"open({str(log)!r}, 'a').write(json.dumps({{'argv': sys.argv[1:], "
            "'env': dict(os.environ)})+chr(10))\""
            f' "$@"\nexit {exit_code}\n',
            encoding="utf-8",
        )
        stub.chmod(0o755)
        return stub

    def calls(self, name: str) -> list[dict[str, Any]]:
        log = self.records / f"{name}.jsonl"
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]

    def hub_serving(self, shard: str) -> None:
        """Stand in for the Hub with a repo that lists ``shard``."""

        snapshot = self.root / "snapshot"
        (snapshot / Path(shard).parent).mkdir(parents=True)
        (snapshot / shard).write_text("x", encoding="utf-8")
        package = self.stubs / "huggingface_hub"
        package.mkdir()
        (package / "__init__.py").write_text(
            "class _Sibling:\n"
            "    def __init__(self, name):\n"
            "        self.rfilename = name\n"
            "class _Info:\n"
            f"    siblings = [_Sibling({shard!r})]\n"
            "    sha = 'deadbeef'\n"
            "class HfApi:\n"
            "    def model_info(self, *a, **k):\n"
            "        return _Info()\n"
            "def snapshot_download(**kwargs):\n"
            f"    return {str(snapshot)!r}\n",
            encoding="utf-8",
        )
        self._image_without_pip()

    def hub_missing(self) -> None:
        """Reproduce the pinned llama.cpp image: no huggingface_hub at all."""

        package = self.stubs / "huggingface_hub"
        package.mkdir()
        (package / "__init__.py").write_text(
            "raise ImportError('No module named huggingface_hub')", encoding="utf-8"
        )
        self._image_without_pip()

    def _image_without_pip(self) -> None:
        # Offline and deterministic: the staging program tries to pip-install
        # hf-xet, which must be survivable on an image with no usable pip.
        (self.stubs / "hf_xet.py").write_text(
            "raise ImportError('no xet in this image')", encoding="utf-8"
        )
        (self.stubs / "pip").mkdir()
        (self.stubs / "pip" / "__init__.py").write_text(
            "raise SystemExit('pip is not usable in this image')", encoding="utf-8"
        )

    def pinned_downloads(self, data: bytes) -> None:
        curl = self.bin / "curl"
        curl.write_text(
            f"#!{self._python}\n"
            "import json, sys\nfrom pathlib import Path\n"
            f"with open({str(self.records / 'curl.jsonl')!r}, 'a') as log:\n"
            "    log.write(json.dumps({'argv': sys.argv[1:]}) + '\\n')\n"
            f"Path(sys.argv[-1]).write_bytes({data!r})\n",
            encoding="utf-8",
        )
        curl.chmod(0o755)

    def pinned_range_downloads(
        self,
        data: bytes,
        *,
        support_ranges: bool = True,
        fail_first_range: str | None = None,
        redirect_url: str | None = None,
    ) -> None:
        payload = self.root / "range_payload.bin"
        payload.write_bytes(data)
        marker = self.root / "failed_once.marker"
        curl = self.bin / "curl"
        curl.write_text(
            f"#!{self._python}\n"
            "import json, sys\n"
            "from pathlib import Path\n"
            "argv = sys.argv[1:]\n"
            f"with open({str(self.records / 'curl.jsonl')!r}, 'a') as log:\n"
            "    log.write(json.dumps({'argv': argv}) + '\\n')\n"
            f"blob = Path({str(payload)!r}).read_bytes()\n"
            "byte_range = None\n"
            "out_path = None\n"
            "write_out = None\n"
            "idx = 0\n"
            "while idx < len(argv):\n"
            "    arg = argv[idx]\n"
            "    if arg == '--range':\n"
            "        byte_range = argv[idx + 1]; idx += 2; continue\n"
            "    if arg == '-o':\n"
            "        out_path = argv[idx + 1]; idx += 2; continue\n"
            "    if arg == '-w':\n"
            "        write_out = argv[idx + 1]; idx += 2; continue\n"
            "    idx += 1\n"
            "req_url = argv[-1] if argv else ''\n"
            f"support_ranges = {support_ranges!r}\n"
            f"fail_first_range = {fail_first_range!r}\n"
            f"redirect_url = {redirect_url!r}\n"
            f"marker = Path({str(marker)!r})\n"
            "if byte_range is not None and fail_first_range == byte_range and not marker.exists():\n"
            "    marker.write_text('1')\n"
            "    sys.stdout.buffer.write(blob[:123])\n"
            "    sys.exit(18)\n"
            "if byte_range is not None and support_ranges:\n"
            "    start_s, end_s = byte_range.split('-', 1)\n"
            "    chunk = blob[int(start_s):int(end_s) + 1]\n"
            "    status = '206'\n"
            "else:\n"
            "    chunk = blob\n"
            "    status = '200'\n"
            "if out_path == '/dev/null':\n"
            "    pass\n"
            "elif out_path:\n"
            "    Path(out_path).write_bytes(chunk)\n"
            "else:\n"
            "    sys.stdout.buffer.write(chunk)\n"
            "if write_out:\n"
            "    eff = redirect_url or req_url\n"
            "    sys.stdout.write(write_out.replace('%{http_code}', status).replace('%{url_effective}', eff))\n",
            encoding="utf-8",
        )
        curl.chmod(0o755)

    def run(
        self, shell: str, script: str, *, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        executable = shutil.which(shell)
        if executable is None:  # pragma: no cover - POSIX hosts always have sh
            raise unittest.SkipTest(f"no {shell} available")
        return subprocess.run(
            [executable, "-c", script],
            env={
                "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
                "PYTHONPATH": str(self.stubs),
                "HOME": str(self.root),
                **(env or {}),
            },
            # A detached rental runs under nohup with stdin closed; a program
            # that reads its code from stdin must fail here the way it did there.
            stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=120,
        )


def _flag(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def _env_file(text: str) -> dict[str, str]:
    """Parse a Docker ``--env-file``: KEY=VALUE per line, no quoting."""

    values: dict[str, str] = {}
    for line in text.splitlines():
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            values[key] = value
    return values


class VastScriptExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.host = _Host(Path(directory.name))
        patcher = patch("llm_launchpad.core.vast_runtime.get_token", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _localise(self, script: str) -> str:
        return script.replace(VAST_RUNTIME_DIR, str(self.host.root / "runtime")).replace(
            "/app/", f"{self.host.bin}/"
        )

    def test_llamacpp_script_stages_and_starts_the_server_on_the_staged_shard(self) -> None:
        self.host.hub_serving(SHARD)
        self.host.recorder("llama-server")

        completed = self.host.run("sh", self._localise(vast_runtime_script(_vast_llamacpp())))

        self.assertEqual(completed.returncode, 0, completed.stderr[-800:])
        self.assertIn("llm-launchpad runtime starting", completed.stdout)
        self.assertIn("staged 1 GGUF file(s)", completed.stdout)
        (call,) = self.host.calls("llama-server")
        argv = call["argv"]
        self.assertEqual(_flag(argv, "--hf-repo"), f"{REPO}:{QUANT}")
        self.assertEqual(_flag(argv, "--hf-file"), SHARD)
        self.assertEqual(_flag(argv, "--alias"), "acme-model")
        self.assertIn("--metrics", argv)
        self.assertIn("--no-mmproj", argv)
        # The key travels by environment; argv is readable by anything that
        # can list processes on the host.
        self.assertEqual(call["env"]["LLAMA_API_KEY"], ENDPOINT_KEY)
        self.assertNotIn(ENDPOINT_KEY, argv)

    def test_llamacpp_script_falls_back_to_llamacpp_download_without_huggingface_hub(
        self,
    ) -> None:
        self.host.hub_missing()
        self.host.recorder("llama-server")

        completed = self.host.run("sh", self._localise(vast_runtime_script(_vast_llamacpp())))

        self.assertEqual(completed.returncode, 0, completed.stderr[-800:])
        (call,) = self.host.calls("llama-server")
        argv = call["argv"]
        # No dangling --hf-file for llama.cpp to read the next flag as.
        self.assertNotIn("--hf-file", argv)
        self.assertEqual(_flag(argv, "--hf-repo"), f"{REPO}:{QUANT}")
        self.assertEqual(_flag(argv, "--host"), "127.0.0.1")

    def test_pinned_script_refuses_a_truncated_shard_before_serving(self) -> None:
        self.host.pinned_downloads(b"GG")
        self.host.recorder("llama-server")
        config = _vast_llamacpp(gguf_artifact=PINNED, revision=PINNED.revision)
        script = self._localise(vast_runtime_script(config))

        failed = self.host.run("sh", script)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("Downloaded GGUF did not match", failed.stderr)
        self.assertEqual(self.host.calls("llama-server"), [])
        self.assertEqual(list(self.host.root.rglob("*.incomplete")), [])

        self.host.pinned_downloads(b"GGUF")
        succeeded = self.host.run("sh", script)
        self.assertEqual(succeeded.returncode, 0, succeeded.stderr)
        (server,) = self.host.calls("llama-server")
        self.assertNotIn("--hf-repo", server["argv"])
        model_path = Path(_flag(server["argv"], "--model"))
        self.assertTrue(model_path.as_posix().endswith(SHARD))
        self.assertEqual((model_path.parent / Path(SECOND_SHARD).name).read_bytes(), b"GGUF")

    def test_pinned_script_stages_large_shard_in_parallel_and_recovers_chunk_retry(self) -> None:
        # Non-block-aligned payload exercises dynamic 16 KiB work-stealing chunks,
        # pre-resolved cross-origin CDN URL (without leaking HF_TOKEN to CDN),
        # trailing partial block, and chunk-level retry without corruption.
        payload = b"GGUF" + bytes((idx * 37 + 11) % 256 for idx in range(73_000))
        artifact = GgufArtifact("b" * 40, (("UD-Q2_K_XL/Model-Single.gguf", len(payload)),))
        config = _vast_llamacpp(gguf_artifact=artifact, revision=artifact.revision)
        script = self._localise(vast_runtime_script(config))
        cdn_url = "https://cas-bridge.xethub.hf.co/signed-shard?sig=abc"
        # Chunk 1 covers bytes 16384..32767 (bs=4096, chunk_blks=4).
        self.host.pinned_range_downloads(payload, fail_first_range="16384-32767", redirect_url=cdn_url)
        self.host.recorder("llama-server")

        for shell in ("sh", "bash"):
            if shell == "bash":
                # Delete staged file so bash exercises the full download path too.
                for gguf in (self.host.root / "runtime").rglob("*.gguf"):
                    gguf.unlink()
            completed = self.host.run(
                shell,
                script,
                env={
                    "HF_TOKEN": "hf_secret_token",
                    "LLM_LAUNCHPAD_PARALLEL_MIN_BYTES": "1",
                    "LLM_LAUNCHPAD_PARALLEL_WORKERS": "4",
                },
            )
            self.assertEqual(completed.returncode, 0, completed.stderr[-800:])
            self.assertIn("parallel streams", completed.stdout)
            calls = self.host.calls("llama-server")
            model_path = Path(_flag(calls[-1]["argv"], "--model"))
            self.assertEqual(model_path.read_bytes(), payload)
            self.assertEqual(list(self.host.root.rglob("*.incomplete")), [])
        range_calls = [c["argv"] for c in self.host.calls("curl") if "--range" in c["argv"]]
        self.assertGreaterEqual(len(range_calls), 12)  # probe + 5 chunks + retry, x2 shells
        cdn_calls = [argv for argv in range_calls if argv[-1] == cdn_url]
        self.assertGreaterEqual(len(cdn_calls), 10)
        # Signed CDN calls must never carry the Hugging Face bearer token.
        self.assertTrue(all("Authorization: Bearer hf_secret_token" not in argv for argv in cdn_calls))

    def test_pinned_script_falls_back_to_single_stream_when_ranges_unsupported(self) -> None:
        payload = b"GGUF" + bytes((idx * 17) % 256 for idx in range(20_000))
        artifact = GgufArtifact("c" * 40, (("UD-Q2_K_XL/Model-Single.gguf", len(payload)),))
        config = _vast_llamacpp(gguf_artifact=artifact, revision=artifact.revision)
        script = self._localise(vast_runtime_script(config))
        self.host.pinned_range_downloads(payload, support_ranges=False)
        self.host.recorder("llama-server")

        completed = self.host.run(
            "sh",
            script,
            env={
                "LLM_LAUNCHPAD_PARALLEL_MIN_BYTES": "1",
                "LLM_LAUNCHPAD_PARALLEL_WORKERS": "4",
            },
        )
        self.assertEqual(completed.returncode, 0, completed.stderr[-800:])
        self.assertNotIn("parallel streams", completed.stdout)
        (server,) = self.host.calls("llama-server")
        self.assertEqual(Path(_flag(server["argv"], "--model")).read_bytes(), payload)

    def test_vllm_script_serves_with_stated_limits_and_the_key_in_the_environment(
        self,
    ) -> None:
        self.host.recorder("vllm")
        config = _vast_vllm(max_context_tokens=32768)

        completed = self.host.run("sh", self._localise(vast_runtime_script(config)))

        self.assertEqual(completed.returncode, 0, completed.stderr[-800:])
        (call,) = self.host.calls("vllm")
        argv = call["argv"]
        self.assertEqual(argv[:2], ["serve", "acme/model"])
        self.assertEqual(_flag(argv, "--max-model-len"), "32768")
        self.assertEqual(_flag(argv, "--max-num-seqs"), "4")
        self.assertIn("--enable-prefix-caching", argv)
        self.assertEqual(_flag(argv, "--served-model-name"), "acme-model")
        self.assertEqual(call["env"]["VLLM_API_KEY"], ENDPOINT_KEY)
        self.assertNotIn(ENDPOINT_KEY, argv)


class PrimeScriptExecutionTests(unittest.TestCase):
    """The outer bootstrap, then the container command docker was handed."""

    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.host = _Host(Path(directory.name))
        self.runtime_root = self.host.root / "opt"
        self.runtime_root.mkdir()
        # Source-build recipes redirect this into `docker build`.
        (self.runtime_root / "runtime.dockerfile").write_text("", encoding="utf-8")
        patcher = patch("huggingface_hub.get_token", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_failed_bootstrap_removes_both_credential_files(self) -> None:
        self.host.recorder("docker")
        self.host.recorder("nvidia-smi", exit_code=3)
        config = _prime_llamacpp()
        script = PrimeBackend._bootstrap_script(config, resolve_prime_launch_spec(config)).replace(
            PRIME_RUNTIME_ROOT, str(self.runtime_root)
        )
        files = [self.runtime_root / filename for filename in ("runtime.env", "probe.curl")]
        for file in files:
            file.write_text("fixture")
        completed = self.host.run("bash", script)
        self.assertEqual(completed.returncode, 3)
        self.assertFalse(any(file.exists() for file in files))

    def _bootstrap(self, config: DeploymentConfig) -> tuple[list[str], dict[str, str]]:
        """Run the bootstrap script; return the `docker run` argv and its env file."""

        self.host.recorder("docker")
        self.host.recorder("nvidia-smi")
        launch = resolve_prime_launch_spec(config)
        script = PrimeBackend._bootstrap_script(config, launch).replace(
            PRIME_RUNTIME_ROOT, str(self.runtime_root)
        )

        env_path = self.runtime_root / "runtime.env"
        env_path.write_text(PrimeBackend._docker_env_file(config))
        completed = self.host.run("bash", script)
        self.assertFalse(env_path.exists())

        self.assertEqual(completed.returncode, 0, completed.stderr[-800:])
        self.assertEqual(
            (self.runtime_root / "bootstrap.exit").read_text(encoding="utf-8").strip(), "0"
        )
        runs = [call["argv"] for call in self.host.calls("docker") if call["argv"][:1] == ["run"]]
        self.assertEqual(len(runs), 1, self.host.calls("docker"))
        run = runs[0]
        self.assertEqual(_flag(run, "--env-file"), f"{self.runtime_root}/runtime.env")
        return run, _env_file(PrimeBackend._docker_env_file(config))

    def _container(
        self, run: list[str], env: dict[str, str]
    ) -> subprocess.CompletedProcess[str]:
        """Run the container command exactly as docker would hand it to the shell."""

        entrypoint = _flag(run, "--entrypoint")
        inner = _flag(run, "-lc")
        for container_path in ("/root/.cache/llama.cpp", "/data/llama.cpp"):
            inner = inner.replace(container_path, str(self.host.root / "cache"))
        inner = inner.replace("/app/", f"{self.host.bin}/")
        return self.host.run(Path(entrypoint).name, inner, env=env)

    def test_llamacpp_container_stages_fits_and_serves_the_staged_shard(self) -> None:
        self.host.hub_serving(SHARD)
        self.host.recorder("llama-fit-params")
        self.host.recorder("llama-server")
        run, env = self._bootstrap(_prime_llamacpp())
        # The endpoint key is in the env file, never in the uploaded script.
        self.assertNotIn(ENDPOINT_KEY, run)
        self.assertEqual(env["LLAMA_API_KEY"], ENDPOINT_KEY)

        completed = self._container(run, env)

        self.assertEqual(completed.returncode, 0, completed.stderr[-800:])
        (fit,) = self.host.calls("llama-fit-params")
        self.assertEqual(_flag(fit["argv"], "--hf-file"), SHARD)
        self.assertIn("LLM_LAUNCHPAD_ATTESTATION_JSON_BEGIN", completed.stdout)
        (server,) = self.host.calls("llama-server")
        argv = server["argv"]
        self.assertEqual(_flag(argv, "--hf-repo"), f"{REPO}:{QUANT}")
        self.assertEqual(_flag(argv, "--hf-file"), SHARD)
        self.assertNotIn(ENDPOINT_KEY, argv)
        self.assertEqual(server["env"]["LLAMA_API_KEY"], ENDPOINT_KEY)
        self.assertEqual(_flag(argv, "--alias"), "acme-model")
        self.assertIn("--metrics", argv)

    def test_llamacpp_container_refuses_to_serve_a_plan_the_planner_rejects(self) -> None:
        self.host.hub_serving(SHARD)
        self.host.recorder("llama-fit-params", exit_code=3)
        self.host.recorder("llama-server")
        run, env = self._bootstrap(_prime_llamacpp())

        completed = self._container(run, env)

        self.assertEqual(completed.returncode, 3)
        self.assertEqual(self.host.calls("llama-server"), [])

    def test_pinned_container_reuses_exact_shards_and_checks_fit_in_llama_server(self) -> None:
        self.host.pinned_downloads(b"GGUF")
        self.host.recorder("llama-fit-params", exit_code=3)
        self.host.recorder("llama-server")
        config = _prime_llamacpp()
        config.gguf_artifact = PINNED
        config.revision = PINNED.revision
        assert config.placement_assessment is not None
        config.placement_assessment = replace(config.placement_assessment, calibration_key="pinned-test")
        run, env = self._bootstrap(config)

        started = self._container(run, env)
        self.assertEqual(started.returncode, 0, started.stderr)
        self.assertEqual(self.host.calls("llama-fit-params"), [])
        self.assertIn(f"{LLAMACPP_FIT_START_MARKER} fingerprint-under-test", started.stdout)
        urls = [call["argv"][-3] for call in self.host.calls("curl")]
        self.assertEqual(len(urls), 2)
        for url, shard in zip(urls, (SHARD, SECOND_SHARD), strict=True):
            self.assertIn(f"/{REPO}/resolve/{PINNED.revision}/{shard.replace(' ', '%20')}", url)
        (server,) = self.host.calls("llama-server")
        self.assertNotIn("--hf-repo", server["argv"])
        model_path = Path(_flag(server["argv"], "--model"))
        self.assertEqual(model_path.read_bytes(), b"GGUF")

        second_path = model_path.parent / Path(SECOND_SHARD).name
        second_path.write_bytes(b"fake")
        restarted = self._container(run, env)
        self.assertEqual(restarted.returncode, 0, restarted.stderr)
        self.assertEqual(second_path.read_bytes(), b"GGUF")
        self.assertEqual([call["argv"][-3] for call in self.host.calls("curl")], [*urls, urls[-1]])

    def test_llamacpp_container_falls_back_without_huggingface_hub(self) -> None:
        self.host.hub_missing()
        self.host.recorder("llama-fit-params")
        self.host.recorder("llama-server")
        run, env = self._bootstrap(_prime_llamacpp())

        completed = self._container(run, env)

        self.assertEqual(completed.returncode, 0, completed.stderr[-800:])
        # Nothing staged, so there is no shard to plan against; the server
        # resolves the quant itself.
        self.assertEqual(self.host.calls("llama-fit-params"), [])
        (server,) = self.host.calls("llama-server")
        self.assertNotIn("--hf-file", server["argv"])
        self.assertNotIn(ENDPOINT_KEY, server["argv"])
        self.assertEqual(server["env"]["LLAMA_API_KEY"], ENDPOINT_KEY)

    def test_vllm_container_serves_with_stated_limits_and_the_endpoint_key(self) -> None:
        self.host.recorder("vllm")
        run, env = self._bootstrap(_prime_vllm(max_concurrent_sequences=16))
        self.assertNotIn(ENDPOINT_KEY, run)

        completed = self._container(run, env)

        self.assertEqual(completed.returncode, 0, completed.stderr[-800:])
        (call,) = self.host.calls("vllm")
        argv = call["argv"]
        self.assertEqual(argv[:2], ["serve", "acme/model"])
        self.assertEqual(_flag(argv, "--max-num-seqs"), "16")
        self.assertNotIn("--max-model-len", argv)
        self.assertNotIn(ENDPOINT_KEY, argv)
        self.assertEqual(call["env"]["VLLM_API_KEY"], ENDPOINT_KEY)


if __name__ == "__main__":
    unittest.main()
