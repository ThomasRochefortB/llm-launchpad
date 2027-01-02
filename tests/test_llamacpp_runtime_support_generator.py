from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "llm_launchpad" / "data"


def _load_generator_module():
    script = (
        REPO_ROOT
        / "scripts"
        / "refresh_llamacpp_runtime_support.py"
    )
    spec = importlib.util.spec_from_file_location(
        "refresh_llamacpp_runtime_support",
        script,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _FakeResponse:
    def __init__(self, payload: dict[str, object] | None = None, chunks: tuple[bytes, ...] = ()):
        self._payload = payload
        self._chunks = chunks

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        assert self._payload is not None
        return self._payload

    def iter_content(self, chunk_size: int):
        del chunk_size
        yield from self._chunks

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class LlamaCppRuntimeSupportGeneratorTests(unittest.TestCase):
    def test_manifest_records_generated_mtp_architectures(self) -> None:
        generator = _load_generator_module()
        architecture_source = """
        { LLM_ARCH_QWEN35, "qwen35" },
        { LLM_ARCH_LLAMA, "llama" },
        """
        model_source = """
        llm_build_qwen35::llm_build_qwen35() {}
        LLM_KV_NEXTN_PREDICT_LAYERS
        LLM_GRAPH_TYPE_DECODER_MTP
        """

        payload = generator.build_manifest(
            architecture_source,
            model_sources=(model_source,),
            source_revision="abc",
            image_ref="example/runtime:server-cuda-b1",
            image_digest="sha256:test",
            runtime_build="b1",
            generated_at="2026-09-02T00:00:00Z",
        )

        self.assertEqual(payload["schema_version"], 2)
        self.assertEqual(payload["mtp_architectures"], ["qwen35"])

    def test_sync_prime_install_script_updates_build_and_checksum(self) -> None:
        generator = _load_generator_module()
        asset = "llama-$build-bin-ubuntu-cuda-12.8-x64.tar.gz"
        old_sha = "a" * 64
        new_sha = "b" * 64
        template = (
            "#!/bin/sh\n"
            "set -eu\n"
            "build=b1\n"
            f"sha256={old_sha}\n"
            f'curl -fsSL "https://example.invalid/${{build}}/{asset}" -o /tmp/llama.tgz\n'
        )
        with TemporaryDirectory() as directory:
            script = Path(directory) / "prime_llamacpp_install.sh"
            script.write_text(template, encoding="utf-8")

            generator.sync_prime_install_script(
                {"runtime_build": "b2"},
                f"sha256:{new_sha.upper()}",
                script,
            )
            updated = script.read_text(encoding="utf-8")

            self.assertIn("build=b2\n", updated)
            self.assertIn(f"sha256={new_sha}\n", updated)
            self.assertIn("llama-$build-bin-ubuntu-cuda-12.8-x64.tar.gz", updated)
            generator.sync_prime_install_script({"runtime_build": "b2"}, new_sha, script)
            self.assertEqual(script.read_text(encoding="utf-8"), updated)

    def test_sync_prime_install_script_rejects_bad_payload_or_script(self) -> None:
        generator = _load_generator_module()
        asset = "llama-$build-bin-ubuntu-cuda-12.8-x64.tar.gz"
        valid_script = (
            f"build=b1\nsha256={'a' * 64}\n"
            f'curl "https://example.invalid/{asset}"\n'
        )
        with TemporaryDirectory() as directory:
            script = Path(directory) / "prime_llamacpp_install.sh"
            script.write_text(valid_script, encoding="utf-8")
            with self.assertRaises(ValueError):
                generator.sync_prime_install_script(
                    {"runtime_build": "not-a-build"},
                    "a" * 64,
                    script,
                )
            with self.assertRaises(ValueError):
                generator.sync_prime_install_script({"runtime_build": "b2"}, "short", script)

            script.write_text("build=b1\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                generator.sync_prime_install_script({"runtime_build": "b2"}, "a" * 64, script)

            script.write_text(valid_script.replace(asset, "other.tar.gz"), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                generator.sync_prime_install_script({"runtime_build": "b2"}, "a" * 64, script)

            script.write_text(valid_script + f"sha256={'c' * 64}\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                generator.sync_prime_install_script({"runtime_build": "b2"}, "a" * 64, script)

    def test_fetch_release_asset_sha256_uses_published_digest(self) -> None:
        generator = _load_generator_module()
        digest = "d" * 64
        release = {
            "assets": [
                {"name": "unrelated.tar.gz", "digest": "sha256:" + "e" * 64},
                {
                    "name": "llama-b2-bin-ubuntu-cuda-12.8-x64.tar.gz",
                    "digest": f"sha256:{digest.upper()}",
                },
            ]
        }
        with mock.patch.object(
            generator.requests,
            "get",
            return_value=_FakeResponse(payload=release),
        ) as get:
            result = generator.fetch_release_asset_sha256("b2", token="secret-token")

        self.assertEqual(result, digest)
        self.assertEqual(
            get.call_args.args[0],
            "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b2",
        )
        self.assertEqual(get.call_args.kwargs["headers"]["Authorization"], "Bearer secret-token")

    def test_fetch_release_asset_sha256_falls_back_to_download(self) -> None:
        generator = _load_generator_module()
        release = {
            "assets": [
                {
                    "name": "llama-b2-bin-ubuntu-cuda-12.8-x64.tar.gz",
                    "digest": None,
                    "browser_download_url": "https://example.invalid/llama.tar.gz",
                }
            ]
        }
        content = b"install archive"
        with mock.patch.object(
            generator.requests,
            "get",
            side_effect=[
                _FakeResponse(payload=release),
                _FakeResponse(chunks=(content,)),
            ],
        ):
            result = generator.fetch_release_asset_sha256("b2")

        self.assertEqual(result, hashlib.sha256(content).hexdigest())

    def test_fetch_release_asset_sha256_rejects_missing_asset(self) -> None:
        generator = _load_generator_module()
        with (
            mock.patch.object(
                generator.requests,
                "get",
                return_value=_FakeResponse(payload={"assets": []}),
            ),
            self.assertRaisesRegex(RuntimeError, "no asset named"),
        ):
            generator.fetch_release_asset_sha256("b2")

    def test_main_syncs_manifest_catalog_and_prime_script(self) -> None:
        generator = _load_generator_module()
        asset = "llama-$build-bin-ubuntu-cuda-12.8-x64.tar.gz"
        prime_script = (
            "#!/bin/sh\n"
            "build=b1\n"
            f"sha256={'a' * 64}\n"
            f'curl "https://example.invalid/releases/download/$build/{asset}"\n'
        )
        catalog = {
            "schema_version": 1,
            "runtimes": {
                "llamacpp": {"runtime_id": "old"},
                "vllm": {"runtime_id": "vllm-1"},
            },
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "llamacpp_runtime_support.json"
            (root / "runtimes.json").write_text(json.dumps(catalog), encoding="utf-8")
            (root / "prime_llamacpp_install.sh").write_text(prime_script, encoding="utf-8")
            with (
                mock.patch.object(
                    generator,
                    "fetch_architecture_source",
                    return_value='{ LLM_ARCH_LLAMA, "llama" }',
                ),
                mock.patch.object(generator, "fetch_model_sources", return_value=[]),
                mock.patch.object(
                    generator,
                    "fetch_release_asset_sha256",
                    return_value="f" * 64,
                ) as fetch_sha,
            ):
                result = generator.main(
                    [
                        "--output",
                        str(output),
                        "--source-revision",
                        "abc123",
                        "--image-digest",
                        "sha256:test",
                        "--runtime-build",
                        "b7",
                    ]
                )

            manifest = json.loads(output.read_text(encoding="utf-8"))
            synced_catalog = json.loads((root / "runtimes.json").read_text(encoding="utf-8"))
            synced_script = (root / "prime_llamacpp_install.sh").read_text(encoding="utf-8")

        self.assertEqual(result, 0)
        self.assertEqual(fetch_sha.call_args.args, ("b7",))
        self.assertEqual(
            manifest["image_ref"],
            "ghcr.io/ggml-org/llama.cpp:server-cuda-b7",
        )
        self.assertEqual(synced_catalog["runtimes"]["llamacpp"]["runtime_build"], "b7")
        self.assertEqual(synced_catalog["runtimes"]["vllm"], {"runtime_id": "vllm-1"})
        self.assertIn("build=b7\n", synced_script)
        self.assertIn(f"sha256={'f' * 64}\n", synced_script)


class RuntimePinSyncGuardTests(unittest.TestCase):
    def test_bundled_prime_install_pin_matches_catalog_and_manifest(self) -> None:
        generator = _load_generator_module()
        catalog = json.loads((DATA_DIR / "runtimes.json").read_text(encoding="utf-8"))
        manifest = json.loads(
            (DATA_DIR / "llamacpp_runtime_support.json").read_text(encoding="utf-8")
        )
        script = (DATA_DIR / "prime_llamacpp_install.sh").read_text(encoding="utf-8")
        runtime = catalog["runtimes"]["llamacpp"]
        build = runtime["runtime_build"]

        self.assertEqual(manifest["runtime_build"], build)
        self.assertEqual(manifest["runtime_id"], runtime["runtime_id"])
        self.assertEqual(
            manifest["image_ref"],
            f"{runtime['image_repository']}:{runtime['image_tag']}",
        )
        self.assertEqual(manifest["image_digest"], runtime["image_digest"])
        self.assertEqual(generator.DEFAULT_RUNTIME_BUILD, build)
        self.assertEqual(generator.DEFAULT_SOURCE_REVISION, manifest["source_revision"])
        self.assertEqual(generator.DEFAULT_IMAGE_DIGEST, manifest["image_digest"])
        self.assertEqual(generator.DEFAULT_IMAGE_REPOSITORY, runtime["image_repository"])

        self.assertEqual(re.findall(r"(?m)^build=(\S+)$", script), [build])
        checksums = re.findall(r"(?m)^sha256=([0-9a-f]{64})$", script)
        self.assertEqual(len(checksums), 1)
        self.assertIn(
            "llama-$build-bin-ubuntu-cuda-12.8-x64.tar.gz",
            script,
        )
        self.assertIn(
            "releases/download/$build/llama-$build-bin-ubuntu-cuda-12.8-x64.tar.gz",
            script,
        )

    def test_upstream_runtime_images_does_not_scan_docker_without_pull(self) -> None:
        workflow = (
            REPO_ROOT
            / ".github"
            / "workflows"
            / "upstream-runtime-images.yml"
        ).read_text(encoding="utf-8")
        logical_lines = re.sub(r"\\\n\s*", " ", workflow).splitlines()
        commands = [
            line.strip()
            for line in logical_lines
            if re.search(r"\btrivy\s+image\b", line)
        ]

        self.assertTrue(commands)
        docker_pull_present = bool(re.search(r"\bdocker\s+pull\b", workflow))
        for command in commands:
            uses_remote = bool(re.search(r"--image-src(?:=|\s+)remote\b", command))
            uses_docker = bool(re.search(r"--image-src(?:=|\s+)docker\b", command))
            self.assertTrue(
                uses_remote or (uses_docker and docker_pull_present),
                f"Trivy scan needs remote pulls or an explicit docker pull: {command}",
            )
            self.assertFalse(uses_docker and not docker_pull_present)
        self.assertTrue(any("--image-src remote" in command for command in commands))


if __name__ == "__main__":
    unittest.main()
