"""The runtime catalog is the single source of truth for upstream images."""

import unittest

from llm_launchpad.core.prime_offers import default_prime_container_image
from llm_launchpad.core.runtime_resolver import runtime_definition
from llm_launchpad.core.runtime_support import (
    DEFAULT_LLAMACPP_IMAGE_REF,
    load_llamacpp_support_manifest,
)
from llm_launchpad.core.vast_runtime import load_vast_runtime
from llm_launchpad.protocol.enums import BackendType


class RuntimeResolverTests(unittest.TestCase):
    def test_llamacpp_definition_matches_support_manifest(self) -> None:
        definition = runtime_definition(BackendType.LLAMACPP)
        manifest = load_llamacpp_support_manifest()
        self.assertEqual(definition.image_reference, DEFAULT_LLAMACPP_IMAGE_REF)
        self.assertEqual(definition.image_reference, manifest.image_ref)
        self.assertEqual(definition.image_digest, manifest.image_digest)
        self.assertEqual(definition.runtime_build, manifest.runtime_build)
        self.assertTrue(definition.digest_reference.endswith(f"@{manifest.image_digest}"))

    def test_vllm_definition_is_digest_pinned(self) -> None:
        definition = runtime_definition(BackendType.VLLM)
        self.assertEqual(definition.image_reference, "vllm/vllm-openai:v0.35.0")
        self.assertTrue(definition.digest_reference.startswith("vllm/vllm-openai@sha256:"))
        self.assertGreaterEqual(definition.min_cuda_version, 13.0)

    def test_vast_uses_catalog_digest_and_floors(self) -> None:
        runtime = load_vast_runtime(BackendType.VLLM)
        self.assertEqual(runtime.image, runtime_definition(BackendType.VLLM).digest_reference)
        self.assertEqual(runtime.min_cuda_version, 13.2)
        self.assertEqual(runtime.min_compute_capability, 7.5)

    def test_prime_defaults_come_from_catalog(self) -> None:
        for backend in (BackendType.LLAMACPP, BackendType.VLLM):
            with self.subTest(backend=backend):
                self.assertEqual(
                    default_prime_container_image(backend),
                    runtime_definition(backend).image_reference,
                )

    def test_unknown_backend_has_no_runtime(self) -> None:
        with self.assertRaises(ValueError):
            load_vast_runtime(BackendType.LLAMACPP)


if __name__ == "__main__":
    unittest.main()
