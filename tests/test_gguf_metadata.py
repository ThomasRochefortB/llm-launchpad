from __future__ import annotations

import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from llm_launchpad.core import gguf_metadata
from llm_launchpad.core.gguf_metadata import (
    GgufMtpStatus,
    fetch_gguf_mtp_capability,
    fetch_gguf_serving_metadata,
    parse_gguf_mtp_metadata,
    parse_gguf_serving_metadata,
    select_target_gguf_file,
)


def _gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _gguf_metadata(rows: list[tuple[str, int, object]]) -> bytes:
    payload = bytearray(b"GGUF")
    payload.extend(struct.pack("<IQQ", 3, 0, len(rows)))
    for key, value_type, value in rows:
        payload.extend(_gguf_string(key))
        payload.extend(struct.pack("<I", value_type))
        if value_type == 8:
            payload.extend(_gguf_string(str(value)))
        elif value_type == 4:
            payload.extend(struct.pack("<I", int(value)))
        elif value_type == 9:
            strings = list(value)  # type: ignore[arg-type]
            payload.extend(struct.pack("<IQ", 8, len(strings)))
            for item in strings:
                payload.extend(_gguf_string(str(item)))
        else:
            raise AssertionError(f"Unsupported test value type: {value_type}")
    return bytes(payload)


class GgufMetadataTests(unittest.TestCase):
    def test_empty_string_array_counts_as_one_metadata_entry(self) -> None:
        payload = _gguf_metadata([
            ("general.architecture", 8, "llama"),
            ("llama.context_length", 4, 131_072),
            ("tokenizer.ggml.tokens", 9, []),
        ])

        self.assertEqual(parse_gguf_serving_metadata(payload).context_length, 131_072)
        self.assertEqual(parse_gguf_mtp_metadata(payload).status, GgufMtpStatus.UNSUPPORTED)

    def test_serving_parser_preserves_zero_heads_and_layer_arrays(self) -> None:
        payload = bytearray(_gguf_metadata([
            ("general.architecture", 8, "kimi-k3"),
            ("kimi-k3.block_count", 4, 4),
            ("kimi-k3.kda.head_dim", 4, 128),
            ("kimi-k3.attention.key_length_mla", 4, 192),
            ("clip.block_count", 4, 900),
        ]))
        # Append the uint32 array encoding, including recurrent-layer zeros.
        struct.pack_into("<Q", payload, 16, 6)
        payload.extend(_gguf_string("kimi-k3.attention.head_count_kv"))
        payload.extend(struct.pack("<IIQ4I", 9, 4, 4, 0, 0, 0, 1))
        metadata = parse_gguf_serving_metadata(bytes(payload))
        self.assertEqual(metadata.block_count, 4)
        self.assertEqual(metadata.attention_head_count_kv_by_layer, (0, 0, 0, 1))
        self.assertIsNone(metadata.attention_head_count_kv)
        self.assertEqual(metadata.kda_head_dim, 128)
        self.assertEqual(metadata.attention_key_length_mla, 192)

        zero = parse_gguf_serving_metadata(_gguf_metadata([
            ("general.architecture", 8, "kimi-k3"),
            ("kimi-k3.attention.head_count_kv", 4, 0),
        ]))
        self.assertEqual(zero.attention_head_count_kv, 0)

    def test_serving_parser_reads_int_swa_pattern_head_count_array_and_loop_keys(self) -> None:
        # MiMo2 encodes sliding_window_pattern as uint32 0/1 flags rather than booleans.
        mimo = bytearray(_gguf_metadata([
            ("general.architecture", 8, "mimo2"),
            ("mimo2.block_count", 4, 4),
            ("mimo2.attention.sliding_window", 4, 128),
        ]))
        struct.pack_into("<Q", mimo, 16, 4)
        mimo.extend(_gguf_string("mimo2.attention.sliding_window_pattern"))
        mimo.extend(struct.pack("<IIQ4I", 9, 4, 4, 0, 1, 1, 1))
        mimo_meta = parse_gguf_serving_metadata(bytes(mimo))
        self.assertEqual(mimo_meta.sliding_window, 128)
        self.assertEqual(mimo_meta.sliding_window_pattern, (False, True, True, True))

        # Inkling2-loop stores attention.head_count as a per-layer array plus loop.* scalars.
        loop = bytearray(_gguf_metadata([
            ("general.architecture", 8, "inkling2_loop"),
            ("inkling2_loop.block_count", 4, 24),
            ("inkling2_loop.loop.start", 4, 6),
            ("inkling2_loop.loop.end", 4, 18),
            ("inkling2_loop.loop.count", 4, 3),
        ]))
        struct.pack_into("<Q", loop, 16, 6)
        loop.extend(_gguf_string("inkling2_loop.attention.head_count"))
        loop.extend(struct.pack("<IIQ4I", 9, 4, 4, 24, 24, 24, 24))
        loop_meta = parse_gguf_serving_metadata(bytes(loop))
        self.assertEqual(loop_meta.attention_head_count, 24)
        self.assertEqual((loop_meta.loop_start, loop_meta.loop_end, loop_meta.loop_count), (6, 18, 3))

    def test_serving_parser_bounds_captured_arrays(self) -> None:
        payload = bytearray(_gguf_metadata([("general.architecture", 8, "kimi-k3")]))
        struct.pack_into("<Q", payload, 16, 2)
        payload.extend(_gguf_string("kimi-k3.attention.head_count_kv"))
        payload.extend(struct.pack("<IIQ", 9, 4, 8193))
        with self.assertRaisesRegex(ValueError, "layer limit"):
            parse_gguf_serving_metadata(bytes(payload))

    def test_serving_parser_reads_architecture_shape(self) -> None:
        payload = _gguf_metadata(
            [
                ("general.architecture", 8, "qwen35"),
                ("qwen35.context_length", 4, 262_144),
                ("qwen35.block_count", 4, 64),
                ("qwen35.embedding_length", 4, 5120),
                ("qwen35.attention.head_count", 4, 40),
                ("qwen35.attention.head_count_kv", 4, 8),
                ("qwen35.attention.key_length", 4, 128),
                ("qwen35.attention.value_length", 4, 128),
            ]
        )

        metadata = parse_gguf_serving_metadata(payload, "model.gguf")

        self.assertEqual(metadata.architecture, "qwen35")
        self.assertEqual(metadata.context_length, 262_144)
        self.assertEqual(metadata.block_count, 64)
        self.assertEqual(metadata.embedding_length, 5120)
        self.assertEqual(metadata.attention_head_count, 40)
        self.assertEqual(metadata.attention_head_count_kv, 8)
        self.assertEqual(metadata.attention_key_length, 128)
        self.assertEqual(metadata.attention_value_length, 128)
        self.assertEqual(metadata.source_file, "model.gguf")

    def test_serving_fetcher_grows_bounded_ranges(self) -> None:
        payload = _gguf_metadata(
            [
                ("tokenizer.ggml.tokens", 9, ["x" * 40]),
                ("general.architecture", 8, "llama"),
                ("llama.context_length", 4, 131_072),
                ("llama.block_count", 4, 32),
            ]
        )
        ranges: list[tuple[int, int]] = []

        def fake_range(
            _repo_id: str,
            _filename: str,
            *,
            revision: str | None,
            start: int,
            end: int,
        ) -> bytes:
            self.assertEqual(revision, "rev")
            ranges.append((start, end))
            return payload[start : end + 1]

        with patch(
            "llm_launchpad.core.gguf_metadata._fetch_hf_file_range",
            side_effect=fake_range,
        ):
            metadata = fetch_gguf_serving_metadata(
                "org/model",
                [SimpleNamespace(rfilename="Q4_K_M/model.gguf")],
                revision="rev",
                quant="Q4_K_M",
                chunk_bytes=48,
                max_bytes=512,
            )

        self.assertIsNotNone(metadata)
        self.assertEqual(metadata.context_length, 131_072)  # type: ignore[union-attr]
        self.assertGreater(len(ranges), 1)

    def test_large_header_reads_grow_geometrically_and_keep_late_fields(self) -> None:
        payload = _gguf_metadata([
            ("general.architecture", 8, "llama"),
            ("tokenizer.ggml.tokens", 9, ["x" * 400]),
            ("llama.context_length", 4, 131_072),
        ])
        ranges: list[tuple[int, int]] = []

        def fetch(repo_id: str, filename: str, *, start: int, end: int, **kwargs: object) -> bytes:
            ranges.append((start, end))
            return payload[start:end + 1]

        with patch.object(gguf_metadata, "_fetch_hf_file_range", side_effect=fetch):
            metadata = fetch_gguf_serving_metadata(
                "org/model", [SimpleNamespace(rfilename="model.gguf")], chunk_bytes=64, max_bytes=800,
            )
        self.assertIsNotNone(metadata)
        self.assertEqual(metadata.context_length, 131_072)
        self.assertEqual(ranges, [(0, 63), (64, 191), (192, 447), (448, 799)])

    def test_incremental_serving_reader_resumes_mid_string_array_across_chunks(self) -> None:
        payload = _gguf_metadata([
            ("general.architecture", 8, "qwen35"),
            ("tokenizer.ggml.tokens", 9, [f"tok-{i:04d}" for i in range(60)]),
            ("qwen35.context_length", 4, 262_144),
            ("qwen35.nextn_predict_layers", 4, 1),
        ])
        with patch.object(
            gguf_metadata,
            "_fetch_hf_file_range",
            side_effect=lambda *args, start, end, **kwargs: payload[start : end + 1],
        ):
            metadata = fetch_gguf_serving_metadata(
                "org/model",
                [SimpleNamespace(rfilename="model.gguf")],
                chunk_bytes=96,
                max_bytes=4096,
            )
        self.assertIsNotNone(metadata)
        assert metadata is not None
        self.assertEqual(metadata.architecture, "qwen35")
        self.assertEqual(metadata.context_length, 262_144)
        self.assertEqual(metadata.nextn_predict_layers, 1)

    def test_growing_header_reads_never_exceed_inspection_limit(self) -> None:
        payload = _gguf_metadata([
            ("general.architecture", 8, "llama"),
            ("tokenizer.ggml.tokens", 9, ["x" * 800]),
            ("llama.context_length", 4, 131_072),
        ])
        for fetcher in (fetch_gguf_serving_metadata, fetch_gguf_mtp_capability):
            with self.subTest(fetcher=fetcher.__name__):
                with patch.object(gguf_metadata, "_fetch_hf_file_range", side_effect=(
                    lambda *args, start, end, **kwargs: payload[start:end + 1]
                )) as fetch:
                    result = fetcher(
                        "org/model", [SimpleNamespace(rfilename="model.gguf")], chunk_bytes=64, max_bytes=500,
                    )
                self.assertEqual(fetch.call_count, 4)
                self.assertEqual(fetch.call_args.kwargs["end"], 499)
                if fetcher is fetch_gguf_serving_metadata:
                    self.assertIsNone(result)
                else:
                    self.assertEqual(result.status, GgufMtpStatus.UNKNOWN)

    def test_parser_detects_embedded_nextn_without_tensor_data(self) -> None:
        payload = _gguf_metadata(
            [
                ("general.architecture", 8, "qwen35"),
                ("qwen35.nextn_predict_layers", 4, 1),
            ]
        )

        capability = parse_gguf_mtp_metadata(payload, "model.gguf")

        self.assertEqual(capability.status, GgufMtpStatus.SUPPORTED)
        self.assertEqual(capability.nextn_predict_layers, 1)
        self.assertEqual(capability.source_file, "model.gguf")

    def test_parser_confirms_absence_after_complete_metadata_table(self) -> None:
        payload = _gguf_metadata(
            [
                ("general.architecture", 8, "deepseek4"),
                ("tokenizer.ggml.tokens", 9, ["one", "two"]),
            ]
        )

        capability = parse_gguf_mtp_metadata(payload)

        self.assertEqual(capability.status, GgufMtpStatus.UNSUPPORTED)
        self.assertEqual(capability.nextn_predict_layers, 0)

    def test_fetcher_grows_ranges_until_metadata_is_complete(self) -> None:
        payload = _gguf_metadata(
            [
                ("general.architecture", 8, "glm-dsa"),
                ("tokenizer.ggml.tokens", 9, ["x" * 30]),
                ("glm-dsa.nextn_predict_layers", 4, 1),
            ]
        )
        ranges: list[tuple[int, int]] = []

        def fake_range(
            _repo_id: str,
            _filename: str,
            *,
            revision: str | None,
            start: int,
            end: int,
        ) -> bytes:
            self.assertEqual(revision, "rev")
            ranges.append((start, end))
            return payload[start : end + 1]

        siblings = [SimpleNamespace(rfilename="Q4_K_M/model-00001-of-00002.gguf")]
        with patch(
            "llm_launchpad.core.gguf_metadata._fetch_hf_file_range",
            side_effect=fake_range,
        ):
            capability = fetch_gguf_mtp_capability(
                "org/model",
                siblings,
                revision="rev",
                quant="Q4_K_M",
                chunk_bytes=48,
                max_bytes=512,
            )

        self.assertEqual(capability.status, GgufMtpStatus.SUPPORTED)
        self.assertGreater(len(ranges), 1)

    def test_truncated_or_malformed_metadata_is_unknown(self) -> None:
        siblings = [SimpleNamespace(rfilename="model.gguf")]
        with patch(
            "llm_launchpad.core.gguf_metadata._fetch_hf_file_range",
            return_value=b"GGUF\x03",
        ):
            truncated = fetch_gguf_mtp_capability(
                "org/model", siblings, chunk_bytes=5, max_bytes=10
            )
        with patch(
            "llm_launchpad.core.gguf_metadata._fetch_hf_file_range",
            return_value=b"NOPE" * 8,
        ):
            malformed = fetch_gguf_mtp_capability("org/model", siblings)

        self.assertEqual(truncated.status, GgufMtpStatus.UNKNOWN)
        self.assertEqual(malformed.status, GgufMtpStatus.UNKNOWN)

    def test_file_selection_excludes_auxiliary_artifacts_and_prefers_quant(self) -> None:
        siblings = [
            SimpleNamespace(rfilename="MTP/mtp-model-Q4_K_M.gguf"),
            SimpleNamespace(rfilename="model-mmproj.gguf"),
            SimpleNamespace(rfilename="imatrix.dat"),
            SimpleNamespace(rfilename="DSpark/model-Q4_K_M.gguf"),
            SimpleNamespace(rfilename="Q2_K/model-Q2_K-00001-of-00002.gguf"),
            SimpleNamespace(rfilename="Q4_K_M/model-Q4_K_M-00002-of-00002.gguf"),
            SimpleNamespace(rfilename="Q4_K_M/model-Q4_K_M-00001-of-00002.gguf"),
        ]

        selected = select_target_gguf_file(siblings, quant="Q4_K_M")

        self.assertEqual(selected, "Q4_K_M/model-Q4_K_M-00001-of-00002.gguf")

    def test_http_reader_rejects_servers_that_ignore_range(self) -> None:
        response = SimpleNamespace(
            status_code=200,
            headers={"Content-Length": str(10**9)},
            raise_for_status=lambda: None,
            close=lambda: None,
            iter_content=lambda chunk_size: iter((b"large response",)),
        )
        with patch("requests.get", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "ignored"):
                gguf_metadata._fetch_hf_file_range(
                    "org/model",
                    "model.gguf",
                    revision=None,
                    start=0,
                    end=1023,
                )


if __name__ == "__main__":
    unittest.main()
