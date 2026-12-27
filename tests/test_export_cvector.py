# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

import torch

from heretic.export.cvector import read_gguf_cvector, write_gguf_cvector

N_LAYERS = 5


class ControlVectorTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.path = self.root / "vector.gguf"
        # Row k only contains values around k, which makes any shift obvious.
        # The size of a row (20 bytes) is not a multiple of the alignment.
        self.directions = (
            torch.arange(N_LAYERS + 1).unsqueeze(1) + torch.arange(5) / 10
        ).float()

    def test_round_trip(self) -> None:
        manifest = write_gguf_cvector(self.directions, self.path, "llama")
        result = read_gguf_cvector(self.path)

        self.assertEqual(result.model_hint, "llama")
        self.assertEqual(result.layer_count, N_LAYERS - 1)
        self.assertEqual(
            result.tensor_names,
            ["direction.1", "direction.2", "direction.3", "direction.4"],
        )
        # Neither the embeddings nor the last layer are included, and nothing is shifted.
        self.assertTrue(torch.equal(result.directions, self.directions[1:N_LAYERS]))
        self.assertEqual(result.sign_convention, "bad_minus_good")
        self.assertEqual(result.layer_convention, "llama_cpp_block_out")

        data = self.path.read_bytes()
        self.assertEqual(manifest.n_layers, N_LAYERS)
        self.assertEqual(manifest.layer_count, N_LAYERS - 1)
        self.assertEqual(manifest.hidden_size, 5)
        self.assertEqual(manifest.active_layers, [1, 2, 3, 4])
        self.assertEqual(manifest.file_size, len(data))
        self.assertEqual(manifest.sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual([path.name for path in self.root.iterdir()], ["vector.gguf"])

    def test_binary_layout(self) -> None:
        # Checks raw bytes, independently of the reader.
        write_gguf_cvector(self.directions, self.path, "llama")
        data = self.path.read_bytes()

        self.assertEqual(data[:4], b"GGUF")
        version, n_tensors, n_entries = struct.unpack_from("<IQQ", data, 4)
        self.assertEqual((version, n_tensors, n_entries), (3, N_LAYERS - 1, 5))

        def string(value: str) -> bytes:
            return struct.pack("<Q", len(value)) + value.encode()

        entries = (
            string("general.architecture")
            + struct.pack("<I", 8)
            + string("controlvector")
            + string("controlvector.model_hint")
            + struct.pack("<I", 8)
            + string("llama")
            + string("controlvector.layer_count")
            + struct.pack("<Ii", 5, N_LAYERS - 1)
        )
        self.assertEqual(data[24 : 24 + len(entries)], entries)

        infos = b"".join(
            string(f"direction.{layer}")
            + struct.pack("<IQIQ", 1, 5, 0, (layer - 1) * 32)
            for layer in range(1, N_LAYERS)
        )
        position = data.index(infos) + len(infos)
        data_start = (position + 31) // 32 * 32
        self.assertEqual(data[position:data_start], bytes(data_start - position))
        # Including padding after the last tensor, which llama.cpp requires.
        self.assertEqual(len(data), data_start + (N_LAYERS - 1) * 32)
        for layer in range(1, N_LAYERS):
            values = struct.unpack_from("<5f", data, data_start + (layer - 1) * 32)
            self.assertEqual(list(values), self.directions[layer].tolist())

        result = read_gguf_cvector(self.path)
        self.assertEqual(result.alignment, 32)
        self.assertEqual(
            result.tensor_offsets,
            [data_start + index * 32 for index in range(N_LAYERS - 1)],
        )

    def test_inactive_layers_are_zero(self) -> None:
        manifest = write_gguf_cvector(
            self.directions,
            self.path,
            "qwen3",
            active_layers=[4, 2],
            sign_convention="good_minus_bad",
        )
        result = read_gguf_cvector(self.path)
        self.assertEqual(manifest.active_layers, [2, 4])
        self.assertEqual(len(result.tensor_names), N_LAYERS - 1)
        expected = self.directions[1:N_LAYERS].clone()
        expected[[0, 2]] = 0
        self.assertTrue(torch.equal(result.directions, expected))
        # The sign is recorded, but the directions are not negated.
        self.assertEqual(result.sign_convention, "good_minus_bad")

    def test_smallest_model(self) -> None:
        write_gguf_cvector(self.directions[:3], self.path, "llama")
        result = read_gguf_cvector(self.path)
        self.assertEqual(result.layer_count, 1)
        self.assertTrue(torch.equal(result.directions, self.directions[1:2]))

    def test_converts_to_fp32(self) -> None:
        for dtype in (torch.bfloat16, torch.float16, torch.float64):
            with self.subTest(dtype=dtype):
                directions = self.directions.to(dtype)
                write_gguf_cvector(directions, self.path, "llama")
                result = read_gguf_cvector(self.path)
                self.assertEqual(result.directions.dtype, torch.float32)
                self.assertTrue(
                    torch.equal(result.directions, directions[1:N_LAYERS].float())
                )

    def test_rejects_invalid_input(self) -> None:
        nan = self.directions.clone()
        nan[2, 1] = float("nan")
        infinite = self.directions.clone()
        infinite[2, 1] = float("inf")
        # Finite in FP64, but not in FP32.
        overflow = self.directions.double() * 1e300
        for name, directions in {
            "single layer": self.directions[:2],
            "wrong rank": self.directions[0],
            "nan": nan,
            "infinite": infinite,
            "overflow": overflow,
        }.items():
            with self.subTest(name), self.assertRaises(ValueError):
                write_gguf_cvector(directions, self.path, "llama")

        # 0 is the embeddings, and N_LAYERS would become an off-by-one "direction.L".
        for active_layers in ([0], [N_LAYERS], [-1], [1, 1], []):
            with self.subTest(active_layers=active_layers):
                with self.assertRaises(ValueError):
                    write_gguf_cvector(
                        self.directions, self.path, "llama", active_layers
                    )

        with self.assertRaisesRegex(ValueError, "sign convention"):
            write_gguf_cvector(
                self.directions, self.path, "llama", sign_convention="unknown"
            )
        with self.assertRaisesRegex(ValueError, "layer convention"):
            write_gguf_cvector(
                self.directions, self.path, "llama", layer_convention="unknown"
            )
        with self.assertRaisesRegex(ValueError, "model hint"):
            write_gguf_cvector(self.directions, self.path, "")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_reader_rejects_corrupt_files(self) -> None:
        write_gguf_cvector(self.directions, self.path, "llama")
        data = self.path.read_bytes()
        first_info = data.index(b"direction.1") + len(b"direction.1")
        cases = {
            "magic": b"GGML" + data[4:],
            "version": data[:4] + struct.pack("<I", 2) + data[8:],
            "truncated data": data[:-32],
            "truncated padding": data[:-1],
            "truncated header": data[:100],
            "off-by-one name": data.replace(b"direction.4", b"direction.5"),
            "layer zero": data.replace(b"direction.1", b"direction.0"),
            "duplicate name": data.replace(b"direction.2", b"direction.1"),
            "architecture": data.replace(
                struct.pack("<Q", 13) + b"controlvector",
                struct.pack("<Q", 13) + b"controlvectox",
            ),
            "layer count": data.replace(
                struct.pack("<Ii", 5, N_LAYERS - 1), struct.pack("<Ii", 5, N_LAYERS)
            ),
            "tensor type": data[: first_info + 12]
            + struct.pack("<I", 1)
            + data[first_info + 16 :],
            "misaligned": data[: first_info + 16]
            + struct.pack("<Q", 4)
            + data[first_info + 24 :],
            "non-finite": data[:-32] + struct.pack("<f", float("nan")) + data[-28:],
        }
        for name, content in cases.items():
            with self.subTest(name):
                self.assertNotEqual(content, data)
                self.path.write_bytes(content)
                with self.assertRaises(ValueError):
                    read_gguf_cvector(self.path)


if __name__ == "__main__":
    unittest.main()
