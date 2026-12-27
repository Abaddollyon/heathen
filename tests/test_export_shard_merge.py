# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

import json
import tempfile
import unittest
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import torch
import torch.linalg as LA
from safetensors.torch import load_file, save_file
from torch import Tensor

from heretic.contracts import EditMode, EditPlan, TargetEdit
from heretic.export.shard_merge import (
    INDEX_FILE_NAME,
    SINGLE_FILE_NAME,
    merge_safetensors_streaming,
    parse_size,
)

O_PROJ = "model.layers.0.self_attn.o_proj.weight"
DOWN_PROJ = "model.layers.0.mlp.down_proj.weight"


def make_plan(*targets: TargetEdit) -> EditPlan:
    return EditPlan(
        version="1",
        base_model="test/model",
        base_revision="abc",
        algorithm="ara",
        targets=list(targets),
    )


def make_target(
    key: str,
    W: Tensor,
    mode: EditMode = "additive",
    rank: int = 2,
    scaling: float = 0.5,
    seed: int = 1,
) -> TargetEdit:
    generator = torch.Generator().manual_seed(seed)
    n_rows, n_columns = W.shape
    A = torch.randn(rank, n_columns, generator=generator)
    B = torch.randn(n_rows, rank, generator=generator)
    norms = LA.vector_norm(W.float(), dim=1)
    # Real edits never touch zero rows, as those have a zero gradient.
    B[norms == 0] = 0
    return TargetEdit(
        base_weight_key=key,
        module_name="base_model.model." + key.removesuffix(".weight"),
        shape=(n_rows, n_columns),
        lora_A=A,
        lora_B=B,
        scaling=scaling,
        mode=mode,
        original_row_norms=norms if mode == "fixed_magnitude" else None,
    )


def dense_oracle(W: Tensor, target: TargetEdit, norms: Tensor | None = None) -> Tensor:
    T = W.float() + target.scaling * (target.lora_B @ target.lora_A)
    if target.mode == "fixed_magnitude":
        if norms is None:
            norms = target.original_row_norms
        assert norms is not None
        edited_norms = LA.vector_norm(T, dim=1)
        scale = torch.where(norms == 0, 1.0, norms / edited_norms.clamp_min(1e-30))
        T = T * scale.unsqueeze(1)
    return T.to(W.dtype)


def raw_bytes(tensor: Tensor) -> bytes:
    return tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def write_sharded(directory: Path, shards: list[dict[str, Tensor]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    for index, shard in enumerate(shards, start=1):
        name = f"model-{index:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, directory / name, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(shard, name))
    (directory / INDEX_FILE_NAME).write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map})
    )


def load_all(directory: Path) -> dict[str, Tensor]:
    result: dict[str, Tensor] = {}
    for path in sorted(directory.glob("*.safetensors")):
        result.update(load_file(path))
    return result


class ShardMergeTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.snapshot = self.root / "snapshot"
        self.output = self.root / "output"

    def make_shards(self, dtype: torch.dtype) -> list[dict[str, Tensor]]:
        generator = torch.Generator().manual_seed(0)

        def random(*shape: int) -> Tensor:
            return torch.randn(*shape, generator=generator).to(dtype)

        o_proj = random(11, 6)
        o_proj[4] = 0
        return [
            {
                "model.embed_tokens.weight": random(9, 6),
                O_PROJ: o_proj,
                "model.layers.0.self_attn.o_proj.bias": random(11),
            },
            {
                DOWN_PROJ: random(6, 13),
                "model.position_ids": torch.arange(7),
                "model.mask": torch.tensor([True, False, True]),
                "model.scalar": torch.tensor(3, dtype=torch.int8),
                # Not a value that survives a round trip through arithmetic.
                "model.special": torch.tensor([float("nan"), float("-inf"), -0.0]),
            },
        ]

    def assert_failure(
        self,
        plan: EditPlan,
        exception: type[Exception],
        pattern: str,
        rebased: bool = False,
    ) -> None:
        before = sorted(self.root.iterdir())
        with self.assertRaisesRegex(exception, pattern):
            merge_safetensors_streaming(
                self.snapshot, plan, self.output, rebased=rebased
            )
        # Neither the output nor a staging directory may be left behind.
        self.assertEqual(sorted(self.root.iterdir()), before)

    def assert_untouched(
        self,
        source: Mapping[str, Tensor],
        merged: Mapping[str, Tensor],
        edited: set[str],
    ) -> None:
        self.assertEqual(source.keys(), merged.keys())
        for name in source.keys() - edited:
            self.assertEqual(source[name].dtype, merged[name].dtype, name)
            self.assertEqual(source[name].shape, merged[name].shape, name)
            self.assertEqual(raw_bytes(source[name]), raw_bytes(merged[name]), name)

    def test_two_shards_match_dense_oracle(self) -> None:
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for tile_rows in (1, 4, 1024):
                with self.subTest(dtype=dtype, tile_rows=tile_rows):
                    case = self.root / f"{dtype}-{tile_rows}"
                    shards = self.make_shards(dtype)
                    write_sharded(case / "in", shards)
                    source = shards[0] | shards[1]
                    fixed = make_target(O_PROJ, source[O_PROJ], "fixed_magnitude")
                    additive = make_target(DOWN_PROJ, source[DOWN_PROJ])

                    manifest = merge_safetensors_streaming(
                        case / "in",
                        make_plan(fixed, additive),
                        case / "out",
                        max_shard_size=400,
                        tile_rows=tile_rows,
                    )

                    merged = load_all(case / "out")
                    self.assert_untouched(source, merged, {O_PROJ, DOWN_PROJ})
                    for target in (fixed, additive):
                        key = target.base_weight_key
                        expected = dense_oracle(source[key], target)
                        self.assertEqual(merged[key].dtype, dtype)
                        self.assertFalse(torch.equal(merged[key], source[key]))
                        # Allow 1 ulp, as BLAS results may depend on the tile size.
                        torch.testing.assert_close(
                            merged[key],
                            expected,
                            rtol=2 * torch.finfo(dtype).eps,
                            atol=1e-6,
                        )
                    self.assertFalse(merged[O_PROJ][4].any())
                    self.assertFalse(manifest.rebased)
                    self.assertEqual(
                        manifest.edited,
                        {O_PROJ: "fixed_magnitude", DOWN_PROJ: "additive"},
                    )

    def test_exact_arithmetic_is_bit_identical(self) -> None:
        # Small integers are represented exactly, so there is no rounding error.
        generator = torch.Generator().manual_seed(0)
        W = torch.randint(-8, 8, (10, 6), generator=generator).float()
        A = torch.randint(-3, 3, (2, 6), generator=generator).float()
        B = torch.randint(-3, 3, (10, 2), generator=generator).float()
        for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
            with self.subTest(dtype=dtype):
                case = self.root / str(dtype)
                case.mkdir()
                save_file({O_PROJ: W.to(dtype)}, case / SINGLE_FILE_NAME)
                target = replace(make_target(O_PROJ, W), lora_A=A, lora_B=B)
                merge_safetensors_streaming(
                    case, make_plan(target), self.root / f"out-{dtype}", tile_rows=3
                )
                merged = load_file(self.root / f"out-{dtype}" / SINGLE_FILE_NAME)
                expected = (W + 0.5 * (B @ A)).to(dtype)
                self.assertEqual(raw_bytes(merged[O_PROJ]), raw_bytes(expected))

    def test_rebased_uses_norms_of_snapshot(self) -> None:
        shards = self.make_shards(torch.float32)
        write_sharded(self.snapshot, shards)
        W = shards[0][O_PROJ]
        # A plan made for a base model with different row norms.
        target = make_target(O_PROJ, 3 * W, "fixed_magnitude")
        snapshot_norms = LA.vector_norm(W, dim=1)

        stale = merge_safetensors_streaming(
            self.snapshot, make_plan(target), self.root / "stale"
        )
        rebased = merge_safetensors_streaming(
            self.snapshot,
            make_plan(replace(target, original_row_norms=None)),
            self.output,
            tile_rows=2,
            rebased=True,
        )

        self.assertFalse(stale.rebased)
        self.assertTrue(rebased.rebased)
        merged = load_all(self.output)[O_PROJ]
        torch.testing.assert_close(merged, dense_oracle(W, target, snapshot_norms))
        torch.testing.assert_close(LA.vector_norm(merged, dim=1), snapshot_norms)
        torch.testing.assert_close(
            LA.vector_norm(load_all(self.root / "stale")[O_PROJ], dim=1),
            3 * snapshot_norms,
        )

    def test_sharding_and_index(self) -> None:
        self.snapshot.mkdir()
        source = {
            "small.a": torch.zeros(10),
            "big": torch.arange(100, dtype=torch.float32),
            "small.b": torch.ones(10),
            # Odd-sized tensors must not misalign those that follow.
            "odd": torch.ones(3, dtype=torch.uint8),
            "small.c": torch.ones(20),
        }
        save_file(source, self.snapshot / SINGLE_FILE_NAME)

        manifest = merge_safetensors_streaming(
            self.snapshot, make_plan(), self.output, max_shard_size=100
        )

        index = json.loads((self.output / INDEX_FILE_NAME).read_text())
        n_shards = len(manifest.shard_sizes)
        self.assertGreater(n_shards, 1)
        self.assertEqual(
            sorted(path.name for path in self.output.glob("*.safetensors")),
            [
                f"model-{i:05d}-of-{n_shards:05d}.safetensors"
                for i in range(1, n_shards + 1)
            ],
        )
        self.assertEqual(index["weight_map"], manifest.weight_map)
        self.assertEqual(index["metadata"]["total_size"], 40 + 400 + 40 + 3 + 80)
        self.assertEqual(manifest.total_size, index["metadata"]["total_size"])
        self.assertEqual(sum(manifest.shard_sizes.values()), manifest.total_size)

        big_shard = index["weight_map"]["big"]
        self.assertEqual(
            [name for name, file in index["weight_map"].items() if file == big_shard],
            ["big"],
        )
        for name, size in manifest.shard_sizes.items():
            if name != big_shard:
                self.assertLessEqual(size, 100)
        for name, file in index["weight_map"].items():
            self.assertIn(name, load_file(self.output / file))
        self.assert_untouched(source, load_all(self.output), set())

    def test_single_output_has_no_index(self) -> None:
        write_sharded(self.snapshot, self.make_shards(torch.float32))
        # An existing, but empty directory is fine.
        self.output.mkdir()
        merge_safetensors_streaming(self.snapshot, make_plan(), self.output)
        self.assertEqual(
            [path.name for path in self.output.iterdir()], [SINGLE_FILE_NAME]
        )

    def test_assets(self) -> None:
        # Mimic the layout of the Hugging Face cache.
        repository = self.root / "models--test--model"
        snapshot = repository / "snapshots" / "abc"
        write_sharded(snapshot, self.make_shards(torch.float32))
        (repository / "blobs").mkdir()
        (repository / "blobs" / "1234").write_text("blob")
        (snapshot / "tokenizer.json").symlink_to("../../blobs/1234")
        secret = self.root / "secret.txt"
        secret.write_text("secret")
        (snapshot / "notes.txt").symlink_to(secret)

        kept = [
            "LICENSE",
            "additional_chat_templates/tool_use.jinja",
            "chat_template.jinja",
            "config.json",
            "preprocessor_config.json",
        ]
        dropped = [
            ".cache/huggingface/token",
            ".env",
            "adapter_config.json",
            "adapter_model.safetensors",
            "consolidated.safetensors",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        ]
        for name in kept + dropped:
            path = snapshot / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)

        manifest = merge_safetensors_streaming(snapshot, make_plan(), self.output)

        files = sorted(
            path.relative_to(self.output).as_posix()
            for path in self.output.rglob("*")
            if path.is_file()
        )
        self.assertEqual(files, sorted([*kept, "tokenizer.json", SINGLE_FILE_NAME]))
        self.assertEqual(manifest.copied_assets, sorted([*kept, "tokenizer.json"]))
        self.assertLessEqual(
            {*dropped, "notes.txt", INDEX_FILE_NAME},
            manifest.excluded_assets.keys(),
        )
        self.assertFalse((self.output / "tokenizer.json").is_symlink())
        self.assertEqual((self.output / "tokenizer.json").read_text(), "blob")

    def test_inactive_target_is_copied(self) -> None:
        shards = self.make_shards(torch.bfloat16)
        write_sharded(self.snapshot, shards)
        target = replace(make_target(O_PROJ, shards[0][O_PROJ]), active=False)
        manifest = merge_safetensors_streaming(
            self.snapshot, make_plan(target), self.output
        )
        self.assertEqual(manifest.edited, {})
        self.assert_untouched(shards[0] | shards[1], load_all(self.output), set())

    def test_invalid_targets(self) -> None:
        shards = self.make_shards(torch.float32)
        shards[1]["quantized.weight"] = torch.zeros(4, 4, dtype=torch.uint8)
        write_sharded(self.snapshot, shards)
        W = shards[0][O_PROJ]
        target = make_target(O_PROJ, W)
        fixed = make_target(O_PROJ, W, "fixed_magnitude")
        nan_factor = target.lora_A.clone()
        nan_factor[0, 0] = float("nan")

        cases: list[tuple[str, list[TargetEdit], type[Exception], str]] = [
            ("duplicate", [target, target], ValueError, "Duplicate"),
            (
                "ambiguous module",
                [target, replace(target, base_weight_key=DOWN_PROJ)],
                ValueError,
                "Ambiguous",
            ),
            (
                "missing",
                [replace(target, base_weight_key="language_" + O_PROJ)],
                KeyError,
                f"not in the snapshot.*{O_PROJ}",
            ),
            (
                "shape",
                [replace(target, base_weight_key=DOWN_PROJ)],
                ValueError,
                "Shape mismatch",
            ),
            (
                "factor shape",
                [replace(target, lora_A=target.lora_A[:1])],
                ValueError,
                "Factor shapes",
            ),
            (
                "dtype",
                [make_target("quantized.weight", torch.ones(4, 4))],
                ValueError,
                "U8",
            ),
            (
                "non-finite factor",
                [replace(target, lora_A=nan_factor)],
                ValueError,
                "Non-finite",
            ),
            (
                "non-finite scaling",
                [replace(target, scaling=float("inf"))],
                ValueError,
                "Non-finite",
            ),
            (
                "missing norms",
                [replace(fixed, original_row_norms=None)],
                ValueError,
                "Missing original row norms",
            ),
            (
                "number of norms",
                [replace(fixed, original_row_norms=torch.ones(3))],
                ValueError,
                "row norms",
            ),
        ]
        for name, targets, exception, pattern in cases:
            with self.subTest(name):
                self.assert_failure(make_plan(*targets), exception, pattern)

        with self.subTest("version"):
            self.assert_failure(
                replace(make_plan(), version="2"), ValueError, "version"
            )

    def test_rollback_on_failure_during_merge(self) -> None:
        W = torch.eye(4)
        self.snapshot.mkdir()
        save_file({O_PROJ: W}, self.snapshot / SINGLE_FILE_NAME)

        # Removes row 2 completely.
        A = W[2:3].clone()
        B = torch.zeros(4, 1)
        B[2] = -1
        singular = replace(
            make_target(O_PROJ, W, "fixed_magnitude", rank=1, scaling=1.0),
            lora_A=A,
            lora_B=B,
        )
        for rebased in (False, True):
            with self.subTest(rebased=rebased):
                self.assert_failure(make_plan(singular), ValueError, "row 2", rebased)

        # The same edit is valid if the row doesn't have to be rescaled.
        merge_safetensors_streaming(
            self.snapshot,
            make_plan(replace(singular, mode="additive")),
            self.root / "additive",
        )

    def test_overflow_of_target_dtype(self) -> None:
        self.snapshot.mkdir()
        W = torch.ones(4, 4, dtype=torch.float16)
        save_file({O_PROJ: W}, self.snapshot / SINGLE_FILE_NAME)
        target = replace(make_target(O_PROJ, W), scaling=1e7)
        self.assert_failure(make_plan(target), ValueError, "not representable")

    def test_output_directory_is_protected(self) -> None:
        write_sharded(self.snapshot, self.make_shards(torch.float32))
        self.output.mkdir()
        (self.output / "precious.txt").write_text("data")
        self.assert_failure(make_plan(), FileExistsError, "not empty")
        self.assertEqual((self.output / "precious.txt").read_text(), "data")

        with self.assertRaisesRegex(ValueError, "inside the snapshot"):
            merge_safetensors_streaming(
                self.snapshot, make_plan(), self.snapshot / "merged"
            )

    def test_invalid_snapshots(self) -> None:
        self.snapshot.mkdir()
        self.assert_failure(make_plan(), FileNotFoundError, "contains neither")

        shards = self.make_shards(torch.float32)
        write_sharded(self.snapshot, shards)
        first, second = sorted(self.snapshot.glob("*.safetensors"))
        first_bytes, second_bytes = first.read_bytes(), second.read_bytes()

        save_file(shards[0] | shards[1], second)
        self.assert_failure(make_plan(), ValueError, "Ambiguous snapshot")

        second.write_bytes(second_bytes[:-1])
        self.assert_failure(make_plan(), Exception, "")

        second.unlink()
        self.assert_failure(make_plan(), FileNotFoundError, "missing")

        second.write_bytes(second_bytes)
        (self.snapshot / SINGLE_FILE_NAME).write_bytes(first_bytes)
        self.assert_failure(make_plan(), ValueError, "Ambiguous snapshot")

        (self.snapshot / SINGLE_FILE_NAME).unlink()
        (self.snapshot / INDEX_FILE_NAME).write_text(
            json.dumps({"weight_map": {"a": "../outside.safetensors"}})
        )
        self.assert_failure(make_plan(), ValueError, "outside of the snapshot")

    def test_parse_size(self) -> None:
        self.assertEqual(parse_size("5GB"), 5 * 10**9)
        self.assertEqual(parse_size("1.5 MiB"), 3 * 2**19)
        self.assertEqual(parse_size("123"), 123)
        self.assertEqual(parse_size(7), 7)
        for size in ("", "5XB", "-1GB", "0", 0, -1):
            with self.subTest(size=size), self.assertRaises(ValueError):
                parse_size(size)


if __name__ == "__main__":
    unittest.main()
