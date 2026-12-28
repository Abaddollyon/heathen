# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import torch
import torch.linalg as LA
from peft import LoraConfig, get_peft_model
from torch import Tensor, nn
from torch.utils._python_dispatch import TorchDispatchMode

from heathen.cartridges import (
    CartridgeLayer,
    TraitCartridge,
    apply_cartridge_to_model,
    cartridge_layer_from_gated_delta,
    clear_cartridge_row_scales,
    compose_cartridges,
    extract_cartridge_from_model,
    gated_delta_from_cartridge_layer,
    measure_crosstalk,
    orthogonalize_cartridges,
)
from heathen.contracts import EditPlan, TargetEdit
from heathen.modifiers.ara_math import row_scale as compute_ara_row_scale
from heathen.modifiers.gated_lora import ConditionalGateController, GatedDeltaSpec
from heathen.nullspace import collect_capability_basis
from heathen.soup import compute_effective_delta, soup_edit_plans

MOD_A = "layers.0.proj_a"
MOD_B = "layers.1.proj_b"
MOD_C = "layers.2.proj_c"


class _RejectShapeAllocation(TorchDispatchMode):
    """Fail if any PyTorch op allocates a new tensor of a forbidden 2D shape."""

    def __init__(
        self, forbidden_shape: tuple[int, ...], allowed_ptrs: set[int] | None = None
    ) -> None:
        super().__init__()
        self.forbidden_shape = forbidden_shape
        self.allowed_ptrs = allowed_ptrs or set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        tensors = result if isinstance(result, tuple) else (result,)
        for item in tensors:
            if (
                isinstance(item, torch.Tensor)
                and tuple(item.shape) == self.forbidden_shape
                and item.untyped_storage().data_ptr() not in self.allowed_ptrs
            ):
                raise AssertionError(
                    f"{func} allocated forbidden dense temporary of shape {self.forbidden_shape}"
                )
        return result


def _make_layer(
    module_name: str,
    d_out: int,
    d_in: int,
    *,
    rank: int = 3,
    scaling: float = 1.0,
    seed: int = 0,
    magnitude: float = 0.1,
    base_weight: Tensor | None = None,
) -> CartridgeLayer:
    gen = torch.Generator().manual_seed(seed)
    A = torch.randn(rank, d_in, generator=gen, dtype=torch.float32) * magnitude
    B = torch.randn(d_out, rank, generator=gen, dtype=torch.float32) * magnitude
    rs: Tensor | None = None
    if base_weight is not None:
        norms = LA.vector_norm(base_weight.float(), dim=1)
        B = B.masked_fill((norms == 0).unsqueeze(1), 0.0)
        rs = compute_ara_row_scale(
            base_weight.float(), norms, A, float(scaling) * B
        ).to(torch.float32)
    return CartridgeLayer(
        module_name=module_name,
        lora_A=A,
        lora_B=B,
        scaling=scaling,
        row_scale=rs,
    )


class _TinyTwoLinearNet(nn.Module):
    def __init__(self, d_in: int = 20, d_hidden: int = 16, d_out: int = 12) -> None:
        super().__init__()
        self.proj_a = nn.Linear(d_in, d_hidden, bias=True)
        self.proj_b = nn.Linear(d_hidden, d_out, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj_b(self.proj_a(x))


class _FakeHeathenModelWrapper:
    """Minimal duck-typed Heathen Model wrapper supporting row scales."""

    def __init__(self, peft_model: nn.Module, model_id: str = "demo/model") -> None:
        self.model = peft_model
        self.settings = SimpleNamespace(model=model_id)
        self._row_scales: dict[str, Tensor] = {}
        self._original_row_norms: dict[str, Tensor] = {}
        self._handles: dict[str, torch.utils.hooks.RemovableHandle] = {}

    def set_row_scale(
        self,
        module_name: str,
        scale: Tensor | None,
        original_row_norms: Tensor | None = None,
    ) -> None:
        prev = self._handles.pop(module_name, None)
        if prev is not None:
            prev.remove()
        if scale is None:
            self._row_scales.pop(module_name, None)
            self._original_row_norms.pop(module_name, None)
            return
        mod = dict(self.model.named_modules())[module_name]
        s_cpu = scale.detach().cpu().float().clone()
        self._row_scales[module_name] = s_cpu
        if original_row_norms is not None:
            self._original_row_norms[module_name] = (
                original_row_norms.detach().cpu().float().clone()
            )

        def _hook(m: nn.Module, _inp: tuple[Tensor, ...], out: Tensor) -> Tensor:
            base = getattr(m, "base_layer", m)
            bias = getattr(base, "bias", None)
            s = s_cpu.to(device=out.device, dtype=torch.float32)
            out_f = out.float()
            if bias is not None:
                b = bias.detach().to(device=out.device, dtype=torch.float32)
                return (b + (out_f - b) * s).to(out.dtype)
            return (out_f * s).to(out.dtype)

        self._handles[module_name] = mod.register_forward_hook(_hook)

    def get_active_row_scales(self) -> dict[str, Tensor]:
        return {k: v.clone() for k, v in self._row_scales.items()}


class EffectiveDeltaAndSerializationTests(unittest.TestCase):
    def test_effective_delta_additive_and_fixed_magnitude(self) -> None:
        gen = torch.Generator().manual_seed(11)
        W = torch.randn(24, 30, generator=gen, dtype=torch.float32)
        W[0].zero_()

        layer_add = _make_layer(MOD_A, 24, 30, rank=3, scaling=0.75, seed=12)
        layer_fm = _make_layer(
            MOD_B, 24, 30, rank=3, scaling=0.6, seed=13, base_weight=W
        )
        cart = TraitCartridge(
            name="dual",
            description="test",
            model_id="test/model",
            layers={MOD_A: layer_add, MOD_B: layer_fm},
        )

        # Additive exact match
        d_add = cart.effective_delta(MOD_A)
        torch.testing.assert_close(
            d_add, 0.75 * (layer_add.lora_B @ layer_add.lora_A), rtol=1e-6, atol=1e-6
        )

        # Fixed-magnitude exact match with W
        d_fm = cart.effective_delta(MOD_B, base_weight=W)
        assert layer_fm.row_scale is not None
        expected_fm = (
            layer_fm.row_scale.unsqueeze(1)
            * (W + 0.6 * (layer_fm.lora_B @ layer_fm.lora_A))
            - W
        )
        torch.testing.assert_close(d_fm, expected_fm, rtol=1e-5, atol=1e-5)
        # Row magnitudes preserved
        torch.testing.assert_close(
            LA.vector_norm(W + d_fm, dim=1),
            LA.vector_norm(W, dim=1),
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(d_fm[0], torch.zeros(30), rtol=0.0, atol=0.0)

        # Missing base_weight rejected unless allow_factor_only=True
        with self.assertRaisesRegex(ValueError, "base_weight"):
            cart.effective_delta(MOD_B)
        d_fac = cart.effective_delta(MOD_B, allow_factor_only=True)
        torch.testing.assert_close(
            d_fac,
            layer_fm.row_scale.unsqueeze(1) * 0.6 * (layer_fm.lora_B @ layer_fm.lora_A),
            rtol=1e-6,
            atol=1e-6,
        )

        with self.assertRaises(KeyError):
            cart.effective_delta("unknown.mod")
        with self.assertRaises(ValueError):
            cart.effective_delta(MOD_B, base_weight=torch.randn(10, 10))

    def test_save_load_roundtrip_atomic_and_path_traversal_rejection(self) -> None:
        gen = torch.Generator().manual_seed(21)
        W = torch.randn(18, 22, generator=gen)
        cart = TraitCartridge(
            name="concise_coder",
            description="Direct coding tone",
            model_id="Qwen/Qwen3-Test",
            layers={
                MOD_A: _make_layer(MOD_A, 18, 22, rank=2, scaling=1.5, seed=22),
                MOD_B: _make_layer(
                    MOD_B, 18, 22, rank=3, scaling=0.8, seed=23, base_weight=W
                ),
            },
            metadata={"tags": ["coding", "v1"], "alpha": 0.5},
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "cart_out"
            cart.save(out_dir)
            self.assertTrue((out_dir / "cartridge.json").is_file())
            self.assertTrue((out_dir / "cartridge.safetensors").is_file())

            loaded = TraitCartridge.load(out_dir)
            self.assertEqual(loaded.name, cart.name)
            self.assertEqual(loaded.description, cart.description)
            self.assertEqual(loaded.model_id, cart.model_id)
            self.assertEqual(loaded.metadata, cart.metadata)
            self.assertEqual(list(loaded.layers.keys()), list(cart.layers.keys()))
            for mod_name, exp_l in cart.layers.items():
                act_l = loaded.layers[mod_name]
                self.assertAlmostEqual(act_l.scaling, exp_l.scaling, places=6)
                torch.testing.assert_close(act_l.lora_A, exp_l.lora_A)
                torch.testing.assert_close(act_l.lora_B, exp_l.lora_B)
                if exp_l.row_scale is None:
                    self.assertIsNone(act_l.row_scale)
                else:
                    self.assertIsNotNone(act_l.row_scale)
                    assert act_l.row_scale is not None
                    torch.testing.assert_close(act_l.row_scale, exp_l.row_scale)

            # Overwriting existing non-empty directory succeeds cleanly
            cart.save(out_dir)
            self.assertEqual(TraitCartridge.load(out_dir).name, cart.name)

            # Saving into an already-created empty directory succeeds cleanly
            empty_target = root / "precreated"
            empty_target.mkdir()
            cart.save(empty_target)
            self.assertEqual(TraitCartridge.load(empty_target).name, cart.name)

            # Empty cartridge (0 layers) round-trips cleanly
            empty_cart = TraitCartridge(name="noop", layers={})
            empty_cart_dir = root / "noop"
            empty_cart.save(empty_cart_dir)
            self.assertEqual(TraitCartridge.load(empty_cart_dir).layers, {})

            # Path traversal rejections
            for bad_weights in (
                "../cart_out/cartridge.safetensors",
                "/etc/passwd",
                "sub/cartridge.safetensors",
                "..\\evil.safetensors",
            ):
                with self.subTest(bad_weights=bad_weights):
                    bad_dir = root / f"bad_{abs(hash(bad_weights))}"
                    bad_dir.mkdir()
                    (bad_dir / "cartridge.json").write_text(
                        json.dumps(
                            {
                                "format_version": "1",
                                "name": "evil",
                                "weights_file": bad_weights,
                                "layers": [],
                            }
                        ),
                        encoding="utf-8",
                    )
                    with self.assertRaises(ValueError):
                        TraitCartridge.load(bad_dir)

            # Symlinked directory and symlinked weights file rejected
            sym_dir = root / "sym_cart"
            sym_dir.symlink_to(out_dir)
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                TraitCartridge.load(sym_dir)
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                cart.save(sym_dir)

            sym_weights_dir = root / "sym_weights"
            sym_weights_dir.mkdir()
            (sym_weights_dir / "cartridge.json").write_text(
                (out_dir / "cartridge.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (sym_weights_dir / "cartridge.safetensors").symlink_to(
                out_dir / "cartridge.safetensors"
            )
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                TraitCartridge.load(sym_weights_dir)

            # Duplicate JSON key, wrong format version, and tampered shape rejected
            dup_dir = root / "dup_json"
            dup_dir.mkdir()
            (dup_dir / "cartridge.json").write_text(
                '{"format_version": "1", "format_version": "1", "name": "x", "layers": []}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate key"):
                TraitCartridge.load(dup_dir)

            ver_dir = root / "bad_ver"
            ver_dir.mkdir()
            (ver_dir / "cartridge.json").write_text(
                json.dumps({"format_version": "99", "name": "x", "layers": []}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "format_version"):
                TraitCartridge.load(ver_dir)

    def test_save_cartridge_with_shared_storage_tensors(self) -> None:
        shared_A = torch.randn(3, 16, dtype=torch.float32)
        shared_B = torch.randn(12, 3, dtype=torch.float32)
        shared_rs = torch.full((12,), 0.9, dtype=torch.float32)
        cart = TraitCartridge(
            name="shared_storage",
            layers={
                MOD_A: CartridgeLayer(
                    MOD_A, shared_A, shared_B, scaling=1.0, row_scale=shared_rs
                ),
                MOD_B: CartridgeLayer(
                    MOD_B, shared_A, shared_B, scaling=0.5, row_scale=shared_rs
                ),
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "shared"
            cart.save(out_dir)
            loaded = TraitCartridge.load(out_dir)
            torch.testing.assert_close(loaded.layers[MOD_A].lora_A, shared_A)
            torch.testing.assert_close(loaded.layers[MOD_B].lora_A, shared_A)
            assert loaded.layers[MOD_A].row_scale is not None
            assert loaded.layers[MOD_B].row_scale is not None
            torch.testing.assert_close(loaded.layers[MOD_A].row_scale, shared_rs)
            torch.testing.assert_close(loaded.layers[MOD_B].row_scale, shared_rs)


class CrosstalkAndOrthogonalizationTests(unittest.TestCase):
    def test_measure_crosstalk_dense_free_matches_dense_oracle_and_no_sign_cancel(
        self,
    ) -> None:
        d_out, d_in = 53, 61
        l0_a = _make_layer(MOD_A, d_out, d_in, rank=3, scaling=0.8, seed=31)
        l1_a = _make_layer(MOD_A, d_out, d_in, rank=4, scaling=1.2, seed=32)
        l0_b = _make_layer(MOD_B, d_out, d_in, rank=2, scaling=1.0, seed=33)
        # Anti-aligned on MOD_B to confirm opposite signs do NOT cancel out!
        l1_b = CartridgeLayer(
            MOD_B, l0_b.lora_A.clone(), -l0_b.lora_B.clone(), scaling=1.0
        )
        # Cartridge 2 has zero delta on MOD_A
        l2_a = CartridgeLayer(
            MOD_A, torch.zeros(2, d_in), torch.zeros(d_out, 2), scaling=1.0
        )

        c0 = TraitCartridge(name="c0", layers={MOD_A: l0_a, MOD_B: l0_b})
        c1 = TraitCartridge(name="c1", layers={MOD_A: l1_a, MOD_B: l1_b})
        c2 = TraitCartridge(name="c2", layers={MOD_A: l2_a})

        with _RejectShapeAllocation((d_out, d_in)):
            report = measure_crosstalk([c0, c1, c2])

        self.assertEqual(report["names"], ["c0", "c1", "c2"])
        self.assertEqual(report["shared_modules"], [MOD_A, MOD_B])

        # Verify MOD_A cosine matches dense oracle
        d0a = l0_a.scaling * (l0_a.lora_B @ l0_a.lora_A)
        d1a = l1_a.scaling * (l1_a.lora_B @ l1_a.lora_A)
        exp_a = abs((d0a * d1a).sum().item()) / (d0a.norm().item() * d1a.norm().item())
        self.assertAlmostEqual(report["per_layer"][MOD_A][0, 1].item(), exp_a, places=5)
        # MOD_B is exact anti-aligned -> cosine = 1.0
        self.assertAlmostEqual(report["per_layer"][MOD_B][0, 1].item(), 1.0, places=5)
        # Zero cartridge has 0 crosstalk with everyone (no NaN)
        self.assertEqual(report["matrix"][0, 2].item(), 0.0)
        self.assertEqual(report["matrix"][1, 2].item(), 0.0)
        self.assertEqual(report["matrix"][2, 2].item(), 0.0)

        # Opposite-sign test: +D on MOD_A, -D on MOD_B must give crosstalk 1.0, NOT 0.0
        c_pos = TraitCartridge(name="pos", layers={MOD_A: l0_a, MOD_B: l0_b})
        c_mix = TraitCartridge(
            name="mix",
            layers={
                MOD_A: CartridgeLayer(
                    MOD_A,
                    l0_a.lora_A.clone(),
                    l0_a.lora_B.clone(),
                    scaling=l0_a.scaling,
                ),
                MOD_B: CartridgeLayer(
                    MOD_B,
                    l0_b.lora_A.clone(),
                    -l0_b.lora_B.clone(),
                    scaling=l0_b.scaling,
                ),
            },
        )
        rep_sign = measure_crosstalk([c_pos, c_mix])
        self.assertAlmostEqual(rep_sign["matrix"][0, 1].item(), 1.0, places=5)

    def test_orthogonalize_drops_crosstalk_below_1e5_and_honors_priority(self) -> None:
        d_out, d_in = 49, 57
        base_a = _make_layer(MOD_A, d_out, d_in, rank=3, seed=41)
        noise1 = _make_layer(MOD_A, d_out, d_in, rank=2, seed=42, magnitude=0.02)
        noise2 = _make_layer(MOD_A, d_out, d_in, rank=2, seed=43, magnitude=0.05)

        # Build strongly correlated cartridges (c1 almost collinear with c0!)
        c0 = TraitCartridge(
            name="safety",
            layers={
                MOD_A: base_a,
                MOD_B: _make_layer(MOD_B, d_out, d_in, rank=2, seed=44),
            },
        )
        c1 = TraitCartridge(
            name="coding",
            layers={
                MOD_A: CartridgeLayer(
                    MOD_A,
                    torch.cat([base_a.lora_A, noise1.lora_A], dim=0),
                    torch.cat([0.95 * base_a.lora_B, noise1.lora_B], dim=1),
                ),
                MOD_B: _make_layer(MOD_B, d_out, d_in, rank=2, seed=45),
            },
        )
        c2 = TraitCartridge(
            name="concise",
            layers={
                MOD_A: CartridgeLayer(
                    MOD_A,
                    torch.cat([base_a.lora_A, noise2.lora_A], dim=0),
                    torch.cat([-0.8 * base_a.lora_B, noise2.lora_B], dim=1),
                ),
                MOD_C: _make_layer(MOD_C, d_out, d_in, rank=2, seed=46),
            },
        )

        before = measure_crosstalk([c0, c1, c2])
        self.assertGreater(before["max_off_diagonal"], 0.8)

        with _RejectShapeAllocation((d_out, d_in)):
            orth = orthogonalize_cartridges([c0, c1, c2])

        after = measure_crosstalk(orth)
        self.assertLess(after["max_off_diagonal"], 1e-5)
        self.assertLess(after["max_layer_off_diagonal"], 1e-5)

        # Highest-priority cartridge (c0) is completely preserved!
        torch.testing.assert_close(
            orth[0].effective_delta(MOD_A),
            c0.effective_delta(MOD_A),
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            orth[0].effective_delta(MOD_B),
            c0.effective_delta(MOD_B),
            rtol=1e-5,
            atol=1e-5,
        )

        # Custom priority_order protects "concise" while preserving return list order.
        orth_prio = orthogonalize_cartridges(
            [c0, c1, c2], priority_order=["concise", "coding", "safety"]
        )
        self.assertEqual([c.name for c in orth_prio], ["safety", "coding", "concise"])
        self.assertLess(measure_crosstalk(orth_prio)["max_off_diagonal"], 1e-5)
        torch.testing.assert_close(
            orth_prio[2].effective_delta(MOD_A),
            c2.effective_delta(MOD_A),
            rtol=1e-5,
            atol=1e-5,
        )

        # Partial priority_order appends remaining cartridges in input order;
        # unknown or duplicate priority names raise cleanly.
        orth_partial = orthogonalize_cartridges(
            [c0, c1, c2], priority_order=["concise"]
        )
        self.assertEqual(
            orth_partial[0].metadata["orthogonalization_priority"],
            ["concise", "safety", "coding"],
        )
        with self.assertRaises(KeyError):
            orthogonalize_cartridges([c0, c1], priority_order=["nonexistent"])
        with self.assertRaises(ValueError):
            orthogonalize_cartridges([c0, c1], priority_order=["safety", "safety"])

        # Duplicate / collinear cartridge zeroes out cleanly without NaN
        c_dup = TraitCartridge(name="dup", layers={MOD_A: base_a})
        orth_dup = orthogonalize_cartridges([c0, c_dup])
        torch.testing.assert_close(
            orth_dup[1].effective_delta(MOD_A), torch.zeros(d_out, d_in)
        )
        self.assertEqual(measure_crosstalk(orth_dup)["max_off_diagonal"], 0.0)

        # Rank truncation cap: re-orthogonalizes after truncating so crosstalk stays < 1e-5!
        with _RejectShapeAllocation((d_out, d_in)):
            orth_capped = orthogonalize_cartridges([c0, c1, c2], max_rank=2)
        for cart in orth_capped:
            for layer in cart.layers.values():
                self.assertLessEqual(layer.rank, 2)
        capped_report = measure_crosstalk(orth_capped)
        self.assertLess(capped_report["max_off_diagonal"], 1e-5)
        self.assertLess(capped_report["max_layer_off_diagonal"], 1e-5)

    def test_orthogonalize_max_rank_with_capability_bases_and_canonical_names(
        self,
    ) -> None:
        gen = torch.Generator().manual_seed(57)
        d_out, d_in = 36, 44
        X_cap = torch.randn(6, d_in, generator=gen, dtype=torch.float32)

        # Mix PEFT-prefixed and canonical layer names across cartridges and capability_bases.
        c0 = TraitCartridge(
            name="prefixed",
            layers={
                f"base_model.model.{MOD_A}": _make_layer(
                    f"base_model.model.{MOD_A}", d_out, d_in, rank=5, seed=58
                )
            },
        )
        c1 = TraitCartridge(
            name="canonical",
            layers={MOD_A: _make_layer(MOD_A, d_out, d_in, rank=5, seed=59)},
        )
        c2 = TraitCartridge(
            name="third",
            layers={MOD_A: _make_layer(MOD_A, d_out, d_in, rank=5, seed=60)},
        )

        # Crosstalk matches prefixed and canonical modules together.
        pre = measure_crosstalk([c0, c1, c2])
        self.assertEqual(pre["shared_modules"], [MOD_A])
        self.assertGreater(pre["max_off_diagonal"], 0.0)

        with _RejectShapeAllocation((d_out, d_in)):
            orth = orthogonalize_cartridges(
                [c0, c1, c2],
                capability_bases={MOD_A: X_cap.T},
                max_rank=2,
            )
        for cart in orth:
            for layer in cart.layers.values():
                self.assertLessEqual(layer.rank, 2)
            res = cart.effective_delta(MOD_A) @ X_cap.T
            torch.testing.assert_close(res, torch.zeros_like(res), rtol=0, atol=1e-5)
        post = measure_crosstalk(orth)
        self.assertLess(post["max_off_diagonal"], 1e-5)
        self.assertLess(post["max_layer_off_diagonal"], 1e-5)
        self.assertEqual(
            orth[0].metadata["capability_projected_modules"],
            [f"base_model.model.{MOD_A}"],
        )

    def test_capability_nullspace_preservation_tensor_and_capability_basis(
        self,
    ) -> None:
        gen = torch.Generator().manual_seed(51)
        d_out, d_in = 32, 48
        # Non-orthonormal capability activations spanning 10-dim subspace
        X_cap_a = torch.randn(10, d_in, generator=gen, dtype=torch.float32)
        X_cap_b = torch.randn(8, d_in, generator=gen, dtype=torch.float32)
        cap_basis_b = collect_capability_basis(
            X_cap_b, energy_threshold=1.0, max_rank=48, ridge=0.0
        )

        c0 = TraitCartridge(
            name="t0",
            layers={
                MOD_A: _make_layer(MOD_A, d_out, d_in, rank=3, seed=52),
                MOD_B: _make_layer(MOD_B, d_out, d_in, rank=3, seed=53),
            },
        )
        c1 = TraitCartridge(
            name="t1",
            layers={
                MOD_A: _make_layer(MOD_A, d_out, d_in, rank=3, seed=54),
                MOD_B: _make_layer(MOD_B, d_out, d_in, rank=3, seed=55),
            },
        )

        # Pass raw tensor columns [d_in, k] for MOD_A and CapabilityBasis for MOD_B
        orth = orthogonalize_cartridges(
            [c0, c1],
            capability_bases={MOD_A: X_cap_a.T, MOD_B: cap_basis_b},
        )

        # Zero pairwise crosstalk AND zero action on capability activations!
        self.assertLess(measure_crosstalk(orth)["max_off_diagonal"], 1e-5)
        for cart in orth:
            res_a = cart.effective_delta(MOD_A) @ X_cap_a.T
            res_b = cart.effective_delta(MOD_B) @ X_cap_b.T
            torch.testing.assert_close(
                res_a, torch.zeros_like(res_a), rtol=0, atol=1e-5
            )
            torch.testing.assert_close(
                res_b, torch.zeros_like(res_b), rtol=0, atol=1e-5
            )


class FixedMagnitudeCompositionTests(unittest.TestCase):
    def test_fixed_magnitude_composition_exact_parity_and_soup_agreement(self) -> None:
        gen = torch.Generator().manual_seed(61)
        d_out, d_in = 28, 36
        W = torch.randn(d_out, d_in, generator=gen, dtype=torch.float32)
        W[0].zero_()

        l0 = _make_layer(
            MOD_A, d_out, d_in, rank=3, scaling=0.8, seed=62, base_weight=W
        )
        l1 = _make_layer(
            MOD_A, d_out, d_in, rank=2, scaling=1.1, seed=63, base_weight=W
        )
        l2_add = _make_layer(MOD_A, d_out, d_in, rank=2, scaling=0.9, seed=64)

        c0 = TraitCartridge(name="fm0", model_id="m/1", layers={MOD_A: l0})
        c1 = TraitCartridge(name="fm1", model_id="m/1", layers={MOD_A: l1})
        c2 = TraitCartridge(name="add2", model_id="m/1", layers={MOD_A: l2_add})

        # 1. Exact closed-form fixed-magnitude parity for arbitrary weights (convex,
        # non-convex, negative subtraction, and mixed fixed-magnitude + additive)
        for pairs in (
            [(c0, 0.35), (c1, 0.65)],
            [(c0, 0.8), (c1, 0.7)],
            [(c0, 1.0), (c1, -0.35)],
            [(c0, 0.6), (c2, 0.4)],
        ):
            with self.subTest(weights=[w for _, w in pairs]):
                composed = compose_cartridges(pairs, orthogonalize=False, name="mix")
                self.assertIsNotNone(composed.layers[MOD_A].row_scale)
                actual = composed.effective_delta(MOD_A, base_weight=W)
                expected = sum(
                    w * cart.effective_delta(MOD_A, base_weight=W) for cart, w in pairs
                )
                assert isinstance(expected, Tensor)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

        # 2. Exact agreement with heathen.soup.soup_edit_plans on convex linear soup
        norms = LA.vector_norm(W, dim=1)
        t0 = TargetEdit(
            base_weight_key=f"{MOD_A}.weight",
            module_name=MOD_A,
            shape=(d_out, d_in),
            lora_A=l0.lora_A,
            lora_B=l0.lora_B,
            scaling=l0.scaling,
            mode="fixed_magnitude",
            original_row_norms=norms,
        )
        t1 = TargetEdit(
            base_weight_key=f"{MOD_A}.weight",
            module_name=MOD_A,
            shape=(d_out, d_in),
            lora_A=l1.lora_A,
            lora_B=l1.lora_B,
            scaling=l1.scaling,
            mode="fixed_magnitude",
            original_row_norms=norms,
        )
        plan0 = EditPlan("1", "m/1", None, "ara", [t0])
        plan1 = EditPlan("1", "m/1", None, "ara", [t1])
        souped = soup_edit_plans(
            [plan0, plan1],
            weights=[0.35, 0.65],
            method="linear",
            target_rank=5,
            base_weights={f"{MOD_A}.weight": W},
            preserve_row_magnitudes="auto",
        )
        # Note: soup re-normalizes final rows to original_row_norms while our
        # cartridge algebra represents the exact linear combination sum w_k Delta_k;
        # verify the underlying factored low-rank delta direction matches soup's!
        composed_convex = compose_cartridges(
            [(c0, 0.35), (c1, 0.65)], orthogonalize=False, max_rank=5
        )
        assert composed_convex.layers[MOD_A].row_scale is not None
        d_soup_raw = compute_effective_delta(souped.targets[0], allow_factor_only=True)
        d_cart_raw = (
            composed_convex.layers[MOD_A].lora_B @ composed_convex.layers[MOD_A].lora_A
        )
        torch.testing.assert_close(d_cart_raw, d_soup_raw, rtol=1e-5, atol=1e-5)

        # 3. Non-unit row_scale orthogonalization & crosstalk require base_weights
        # (never silently ignore (s - 1) W!).
        with self.assertRaisesRegex(ValueError, "base_weights"):
            orthogonalize_cartridges([c0, c1])
        with self.assertRaisesRegex(ValueError, "base_weights"):
            measure_crosstalk([c0, c1])

        # Opt-in allow_factor_only=True succeeds for factor-only inspection.
        fac_report = measure_crosstalk([c0, c1], allow_factor_only=True)
        self.assertEqual(fac_report["shared_modules"], [MOD_A])

        # Exact crosstalk with base_weights matches dense oracle on (s - 1) W + s D.
        exact_pre = measure_crosstalk([c0, c1], base_weights={MOD_A: W})
        d0_true = c0.effective_delta(MOD_A, base_weight=W)
        d1_true = c1.effective_delta(MOD_A, base_weight=W)
        expected_cos = abs((d0_true * d1_true).sum().item()) / (
            d0_true.norm().item() * d1_true.norm().item()
        )
        self.assertAlmostEqual(exact_pre["max_off_diagonal"], expected_cos, places=5)

        # Orthogonalizing with base_weights emits exact additive refits (row_scale=None)
        # with true effective-delta crosstalk < 1e-5 and exact priority preservation!
        orth_fm = orthogonalize_cartridges([c0, c1], base_weights={MOD_A: W})
        self.assertIsNone(orth_fm[0].layers[MOD_A].row_scale)
        self.assertIsNone(orth_fm[1].layers[MOD_A].row_scale)
        torch.testing.assert_close(
            orth_fm[0].effective_delta(MOD_A), d0_true, rtol=1e-5, atol=1e-5
        )
        self.assertLess(measure_crosstalk(orth_fm)["max_off_diagonal"], 1e-5)

        # With capability_bases AND max_rank on fixed-magnitude cartridges, true
        # effective deltas (W_edited - W) satisfy BOTH null-space and zero crosstalk!
        X_cap = torch.randn(6, d_in, generator=gen)
        orth_fm_cap = orthogonalize_cartridges(
            [c0, c1],
            capability_bases={MOD_A: X_cap.T},
            base_weights={f"{MOD_A}.weight": W},
            max_rank=3,
        )
        self.assertLess(measure_crosstalk(orth_fm_cap)["max_off_diagonal"], 1e-5)
        for cart in orth_fm_cap:
            self.assertIsNone(cart.layers[MOD_A].row_scale)
            self.assertLessEqual(cart.layers[MOD_A].rank, 3)
            res = cart.effective_delta(MOD_A) @ X_cap.T
            torch.testing.assert_close(res, torch.zeros_like(res), rtol=0, atol=1e-5)

        # 4. Composing with orthogonalize=True + capability_bases + base_weights + max_rank
        with self.assertRaisesRegex(ValueError, "base_weights"):
            compose_cartridges(
                [(c0, 0.5), (c1, 0.5)],
                orthogonalize=True,
                capability_bases={MOD_A: X_cap.T},
                max_rank=3,
            )
        composed_orth = compose_cartridges(
            [(c0, 0.5), (c1, 0.5)],
            orthogonalize=True,
            capability_bases={MOD_A: X_cap.T},
            base_weights={MOD_A: W},
            max_rank=3,
            name="safe_mix",
        )
        self.assertEqual(composed_orth.name, "safe_mix")
        self.assertLessEqual(composed_orth.layers[MOD_A].rank, 3)
        res = composed_orth.effective_delta(MOD_A) @ X_cap.T
        torch.testing.assert_close(res, torch.zeros_like(res), rtol=0, atol=1e-5)

    def test_compose_validation_errors_and_negative_c_and_zero_row_scale(self) -> None:
        c_a = TraitCartridge(
            name="a",
            model_id="model-a",
            layers={MOD_A: _make_layer(MOD_A, 8, 10, seed=1)},
        )
        c_b = TraitCartridge(
            name="b",
            model_id="model-b",
            layers={MOD_A: _make_layer(MOD_A, 8, 10, seed=2)},
        )
        with self.assertRaises(ValueError):
            compose_cartridges([])
        with self.assertRaisesRegex(ValueError, "model_id"):
            compose_cartridges([(c_a, 0.5), (c_b, 0.5)])
        with self.assertRaises(ValueError):
            compose_cartridges([(c_a, float("nan"))])
        with self.assertRaises(ValueError):
            compose_cartridges([(c_a, 1.0)], max_rank=0)

        gen = torch.Generator().manual_seed(67)
        W = torch.randn(8, 10, generator=gen)
        c_fm = TraitCartridge(
            name="fm_extreme",
            layers={
                MOD_A: CartridgeLayer(
                    MOD_A,
                    torch.randn(2, 10, generator=gen),
                    torch.randn(8, 2, generator=gen),
                    row_scale=torch.full((8,), 1.5),
                )
            },
        )
        # Negative non-singular c = 1 + (-3.0)*(1.5 - 1.0) = -0.5 is exact!
        comp_neg = compose_cartridges([(c_fm, -3.0)], orthogonalize=False)
        assert comp_neg.layers[MOD_A].row_scale is not None
        torch.testing.assert_close(
            comp_neg.layers[MOD_A].row_scale, torch.full((8,), -0.5)
        )
        torch.testing.assert_close(
            comp_neg.effective_delta(MOD_A, base_weight=W),
            -3.0 * c_fm.effective_delta(MOD_A, base_weight=W),
            rtol=1e-5,
            atol=1e-5,
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "neg_c"
            comp_neg.save(p)
            reloaded_neg = TraitCartridge.load(p)
            torch.testing.assert_close(
                reloaded_neg.effective_delta(MOD_A, base_weight=W),
                -3.0 * c_fm.effective_delta(MOD_A, base_weight=W),
                rtol=1e-5,
                atol=1e-5,
            )

        # Valid s=0 row_scale works both alone (c=0, w*s=0) and combined (negative c).
        c_zero_s = TraitCartridge(
            name="zero_s",
            layers={
                MOD_A: CartridgeLayer(
                    MOD_A,
                    torch.randn(2, 10, generator=gen),
                    torch.randn(8, 2, generator=gen),
                    row_scale=torch.zeros(8),
                )
            },
        )
        c_half_s = TraitCartridge(
            name="half_s",
            layers={
                MOD_A: CartridgeLayer(
                    MOD_A,
                    torch.randn(2, 10, generator=gen),
                    torch.randn(8, 2, generator=gen),
                    row_scale=torch.full((8,), 0.5),
                )
            },
        )
        comp_s0_alone = compose_cartridges([(c_zero_s, 1.0)], orthogonalize=False)
        torch.testing.assert_close(
            comp_s0_alone.effective_delta(MOD_A, base_weight=W),
            -W,
            rtol=1e-5,
            atol=1e-5,
        )
        comp_s0_mix = compose_cartridges(
            [(c_zero_s, 1.0), (c_half_s, 1.0)], orthogonalize=False
        )
        torch.testing.assert_close(
            comp_s0_mix.effective_delta(MOD_A, base_weight=W),
            c_zero_s.effective_delta(MOD_A, base_weight=W)
            + c_half_s.effective_delta(MOD_A, base_weight=W),
            rtol=1e-5,
            atol=1e-5,
        )

        # Singular c = 1 + (-2.0)*(1.5 - 1.0) = 0.0 with non-zero w*s raises ValueError!
        with self.assertRaisesRegex(ValueError, "singular"):
            compose_cartridges([(c_fm, -2.0)], orthogonalize=False)


class PeftExtractApplyTests(unittest.TestCase):
    def _build_peft_net(self, rank: int = 4, lora_alpha: int = 8):
        torch.manual_seed(71)
        base = _TinyTwoLinearNet(d_in=20, d_hidden=16, d_out=12)
        w_a = base.proj_a.weight.detach().clone()
        b_a = base.proj_a.bias.detach().clone()
        w_b = base.proj_b.weight.detach().clone()
        cfg = LoraConfig(
            r=rank,
            lora_alpha=lora_alpha,
            target_modules=["proj_a", "proj_b"],
            bias="none",
        )
        peft_model = get_peft_model(base, cfg)
        with torch.no_grad():
            for name, mod in peft_model.named_modules():
                if ("lora_A" in name or "lora_B" in name) and hasattr(mod, "weight"):
                    nn.init.zeros_(mod.weight)
        return peft_model, w_a, b_a, w_b

    def test_apply_and_extract_additive_and_fixed_magnitude_on_peft_model(
        self,
    ) -> None:
        peft_model, w_a, b_a, w_b = self._build_peft_net(rank=4, lora_alpha=8)
        x = torch.randn(5, 20)

        # Build cartridge with fixed-magnitude on proj_a (with bias!) and additive on proj_b
        layer_a = _make_layer(
            "proj_a", 16, 20, rank=3, scaling=0.7, seed=72, base_weight=w_a
        )
        layer_b = _make_layer("proj_b", 12, 16, rank=2, scaling=1.3, seed=73)
        cart = TraitCartridge(
            name="combo",
            description="PEFT test",
            layers={"proj_a": layer_a, "proj_b": layer_b},
        )

        delta_a = cart.effective_delta("proj_a", base_weight=w_a)
        delta_b = cart.effective_delta("proj_b")

        for strength in (1.0, 0.5, 1.4, 0.0):
            with self.subTest(strength=strength):
                apply_cartridge_to_model(peft_model, cart, strength=strength)
                with torch.no_grad():
                    actual_y = peft_model(x)
                    h_exp = x @ (w_a + strength * delta_a).T + b_a
                    expected_y = h_exp @ (w_b + strength * delta_b).T
                torch.testing.assert_close(actual_y, expected_y, rtol=1e-5, atol=1e-5)

        # Verify repeated apply did not leak duplicate forward hooks.
        proj_a_mod = dict(peft_model.named_modules())["base_model.model.proj_a"]
        self.assertEqual(len(proj_a_mod._forward_hooks), 0)  # last strength was 0.0

        # Apply at strength=1.0 and extract back -> round-trip parity!
        apply_cartridge_to_model(peft_model, cart, strength=1.0)
        self.assertEqual(len(proj_a_mod._forward_hooks), 1)

        extracted = extract_cartridge_from_model(
            peft_model, name="extracted", include_row_scales=True
        )
        # Canonical module names (base_model.model. stripped)
        self.assertEqual(set(extracted.layers.keys()), {"proj_a", "proj_b"})
        torch.testing.assert_close(
            extracted.effective_delta("proj_a", base_weight=w_a),
            delta_a,
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            extracted.effective_delta("proj_b"),
            delta_b,
            rtol=1e-5,
            atol=1e-5,
        )
        assert layer_a.row_scale is not None
        assert extracted.layers["proj_a"].row_scale is not None
        torch.testing.assert_close(
            extracted.layers["proj_a"].row_scale,
            layer_a.row_scale,
            rtol=1e-5,
            atol=1e-5,
        )

        # include_row_scales=False omits row scales cleanly
        extracted_no_rs = extract_cartridge_from_model(
            peft_model, name="no_rs", include_row_scales=False
        )
        self.assertIsNone(extracted_no_rs.layers["proj_a"].row_scale)

    def test_apply_rank_compression_wrapper_and_fail_fast_validation(self) -> None:
        peft_model, w_a, b_a, w_b = self._build_peft_net(rank=2, lora_alpha=4)
        wrapper = _FakeHeathenModelWrapper(peft_model, model_id="org/tiny")

        # Cartridge with rank 5 > model PEFT rank 2 raises ValueError by default!
        layer_a = _make_layer(
            "base_model.model.proj_a",
            16,
            20,
            rank=5,
            scaling=1.0,
            seed=81,
            base_weight=w_a,
        )
        cart_hi = TraitCartridge(
            name="high_rank", layers={"base_model.model.proj_a": layer_a}
        )
        proj_a_mod = dict(peft_model.named_modules())["base_model.model.proj_a"]
        init_A = proj_a_mod.lora_A["default"].weight.detach().clone()
        init_B = proj_a_mod.lora_B["default"].weight.detach().clone()
        with self.assertRaisesRegex(ValueError, "allow_truncation"):
            apply_cartridge_to_model(wrapper, cart_hi, strength=1.0)
        torch.testing.assert_close(proj_a_mod.lora_A["default"].weight, init_A)
        torch.testing.assert_close(proj_a_mod.lora_B["default"].weight, init_B)

        # With allow_truncation=True, logs warning and returns exact relative Frobenius error.
        with self.assertLogs("heathen.cartridges", level="WARNING") as cm:
            trunc_errors = apply_cartridge_to_model(
                wrapper, cart_hi, strength=1.0, allow_truncation=True
            )
        self.assertIn("proj_a", trunc_errors)
        self.assertGreater(trunc_errors["proj_a"], 0.0)
        self.assertLess(trunc_errors["proj_a"], 1.0)
        self.assertTrue(any("Truncated cartridge layer" in msg for msg in cm.output))

        # Verify returned truncation error matches dense SVD oracle.
        adapter_scaling = float(proj_a_mod.scaling["default"])
        full_scaled = (
            layer_a.scaling * (layer_a.lora_B.double() @ layer_a.lora_A.double())
        ) / adapter_scaling
        s_vals = LA.svdvals(full_scaled)
        expected_err = (s_vals[2:].square().sum() / s_vals.square().sum()).sqrt().item()
        self.assertAlmostEqual(trunc_errors["proj_a"], expected_err, places=5)

        extracted = extract_cartridge_from_model(wrapper, name="re_extracted")
        self.assertEqual(extracted.model_id, "org/tiny")
        self.assertIn("proj_a", extracted.layers)
        self.assertIsNotNone(extracted.layers["proj_a"].row_scale)

        # Snapshot current proj_a adapter weights, then apply an invalid cartridge
        # whose second layer doesn't exist -> must fail fast with ZERO mutation!
        before_A = proj_a_mod.lora_A["default"].weight.detach().clone()
        before_B = proj_a_mod.lora_B["default"].weight.detach().clone()

        bad_cart = TraitCartridge(
            name="bad",
            layers={
                "base_model.model.proj_a": _make_layer(
                    "base_model.model.proj_a", 16, 20, rank=2, seed=82
                ),
                "nonexistent.module": _make_layer(
                    "nonexistent.module", 8, 8, rank=2, seed=83
                ),
            },
        )
        with self.assertRaises(KeyError):
            apply_cartridge_to_model(wrapper, bad_cart, strength=1.0)

        torch.testing.assert_close(proj_a_mod.lora_A["default"].weight, before_A)
        torch.testing.assert_close(proj_a_mod.lora_B["default"].weight, before_B)
        del b_a, w_b

    def test_apply_replace_clears_stale_edits_and_respects_replace_false(self) -> None:
        x = torch.randn(4, 20)
        for use_wrapper in (False, True):
            with self.subTest(use_wrapper=use_wrapper):
                peft_model, w_a, b_a, w_b = self._build_peft_net(rank=4, lora_alpha=8)
                target: object = (
                    _FakeHeathenModelWrapper(peft_model) if use_wrapper else peft_model
                )
                l_a = _make_layer(
                    "proj_a", 16, 20, rank=2, scaling=1.0, seed=91, base_weight=w_a
                )
                l_b = _make_layer(
                    "proj_b", 12, 16, rank=2, scaling=1.0, seed=92, base_weight=w_b
                )
                cart_ab = TraitCartridge(
                    name="ab", layers={"proj_a": l_a, "proj_b": l_b}
                )
                cart_a = TraitCartridge(name="a_only", layers={"proj_a": l_a})

                # Apply {a, b}, then apply {a} with default replace=True -> b must be completely cleared!
                apply_cartridge_to_model(target, cart_ab, strength=1.0)
                apply_cartridge_to_model(target, cart_a, strength=1.0)

                proj_b_mod = dict(peft_model.named_modules())["base_model.model.proj_b"]
                torch.testing.assert_close(
                    proj_b_mod.lora_A["default"].weight,
                    torch.zeros_like(proj_b_mod.lora_A["default"].weight),
                )
                torch.testing.assert_close(
                    proj_b_mod.lora_B["default"].weight,
                    torch.zeros_like(proj_b_mod.lora_B["default"].weight),
                )
                self.assertEqual(len(proj_b_mod._forward_hooks), 0)
                extracted = extract_cartridge_from_model(target, name="after_replace")
                self.assertEqual(set(extracted.layers.keys()), {"proj_a"})

                delta_a = cart_a.effective_delta("proj_a", base_weight=w_a)
                with torch.no_grad():
                    expected_y = (x @ (w_a + delta_a).T + b_a) @ w_b.T
                    torch.testing.assert_close(
                        peft_model(x), expected_y, rtol=1e-5, atol=1e-5
                    )

                # With replace=False, untouched proj_b stays active!
                apply_cartridge_to_model(target, cart_ab, strength=1.0)
                l_a2 = _make_layer(
                    "proj_a", 16, 20, rank=2, scaling=0.8, seed=93, base_weight=w_a
                )
                cart_a2 = TraitCartridge(name="a2", layers={"proj_a": l_a2})
                apply_cartridge_to_model(target, cart_a2, strength=1.0, replace=False)
                extracted_keep = extract_cartridge_from_model(target, name="keep_b")
                self.assertEqual(
                    set(extracted_keep.layers.keys()), {"proj_a", "proj_b"}
                )
                self.assertEqual(len(proj_b_mod._forward_hooks), 1)

    def test_standalone_hook_keying_inner_model_deepcopy_negative_c_and_clear(
        self,
    ) -> None:
        peft_model, w_a, b_a, w_b = self._build_peft_net(rank=4, lora_alpha=8)
        x = torch.randn(5, 20)

        l_a1 = _make_layer(
            "proj_a", 16, 20, rank=2, scaling=1.0, seed=101, base_weight=w_a
        )
        l_a2 = _make_layer(
            "proj_a", 16, 20, rank=2, scaling=0.7, seed=102, base_weight=w_a
        )
        cart1 = TraitCartridge(name="c1", layers={"proj_a": l_a1})
        cart2 = TraitCartridge(name="c2", layers={"proj_a": l_a2})

        proj_a_mod = dict(peft_model.named_modules())["base_model.model.proj_a"]

        # 1. Apply via outer peft_model, then apply via inner peft_model.base_model.model:
        # hooks must replace cleanly (never stack!) and extract must see active row_scale.
        apply_cartridge_to_model(peft_model, cart1, strength=1.0)
        self.assertEqual(len(proj_a_mod._forward_hooks), 1)
        apply_cartridge_to_model(peft_model.base_model.model, cart2, strength=1.0)
        self.assertEqual(len(proj_a_mod._forward_hooks), 1)

        delta_a2 = cart2.effective_delta("proj_a", base_weight=w_a)
        with torch.no_grad():
            expected_y2 = (x @ (w_a + delta_a2).T + b_a) @ w_b.T
            torch.testing.assert_close(peft_model(x), expected_y2, rtol=1e-5, atol=1e-5)

        ext_inner = extract_cartridge_from_model(
            peft_model.base_model.model, name="inner"
        )
        assert l_a2.row_scale is not None
        assert ext_inner.layers["proj_a"].row_scale is not None
        torch.testing.assert_close(
            ext_inner.layers["proj_a"].row_scale, l_a2.row_scale, rtol=1e-5, atol=1e-5
        )

        # 2. copy.deepcopy(peft_model) keeps parity, never stacks hooks on re-apply,
        # and clear_cartridge_row_scales removes hooks cleanly without touching original.
        peft_copy = copy.deepcopy(peft_model)
        copy_proj_a = dict(peft_copy.named_modules())["base_model.model.proj_a"]
        with torch.no_grad():
            torch.testing.assert_close(peft_copy(x), expected_y2, rtol=1e-5, atol=1e-5)
        ext_copy = extract_cartridge_from_model(peft_copy, name="from_copy")
        assert ext_copy.layers["proj_a"].row_scale is not None
        torch.testing.assert_close(
            ext_copy.layers["proj_a"].row_scale, l_a2.row_scale, rtol=1e-5, atol=1e-5
        )

        apply_cartridge_to_model(peft_copy, cart1, strength=1.0)
        self.assertEqual(len(copy_proj_a._forward_hooks), 1)
        delta_a1 = cart1.effective_delta("proj_a", base_weight=w_a)
        with torch.no_grad():
            expected_y1 = (x @ (w_a + delta_a1).T + b_a) @ w_b.T
            torch.testing.assert_close(peft_copy(x), expected_y1, rtol=1e-5, atol=1e-5)
            # Original model untouched!
            torch.testing.assert_close(peft_model(x), expected_y2, rtol=1e-5, atol=1e-5)

        clear_cartridge_row_scales(peft_copy)
        self.assertEqual(len(copy_proj_a._forward_hooks), 0)
        self.assertEqual(len(proj_a_mod._forward_hooks), 1)
        clear_cartridge_row_scales(peft_model)
        self.assertEqual(len(proj_a_mod._forward_hooks), 0)

        # 3. Negative non-singular s_eff and singular s_eff in apply_cartridge_to_model.
        cart_rs = TraitCartridge(
            name="rs15",
            layers={
                "proj_a": CartridgeLayer(
                    "proj_a",
                    l_a1.lora_A,
                    l_a1.lora_B,
                    scaling=1.0,
                    row_scale=torch.full((16,), 1.5),
                )
            },
        )
        # strength=-3.0 -> s_eff = -0.5 (valid, exact!)
        apply_cartridge_to_model(peft_model, cart_rs, strength=-3.0)
        delta_rs = cart_rs.effective_delta("proj_a", base_weight=w_a)
        with torch.no_grad():
            expected_neg = (x @ (w_a - 3.0 * delta_rs).T + b_a) @ w_b.T
            torch.testing.assert_close(
                peft_model(x), expected_neg, rtol=1e-5, atol=1e-5
            )
        # strength=-2.0 -> s_eff = 0.0 while t*s = -3.0 (singular -> raises ValueError!)
        with self.assertRaisesRegex(ValueError, "singular"):
            apply_cartridge_to_model(peft_model, cart_rs, strength=-2.0)

        # Wrapper clear_cartridge_row_scales removes wrapper hooks too.
        wrapper = _FakeHeathenModelWrapper(peft_model)
        apply_cartridge_to_model(wrapper, cart1, strength=1.0)
        self.assertEqual(len(proj_a_mod._forward_hooks), 1)
        clear_cartridge_row_scales(wrapper)
        self.assertEqual(len(proj_a_mod._forward_hooks), 0)
        self.assertEqual(wrapper.get_active_row_scales(), {})


class _TinyDecoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 8)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.proj(hidden_states)


class _TinyDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyDecoderLayer()])

    def forward(self, x: Tensor) -> Tensor:
        for layer in cast(nn.ModuleList, self.model.layers):
            x = layer(x)
        return x


class GatedDeltaInteropTests(unittest.TestCase):
    MODULE = "model.layers.0.proj"

    def _spec(self, row_scale: Tensor | None) -> GatedDeltaSpec:
        gen = torch.Generator().manual_seed(5)
        return GatedDeltaSpec(
            self.MODULE,
            0,
            torch.randn(2, 8, generator=gen),
            torch.randn(8, 2, generator=gen),
            0.3,
            row_scale=row_scale,
        )

    def test_gated_delta_round_trip_is_lossless(self) -> None:
        for row_scale in (None, torch.ones(8), torch.linspace(0.7, 1.3, 8)):
            with self.subTest(row_scale=row_scale):
                spec = self._spec(row_scale)
                layer = cartridge_layer_from_gated_delta(spec)
                back = gated_delta_from_cartridge_layer(layer)
                self.assertEqual(
                    (back.module_name, back.layer_index, back.scaling),
                    (spec.module_name, spec.layer_index, spec.scaling),
                )
                self.assertTrue(torch.equal(back.lora_a, spec.lora_a))
                self.assertTrue(torch.equal(back.lora_b, spec.lora_b))
                self.assertEqual(back.lora_a.dtype, spec.lora_a.dtype)
                if row_scale is None:
                    self.assertIsNone(back.row_scale)
                else:
                    assert back.row_scale is not None
                    self.assertTrue(torch.equal(back.row_scale, row_scale))
                # The copies don't alias the source.
                layer.lora_A.zero_()
                self.assertTrue(spec.lora_a.any())
                self.assertTrue(back.lora_a.any())

        layer = _make_layer("proj", 4, 4)
        with self.assertRaisesRegex(ValueError, "layer_index"):
            gated_delta_from_cartridge_layer(layer)
        for invalid in (-1, True, 0.5, 3.0):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "layer_index"),
            ):
                gated_delta_from_cartridge_layer(layer, layer_index=cast(Any, invalid))
        self.assertEqual(
            gated_delta_from_cartridge_layer(layer, layer_index=3).layer_index, 3
        )
        expert = _make_layer("model.layers.7.mlp.experts.2.down_proj", 4, 4)
        self.assertEqual(gated_delta_from_cartridge_layer(expert).layer_index, 7)

    def test_extract_uses_controller_owned_edits(self) -> None:
        spec = self._spec(torch.linspace(0.7, 1.3, 8))
        for standalone in (False, True):
            for sensor in (False, True):
                with self.subTest(standalone=standalone, sensor=sensor):
                    torch.manual_seed(3)
                    base = _TinyDecoder()
                    x = torch.randn(1, 4, 8)
                    linear = cast(nn.Linear, base.get_submodule("model.layers.0.proj"))
                    weight = linear.weight.detach().clone()
                    bias = linear.bias.detach().clone()
                    peft_model = get_peft_model(
                        cast(Any, base),
                        LoraConfig(r=2, lora_alpha=2, target_modules=["proj"]),
                    )
                    mod = cast(
                        Any, peft_model.get_submodule(f"base_model.model.{self.MODULE}")
                    )
                    with torch.no_grad():
                        mod.lora_A["default"].weight.copy_(spec.lora_a)
                        mod.lora_B["default"].weight.copy_(
                            torch.zeros(8, 2)
                            if standalone
                            else spec.scaling * spec.lora_b
                        )
                    # The gate is saturated for every token: the probe's bias is large.
                    controller = ConditionalGateController(
                        {0: torch.ones(8)},
                        threshold=0.1,
                        temperature=0.01,
                        deadzone=0.05,
                        gate_scorer="linear_probe",
                        probe_biases={0: 1000.0},
                        gate_mode="sensor" if sensor else "per_layer",
                        row_scales={self.MODULE: cast(Tensor, spec.row_scale)},
                        deltas={self.MODULE: spec} if standalone else None,
                    )
                    with controller.attach(cast(Any, peft_model)):
                        extracted = extract_cartridge_from_model(
                            peft_model, name="gated"
                        )
                        with torch.no_grad():
                            live = peft_model(x)
                        additive = extract_cartridge_from_model(
                            peft_model, name="additive", include_row_scales=False
                        )
                    delta = extracted.effective_delta(self.MODULE, weight)
                    torch.testing.assert_close(
                        live, x @ (weight + delta).T + bias, rtol=1e-5, atol=1e-5
                    )
                    self.assertIsNone(additive.layers[self.MODULE].row_scale)

                    # A detached controller only counts when passed explicitly.
                    detached = extract_cartridge_from_model(peft_model, name="off")
                    self.assertTrue(
                        self.MODULE not in detached.layers
                        or detached.layers[self.MODULE].row_scale is None
                    )
                    explicit = extract_cartridge_from_model(
                        peft_model, name="explicit", gate_controller=controller
                    )
                    torch.testing.assert_close(
                        explicit.effective_delta(self.MODULE, weight), delta
                    )


if __name__ == "__main__":
    unittest.main()
