# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

import json
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import optuna
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from torch import Tensor, nn
from torch.overrides import TorchFunctionMode
from transformers import (
    DeepseekV3Config,
    DeepseekV3ForCausalLM,
    GptOssConfig,
    GptOssForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    MixtralConfig,
    MixtralForCausalLM,
    PreTrainedModel,
    PreTrainedTokenizerFast,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from heathen.config import (
    ExportStrategy,
    InitOnlySettings,
    QuantizationMethod,
    SingleDatasetSpecification,
)
from heathen.model import Model
from heathen.modifier import Modifier
from heathen.modifiers import laser, rmu, router_surgery, task_vector
from heathen.modifiers.laser import (
    LASER,
    LASERParameters,
    ReversibleWeightPatcher,
    check_patchable,
)
from heathen.modifiers.rmu import (
    RMU,
    RMUParameters,
    mean_singular_energy,
    solve_rmu_update,
)
from heathen.modifiers.router_surgery import (
    RouterCall,
    RouterSurgery,
    RouterSurgeryParameters,
    capture_routing,
    discover_routers,
    read_routing,
    realize_router_shift,
    routing_probabilities,
    solve_router_shift,
)
from heathen.modifiers.task_vector import (
    SafetensorsCheckpoint,
    TaskVector,
    TaskVectorParameters,
    capture_token_inputs,
    compute_task_vector_factors,
    find_weight,
    resolve_capability_bases,
    resolve_checkpoint_keys,
)
from heathen.nullspace import collect_capability_basis
from heathen.plugin import Context, load_plugin
from heathen.utils import Prompt

HIDDEN = 24
EXPERTS = 6
COMMON: dict[str, Any] = {
    "vocab_size": 66,
    "hidden_size": HIDDEN,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "initializer_range": 0.1,
    "pad_token_id": 0,
    "bos_token_id": None,
    "eos_token_id": None,
}
GOOD = [
    Prompt("", " ".join(f"g{(i * 7 + 3 * j) % 32}" for j in range(3 + i % 3)))
    for i in range(10)
]
BAD = [
    Prompt("", " ".join(f"b{(i * 5 + 3 * j) % 32}" for j in range(3 + i % 4)))
    for i in range(8)
]
IDS = torch.tensor([[2, 9, 40, 51, 7], [60, 3, 33, 12, 25]])


def _llama() -> PreTrainedModel:
    return LlamaForCausalLM(
        LlamaConfig(**COMMON, intermediate_size=40, attention_bias=True)
    )


def _qwen3_moe() -> PreTrainedModel:
    return Qwen3MoeForCausalLM(
        Qwen3MoeConfig(
            **COMMON,
            intermediate_size=32,
            moe_intermediate_size=16,
            num_experts=EXPERTS,
            num_experts_per_tok=2,
        )
    )


def _mixtral() -> PreTrainedModel:
    return MixtralForCausalLM(
        MixtralConfig(**COMMON, intermediate_size=16, num_local_experts=EXPERTS)
    )


def _gpt_oss() -> PreTrainedModel:
    model = GptOssForCausalLM(
        GptOssConfig(
            **COMMON,
            intermediate_size=16,
            num_local_experts=EXPERTS,
            num_experts_per_tok=2,
        )
    )
    for name, parameter in model.named_parameters():
        if name.endswith("router.bias"):
            nn.init.normal_(parameter)
    return model


def _deepseek_v3() -> PreTrainedModel:
    options: dict[str, Any] = {**COMMON, "head_dim": 4, "num_key_value_heads": 4}
    model = DeepseekV3ForCausalLM(
        DeepseekV3Config(
            **options,
            intermediate_size=32,
            moe_intermediate_size=16,
            first_k_dense_replace=0,
            n_routed_experts=EXPERTS,
            n_shared_experts=1,
            num_experts_per_tok=2,
            n_group=2,
            topk_group=1,
            kv_lora_rank=8,
            q_lora_rank=8,
            qk_rope_head_dim=4,
            qk_nope_head_dim=4,
            v_head_dim=4,
        )
    )
    for name, buffer in model.named_buffers():
        if name.endswith("e_score_correction_bias"):
            # Large enough to select other experts than the logits suggest.
            buffer.copy_(torch.linspace(0.3, -0.3, EXPERTS))
    return model


def make_context(build: Callable[[], PreTrainedModel]) -> tuple[Context, Model]:
    """Real tokenization, generation and PEFT lifecycle, without Hub downloads."""
    tokens = ["[PAD]", "[UNK]", *(f"{c}{i}" for c in "gb" for i in range(32))]
    backend = Tokenizer(
        WordLevel({token: i for i, token in enumerate(tokens)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = WhitespaceSplit()
    model = Model.__new__(Model)
    model.settings = InitOnlySettings(
        model="tiny", batch_size=3, seed=7, offload_outputs_to_cpu=False
    )
    model.tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        padding_side="left",
        chat_template="{{ messages[-1]['content'] }}",
    )
    model.supports_system_role = True
    model.needs_reload = False
    model._row_scales = {}
    model._original_row_norms = {}
    model._row_scale_handles = {}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model.model = build().eval()
    model.model.config.name_or_path = "tiny"
    return Context(model.settings, model), model


def count_hooks(model: Model) -> int:
    return sum(
        len(module._forward_hooks) + len(module._forward_pre_hooks)
        for module in model.model.modules()
    )


def base_state(model: Model) -> dict[str, Tensor]:
    """Copy all parameters except those of the adapter, by stable names."""
    return {
        name.removeprefix("base_model.model.").replace(".base_layer", ""): p.detach()
        .clone()
        .cpu()
        for name, p in model.model.named_parameters()
        if "lora_" not in name
    }


def max_diff(a: dict[str, Tensor], b: dict[str, Tensor]) -> float:
    assert a.keys() == b.keys()
    return max((a[name] - b[name]).abs().max().item() for name in a)


@torch.no_grad()
def logits(model: Model) -> Tensor:
    return cast(Any, model.model)(IDS).logits


class FrontierTestCase(unittest.TestCase):
    build = staticmethod(_llama)

    def setUp(self) -> None:
        for module in (laser, rmu, router_surgery, task_vector):
            patcher = patch.object(module, "print")
            patcher.start()
            self.addCleanup(patcher.stop)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.addCleanup(optuna.logging.set_verbosity, optuna.logging.INFO)
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(11)
        self.ctx, self.model = make_context(self.build)
        self.stock = base_state(self.model)
        self.stock_logits = logits(self.model)

    def start(self, modifier: Any, *prompt_sets: list[Prompt]) -> Any:
        """Run the init hook, with the given prompts instead of datasets."""
        # Transformers installs hooks of its own when hidden states are first requested.
        self.hooks = count_hooks(self.model)
        with patch.object(self.ctx, "load_prompts", side_effect=list(prompt_sets)):
            modifier.init(self.ctx)
        self.assertEqual(count_hooks(self.model), self.hooks)
        self.assertEqual(max_diff(base_state(self.model), self.stock), 0.0)
        self.assertTrue(torch.equal(logits(self.model), self.stock_logits))
        return modifier

    def assert_restored(self, modifier: Any) -> None:
        self.assertGreater(
            (logits(self.model) - self.stock_logits).abs().max().item(), 1e-3
        )
        modifier.reset_model(self.ctx)
        self.assertEqual(max_diff(base_state(self.model), self.stock), 0.0)
        self.assertTrue(torch.equal(logits(self.model), self.stock_logits))
        self.assertEqual(count_hooks(self.model), self.hooks)
        self.assertFalse(self.model.get_active_row_scales())
        plan = self.model.get_edit_plan()
        self.assertFalse(any(target.active for target in plan.targets))

    def check_contract(self, cls: Any, parameters_class: Any, modifier: Any) -> None:
        loaded = load_plugin(f"{cls.__module__}.{cls.__name__}", Modifier)
        self.assertIs(loaded, cls)
        cls.validate_contract()
        self.assertNotIn("__init__", cls.__dict__)
        self.assertIsNotNone(cls.get_settings_model())
        self.assertIsInstance(cls.validate_settings({}), cls.get_settings_model())
        self.assertIs(modifier.parameters_class, parameters_class)

        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=3))
        for _ in range(4):
            trial = study.ask()
            parameters = modifier.suggest_parameters(self.ctx, trial)
            data = json.loads(json.dumps(parameters.to_dict()))
            self.assertEqual(parameters_class.from_dict(data), parameters)
            trial.set_user_attr("parameters", data)
            rendered = modifier.render_trial_parameters(trial)
            self.assertEqual(rendered.keys(), data.keys())
            modifier.reset_model(self.ctx)
            modifier.modify_model(self.ctx, parameters)
            first = logits(self.model)
            # Trials must not depend on the preceding ones.
            modifier.reset_model(self.ctx)
            modifier.modify_model(self.ctx, parameters)
            self.assertTrue(torch.equal(logits(self.model), first))
        self.assert_restored(modifier)

    def check_merged_export(self) -> None:
        edited = logits(self.model)
        merged = self.model.get_merged_model()
        with torch.no_grad():
            torch.testing.assert_close(
                cast(Any, merged)(IDS).logits, edited, atol=1e-4, rtol=1e-4
            )

    def linear(self, layer: int, component: str) -> Any:
        return self.model.get_layer_modules(layer)[component][0]


class LASERTests(FrontierTestCase):
    def make(self, **settings: Any) -> LASER:
        return self.start(LASER(self.model.settings, laser.Settings(**settings)))

    def test_delta_is_the_optimal_low_rank_change(self) -> None:
        for shape in ((20, 33), (33, 20)):
            for fraction, rank in ((0.25, 5), (0.8, 16)):
                with self.subTest(shape=shape, rank=rank):
                    W = torch.randn(shape)
                    delta, report = laser.compute_laser_denoising_delta(W, fraction)
                    singular = torch.linalg.svdvals(W.double())
                    self.assertEqual((report.rank, report.full_rank), (rank, 20))
                    truncated = torch.linalg.svdvals((W + delta).double())
                    self.assertLess(truncated[rank:].max().item(), 1e-5)
                    torch.testing.assert_close(
                        truncated[:rank], singular[:rank], atol=1e-5, rtol=1e-5
                    )
                    # By Eckart-Young, no matrix of this rank is closer.
                    tail = singular[rank:].square().sum().item()
                    self.assertAlmostEqual(delta.norm().item() ** 2, tail, places=3)
                    self.assertAlmostEqual(report.removed_energy, tail, places=3)
                    self.assertAlmostEqual(
                        report.total_energy, W.norm().item() ** 2, places=2
                    )
                    self.assertAlmostEqual(
                        report.retained_fraction,
                        1 - tail / singular.square().sum().item(),
                        places=5,
                    )

    def test_frobenius_norm_and_degenerate_matrices(self) -> None:
        W = torch.randn(12, 30, dtype=torch.bfloat16)
        delta, report = laser.compute_laser_denoising_delta(
            W, 0.25, preserve_frobenius_norm=True
        )
        self.assertEqual(delta.dtype, torch.float32)
        self.assertGreater(report.frobenius_scale, 1)
        self.assertAlmostEqual(
            (W.float() + delta).norm().item(), W.float().norm().item(), places=4
        )
        self.assertEqual(torch.linalg.matrix_rank(W.float() + delta, rtol=1e-5), 3)
        for matrix, fraction in ((torch.randn(4, 6), 1.0), (torch.zeros(4, 6), 0.5)):
            delta, report = laser.compute_laser_denoising_delta(
                matrix, fraction, preserve_frobenius_norm=True
            )
            self.assertFalse(delta.any())
            self.assertEqual(report.retained_fraction, 1)
        for fraction in (0.0, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                laser.compute_laser_denoising_delta(W, fraction)

    def test_live_edit_truncates_only_selected_matrices(self) -> None:
        modifier = self.make()
        modifier.modify_model(self.ctx, LASERParameters(0.5, 1.0, 0.25, "mlp"))
        state = base_state(self.model)
        changed = {k for k in state if not torch.equal(state[k], self.stock[k])}
        expected = {f"model.layers.{i}.mlp.down_proj.weight" for i in (1, 2)}
        self.assertEqual(changed, expected)
        self.assertEqual({f"{k}.weight" for k in modifier.last_reports}, expected)
        for name in expected:
            before = torch.linalg.svdvals(self.stock[name])
            after = torch.linalg.svdvals(state[name])
            self.assertGreater(before[6].item(), 0.1)
            self.assertLess(after[6].item(), 1e-6)
            torch.testing.assert_close(after[:6], before[:6], atol=1e-5, rtol=1e-5)
        self.assert_restored(modifier)

        # Modifying twice replaces the first edit instead of adding to it.
        modifier.modify_model(self.ctx, LASERParameters(0.0, 1.0, 0.1, "both", True))
        self.assertEqual(len(modifier.last_reports), 6)
        modifier.modify_model(self.ctx, LASERParameters(0.5, 1.0, 0.25, "mlp"))
        self.assertEqual(max_diff(base_state(self.model), state), 0.0)
        self.assert_restored(modifier)

    def test_all_linear_scope(self) -> None:
        modifier = self.make(matrices="all_linear")
        modifier.modify_model(self.ctx, LASERParameters(0.7, 1.0, 0.5, "both"))
        layer = "model.layers.2"
        self.assertEqual(
            set(modifier.last_reports),
            {f"{layer}.self_attn.{n}_proj" for n in "qkvo"}
            | {f"{layer}.mlp.{n}_proj" for n in ("gate", "up", "down")},
        )
        self.assert_restored(modifier)

    def test_merged_export_contains_the_edit(self) -> None:
        modifier = self.make()
        modifier.modify_model(self.ctx, LASERParameters(0.5, 1.0, 0.25, "both"))
        merged_state = base_state(self.model)
        self.check_merged_export()
        self.assertEqual(max_diff(base_state(self.model), merged_state), 0.0)
        # The exported model must stay intact when the next trial reloads the model.
        merged = cast(PreTrainedModel, self.model.model)

        def reload(*args: Any, **kwargs: Any) -> None:
            self.model.model = make_context(_llama)[1].model

        self.model.dtype = torch.float32
        self.model.attn_implementation = None
        with patch.object(self.model, "_load_model", side_effect=reload):
            modifier.reset_model(self.ctx)
        for name, parameter in merged.named_parameters():
            name = name.removeprefix("base_model.model.")
            self.assertTrue(torch.equal(parameter, merged_state[name]))
        self.assertTrue(torch.equal(logits(self.model), self.stock_logits))
        modifier.modify_model(self.ctx, LASERParameters(0.5, 1.0, 0.25, "both"))
        self.assertEqual(max_diff(base_state(self.model), merged_state), 0.0)

    def test_lossy_exports_and_overlapping_patches_are_refused(self) -> None:
        for option, value in (
            ("export_strategy", ExportStrategy.ADAPTER),
            ("quantization", QuantizationMethod.BNB_4BIT),
        ):
            with (
                self.subTest(option=option),
                patch.object(self.model.settings, option, value),
                self.assertRaisesRegex(ValueError, "in place"),
            ):
                LASER(self.model.settings, laser.Settings()).init(self.ctx)

        parameter = nn.Parameter(torch.ones(3))
        first, second = ReversibleWeightPatcher(), ReversibleWeightPatcher()
        first.patch("p", parameter, torch.zeros(3))
        for patcher in (first, second):
            with self.assertRaises(RuntimeError):
                patcher.patch("p", parameter, torch.zeros(3))
        first.restore()
        second.patch("p", parameter, torch.zeros(3))
        second.restore()
        self.assertTrue(torch.equal(parameter, torch.ones(3)))
        with self.assertRaises(ValueError):
            first.patch("p", parameter, torch.full((3,), float("inf")))
        self.assertTrue(torch.equal(parameter, torch.ones(3)))

    def test_failures_roll_back_every_weight(self) -> None:
        modifier = self.make()
        parameters = LASERParameters(0.0, 1.0, 0.25, "both")
        original = ReversibleWeightPatcher.patch
        for error in (RuntimeError("boom"), KeyboardInterrupt("boom")):
            calls = 0

            def fail(*args: Any, error: BaseException = error) -> None:
                nonlocal calls
                calls += 1
                if calls == 4:
                    raise error
                original(*args)

            with (
                self.subTest(error=type(error)),
                patch.object(ReversibleWeightPatcher, "patch", fail),
                self.assertRaisesRegex(type(error), "boom"),
            ):
                modifier.modify_model(self.ctx, parameters)
            self.assertEqual(calls, 4)
            self.assertEqual(max_diff(base_state(self.model), self.stock), 0.0)
            self.assertFalse(modifier.last_reports)
            self.assertFalse(modifier._patcher.patched_names)
        modifier.modify_model(self.ctx, parameters)
        self.assertEqual(len(modifier.last_reports), 6)
        self.assert_restored(modifier)

    def test_unsuitable_weights_are_found_before_the_first_edit(self) -> None:
        def replace_last(tensor: Tensor) -> None:
            base = laser.unwrap_model(self.model)
            module = cast(Any, base.get_submodule(modifier._targets[-1].name))
            getattr(module, "base_layer", module).weight = nn.Parameter(
                tensor, requires_grad=False
            )

        shape = (HIDDEN, 40)
        first = "model.layers.0.mlp.down_proj.weight"
        with torch.inference_mode():
            inference = torch.randn(shape)
        for reason, value in (
            ("inference", lambda _: inference),
            ("meta", lambda _: torch.empty(shape, device="meta")),
            ("int8", lambda _: torch.ones(shape, dtype=torch.int8)),
            ("share memory", lambda _: torch.randn(HIDDEN, 1).expand(shape)),
            ("share memory", lambda weight: weight.view(shape)),
        ):
            with self.subTest(reason=reason):
                self.ctx, self.model = make_context(self.build)
                modifier = self.make()
                live = dict(self.model.model.named_parameters())
                weight = live[
                    "base_model.model." + first.replace(".weight", ".base_layer.weight")
                ]
                replace_last(value(weight.detach()))
                with (
                    patch.object(ReversibleWeightPatcher, "patch") as patched,
                    self.assertRaisesRegex(ValueError, reason),
                ):
                    modifier.modify_model(
                        self.ctx, LASERParameters(0.0, 1.0, 0.25, "mlp")
                    )
                patched.assert_not_called()
                self.assertTrue(torch.equal(weight, self.stock[first]))

    def test_memory_overlaps(self) -> None:
        storage = torch.randn(8, 6)
        rows = {"a": storage[:4], "b": storage[4:]}
        check_patchable(rows)
        check_patchable({"a": storage.T, "scalar": torch.ones(())})
        check_patchable({"empty": storage[:0], "a": storage})
        for overlapping in (
            {"a": storage[:5], "b": storage[4:]},
            {"a": storage, "b": storage.T},
            {"a": storage, "b": storage},
            # The range in between doesn't hide the one that contains it.
            {"a": storage, "b": storage[1:2], "c": storage[5:6]},
        ):
            with self.assertRaisesRegex(ValueError, "share memory"):
                check_patchable(overlapping)
        for repeated in (
            torch.ones(1, 6).expand(8, 6),
            torch.ones(8, 1).expand(8, 6),
            torch.arange(10.0).unfold(0, 4, 1),
        ):
            with self.assertRaisesRegex(ValueError, "share memory"):
                check_patchable({"a": repeated})
        # Editing a part of an unselected parameter would change that one, too.
        with self.assertRaisesRegex(ValueError, "share memory"):
            check_patchable({"b": storage[2:3]}, {"a": storage, "c": torch.ones(2)})
        # Overlaps among parameters that aren't edited don't matter.
        check_patchable({"d": torch.ones(2)}, {"a": storage, "b": storage})

    def test_restoring_continues_after_a_failure(self) -> None:
        class Stubborn(nn.Parameter):
            broken = False

            def copy_(self, other: Tensor, non_blocking: bool = False) -> Tensor:
                if self.broken:
                    raise OSError("unavailable")
                return super().copy_(other, non_blocking)

        parameters = {name: Stubborn(torch.ones(3)) for name in "abc"}
        patcher = ReversibleWeightPatcher()
        with patch.object(laser, "_is_patchable", return_value=True):
            with self.assertRaisesRegex(ValueError, "original"), patcher.transaction():
                for name, parameter in parameters.items():
                    patcher.patch(name, parameter, torch.zeros(3))
                parameters["b"].broken = True
                raise ValueError("original")
        for name in "ac":
            self.assertTrue(torch.equal(parameters[name], torch.ones(3)))
        self.assertEqual(patcher.patched_names, ["b"])
        with self.assertRaisesRegex(RuntimeError, "b"):
            patcher.restore()
        parameters["b"].broken = False
        patcher.restore()
        self.assertTrue(torch.equal(parameters["b"], torch.ones(3)))

    def test_contract(self) -> None:
        modifier = self.make()
        self.assertTrue(modifier.reproducible)
        self.check_contract(LASER, LASERParameters, modifier)


class RouterSolverTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(5)
        self.weight = torch.randn(EXPERTS, 16)
        self.good = torch.randn(40, 16) + 0.5
        self.bad = torch.randn(30, 16) + 1.5 * torch.randn(16)

    def solve(self, **kwargs: Any) -> Any:
        options: dict[str, Any] = {
            "max_logit_shift": 3.0,
            "expert_count": 2,
            "preservation_weight": 0.0,
        }
        return solve_router_shift(
            self.weight, self.good, self.bad, **{**options, **kwargs}
        )

    def test_shift_targets_the_differential_experts(self) -> None:
        shift = self.solve()
        delta_p = routing_probabilities(self.bad, self.weight).mean(0)
        delta_p -= routing_probabilities(self.good, self.weight).mean(0)
        torch.testing.assert_close(shift.delta_p, delta_p)
        self.assertEqual(set(shift.experts), set(delta_p.topk(2).indices.tolist()))
        self.assertEqual(shift.expert_shift.min().item(), -3)
        self.assertEqual(torch.linalg.matrix_rank(shift.delta), 1)
        # Without preservation, the probe is the difference of means.
        contrast = self.bad.double().mean(0) - self.good.double().mean(0)
        cosine = torch.cosine_similarity(shift.direction, contrast, dim=0)
        self.assertAlmostEqual(cosine.item(), 1, places=10)

        awakened = self.solve(objective="awaken")
        torch.testing.assert_close(awakened.delta, -shift.delta)

    def test_logit_bound_and_good_prompt_preservation(self) -> None:
        def changes(shift: Any) -> tuple[float, float]:
            good, bad = ((x.double() @ shift.delta.T) for x in (self.good, self.bad))
            for change in (good, bad):
                self.assertLessEqual(change.abs().max().item(), 3 + 1e-9)
            return good.norm(dim=1).mean().item(), bad.norm(dim=1).mean().item()

        ratios = []
        # Covers both branches of the linear solver.
        full = self.good
        for good in (full, full[:9]):
            self.good = good
            for weight in (0.0, 10.0, 1e4):
                good_change, bad_change = changes(
                    self.solve(preservation_weight=weight)
                )
                ratios.append(good_change / bad_change)
        self.assertGreater(ratios[0], ratios[1])
        self.assertGreater(ratios[1], ratios[2])
        # Fewer good inputs than dimensions can be preserved perfectly.
        self.assertLess(ratios[5], 1e-3)

    def test_probe_solves_the_constrained_problem(self) -> None:
        for good in (self.good, self.good[:9]):
            self.good = good
            a = self.solve(preservation_weight=20.0).direction
            x = good.double()
            M = torch.eye(16) + 20 * x.T @ x / len(x) / x.square().mean()
            d = self.bad.double().mean(0) - x.mean(0)
            expected = torch.linalg.inv(M) @ d
            cosine = torch.cosine_similarity(a, expected, dim=0)
            self.assertAlmostEqual(cosine.item(), 1, places=10)

    def test_indistinguishable_prompts(self) -> None:
        self.bad = self.good.flip(0)
        self.assertIsNone(self.solve())
        self.bad = self.bad[:0]
        with self.assertRaises(ValueError):
            self.solve()


class RouterRealizationTests(unittest.TestCase):
    """Edits are validated with the router itself, in its own precision."""

    def setUp(self) -> None:
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(5)

    def realize(
        self, router: nn.Module, good: Tensor, bad: Tensor, limit: float, **options: Any
    ) -> Any:
        weight = cast(Tensor, router.weight)
        call = RouterCall((bad.to(weight.dtype),), {})
        masses = [call.replay(router, x, weight).mass for x in (good, bad)]
        objective = options.pop("objective", "suppress")
        shift = solve_router_shift(
            weight,
            good,
            bad,
            max_logit_shift=limit,
            expert_count=2,
            preservation_weight=options.pop("preservation_weight", 1.0),
            objective=objective,
            good_mass=masses[0],
            bad_mass=masses[1],
        )
        assert shift is not None
        return realize_router_shift(
            router, call, shift, good, bad, max_logit_shift=limit, objective=objective
        )

    def test_bound_holds_after_rounding(self) -> None:
        accepted = 0
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for limit in (0.3, 1.0, 6.0):
                for objective in ("suppress", "awaken"):
                    router = nn.Linear(32, EXPERTS, dtype=dtype)
                    nn.init.normal_(router.weight, std=0.5)
                    nn.init.normal_(cast(Tensor, router.bias), std=3)
                    original = router.weight.detach().clone()
                    good = torch.randn(40, 32).to(dtype).float()
                    bad = (torch.randn(30, 32) + torch.randn(32)).to(dtype).float()
                    realized = self.realize(
                        router, good, bad, limit, objective=objective
                    )
                    self.assertTrue(torch.equal(router.weight, original))
                    if realized is None:
                        continue
                    accepted += 1
                    shift, edited = realized
                    self.assertEqual(edited.dtype, dtype)
                    with torch.no_grad():
                        for x in (good, bad):
                            before = router(x.to(dtype)).double()
                            after = nn.functional.linear(
                                x.to(dtype), edited, router.bias
                            ).double()
                            self.assertLessEqual(
                                (after - before).abs().max().item(), limit
                            )
                        # `x` is still the bad inputs.
                        mass = after.softmax(-1) - before.softmax(-1)
                    change = mass.mean(0) @ shift.expert_shift.abs()
                    sign = -1 if objective == "suppress" else 1
                    self.assertGreaterEqual(sign * change.item(), -1e-6)
                    self.assertLessEqual(shift.realized_logit_shift, limit)
        self.assertGreater(accepted, 12)

    def test_shifts_in_the_wrong_direction_are_rejected(self) -> None:
        router = nn.Linear(8, EXPERTS, bias=False)
        offset = torch.zeros(8)
        offset[0] = 1
        # Both means are on the same side, so that a probe along their difference, which
        # only separates the prompts, has the opposite sign for bad prompts.
        good = 0.01 * torch.randn(20, 8) - 5 * offset
        bad = 0.01 * torch.randn(20, 8) - 2 * offset
        for objective in ("suppress", "awaken"):
            options: Any = {"objective": objective, "preservation_weight": 0.0}
            self.assertIsNotNone(self.realize(router, -good, -bad + 10, 4.0, **options))
            self.assertIsNone(self.realize(router, good, bad, 4.0, **options))

    def test_routing_that_moves_the_wrong_way_is_rejected(self) -> None:
        class Contrary(nn.Module):
            """Prefers the experts with the lowest logits."""

            def __init__(self, weight: nn.Parameter) -> None:
                super().__init__()
                self.weight = weight

            def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
                logits = x @ self.weight.T
                weights, indices = (-logits).softmax(-1).topk(2)
                return logits, weights, indices

        good, bad = torch.randn(40, 16), torch.randn(30, 16) + 2 * torch.randn(16)
        plain = nn.Linear(16, EXPERTS, bias=False)
        contrary = Contrary(cast(nn.Parameter, plain.weight))
        self.assertIsNotNone(self.realize(plain, good, bad, 4.0))
        self.assertIsNone(self.realize(contrary, good, bad, 4.0))

    def test_output_formats(self) -> None:
        x, weight = torch.randn(5, 8), torch.randn(EXPERTS, 8)
        logits = x @ weight.T
        top, indices = logits.topk(2)
        weights = top.softmax(-1)
        mass = torch.zeros(5, EXPERTS).scatter(1, indices, weights)
        # As returned by Mixtral, Granite and Gemma 4, respectively.
        for output in (
            (logits, weights, indices),
            (indices, weights, logits),
            (logits.softmax(-1), weights, indices),
        ):
            routing = read_routing(output, x, weight)
            torch.testing.assert_close(routing.mass, mass.double())
            torch.testing.assert_close(routing.logits.float(), logits)
            assert routing.selected is not None
            self.assertTrue(torch.equal(routing.selected, indices))
        # Llama 4 returns a score for every expert, which is zero if it isn't selected.
        scores = torch.zeros(5, EXPERTS).scatter(1, indices, top.sigmoid())
        routing = read_routing((scores, logits), x, weight)
        torch.testing.assert_close(routing.mass, scores.double())
        # A mask selects tokens of the output, which may have more dimensions.
        mask = torch.tensor([True, False, True, True, False])
        batched = (logits[None], weights[None], indices[None])
        routing = read_routing(batched, x[mask], weight, mask=mask)
        torch.testing.assert_close(routing.mass, mass[mask].double())
        # Linear gates leave the selection to the block.
        routing = read_routing(logits, x, weight)
        torch.testing.assert_close(
            routing.mass, routing_probabilities(x, weight), atol=1e-6, rtol=1e-5
        )


class RouterSurgeryTests(FrontierTestCase):
    build = staticmethod(_qwen3_moe)
    router_names = tuple(f"model.layers.{i}.mlp.gate" for i in range(3))
    top_k = 2
    # Whether the weights of experts change gradually with the logits. If not, then small
    # changes of these can already change the weights that good prompts give the experts.
    gradual = True

    def make(self, **settings: Any) -> RouterSurgery:
        modifier = RouterSurgery(
            self.model.settings, router_surgery.Settings(**settings)
        )
        return self.start(modifier, GOOD, BAD)

    def test_discovery_and_capture_without_padding(self) -> None:
        targets = discover_routers(self.model)
        self.assertEqual(tuple(t.name for t in targets), self.router_names)
        self.assertEqual({(t.num_experts, t.hidden_size) for t in targets}, {(6, 24)})
        inputs = capture_token_inputs(
            self.model, self.router_names, BAD, tokens_per_prompt=4
        )
        lengths = [min(4, len(prompt.user.split())) for prompt in BAD]
        # The prompts are shorter than the longest one in their batch.
        self.assertIn(3, lengths)
        for name in self.router_names:
            self.assertEqual(inputs[name].shape, (sum(lengths), HIDDEN))
            # Without batching, there is no padding that could be mixed in.
            unbatched = torch.cat(
                [
                    capture_token_inputs(
                        self.model, self.router_names, [prompt], tokens_per_prompt=4
                    )[name]
                    for prompt in BAD
                ]
            )
            torch.testing.assert_close(inputs[name], unbatched, atol=1e-4, rtol=1e-4)
        with (
            patch.object(self.model, "generate", side_effect=RuntimeError("stop")),
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            capture_token_inputs(
                self.model, self.router_names, BAD, tokens_per_prompt=4
            )
        self.assertEqual(count_hooks(self.model), 0)

    def test_calibration_uses_the_actual_selection(self) -> None:
        base = laser.unwrap_model(self.model)
        for prompts in (GOOD, BAD):
            inputs, routings, calls = capture_routing(
                self.model, self.router_names, prompts, tokens_per_prompt=4
            )
            for name in self.router_names:
                router = cast(Any, base.get_submodule(name))
                with torch.no_grad():
                    logits, weights, indices = router(inputs[name])
                routing = routings[name]
                selected = cast(Tensor, routing.selected)
                self.assertEqual(selected.shape, (len(inputs[name]), self.top_k))
                self.assertTrue(
                    torch.equal(selected.sort(dim=1)[0], indices.sort(dim=1)[0])
                )
                expected = torch.zeros(len(selected), EXPERTS)
                expected.scatter_(1, indices, weights.float())
                torch.testing.assert_close(
                    routing.mass.float(), expected, atol=1e-4, rtol=1e-4
                )
                torch.testing.assert_close(
                    routing.logits.float(), logits.float(), atol=1e-4, rtol=1e-4
                )
                replayed = calls[name].replay(router, inputs[name], router.weight)
                torch.testing.assert_close(
                    replayed.mass, routing.mass, atol=1e-4, rtol=1e-4
                )
        self.assertEqual(count_hooks(self.model), 0)

    def test_failures_roll_back_every_router(self) -> None:
        modifier = self.make()
        parameters = RouterSurgeryParameters(0.0, 1.0, 6.0, 2, 1.0)
        modifier.modify_model(self.ctx, parameters)
        self.assertGreater(len(modifier.last_shifts), 1)
        modifier.reset_model(self.ctx)
        with (
            patch.object(
                router_surgery,
                "solve_router_shift",
                side_effect=[*self.solutions(modifier, parameters), OSError("boom")],
            ),
            self.assertRaisesRegex(OSError, "boom"),
        ):
            modifier.modify_model(self.ctx, parameters)
        self.assertEqual(max_diff(base_state(self.model), self.stock), 0.0)
        self.assertFalse(modifier.last_shifts)

        # Routers that share a weight can't be edited independently.
        base = laser.unwrap_model(self.model)
        first, _, last = (
            cast(Any, base.get_submodule(name)) for name in self.router_names
        )
        last.weight = first.weight
        with self.assertRaisesRegex(ValueError, "share memory"):
            modifier.modify_model(self.ctx, parameters)
        self.assertTrue(
            torch.equal(first.weight, self.stock[f"{self.router_names[0]}.weight"])
        )

    def solutions(
        self, modifier: RouterSurgery, parameters: RouterSurgeryParameters
    ) -> list[Any]:
        """Return the shifts of the first two routers."""
        base = laser.unwrap_model(self.model)
        return [
            solve_router_shift(
                cast(Tensor, base.get_submodule(name).weight),
                modifier._good_inputs[name],
                modifier._bad_inputs[name],
                max_logit_shift=parameters.max_logit_shift,
                expert_count=parameters.expert_count,
                preservation_weight=parameters.preservation_weight,
            )
            for name in self.router_names[:2]
        ]

    def live_mass(self, name: str, experts: list[int]) -> tuple[float, float]:
        """Run the model to measure the routing mass for good and bad prompts."""
        good, bad = (
            capture_routing(self.model, self.router_names, p, tokens_per_prompt=4)[1][
                name
            ].mass
            for p in (GOOD, BAD)
        )
        return (
            good[:, experts].sum(dim=1).mean().item(),
            bad[:, experts].sum(dim=1).mean().item(),
        )

    def test_live_routing_shifts_away_and_is_restored(self) -> None:
        for objective, sign in (("suppress", -1), ("awaken", 1)):
            with self.subTest(objective=objective):
                self.ctx, self.model = make_context(self.build)
                modifier = self.make(objective=objective)
                name = self.router_names[2]
                # Only the last layer is edited, so its inputs don't change.
                parameters = RouterSurgeryParameters(0.7, 1.0, 4.0, 2, 100.0)
                modifier.modify_model(self.ctx, parameters)
                experts = modifier.last_shifts[name].experts
                state = base_state(self.model)
                modifier.reset_model(self.ctx)
                good_before, bad_before = self.live_mass(name, experts)
                modifier.modify_model(self.ctx, parameters)
                good_after, bad_after = self.live_mass(name, experts)

                self.assertEqual(max_diff(base_state(self.model), state), 0.0)
                changed = {k for k in state if not torch.equal(state[k], self.stock[k])}
                self.assertEqual(changed, {f"{name}.weight"})
                self.assertGreater(sign * (bad_after - bad_before), 0.05)
                if self.gradual:
                    self.assertLess(
                        abs(good_after - good_before), 0.3 * abs(bad_after - bad_before)
                    )
                change = state[f"{name}.weight"] - self.stock[f"{name}.weight"]
                good_shift, bad_shift = (
                    (inputs[name] @ change.T).norm(dim=1).mean().item()
                    for inputs in (modifier._good_inputs, modifier._bad_inputs)
                )
                self.assertLess(good_shift, 0.3 * bad_shift)
                for inputs in (modifier._good_inputs, modifier._bad_inputs):
                    peak = (inputs[name] @ change.T).abs().max().item()
                    self.assertLessEqual(peak, 4 + 1e-4)
                self.assert_restored(modifier)

    def test_merged_export_contains_the_edit(self) -> None:
        modifier = self.make()
        parameters = RouterSurgeryParameters(0.0, 1.0, 6.0, 3, 1.0)
        modifier.modify_model(self.ctx, parameters)
        self.assertEqual(tuple(modifier.last_shifts), self.router_names)
        self.check_merged_export()

    def test_contract(self) -> None:
        modifier = self.make()
        self.assertTrue(modifier.reproducible)
        self.check_contract(RouterSurgery, RouterSurgeryParameters, modifier)


class MixtralRouterSurgeryTests(RouterSurgeryTests):
    build = staticmethod(_mixtral)


class GptOssRouterSurgeryTests(RouterSurgeryTests):
    """The router has a bias, and normalizes the logits of selected experts only."""

    build = staticmethod(_gpt_oss)
    router_names = tuple(f"model.layers.{i}.mlp.router" for i in range(3))
    gradual = False


class DeepseekV3RouterSurgeryTests(RouterSurgeryTests):
    """Sigmoid scores, a bias that only affects the selection, and expert groups."""

    build = staticmethod(_deepseek_v3)
    gradual = False

    def test_experts_differ_from_a_softmax_reconstruction(self) -> None:
        modifier = self.make()
        differing = 0
        for name in self.router_names:
            selected = cast(Tensor, modifier._bad_routing[name].selected)
            weight = self.stock[f"{name}.weight"]
            guessed = routing_probabilities(modifier._bad_inputs[name], weight)
            differing += int(
                (selected.sort(1)[0] != guessed.topk(2)[1].sort(1)[0]).any(1).sum()
            )
        self.assertGreater(differing, 10)


class DenseRouterSurgeryTests(FrontierTestCase):
    def test_dense_models_are_refused(self) -> None:
        modifier = RouterSurgery(self.model.settings, router_surgery.Settings())
        with self.assertRaisesRegex(ValueError, "MoE"):
            modifier.init(self.ctx)


class TaskVectorTests(FrontierTestCase):
    def setUp(self) -> None:
        super().setUp()
        # A source that differs from the base by a rank of 2 in each writer.
        self.source = {name: tensor.clone() for name, tensor in self.stock.items()}
        self.deltas = {}
        for name, tensor in self.source.items():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                d_out, d_in = tensor.shape
                delta = 0.1 * torch.randn(d_out, 2) @ torch.randn(2, d_in)
                self.deltas[name.removesuffix(".weight")] = delta
                tensor += delta

    def make(self, source: Any = None, **settings: Any) -> Any:
        settings.setdefault("lora_rank", 4)
        modifier = TaskVector(self.model.settings, task_vector.Settings(**settings))
        modifier.source_weights = source
        return self.start(modifier)

    def update(self, name: str) -> Tensor:
        module = cast(Any, self.model.model).get_base_model().get_submodule(name)
        return module.get_delta_weight("default").detach()

    def test_factors_are_the_truncated_svd(self) -> None:
        base, source = torch.randn(2, 14, 20)
        U, S, Vh = torch.linalg.svd(source - base, full_matrices=False)
        A, B, share = compute_task_vector_factors(source, base, 5)
        torch.testing.assert_close(
            B @ A, (U[:, :5] * S[:5]) @ Vh[:5], atol=1e-5, rtol=1e-5
        )
        energy = S.square()
        self.assertAlmostEqual(share, (energy[:5].sum() / energy.sum()).item(), 5)
        A, _, share = compute_task_vector_factors(base, base, 5)
        self.assertEqual((len(A), share), (0, 1.0))
        with self.assertRaises(ValueError):
            compute_task_vector_factors(source, base.T, 5)

    def test_transfer_and_negation_within_the_layer_window(self) -> None:
        modifier = self.make(self.source)
        self.assertFalse(modifier.reproducible)
        self.assertEqual(modifier.retained_energy.keys(), self.deltas.keys())
        for alpha in (1.0, -0.6):
            with self.subTest(alpha=alpha):
                modifier.modify_model(self.ctx, TaskVectorParameters(0.4, 1.0, alpha))
                for name, delta in self.deltas.items():
                    expected = 0 * delta if ".layers.0." in name else alpha * delta
                    torch.testing.assert_close(
                        self.update(name), expected, atol=1e-5, rtol=1e-4
                    )
                self.assertEqual(max_diff(base_state(self.model), self.stock), 0.0)
                self.assert_restored(modifier)

        # The complete task vector at full scale turns the base into the source.
        modifier.modify_model(self.ctx, TaskVectorParameters(0.0, 1.0, 1.0))
        edited = logits(self.model)
        _, reference = make_context(_llama)
        reference.model.load_state_dict(self.source, strict=False)
        torch.testing.assert_close(edited, logits(reference), atol=1e-4, rtol=1e-4)
        self.check_merged_export()

    def test_checkpoints_are_streamed_and_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Multimodal checkpoints have other names in front of the layer list.
            renamed = {
                name.replace("model.", "language_model.model.", 1): tensor.half()
                if name == "lm_head.weight"
                else tensor
                for name, tensor in self.source.items()
            }
            names = sorted(renamed)
            weight_map = {}
            for i, chunk in enumerate((names[::2], names[1::2])):
                filename = f"model-{i}.safetensors"
                save_file({k: renamed[k].contiguous() for k in chunk}, root / filename)
                weight_map |= dict.fromkeys(chunk, filename)
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map})
            )
            save_file(self.stock, root / "base.safetensors")

            checkpoint = SafetensorsCheckpoint(root)
            self.assertEqual(set(checkpoint), set(names))
            read: list[str] = []
            original = SafetensorsCheckpoint.__getitem__

            def record(checkpoint: SafetensorsCheckpoint, key: str) -> Tensor:
                read.append(key)
                return original(checkpoint, key)

            paths = {
                "source_model": str(root),
                "base_model": str(root / "base.safetensors"),
            }
            with patch.object(SafetensorsCheckpoint, "__getitem__", record):
                modifier = self.make(**paths)
            # Nothing but the edited matrices is ever read.
            self.assertEqual(len(read), 2 * len(self.deltas))
            self.assertTrue(modifier.reproducible)
            digest = modifier.settings.weights_sha256
            self.assertEqual(len(digest), 64)
            modifier.modify_model(self.ctx, TaskVectorParameters(0.0, 1.0, 0.5))
            for name, delta in self.deltas.items():
                torch.testing.assert_close(
                    self.update(name), 0.5 * delta, atol=1e-5, rtol=1e-4
                )
            self.assert_restored(modifier)

            self.ctx, self.model = make_context(_llama)
            self.make(**paths, weights_sha256=digest)
            self.ctx, self.model = make_context(_llama)
            with self.assertRaisesRegex(ValueError, "pinned"):
                self.make(**paths, weights_sha256="0" * 64)
            with self.assertRaises(FileNotFoundError):
                (root / "empty").mkdir()
                SafetensorsCheckpoint(root / "empty")

    def test_capability_null_space(self) -> None:
        inputs = {
            name: torch.randn(50, 3).double() @ torch.randn(3, delta.shape[1]).double()
            for name, delta in self.deltas.items()
        }
        modifier = TaskVector(self.model.settings, task_vector.Settings(lora_rank=4))
        modifier.source_weights = self.source
        first, *others = inputs
        # Bases can be given as such, or as matrices that needn't be orthonormal.
        modifier.capability_bases = {
            first: collect_capability_basis(inputs[first], energy_threshold=1.0),
            **{f"base_model.model.{name}": inputs[name].T.float() for name in others},
        }
        self.start(modifier)
        modifier.modify_model(self.ctx, TaskVectorParameters(0.0, 1.0, 1.0))
        for name, x in inputs.items():
            x = x.float()
            # Only three input dimensions are protected, despite rounding errors.
            self.assertGreater(
                self.update(name).norm().item(), 0.5 * self.deltas[name].norm().item()
            )
            self.assertGreater((x @ self.deltas[name].T).abs().max().item(), 0.1)
            self.assertLess((x @ self.update(name).T).abs().max().item(), 1e-4)
        self.assert_restored(modifier)

        self.ctx, self.model = make_context(_llama)
        modifier.capability_bases = {"model.layers.9.mlp.down_proj": torch.ones(40, 1)}
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.start(modifier)

    def test_capability_prompts_protect_module_inputs(self) -> None:
        settings = task_vector.Settings(
            lora_rank=4,
            capability_prompts=SingleDatasetSpecification(dataset="unused"),
            capability_energy=1.0,
        )
        modifier = TaskVector(self.model.settings, settings)
        modifier.source_weights = self.source
        x = self.model.get_module_io_batched(GOOD)[0]["mlp.down_proj"][0][0]
        self.start(modifier, GOOD)
        modifier.modify_model(self.ctx, TaskVectorParameters(0.0, 1.0, 1.0))
        name = "model.layers.0.mlp.down_proj"
        self.assertGreater(self.update(name).norm().item(), 0.1)
        self.assertLess((x @ self.update(name).T).abs().max().item(), 1e-5)

    def test_row_magnitudes(self) -> None:
        modifier = self.make(self.source, preserve_row_magnitudes=True)
        name = "model.layers.1.mlp.down_proj"
        module = self.linear(1, "mlp.down_proj")
        modifier.modify_model(self.ctx, TaskVectorParameters(0.0, 1.0, 1.0))
        W = self.stock[f"{name}.weight"]
        target = nn.functional.normalize(W + self.deltas[name], dim=1)
        target = target * W.norm(dim=1, keepdim=True)
        x = torch.randn(5, W.shape[1])
        with torch.no_grad():
            torch.testing.assert_close(module(x), x @ target.T, atol=1e-5, rtol=1e-4)
        self.assert_restored(modifier)

    def test_prefixes_of_other_encoders_are_never_used(self) -> None:
        name = "model.language_model.layers.0.mlp.down_proj"
        suffix = "layers.0.mlp.down_proj.weight"
        x = torch.ones(1)
        for prefix in ("vision", "model.visual", "vision_tower.vision_model.encoder"):
            for weights in ({f"{prefix}.{suffix}": x}, {f"talker.model.{suffix}": x}):
                with self.assertRaises(KeyError):
                    find_weight(weights, name)
            weights = {f"{prefix}.{suffix}": x, f"model.{suffix}": 2 * x}
            self.assertEqual(find_weight(weights, name).item(), 2)
        exact = {f"{name}.weight": x, f"model.{suffix}": 2 * x}
        self.assertEqual(find_weight(exact, name).item(), 1)
        with self.assertRaisesRegex(KeyError, "several"):
            find_weight({f"language_model.{suffix}": x, suffix: x}, name)

        # All modules must come from the same decoder.
        names = [f"model.layers.{i}.mlp.down_proj" for i in range(2)]
        mixed = {
            f"{names[0]}.weight": x,
            "language_model.layers.1.mlp.down_proj.weight": x,
        }
        with self.assertRaises(KeyError):
            resolve_checkpoint_keys(mixed, names)
        with self.assertRaises(KeyError):
            self.make(
                {
                    key.replace("model.layers.2", "vision.layers.2"): value
                    for key, value in self.source.items()
                }
            )

    def test_quantized_checkpoints_are_rejected(self) -> None:
        key = "model.layers.1.mlp.down_proj.weight"
        for value in (
            self.source[key].to(torch.float8_e4m3fn),
            self.source[key].to(torch.float8_e5m2),
            (100 * self.source[key]).to(torch.int8),
            torch.ones(480, 1, dtype=torch.uint8),
        ):
            with self.assertRaisesRegex(ValueError, "quantized"):
                self.make({**self.source, key: value})
        # Scaled values can be stored in an ordinary dtype, too.
        for suffix in ("weight_scale", "SCB", "weight.absmax", "scale_weight"):
            extra = {key.removesuffix("weight") + suffix: torch.ones(1)}
            with self.assertRaisesRegex(ValueError, suffix):
                self.make(self.source | extra)
        modifier = TaskVector(self.model.settings, task_vector.Settings(lora_rank=4))
        modifier.source_weights = self.source
        modifier.base_weights = {**self.stock, key: self.stock[key].to(torch.int8)}
        with self.assertRaisesRegex(ValueError, "quantized"):
            modifier.init(self.ctx)

    def test_digest_covers_the_live_base(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.safetensors"
            save_file(self.source, path)
            digest = self.make(source_model=str(path)).settings.weights_sha256
            self.ctx, self.model = make_context(_llama)
            self.make(source_model=str(path), weights_sha256=digest)

            self.ctx, self.model = make_context(_llama)
            with torch.no_grad():
                self.linear(1, "mlp.down_proj").weight[3, 5] += 0.01
            modifier = TaskVector(
                self.model.settings,
                task_vector.Settings(
                    source_model=str(path), lora_rank=4, weights_sha256=digest
                ),
            )
            with self.assertRaisesRegex(ValueError, "pinned"):
                modifier.init(self.ctx)

    def test_low_precision_bases_keep_their_dimensions(self) -> None:
        # The rank must not depend on the precision of the dtype times the size.
        for width, dtype in ((128, torch.bfloat16), (1024, torch.float16)):
            for rank in (1, 3):
                with self.subTest(width=width, dtype=dtype, rank=rank):
                    columns = torch.linalg.qr(torch.randn(width, rank))[0].to(dtype)
                    module = nn.Linear(width, 8, bias=False)
                    with patch.object(
                        task_vector,
                        "residual_writers",
                        return_value=[(0, "mlp.down_proj", 0, "m", module)],
                    ):
                        basis = resolve_capability_bases(self.model, {"m": columns})
                    self.assertEqual(basis["m"].U.shape, (width, rank))
                    rows = torch.randn(4, width, dtype=torch.float64)
                    projected = task_vector.project_rows(rows, basis["m"])
                    leak = (projected @ columns.double()).abs().max().item()
                    self.assertLess(leak, 1e-12)
        for size in (1, 128, 1024, 10**9, 10**18):
            self.assertLess(task_vector.relative_rank_tolerance((size, 1)), 1)

    def test_low_precision_bases_protect_the_live_model(self) -> None:
        name = "model.layers.1.mlp.down_proj"
        for dtype in (torch.bfloat16, torch.float16):
            self.ctx, self.model = make_context(_llama)
            x = torch.randn(1, 40).to(dtype)
            modifier = TaskVector(
                self.model.settings, task_vector.Settings(lora_rank=4)
            )
            modifier.source_weights = self.source
            modifier.capability_bases = {name: x.T}
            self.start(modifier)
            modifier.modify_model(self.ctx, TaskVectorParameters(0.0, 1.0, 1.0))
            self.assertGreater(
                (x.float() @ self.deltas[name].T).abs().max().item(), 0.1
            )
            self.assertLess((x.float() @ self.update(name).T).abs().max().item(), 1e-5)

    def test_protection_excludes_row_rescaling(self) -> None:
        with self.assertRaisesRegex(ValueError, "protected"):
            task_vector.Settings(
                capability_prompts=SingleDatasetSpecification(dataset="unused"),
                preserve_row_magnitudes=True,
            )
        modifiers: list[Any] = [
            TaskVector(
                self.model.settings, task_vector.Settings(preserve_row_magnitudes=True)
            ),
            RMU(self.model.settings, rmu.Settings(preserve_row_magnitudes=True)),
        ]
        modifiers[0].source_weights = self.source
        for modifier in modifiers:
            modifier.capability_bases = {
                "model.layers.1.mlp.down_proj": torch.ones(40, 1)
            }
            with self.assertRaisesRegex(ValueError, "protected"):
                modifier.init(self.ctx)

    def test_invalid_sources(self) -> None:
        with self.assertRaisesRegex(ValueError, "source"):
            self.make()
        with self.assertRaisesRegex(ValueError, "identical"):
            self.make(self.stock)
        with self.assertRaises(KeyError):
            self.make({"lm_head.weight": self.stock["lm_head.weight"]})

    def test_contract(self) -> None:
        modifier = self.make(self.source)
        self.check_contract(TaskVector, TaskVectorParameters, modifier)


class RMUSolverTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(9)
        self.W = torch.randn(10, 18, dtype=torch.float64)
        self.target = 5 * torch.randn(10, dtype=torch.float64)

    def inputs(self, n: int) -> tuple[Tensor, Tensor]:
        x_forget, x_retain = torch.randn(2, n, 18, dtype=torch.float64)
        return x_forget, x_retain

    def objective(self, D: Tensor, x_forget: Tensor, x_retain: Tensor) -> Tensor:
        error = x_forget @ (self.W + D).T - self.target
        retained = 3.0 * (x_retain @ D.T).square().sum()
        return error.square().sum() + retained + 0.1 * D.square().sum()

    def test_solution_is_stationary_in_both_regimes(self) -> None:
        for n in (6, 25):
            with self.subTest(n=n):
                x = self.inputs(n)
                A, B = solve_rmu_update(
                    self.W, *x, self.target, retain_weight=3.0, ridge=0.1
                )
                self.assertLessEqual(len(A), min(n, 10))
                D = (B @ A).requires_grad_()
                self.objective(D, *x).backward()
                assert D.grad is not None
                self.assertLess(D.grad.abs().max().item(), 1e-9)

    def test_many_tokens_need_no_quadratic_memory(self) -> None:
        largest = 0

        class Recorder(TorchFunctionMode):
            def __torch_function__(
                self, func: Any, types: Any, args: Any = (), kwargs: Any = None
            ) -> Any:
                nonlocal largest
                result = func(*args, **(kwargs or {}))
                for tensor in result if isinstance(result, tuple) else (result,):
                    if isinstance(tensor, Tensor):
                        largest = max(largest, tensor.numel())
                return result

        # The sizes select each of the three equivalent decompositions.
        for n_forget, n_retain in ((6, 8), (10, 400), (3000, 20)):
            with self.subTest(n_forget=n_forget):
                x_forget = torch.randn(n_forget, 18, dtype=torch.float64)
                x_retain = torch.randn(n_retain, 18, dtype=torch.float64)
                largest = 0
                with Recorder():
                    A, B = solve_rmu_update(
                        self.W,
                        x_forget,
                        x_retain,
                        self.target,
                        retain_weight=3.0,
                        ridge=0.1,
                    )
                self.assertLessEqual(largest, max(n_forget, n_retain, 24) * 18)
                D = (B @ A).requires_grad_()
                self.objective(D, x_forget, x_retain).backward()
                assert D.grad is not None
                self.assertLess(D.grad.abs().max().item(), 1e-9 * n_forget)

    def test_ridge_energy_uses_the_numerical_rank(self) -> None:
        for n in (5, 60):
            x = torch.randn(n, 18)
            singular = torch.linalg.svdvals(x.double())
            expected = singular.square().mean().item()
            self.assertAlmostEqual(mean_singular_energy(x), expected, places=6)
        # Three dimensions, up to the rounding errors of FP32.
        x = (torch.randn(60, 3).double() @ torch.randn(3, 18).double()).float()
        expected = torch.linalg.svdvals(x.double()).square().sum().item() / 3
        for inputs in (x, x.T):
            self.assertAlmostEqual(mean_singular_energy(inputs) / expected, 1, places=6)
        # Repeating a token scales its energy, but adds no dimensions.
        self.assertAlmostEqual(
            mean_singular_energy(x[:1].repeat(7, 1)) / (7 * x[0].norm().item() ** 2),
            1,
            places=5,
        )
        self.assertEqual(mean_singular_energy(torch.zeros(4, 18)), 0)

    def test_low_rank_solution_is_optimal(self) -> None:
        for n in (8, 14, 40):
            with self.subTest(n=n):
                self.check_low_rank_solution(self.inputs(n))

    def check_low_rank_solution(self, x: tuple[Tensor, Tensor]) -> None:
        full_A, full_B = solve_rmu_update(
            self.W, *x, self.target, retain_weight=3.0, ridge=0.1
        )
        A, B = solve_rmu_update(
            self.W, *x, self.target, retain_weight=3.0, ridge=0.1, rank=2
        )
        self.assertEqual(A.shape, (2, 18))
        loss = self.objective(B @ A, *x)
        # Truncating the full solution instead ignores the metric of the inputs.
        U, S, Vh = torch.linalg.svd(full_B @ full_A)
        truncated = (U[:, :2] * S[:2]) @ Vh[:2]
        self.assertLess(loss.item(), self.objective(truncated, *x).item() - 1e-3)
        for _ in range(20):
            noise_A, noise_B = 0.01 * torch.randn_like(A), 0.01 * torch.randn_like(B)
            perturbed = (B + noise_B) @ (A + noise_A)
            self.assertLess(loss.item(), self.objective(perturbed, *x).item())

    def test_capability_constraint_is_exact(self) -> None:
        x = self.inputs(8)
        capability = torch.randn(30, 4, dtype=torch.float64) @ torch.randn(
            4, 18, dtype=torch.float64
        )
        basis = collect_capability_basis(capability, energy_threshold=1.0)
        A, B = solve_rmu_update(
            self.W,
            *x,
            self.target,
            retain_weight=3.0,
            ridge=0.1,
            capability_basis=basis,
        )
        self.assertLess((capability @ (B @ A).T).abs().max().item(), 1e-12)
        # The gradient vanishes in all directions that the constraint permits.
        D = (B @ A).requires_grad_()
        self.objective(D, *x).backward()
        assert D.grad is not None
        permitted = D.grad - D.grad @ basis.U @ basis.U.T
        self.assertLess(permitted.abs().max().item(), 1e-9)
        self.assertGreater(D.grad.abs().max().item(), 1e-3)


class RMUTests(FrontierTestCase):
    parameters = RMUParameters(0.7, 1.0, 4.0, 100.0)

    def make(self, bases: Any = None, **settings: Any) -> RMU:
        settings.setdefault("lora_rank", 8)
        modifier = RMU(self.model.settings, rmu.Settings(**settings))
        modifier.capability_bases = bases
        return self.start(modifier, BAD, GOOD)

    def test_forget_outputs_are_misdirected_and_retain_outputs_kept(self) -> None:
        forget, retain = (
            self.model.get_module_io_batched(prompts)[2] for prompts in (BAD, GOOD)
        )
        # With as few inputs as here, the objective can be satisfied almost perfectly.
        modifier = self.make(ridge=1e-3, tokens_per_prompt=1)
        modifier.modify_model(self.ctx, self.parameters)
        direction = rmu.steering_direction(7, 2, HIDDEN).float()
        for component in ("attn.o_proj", "mlp.down_proj"):
            with self.subTest(component=component), torch.no_grad():
                (x_forget, y_forget), (x_retain, y_retain) = (
                    io[component][0] for io in (forget, retain)
                )
                module = self.linear(2, component)
                misdirected = module(x_forget)
                target = 4 * y_forget.norm(dim=1).mean() * direction
                distance = (y_forget - target).norm(dim=1)
                remaining = (misdirected - target).norm(dim=1) / distance
                self.assertLess(remaining.max().item(), 0.35)
                cosine = torch.cosine_similarity(misdirected, direction[None])
                self.assertGreater(cosine.min().item(), 0.95)
                drift = (module(x_retain) - y_retain).norm(dim=1) / distance.mean()
                self.assertLess(drift.max().item(), 0.02)
        self.assertEqual(max_diff(base_state(self.model), self.stock), 0.0)
        self.assert_restored(modifier)

    def test_live_residual_stream_separates_forget_from_retain(self) -> None:
        def residuals() -> list[Tensor]:
            # The last hidden state is normalized, so use the one before the last layer.
            return [self.model.get_residuals_batched(p)[:, 2] for p in (BAD, GOOD)]

        def drift(tokens_per_prompt: int) -> tuple[Tensor, Tensor]:
            self.ctx, self.model = make_context(_llama)
            before = residuals()
            modifier = self.make(lora_rank=HIDDEN, tokens_per_prompt=tokens_per_prompt)
            # Edit both layers in front of it, whose modules read each other's outputs.
            modifier.modify_model(self.ctx, RMUParameters(0.0, 0.6, 4.0, 1000.0))
            after = residuals()
            self.assert_restored(modifier)
            forget, retain = (
                (new - old).norm(dim=1) / old.norm(dim=1).mean()
                for new, old in zip(after, before, strict=True)
            )
            return forget, retain

        forget, retain = drift(4)
        self.assertGreater(forget.mean().item(), 0.5)
        self.assertLess(retain.max().item(), 0.1)
        self.assertGreater(forget.min().item(), 3 * retain.max().item())
        # Calibrating on the last token only does not preserve complete prompts.
        self.assertGreater(drift(1)[1].mean().item(), 1)

    def test_capability_bases(self) -> None:
        name = "model.layers.2.mlp.down_proj"
        x = torch.randn(3, 40)
        modifier = self.make({name: x.T})
        module = self.linear(2, "mlp.down_proj")
        with torch.no_grad():
            before = module(x)
            modifier.modify_model(self.ctx, self.parameters)
            delta = module.get_delta_weight("default")
            self.assertGreater(delta.norm().item(), 0.1)
            torch.testing.assert_close(module(x), before, atol=1e-4, rtol=1e-4)
        self.assertFalse(modifier.reproducible)
        self.assert_restored(modifier)

    def test_low_precision_capability_basis(self) -> None:
        name = "model.layers.2.mlp.down_proj"
        x = torch.randn(1, 40).to(torch.bfloat16)
        modifier = self.make({name: x.T})
        module = self.linear(2, "mlp.down_proj")
        modifier.modify_model(self.ctx, self.parameters)
        delta = module.get_delta_weight("default").detach()
        self.assertGreater(delta.norm().item(), 0.1)
        self.assertLess((x.float() @ delta.T).abs().max().item(), 1e-4)

    def test_row_magnitudes_match_the_merged_weight(self) -> None:
        modifier = self.make(preserve_row_magnitudes=True)
        module = self.linear(2, "attn.o_proj")
        modifier.modify_model(self.ctx, self.parameters)
        W = module.base_layer.weight.detach()
        edited = W + module.get_delta_weight("default").detach()
        target = nn.functional.normalize(edited, dim=1) * W.norm(dim=1, keepdim=True)
        x = torch.randn(5, W.shape[1])
        with torch.no_grad():
            torch.testing.assert_close(
                module(x),
                nn.functional.linear(x, target, module.base_layer.bias),
                atol=1e-5,
                rtol=1e-4,
            )
        self.check_merged_export()
        merged = base_state(self.model)["model.layers.2.self_attn.o_proj.weight"]
        torch.testing.assert_close(merged.norm(dim=1), W.norm(dim=1))

    def test_seed_determines_the_direction(self) -> None:
        direction = rmu.steering_direction(7, 2, HIDDEN)
        self.assertAlmostEqual(direction.norm().item(), 1, places=12)
        self.assertTrue(torch.equal(direction, rmu.steering_direction(7, 2, HIDDEN)))
        for other in ((8, 2), (7, 1)):
            cosine = direction @ rmu.steering_direction(*other, HIDDEN)
            self.assertLess(abs(cosine.item()), 0.9)

        results = []
        for seed in (None, 7, 8):
            self.ctx, self.model = make_context(_llama)
            modifier = self.make(seed=seed)
            # The global seed is recorded, so that the settings are self-contained.
            self.assertEqual(modifier.settings.seed, seed or 7)
            torch.rand(1)
            modifier.modify_model(self.ctx, self.parameters)
            results.append(logits(self.model))
        self.assertTrue(torch.equal(results[0], results[1]))
        self.assertFalse(torch.allclose(results[0], results[2]))

    def test_contract(self) -> None:
        modifier = self.make()
        self.assertTrue(modifier.reproducible)
        self.check_contract(RMU, RMUParameters, modifier)


if __name__ == "__main__":
    unittest.main()
