# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

import unittest
from collections import UserDict
from typing import Any, cast
from unittest.mock import patch

import optuna
import torch
from peft.tuners.lora.layer import Linear
from torch import Tensor, nn
from transformers import BatchEncoding, LlamaConfig, LlamaForCausalLM

from heathen.config import InitOnlySettings
from heathen.model import Model
from heathen.modifier import Modifier
from heathen.modifiers import cascaded_ara
from heathen.modifiers.ara import ARA
from heathen.modifiers.ara import Parameters as ARAParameters
from heathen.modifiers.ara import Settings as ARASettings
from heathen.modifiers.ara_math import ARANumericalError, mean_distances_to_knn
from heathen.modifiers.cascaded_ara import (
    CascadedARA,
    NotStreamableError,
    Parameters,
    Settings,
)
from heathen.plugin import Context, load_plugin
from heathen.utils import Prompt

LAYERS = 3
HIDDEN = 32
HEADS = 4
O_PROJ = "model.layers.{}.self_attn.o_proj"
DOWN_PROJ = "model.layers.{}.mlp.down_proj"


class _Tokenizer:
    """Turns "3 1 4" into the tokens 3, 1, 4, and pads on the left like Heathen does."""

    pad_token_id = 0
    eos_token_id = None

    def apply_chat_template(self, chats: list[Any], **_: Any) -> list[str]:
        return [chat[-1]["content"] for chat in chats]

    def __call__(self, texts: list[str], **_: Any) -> BatchEncoding:
        rows = [[int(token) for token in text.split()] for text in texts]
        width = max(len(row) for row in rows)
        return BatchEncoding(
            {
                "input_ids": torch.tensor(
                    [[0] * (width - len(row)) + row for row in rows]
                ),
                "attention_mask": torch.tensor(
                    [[0] * (width - len(row)) + [1] * len(row) for row in rows]
                ),
            }
        )


def make_prompts(count: int, low: int, high: int, seed: int) -> list[Prompt]:
    generator = torch.Generator().manual_seed(seed)
    prompts = []
    for _ in range(count):
        # Prompts of different lengths ensure that the attention mask matters.
        length = int(torch.randint(3, 9, (1,), generator=generator))
        tokens = torch.randint(low, high, (length,), generator=generator)
        prompts.append(Prompt(system="", user=" ".join(map(str, tokens.tolist()))))
    return prompts


def make_model(seed: int = 7, mlp_bias: bool = True) -> Model:
    # Real PEFT and Model lifecycle, without Hub downloads.
    torch.manual_seed(seed)
    model = Model.__new__(Model)
    model.settings = InitOnlySettings(
        model="tiny",
        seed=7,
        batch_size=4,
        # Offloading runs the garbage collector for each batch, which is slow.
        offload_outputs_to_cpu=False,
    )
    model.needs_reload = False
    model.supports_system_role = True
    model.tokenizer = cast(Any, _Tokenizer())
    model._row_scales = {}
    model._original_row_norms = {}
    model._row_scale_handles = {}
    model.model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=HIDDEN,
            intermediate_size=48,
            num_hidden_layers=LAYERS,
            num_attention_heads=HEADS,
            num_key_value_heads=2,
            mlp_bias=mlp_bias,
            # Large enough for the layers to interact strongly.
            initializer_range=0.2,
            bos_token_id=None,
            eos_token_id=None,
            pad_token_id=0,
        )
    ).eval()
    model.model.config.name_or_path = "tiny"
    return model


GOOD = make_prompts(10, 1, 32, 1)
BAD = make_prompts(9, 32, 64, 2)
PARAMS: dict[str, Any] = {
    "start_layer_index": 0,
    "end_layer_index": LAYERS,
    "preserve_good_behavior_weight": 1.0,
    "steer_bad_behavior_weight": 0.2,
    "overcorrect_relative_weight": 0.3,
    "neighbor_count": 2,
}
FAST: dict[str, Any] = {"lora_rank": 4, "n_optimization_steps": 1, "max_iter": 8}


def initialize(modifier: Modifier[Any], model: Model) -> Context:
    ctx = Context(model.settings, model)
    with patch.object(ctx, "load_prompts", side_effect=[GOOD, BAD]):
        modifier.init(ctx)
    return ctx


def make_cascade(
    model: Model | None = None, /, **settings: Any
) -> tuple[CascadedARA, Model, Context]:
    model = make_model() if model is None else model
    cascade = CascadedARA(model.settings, Settings(**(FAST | settings)))
    return cascade, model, initialize(cascade, model)


def make_ara(model: Model, **settings: Any) -> tuple[ARA, Context]:
    ara = ARA(model.settings, ARASettings(warm_start=True, **(FAST | settings)))
    return ara, initialize(ara, model)


def effective_updates(model: Model) -> dict[str, Tensor]:
    """The change of each target's weights, including row scales."""
    scales = model.get_active_row_scales()
    result = {}
    for name, module in model.model.named_modules():
        if isinstance(module, Linear):
            weight = cast(Tensor, module.base_layer.weight).detach()
            edited = weight + module.get_delta_weight("default").detach()
            if name in scales:
                edited = edited * scales[name][:, None]
            result[name.removeprefix("base_model.model.")] = edited - weight
    return result


def get_target(model: Model, name: str) -> Linear:
    return cast(Linear, model.model.get_submodule(f"base_model.model.{name}"))


@torch.no_grad()
def final_hidden(model: Model, prompts: list[Prompt]) -> Tensor:
    """The last position's output of the last decoder layer."""
    outputs = []

    def hook(_module: Any, _inputs: Any, output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        outputs.append(hidden[:, -1].clone())

    handle = model.get_layers()[-1].register_forward_hook(hook)
    try:
        model.get_logits_batched(prompts)
    finally:
        handle.remove()
    return torch.cat(outputs)


def hook_count(model: Model) -> int:
    return sum(
        len(module._forward_hooks) + len(module._forward_pre_hooks)
        for module in model.model.modules()
    )


class ContractTests(unittest.TestCase):
    def test_plugin_contract_and_parameters(self) -> None:
        plugin = load_plugin("heathen.modifiers.cascaded_ara.CascadedARA", Modifier)
        self.assertIs(plugin, CascadedARA)
        plugin.validate_contract()
        self.assertIs(plugin.get_settings_model(), Settings)

        raw = {
            "modifier": {"CascadedARA": {"block_size": 2, "lora_rank": 3, "other": 1}}
        }
        settings = plugin.validate_settings(
            plugin.get_settings_raw(raw, "modifier", None)
        )
        assert isinstance(settings, Settings)
        self.assertEqual((settings.block_size, settings.lora_rank), (2, 3))
        self.assertTrue(settings.warm_start)
        self.assertTrue(settings.anchor_to_unmodified_good)
        self.assertEqual(settings.cascade_mode, "auto")
        self.assertEqual(settings.repulsion_mode, "linear")
        self.assertEqual(settings.repulsion_margin, 1.5)
        self.assertEqual(settings.repulsion_beta, 4.0)
        for invalid in (
            {"block_size": 0},
            {"cascade_mode": "other"},
            {"repulsion_mode": "other"},
            {"repulsion_margin": 0},
            {"repulsion_beta": -1},
        ):
            with self.assertRaises(ValueError):
                Settings(**cast(dict[str, Any], invalid))

        modifier = CascadedARA(make_model().settings, settings)
        self.assertIs(modifier.parameters_class, Parameters)
        params = Parameters(**PARAMS)
        self.assertEqual(params.to_dict(), PARAMS)
        self.assertEqual(Parameters.from_dict(params.to_dict()), params)
        self.assertIs(type(Parameters.from_dict(PARAMS)), Parameters)
        self.assertEqual(
            params.to_presentation_dict(),
            ARAParameters(**PARAMS).to_presentation_dict(),
        )

    def test_search_space_is_that_of_ara(self) -> None:
        cascade, _, ctx = make_cascade()
        ara, ara_ctx = make_ara(make_model())
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        trials = []
        for modifier, context in ((cascade, ctx), (ara, ara_ctx)):
            study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
            trial = study.ask()
            trials.append((trial, modifier.suggest_parameters(context, trial)))
        self.assertEqual(trials[0][0].distributions, trials[1][0].distributions)
        self.assertEqual(trials[0][1].to_dict(), trials[1][1].to_dict())
        self.assertIs(type(trials[0][1]), Parameters)

    def test_init_rejects_empty_prompt_sets(self) -> None:
        model = make_model()
        cascade = CascadedARA(model.settings, Settings(**FAST))
        ctx = Context(model.settings, model)
        with patch.object(ctx, "load_prompts", side_effect=[GOOD, []]):
            with self.assertRaisesRegex(ValueError, "nonempty"):
                cascade.init(ctx)


class CascadeTests(unittest.TestCase):
    def assert_same_updates(
        self, a: dict[str, Tensor], b: dict[str, Tensor], atol: float = 0.0
    ) -> None:
        self.assertEqual(a.keys(), b.keys())
        for name, update in a.items():
            torch.testing.assert_close(update, b[name], atol=atol, rtol=0, msg=name)

    def test_single_layer_is_identical_to_ara(self) -> None:
        # Without modified layers upstream, there is no feedback to take into account.
        # The solver is shared in spirit but not in code, so this also ensures that
        # the two implementations don't diverge.
        for layer in range(LAYERS):
            for settings in (
                {},
                {
                    "repulsion_mode": "softplus",
                    "repulsion_margin": 2.0,
                    "repulsion_beta": 0.75,
                },
                {
                    "warm_start": False,
                    "subspace_projection": True,
                    "norm_penalty_weight": 0.1,
                    "max_row_norm_ratio": 0.3,
                },
            ):
                with self.subTest(layer=layer, settings=settings):
                    values = PARAMS | {
                        "start_layer_index": layer,
                        "end_layer_index": layer + 1,
                    }
                    cascade, model, ctx = make_cascade(**settings)
                    cascade.modify_model(ctx, Parameters(**values))
                    reference = make_model()
                    ara = ARA(
                        reference.settings,
                        ARASettings(
                            **cast(Any, FAST | {"warm_start": True} | settings)
                        ),
                    )
                    ara.modify_model(
                        initialize(ara, reference), ARAParameters(**values)
                    )
                    updates = effective_updates(model)
                    self.assertGreater(updates[O_PROJ.format(layer)].norm().item(), 0.1)
                    self.assert_same_updates(
                        updates, effective_updates(reference), atol=1e-5
                    )

    def test_repulsion_uses_original_bad_outputs_after_upstream_edit(self) -> None:
        for mode in ("layer_stream", "full_reforward"):
            for repulsion in ("linear", "softplus"):
                with self.subTest(mode=mode, repulsion=repulsion):
                    cascade, model, ctx = make_cascade(
                        cascade_mode=mode,
                        warm_start=False,
                        repulsion_mode=repulsion,
                        repulsion_margin=2.25,
                        repulsion_beta=1.75,
                    )
                    original = model.get_module_io_batched(BAD)[1]
                    cascade.modify_model(
                        ctx, Parameters(**(PARAMS | {"end_layer_index": 1}))
                    )
                    live = model.get_module_io_batched(BAD)[1]
                    # Keep layer zero edited and inspect every objective evaluation
                    # while the next block is fitted to the resulting activations.
                    with patch.object(
                        cascaded_ara, "ara_loss", wraps=cascaded_ara.ara_loss
                    ) as loss:
                        cascade.modify_model(
                            ctx,
                            Parameters(
                                **(
                                    PARAMS
                                    | {"start_layer_index": 1, "end_layer_index": 2}
                                )
                            ),
                        )
                    seen = set()
                    for call in loss.call_args_list:
                        anchor = call.args[1]
                        matches = [
                            key
                            for key in original
                            if torch.equal(anchor, original[key][0][1])
                        ]
                        self.assertEqual(len(matches), 1)
                        key = matches[0]
                        if key not in seen:
                            # Cold start has B=0, so the first prediction is live.
                            torch.testing.assert_close(call.args[3], live[key][0][1])
                            self.assertGreater((anchor - live[key][0][1]).norm(), 0.01)
                            seen.add(key)
                        self.assertEqual(call.kwargs["repulsion_mode"], repulsion)
                        self.assertEqual(call.kwargs["repulsion_margin"], 2.25)
                        self.assertEqual(call.kwargs["repulsion_beta"], 1.75)
                    self.assertEqual(seen, set(original))
                    cascade.set_prompts(GOOD, BAD[:2])
                    self.assertEqual(cascade._bad_reference, [])

    def test_beats_stale_ara_at_the_final_layer(self) -> None:
        settings = {"lora_rank": 8, "n_optimization_steps": 3, "max_iter": 20}
        sum_wins = 0
        ara_totals: list[float] = []
        casc_totals: list[float] = []
        for seed in range(5):
            with self.subTest(seed=seed):
                results = []
                for cascaded in (False, True):
                    model = make_model(seed)
                    if cascaded:
                        modifier, _, ctx = make_cascade(
                            model, cascade_mode="layer_stream", **settings
                        )
                    else:
                        modifier, ctx = make_ara(model, **settings)
                    clean = final_hidden(model, GOOD)
                    modifier.modify_model(ctx, cast(Any, Parameters(**PARAMS)))
                    drift = (final_hidden(model, GOOD) - clean).square().mean()
                    distance = mean_distances_to_knn(
                        final_hidden(model, BAD), clean, PARAMS["neighbor_count"]
                    ).mean()
                    results.append((drift.item(), distance.item()))
                (ara_drift, ara_distance), (drift, distance) = results
                self.assertLess(drift, ara_drift)
                ara_total = ara_drift + ara_distance
                casc_total = drift + distance
                ara_totals.append(ara_total)
                casc_totals.append(casc_total)
                if casc_total < ara_total:
                    sum_wins += 1
        # Benign drift must improve on every seed; total (drift + distance)
        # must win on at least 4/5 seeds and strictly on mean across platforms.
        self.assertGreaterEqual(sum_wins, 4)
        self.assertLess(sum(casc_totals), sum(ara_totals))

    def test_streaming_matches_full_reforward(self) -> None:
        for settings in (
            {},
            {"block_size": 2},
            {"anchor_to_unmodified_good": False},
            {"preserve_row_magnitudes": False},
        ):
            for start in (0, 1):
                with self.subTest(settings=settings, start=start):
                    updates = []
                    for mode in ("layer_stream", "full_reforward"):
                        cascade, model, ctx = make_cascade(
                            cascade_mode=mode, **settings
                        )
                        cascade.modify_model(
                            ctx, Parameters(**(PARAMS | {"start_layer_index": start}))
                        )
                        self.assertEqual(cascade.last_cascade_stats["mode"], mode)
                        updates.append(effective_updates(model))
                    self.assertGreater(
                        updates[0][DOWN_PROJ.format(2)].norm().item(), 0.1
                    )
                    self.assert_same_updates(updates[0], updates[1], atol=1e-5)

    def test_captured_arguments_matter_and_live_activations_are_exact(self) -> None:
        cascade, model, ctx = make_cascade()
        self.assertEqual(cascade._resolved_mode, "layer_stream")
        self.assertEqual(len(cascade._good_batches), 3)
        call = cascade._good_batches[0].calls[1]
        for name in ("attention_mask", "position_embeddings", "position_ids"):
            self.assertIsNotNone(call.kwargs[name], name)
        # Arguments shared between layers are stored once.
        self.assertIs(
            call.kwargs["attention_mask"],
            cascade._good_batches[0].calls[2].kwargs["attention_mask"],
        )

        # With everything edited, streaming must still agree with the full model.
        cascade.modify_model(ctx, Parameters(**PARAMS))
        with torch.no_grad():
            streamed = cascaded_ara._stream_module_io(
                model,
                cascade._good_batches,
                [batch.entry for batch in cascade._good_batches],
                0,
                LAYERS,
            )
        full = model.get_module_io_batched(GOOD)
        for layer in range(LAYERS):
            for component, io_map in full[layer].items():
                for position in (0, 1):
                    torch.testing.assert_close(
                        torch.cat(
                            [io[layer][component][0][position] for io in streamed]
                        ),
                        io_map[0][position],
                        atol=1e-5,
                        rtol=1e-5,
                    )

        # Losing the attention mask is noticed.
        batch = cascade._good_batches[0]
        with torch.no_grad():
            (reference,) = cascaded_ara._stream_module_io(
                model, [batch], [batch.entry], 0, LAYERS
            )
            for layer_call in batch.calls:
                layer_call.kwargs["attention_mask"] = None
            (broken,) = cascaded_ara._stream_module_io(
                model, [batch], [batch.entry], 0, LAYERS
            )
        cascaded_ara._check_replay(reference, reference)
        with self.assertRaises(NotStreamableError):
            cascaded_ara._check_replay(broken, reference)

    def test_edits_are_published_faithfully_and_reset_restores_the_model(self) -> None:
        cascade, model, ctx = make_cascade()
        stock = model.get_logits_batched(GOOD + BAD)
        hooks = hook_count(model)
        cascade.modify_model(ctx, Parameters(**(PARAMS | {"start_layer_index": 1})))
        updates = effective_updates(model)
        scales = model.get_active_row_scales()
        self.assertEqual(len(scales), 4)
        # The only hooks left are the managed row scales.
        self.assertEqual(hook_count(model), hooks + len(scales))

        x = torch.randn(6, 48, generator=torch.Generator().manual_seed(3))
        for name, update in updates.items():
            target = get_target(model, name)
            base = cast(nn.Linear, target.base_layer)
            inputs = x[:, : base.in_features]
            with torch.no_grad():
                torch.testing.assert_close(
                    target(inputs),
                    nn.functional.linear(inputs, base.weight + update, base.bias),
                    atol=1e-5,
                    rtol=1e-5,
                )
            torch.testing.assert_close(
                (base.weight + update).norm(dim=1), base.weight.norm(dim=1)
            )
            untouched = ".layers.0." in name
            self.assertEqual(bool(update.any()), not untouched, name)
            self.assertEqual(f"base_model.model.{name}" in scales, not untouched)

        edited = model.get_logits_batched(GOOD + BAD)
        self.assertGreater((edited - stock).abs().max().item(), 1e-2)
        cascade.reset_model(ctx)
        self.assertTrue(torch.equal(model.get_logits_batched(GOOD + BAD), stock))
        self.assertEqual(hook_count(model), hooks)
        self.assertFalse(any(t.active for t in model.get_edit_plan().targets))

        # Merging destroys the adapters, so it has to come last.
        cascade.modify_model(ctx, Parameters(**(PARAMS | {"start_layer_index": 1})))
        torch.testing.assert_close(model.get_logits_batched(GOOD + BAD), edited)
        model.model = model.get_merged_model()
        torch.testing.assert_close(
            model.get_logits_batched(GOOD + BAD), edited, atol=1e-4, rtol=1e-4
        )

    def test_reload_recaptures_both_anchors_and_stream_entries(self) -> None:
        for mode in ("layer_stream", "full_reforward"):
            with self.subTest(mode=mode):
                cascade, model, ctx = make_cascade(make_model(7), cascade_mode=mode)
                previous = cascade._bad_reference
                cascade.reset_model(ctx)
                self.assertIs(cascade._bad_reference, previous)

                replacement = make_model(8)
                fresh, _, _ = make_cascade(make_model(8), cascade_mode=mode)
                model.needs_reload = True
                model.dtype = torch.float32
                with patch.object(
                    model,
                    "_load_model",
                    side_effect=lambda *args, **kwargs: setattr(
                        model, "model", replacement.model
                    ),
                ):
                    cascade.reset_model(ctx)
                self.assertIsNone(cascade._resolved_mode)
                self.assertEqual(cascade._good_reference, [])
                self.assertEqual(cascade._bad_reference, [])
                self.assertEqual(cascade._good_batches, [])
                self.assertEqual(cascade._bad_batches, [])

                params = Parameters(**(PARAMS | {"end_layer_index": 1}))
                cascade.modify_model(ctx, params)
                self.assertEqual(cascade._resolved_mode, mode)
                torch.testing.assert_close(
                    cascade._good_reference, fresh._good_reference
                )
                torch.testing.assert_close(cascade._bad_reference, fresh._bad_reference)
                for actual, expected in zip(
                    cascade._good_batches + cascade._bad_batches,
                    fresh._good_batches + fresh._bad_batches,
                    strict=True,
                ):
                    torch.testing.assert_close(actual.entry, expected.entry)

    def test_model_replaced_outside_reset_triggers_recapture(self) -> None:
        cascade, model, ctx = make_cascade()
        fresh, replacement, _ = make_cascade(make_model(9))
        model.model = replacement.model
        cascade.modify_model(ctx, Parameters(**(PARAMS | {"end_layer_index": 1})))
        torch.testing.assert_close(cascade._bad_reference, fresh._bad_reference)
        torch.testing.assert_close(cascade._good_reference, fresh._good_reference)

    def test_results_do_not_depend_on_previous_edits(self) -> None:
        cascade, model, ctx = make_cascade()
        cascade.modify_model(ctx, Parameters(**PARAMS))
        first = effective_updates(model)
        # Neither with a reset, nor when overwriting other edits of the same layers.
        cascade.reset_model(ctx)
        cascade.modify_model(ctx, Parameters(**(PARAMS | {"neighbor_count": 5})))
        self.assertFalse(
            torch.equal(
                effective_updates(model)[O_PROJ.format(0)], first[O_PROJ.format(0)]
            )
        )
        cascade.modify_model(ctx, Parameters(**PARAMS))
        self.assert_same_updates(effective_updates(model), first)

        # A capture that happens late, on a modified model, must ignore the edits.
        cascade.set_prompts(GOOD, BAD)
        cascade.modify_model(ctx, Parameters(**PARAMS))
        self.assert_same_updates(effective_updates(model), first)

    def test_block_size_and_anchoring(self) -> None:
        results = {}
        for block_size in (1, 2, LAYERS):
            for anchor in (True, False):
                cascade, model, ctx = make_cascade(
                    block_size=block_size, anchor_to_unmodified_good=anchor
                )
                cascade.modify_model(ctx, Parameters(**PARAMS))
                results[block_size, anchor] = effective_updates(model)
                stats = cascade.last_cascade_stats
                blocks = [
                    (block["start_layer_index"], block["end_layer_index"])
                    for block in stats["blocks"]
                ]
                expected = {1: [(0, 1), (1, 2), (2, 3)], 2: [(0, 2), (2, 3)]}
                self.assertEqual(blocks, expected.get(block_size, [(0, LAYERS)]))
                self.assertEqual(stats["blocks_processed"], len(blocks))
                self.assertEqual((stats["optimized"], stats["skipped"]), (6, 0))
                self.assertEqual(stats["anchored"], anchor)
                self.assertEqual(stats["unanchored"], 0)
                self.assertGreater(stats["steering_distance_reduction"], 0)
                for i, block in enumerate(stats["blocks"]):
                    self.assertGreater(block["steering_distance_reduction"], 0)
                    drift = block["good_drift_before"]
                    # The first block has nothing upstream that could cause drift.
                    if anchor and i > 0:
                        self.assertGreater(drift, 1e-3)
                        self.assertLess(block["good_drift_after"], drift)
                    else:
                        self.assertEqual(drift, 0)

        first, last = O_PROJ.format(0), O_PROJ.format(2)
        for key in ((1, False), (2, True)):
            torch.testing.assert_close(results[key][first], results[1, True][first])
            self.assertGreater(
                (results[key][last] - results[1, True][last]).norm(), 0.01
            )

        # One block covering everything is just ARA.
        model = make_model()
        ara, ctx = make_ara(model)
        ara.modify_model(ctx, ARAParameters(**PARAMS))
        self.assert_same_updates(
            results[LAYERS, True], effective_updates(model), atol=1e-5
        )

    def test_hooks_are_removed_when_fitting_or_propagation_fails(self) -> None:
        for mode in ("layer_stream", "full_reforward"):
            cascade, model, ctx = make_cascade(cascade_mode=mode)
            hooks = hook_count(model)
            stock = model.get_logits_batched(GOOD)
            original = cascaded_ara.ara_loss

            def failing_loss(*args: Any, **kwargs: Any) -> Tensor:
                # Fail in the second block, after the first one has been published.
                if cascade.last_cascade_stats["blocks_processed"] == 1:
                    return original(*args, **kwargs) * float("nan")
                return original(*args, **kwargs)

            with patch.object(cascaded_ara, "ara_loss", failing_loss):
                with self.assertRaises(ARANumericalError):
                    cascade.modify_model(ctx, Parameters(**PARAMS))
            self.assertEqual(cascade.last_cascade_stats["optimized"], 2)
            self.assertEqual(
                hook_count(model), hooks + len(model.get_active_row_scales())
            )

            # Fail in the middle of a forward pass, with recording hooks attached.
            with patch.object(
                type(cast(Any, model.get_layers()[2]).mlp),
                "forward",
                side_effect=RuntimeError("failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    cascade.modify_model(ctx, Parameters(**PARAMS))
                cascade.set_prompts(GOOD, BAD)
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    cascade.modify_model(ctx, Parameters(**PARAMS))
            cascade.reset_model(ctx)
            self.assertEqual(hook_count(model), hooks)
            self.assertTrue(torch.equal(model.get_logits_batched(GOOD), stock))

    def test_zero_rows_are_frozen(self) -> None:
        model = make_model()
        for layer in cast(Any, model.get_layers()):
            layer.mlp.down_proj.weight.data[0] = 0
        cascade, _, ctx = make_cascade(model)
        cascade.modify_model(ctx, Parameters(**PARAMS))
        for layer in range(LAYERS):
            target = get_target(model, DOWN_PROJ.format(layer))
            delta = target.get_delta_weight("default")
            self.assertFalse(delta[0].any())
            self.assertTrue(delta[1:].any(dim=1).all())
            name = f"base_model.model.{DOWN_PROJ.format(layer)}"
            self.assertEqual(model.get_active_row_scales()[name][0].item(), 1)

    def test_invalid_layer_range(self) -> None:
        cascade, model, ctx = make_cascade()
        with self.assertRaisesRegex(ValueError, "Layer range"):
            cascade.modify_model(ctx, Parameters(**(PARAMS | {"end_layer_index": 4})))
        cascade.modify_model(ctx, Parameters(**(PARAMS | {"start_layer_index": 3})))
        self.assertEqual(cascade.last_cascade_stats["blocks_processed"], 0)
        self.assertFalse(any(t.active for t in model.get_edit_plan().targets))


class SparseTests(unittest.TestCase):
    """Extra leaves are discovered as experts, but only some of them ever run."""

    @staticmethod
    def make_sparse_model() -> Model:
        model = make_model()
        for layer in cast(Any, model.get_layers()):
            mlp = layer.mlp
            mlp.experts = nn.ModuleList(
                nn.ModuleDict({"down_proj": nn.Linear(48, HIDDEN)}) for _ in range(2)
            )

            def forward(x: Tensor, mlp: Any = mlp) -> Tensor:
                hidden = mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)
                # Expert 1 sees all tokens, flattened. Expert 0 sees only some of
                # them, which can't be attributed to prompts.
                flat = hidden.flatten(0, 1)
                expert = mlp.experts[1].down_proj(flat).view_as(x)
                mlp.experts[0].down_proj(flat[:1])
                return mlp.down_proj(hidden) + expert

            mlp.forward = forward
        return model

    def test_unobserved_experts_are_skipped(self) -> None:
        updates = []
        for mode in ("layer_stream", "full_reforward"):
            cascade, model, ctx = make_cascade(
                self.make_sparse_model(), cascade_mode=mode
            )
            # A stale edit of a module that is going to be skipped.
            idle = get_target(model, "model.layers.1.mlp.experts.0.down_proj")
            with torch.no_grad():
                for factors in (idle.lora_A, idle.lora_B):
                    cast(Tensor, factors["default"].weight).fill_(1)
            cascade.modify_model(ctx, Parameters(**PARAMS))
            stats = cascade.last_cascade_stats
            self.assertEqual((stats["optimized"], stats["skipped"]), (9, 3))
            self.assertEqual((stats["missing"], stats["unanchored"]), (3, 0))
            updates.append(effective_updates(model))
            for name, update in updates[-1].items():
                self.assertEqual(bool(update.any()), "experts.0" not in name, name)
        for name in updates[0]:
            torch.testing.assert_close(
                updates[0][name], updates[1][name], atol=1e-5, rtol=0
            )

    def test_targets_are_matched_to_prompts_by_batch(self) -> None:
        def io(value: float) -> tuple[Tensor, Tensor]:
            return torch.full((2, 3), value), torch.full((2, 4), value)

        live: Any = [[{"c": {5: io(1)}}], [{}], [{"c": {5: io(3)}}]]
        reference: Any = [[{}], [{"c": {5: io(20)}}], [{"c": {5: io(30)}}]]
        collected = cascaded_ara._collect(live, 0, "c", 5, reference)
        assert collected is not None
        x, y, target, anchored = collected
        self.assertEqual(x[:, 0].tolist(), [1, 1, 3, 3])
        self.assertEqual(y[:, 0].tolist(), [1, 1, 3, 3])
        self.assertEqual(target[:, 0].tolist(), [1, 1, 30, 30])
        self.assertFalse(anchored)
        self.assertIsNone(cascaded_ara._collect(live, 0, "c", 4, reference))

        # kNN has no row correspondence. Preserve even the original rows from
        # batches that no longer reach this expert, and never mix in live rows.
        bad = cascaded_ara._collect_bad(live, reference, 0, "c", 5)
        assert bad is not None
        self.assertTrue(torch.equal(bad[0], x))
        self.assertTrue(torch.equal(bad[1], y))
        self.assertEqual(bad[2][:, 0].tolist(), [20, 20, 30, 30])
        self.assertIsNone(cascaded_ara._collect_bad(live, [[{}]], 0, "c", 5))


class FallbackTests(unittest.TestCase):
    def test_model_without_callable_layers_uses_full_reforward(self) -> None:
        cascade, model, ctx = make_cascade(cascade_mode="full_reforward")
        cascade.modify_model(ctx, Parameters(**PARAMS))
        expected = effective_updates(model)

        class Stub:
            """Exposes only what ARA itself needs."""

            def __init__(self) -> None:
                self._model = make_model()
                self.settings = self._model.settings
                self.calls: list[int] = []

            @property
            def model(self) -> Any:
                return self._model.model

            def get_layers(self) -> list[object]:
                return [object()] * LAYERS

            def get_module_io_batched(self, prompts: list[Prompt]) -> Any:
                self.calls.append(len(prompts))
                return self._model.get_module_io_batched(prompts)

            def get_layer_modules(self, index: int) -> Any:
                return self._model.get_layer_modules(index)

            def set_row_scale(self, *args: Any, **kwargs: Any) -> None:
                self._model.set_row_scale(*args, **kwargs)

            def apply_lora(self, rank: int) -> None:
                self._model.apply_lora(rank)

        stub = Stub()
        settings = make_model().settings
        cascade = CascadedARA(settings, Settings(**FAST))
        ctx = initialize(cascade, cast(Any, stub))
        self.assertEqual(stub.calls, [len(GOOD), len(BAD)])
        cascade.modify_model(ctx, Parameters(**PARAMS))
        self.assertEqual(cascade.last_cascade_stats["mode"], "full_reforward")
        # Both prompt sets are evaluated again before each block.
        self.assertEqual(stub.calls, [len(GOOD), len(BAD)] * (LAYERS + 1))
        for name, update in effective_updates(stub._model).items():
            torch.testing.assert_close(update, expected[name], atol=1e-6, rtol=0)

        strict = CascadedARA(settings, Settings(cascade_mode="layer_stream", **FAST))
        with self.assertRaises(NotStreamableError):
            initialize(strict, cast(Any, Stub()))

    def test_models_with_extra_dataflow_between_layers_are_detected(self) -> None:
        def shared_container(model: Model) -> None:
            # Like the shared key-value states of Gemma 4.
            shared: UserDict[str, Tensor] = UserDict()

            def before(_module: Any, args: Any, kwargs: Any) -> Any:
                return args, kwargs | {"shared_states": shared}

            def after(_module: Any, _args: Any, output: Tensor) -> None:
                shared["states"] = output

            for layer in model.get_layers():
                layer.register_forward_pre_hook(before, with_kwargs=True)
                layer.register_forward_hook(after)

        def side_output(model: Model) -> None:
            # Like the top-k indices of GLM 5.
            inner = cast(Any, model.model).model

            class Layer(nn.Module):
                def __init__(self, layer: nn.Module) -> None:
                    super().__init__()
                    self.self_attn = layer.self_attn
                    self.mlp = layer.mlp
                    self.layer = [layer]

                def forward(self, x: Tensor, side: Any = None, **kwargs: Any) -> Any:
                    return self.layer[0](x, **kwargs), x.mean(-1)

            inner.layers = nn.ModuleList(Layer(layer) for layer in inner.layers)

            def model_forward(input_ids: Tensor, **kwargs: Any) -> Any:
                x, side = inner.embed_tokens(input_ids), None
                positions = torch.arange(x.shape[1])[None]
                embeddings = inner.rotary_emb(x, positions)
                for layer in inner.layers:
                    x, side = layer(x, side=side, position_embeddings=embeddings)
                return x

            inner.forward = lambda input_ids, **kwargs: type(
                "Output",
                (),
                {
                    "last_hidden_state": model_forward(input_ids),
                    "past_key_values": None,
                    "cache": None,
                    "hidden_states": None,
                    "attentions": None,
                },
            )()

        def changed_between_layers(model: Model) -> None:
            # Like models that inject additional features after some layers.
            inner = cast(Any, model.model).model
            first = inner.layers[0]
            original = type(first).__call__

            def call(self: Any, *args: Any, **kwargs: Any) -> Any:
                output = original(self, *args, **kwargs)
                # Only as part of the full model.
                return output * 1.5 if self is first and active else output

            active: list[bool] = []
            patcher = patch.object(type(first), "__call__", call)
            patcher.start()
            self.addCleanup(patcher.stop)
            inner.register_forward_pre_hook(lambda *_: active.append(True))
            inner.register_forward_hook(lambda *_: active.clear())

        for modify, message in (
            (shared_container, "shared container"),
            (side_output, "side outputs"),
            (changed_between_layers, "reproduce the activations"),
        ):
            with self.subTest(modify.__name__):
                model = make_model()
                modify(model)
                hooks = hook_count(model)
                cascade = CascadedARA(model.settings, Settings(**FAST))
                cascade.set_prompts(GOOD, BAD)
                with patch.object(cascaded_ara, "print") as output:
                    cascade._capture(model)
                self.assertIn(message, output.call_args.args[0])
                self.assertEqual(cascade._resolved_mode, "full_reforward")
                self.assertEqual(hook_count(model), hooks)
                cascade.settings.cascade_mode = "layer_stream"
                with self.assertRaisesRegex(NotStreamableError, message):
                    cascade._capture(model)


class ConstraintTests(unittest.TestCase):
    def test_head_masks_and_capability_bases_restrict_the_edit(self) -> None:
        name = O_PROJ.format(1)
        mask = torch.zeros(HIDDEN)
        mask[HIDDEN // HEADS : 2 * HIDDEN // HEADS] = 1  # Only head 1.
        # Neither orthogonal nor normalized.
        basis = torch.randn(HIDDEN, 3, generator=torch.Generator().manual_seed(5)) * 3
        for settings in ({}, {"subspace_projection": True}, {"warm_start": False}):
            with self.subTest(settings=settings):
                cascade, model, ctx = make_cascade(**settings)
                cascade.head_masks = {name: mask}
                cascade.capability_bases = {f"base_model.model.{name}": basis}
                cascade.modify_model(ctx, Parameters(**PARAMS))
                delta = get_target(model, name).get_delta_weight("default")
                self.assertGreater(delta.norm().item(), 0.05)
                self.assertFalse(delta[:, mask == 0].any())
                self.assertLess((delta @ basis).abs().max().item(), 1e-5)
                # Other modules aren't constrained.
                other = get_target(model, O_PROJ.format(0)).get_delta_weight("default")
                self.assertTrue(other[:, mask == 0].any())
                self.assertEqual(cascade.last_cascade_stats["optimized"], 6)

    def test_fully_constrained_and_invalid(self) -> None:
        name = O_PROJ.format(1)
        cascade, model, ctx = make_cascade()
        for constraints in (
            {"head_masks": {name: torch.zeros(HIDDEN)}},
            {"capability_bases": {name: torch.eye(HIDDEN) + 0.1}},
        ):
            cascade.head_masks = constraints.get("head_masks")
            cascade.capability_bases = constraints.get("capability_bases")
            cascade.modify_model(ctx, Parameters(**PARAMS))
            self.assertEqual(cascade.last_cascade_stats["empty_span"], 1)
            self.assertEqual(cascade.last_cascade_stats["optimized"], 5)
            self.assertFalse(get_target(model, name).get_delta_weight("default").any())

        cascade.capability_bases = None
        for masks, message in (
            ({"layers.1.o_proj": torch.ones(HIDDEN)}, "unknown modules"),
            ({name: torch.ones(HEADS)}, "must be binary"),
            ({name: torch.full((HIDDEN,), 0.5)}, "must be binary"),
        ):
            cascade.head_masks = masks
            with self.assertRaisesRegex(ValueError, message):
                cascade.modify_model(ctx, Parameters(**PARAMS))
        cascade.head_masks = None
        cascade.capability_bases = {name: torch.ones(3, HIDDEN)}
        with self.assertRaisesRegex(ValueError, "capability basis"):
            cascade.modify_model(ctx, Parameters(**PARAMS))


if __name__ == "__main__":
    unittest.main()
