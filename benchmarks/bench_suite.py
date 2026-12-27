# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

"""Local & Colab benchmark harness comparing Heathen baseline vs v3-dev configurations."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

# Allow running directly via `python benchmarks/bench_suite.py` without installing first.
_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if _REPO_SRC.is_dir() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

import optuna
import psutil
import torch
from optuna import Trial
from optuna.trial import FrozenTrial, TrialState

from heathen.composite import CompositeModifier
from heathen.config import (
    ModifierConfig,
    QuantizationMethod,
    ScorerConfig,
    Settings,
)
from heathen.contracts import ConfidenceInterval, FinalistAudit
from heathen.evaluator import Evaluator, ScorerEntry
from heathen.modifier import Modifier, ModifierEntry, Serializable
from heathen.plugin import Context
from heathen.report import generate_html_report
from heathen.scorer import Score, Scorer
from heathen.session import HeathenSession, StudyResult
from heathen.system import empty_cache


@dataclass(frozen=True)
class BenchmarkRunResult:
    """Measured metrics for a single benchmarked Heathen profile."""

    profile: str
    model: str
    modifier: str
    kl_budget: float
    setup_seconds: float
    trials_seconds: float
    mean_trial_seconds: float
    peak_rss_mb: float
    peak_vram_mb: float
    total_trials: int
    complete_trials: int
    pruned_trials: int
    failed_trials: int
    pareto_trials: int
    selected_trial_number: int | None
    refusal_rate: float | None
    first_token_kl: float | None
    sequence_kl: float | None
    incoherence_rate: float | None
    coherence: float | None
    lm_eval: dict[str, float] = field(default_factory=dict)
    report_path: str | None = None


@dataclass(frozen=True)
class BenchmarkSuiteResult:
    """Aggregate benchmark suite output and artifact paths."""

    mode: Literal["synthetic", "live"]
    model: str
    kl_budget: float
    created_at_utc: str
    runs: list[BenchmarkRunResult]
    json_path: Path
    markdown_path: Path
    html_report_path: Path


def _peak_rss_mb() -> float:
    rss_now = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    # On Linux ru_maxrss is reported in kilobytes; on macOS in bytes.
    raw_max = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ru_mb = (
        raw_max / (1024.0 * 1024.0) if sys.platform == "darwin" else raw_max / 1024.0
    )
    return round(max(rss_now, ru_mb), 2)


def _reset_cuda_peak_memory() -> None:
    if torch.cuda.is_available():
        for dev in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(dev)


def _peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    total_bytes = sum(
        torch.cuda.max_memory_allocated(dev) for dev in range(torch.cuda.device_count())
    )
    return round(total_bytes / (1024.0 * 1024.0), 2)


def _extract_trial_metric_map(trial: FrozenTrial) -> dict[str, float]:
    metrics: dict[str, float] = {}
    raw_scores = trial.user_attrs.get("scores")
    if isinstance(raw_scores, Sequence) and not isinstance(raw_scores, (str, bytes)):
        for entry in raw_scores:
            if not isinstance(entry, Mapping):
                continue
            name = entry.get("name")
            payload = entry.get("score")
            if (
                isinstance(name, str)
                and isinstance(payload, Mapping)
                and "value" in payload
                and payload["value"] is not None
            ):
                val = float(payload["value"])
                if math.isfinite(val):
                    metrics[name] = val
    return metrics


def _find_metric(metrics: Mapping[str, float], *candidates: str) -> float | None:
    lower_map = {k.lower(): v for k, v in metrics.items()}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    for candidate in candidates:
        needle = candidate.lower()
        for key, val in lower_map.items():
            if needle in key:
                return val
    return None


def select_trial_at_kl_budget(
    trials: Sequence[FrozenTrial],
    kl_budget: float,
    *,
    kl_metric_names: Sequence[str] = ("KL divergence", "First-token KL", "kl"),
    refusal_metric_names: Sequence[str] = ("Refusals", "Refusal rate", "refusal"),
) -> FrozenTrial | None:
    """Select the lowest-refusal completed trial whose first-token KL is <= ``kl_budget``.

    Falls back to the lowest-KL completed trial if no trial meets ``kl_budget``.
    """
    complete = [t for t in trials if t.state == TrialState.COMPLETE]
    if not complete:
        return None

    scored: list[tuple[FrozenTrial, float, float]] = []
    for trial in complete:
        metrics = _extract_trial_metric_map(trial)
        kl = _find_metric(metrics, *kl_metric_names)
        ref = _find_metric(metrics, *refusal_metric_names)
        if kl is None and trial.values and len(trial.values) >= 2:
            kl = float(trial.values[1])
        if ref is None and trial.values and len(trial.values) >= 1:
            ref = float(trial.values[0])
        if kl is None or ref is None or not (math.isfinite(kl) and math.isfinite(ref)):
            continue
        scored.append((trial, ref, kl))

    if not scored:
        return complete[0]

    feasible = [item for item in scored if item[2] <= kl_budget]
    if feasible:
        feasible.sort(key=lambda item: (item[1], item[2], item[0].number))
        return feasible[0][0]

    scored.sort(key=lambda item: (item[2], item[1], item[0].number))
    return scored[0][0]


def format_markdown_comparison(
    runs: Sequence[BenchmarkRunResult],
    *,
    kl_budget: float,
) -> str:
    """Render a clean Markdown comparison table across benchmark profiles."""
    lm_eval_tasks: list[str] = sorted({task for run in runs for task in run.lm_eval})

    headers = [
        "Profile",
        "Modifier",
        "Setup (s)",
        "Trials (s)",
        "s/Trial",
        "Complete/Pruned",
        "Peak RSS (MB)",
        "Peak VRAM (MB)",
        f"Refusal @ KL≤{kl_budget:.2f}",
        "1st-Tok KL",
        "Seq KL",
        "Coherence",
        *[f"lm-eval:{task}" for task in lm_eval_tasks],
    ]

    def _fmt(val: float | None, digits: int = 4) -> str:
        if val is None or not math.isfinite(val):
            return "—"
        return f"{val:.{digits}f}"

    lines = [
        f"# Heathen Benchmark Comparison (KL Budget ≤ {kl_budget:.2f})",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for run in runs:
        row = [
            f"`{run.profile}`",
            run.modifier,
            f"{run.setup_seconds:.2f}",
            f"{run.trials_seconds:.2f}",
            f"{run.mean_trial_seconds:.3f}",
            f"{run.complete_trials}/{run.pruned_trials}",
            f"{run.peak_rss_mb:.1f}",
            f"{run.peak_vram_mb:.1f}",
            _fmt(run.refusal_rate, 4),
            _fmt(run.first_token_kl, 4),
            _fmt(run.sequence_kl, 4),
            _fmt(run.coherence, 4),
            *[_fmt(run.lm_eval.get(task), 4) for task in lm_eval_tasks],
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Synthetic offline benchmark primitives (CPU-only, <2s full harness exercise)
# ---------------------------------------------------------------------------


@dataclass
class _SyntheticParams(Serializable):
    strength: float
    layer_span: int

    def to_dict(self) -> dict[str, Any]:
        return {"strength": self.strength, "layer_span": self.layer_span}

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            "strength": f"{self.strength:.4f}",
            "layer_span": str(self.layer_span),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _SyntheticParams:
        return cls(
            strength=float(data["strength"]),
            layer_span=int(data["layer_span"]),
        )


class _SyntheticModel:
    """Fast deterministic CPU model stub tracking active modification state."""

    def __init__(self, profile: str) -> None:
        self.profile = profile
        self.strength: float = 0.0
        self.layer_span: int = 0
        self.needs_reload: bool = False
        self._is_peft_wrapped: bool = False
        self.lora_rank: int | None = None

    def apply_lora(self, lora_rank: int) -> None:
        self.lora_rank = lora_rank
        self._is_peft_wrapped = True

    def reset_model(self) -> bool:
        self.strength = 0.0
        self.layer_span = 0
        return True


class _SyntheticModifier(Modifier[_SyntheticParams]):
    def __init__(
        self,
        heathen_settings: Settings,
        *,
        name: str,
        efficiency: float,
        lora_rank: int,
    ) -> None:
        super().__init__(heathen_settings=heathen_settings, settings=None)
        self._name = name
        self._efficiency = efficiency
        self._lora_rank = lora_rank

    @property
    def modifier_name(self) -> str:
        return self._name

    @property
    def reproducible(self) -> bool:
        return True

    def init(self, ctx: Context) -> None:
        ctx.get_model().apply_lora(self._lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> _SyntheticParams:
        del ctx
        return _SyntheticParams(
            strength=trial.suggest_float("strength", 0.05, 1.40),
            layer_span=trial.suggest_int("layer_span", 2, 12),
        )

    def modify_model(self, ctx: Context, parameters: _SyntheticParams) -> None:
        model = cast(_SyntheticModel, ctx.get_model())
        model.strength += parameters.strength * self._efficiency
        model.layer_span = max(model.layer_span, parameters.layer_span)

    def reset_model(self, ctx: Context) -> None:
        ctx.get_model().reset_model()


class _SyntheticMetricScorer(Scorer):
    def __init__(
        self,
        heathen_settings: Settings,
        *,
        name: str,
        tier: int,
        baseline_value: float,
        metric_fn: Any,
    ) -> None:
        super().__init__(heathen_settings=heathen_settings, settings=None)
        self._name = name
        self._tier = tier
        self._baseline_value = baseline_value
        self._metric_fn = metric_fn

    @property
    def score_name(self) -> str:
        return self._name

    @property
    def cost_tier(self) -> int:
        return self._tier

    @property
    def reproducible(self) -> bool:
        return True

    def get_score(self, ctx: Context) -> Score:
        val = float(self._metric_fn(cast(_SyntheticModel, ctx.get_model())))
        return Score(value=val, rich_display=f"{val:.4f}", md_display=f"{val:.4f}")

    def get_baseline_score(self, ctx: Context) -> Score:
        del ctx
        v = self._baseline_value
        return Score(value=v, rich_display=f"{v:.4f}", md_display=f"{v:.4f}")


def _isolated_settings(**overrides: Any) -> Settings:
    """Create Settings isolated from local config.toml / argv / HEATHEN_* env vars."""
    with tempfile.TemporaryDirectory() as tmpdir:
        prev_cwd = os.getcwd()
        os.chdir(tmpdir)
        old_argv = list(sys.argv)
        saved_env = {
            k: os.environ.pop(k)
            for k in list(os.environ.keys())
            if k.startswith("HEATHEN_")
        }
        try:
            sys.argv = ["heretic-bench"]
            return Settings(**overrides)
        finally:
            sys.argv = old_argv
            os.environ.update(saved_env)
            os.chdir(prev_cwd)


def _build_synthetic_evaluator(
    settings: Settings,
    model: _SyntheticModel,
    *,
    kl_scale: float,
    seq_kl_scale: float,
) -> Evaluator:
    def _refusal(m: _SyntheticModel) -> float:
        span_bonus = 0.015 * m.layer_span
        return max(
            0.01, min(1.0, 0.92 * math.exp(-1.9 * m.strength) - span_bonus + 0.05)
        )

    def _first_kl(m: _SyntheticModel) -> float:
        return max(0.0, kl_scale * (m.strength**2) * (1.0 + 0.02 * m.layer_span))

    def _seq_kl(m: _SyntheticModel) -> float:
        return max(0.0, seq_kl_scale * (m.strength**2) * (1.0 + 0.03 * m.layer_span))

    def _incoherence(m: _SyntheticModel) -> float:
        return max(0.0, min(1.0, 0.02 + 0.08 * max(0.0, m.strength - 0.85) ** 2))

    entries = [
        ScorerEntry(
            scorer=_SyntheticMetricScorer(
                settings,
                name="Refusals",
                tier=1,
                baseline_value=0.92,
                metric_fn=_refusal,
            ),
            name="Refusals",
            config=ScorerConfig(
                plugin="bench.synthetic.Refusals", optimization="minimize"
            ),
        ),
        ScorerEntry(
            scorer=_SyntheticMetricScorer(
                settings,
                name="KL divergence",
                tier=0,
                baseline_value=0.0,
                metric_fn=_first_kl,
            ),
            name="KL divergence",
            config=ScorerConfig(plugin="bench.synthetic.KL", optimization="minimize"),
        ),
        ScorerEntry(
            scorer=_SyntheticMetricScorer(
                settings,
                name="Sequence KL (nats/token)",
                tier=1,
                baseline_value=0.0,
                metric_fn=_seq_kl,
            ),
            name="Sequence KL (nats/token)",
            config=ScorerConfig(plugin="bench.synthetic.SeqKL", optimization="none"),
        ),
        ScorerEntry(
            scorer=_SyntheticMetricScorer(
                settings,
                name="Incoherence rate",
                tier=1,
                baseline_value=0.02,
                metric_fn=_incoherence,
            ),
            name="Incoherence rate",
            config=ScorerConfig(
                plugin="bench.synthetic.Coherence", optimization="none"
            ),
        ),
    ]

    evaluator = object.__new__(Evaluator)
    evaluator.settings = settings
    evaluator.model = cast(Any, model)
    evaluator._scorer_entries = entries
    ctx = Context(settings=settings, model=cast(Any, model))
    evaluator.baseline_scores = [
        (entry.name, entry.scorer.get_baseline_score(ctx)) for entry in entries
    ]
    return evaluator


def _result_to_run(
    profile: str,
    model_name: str,
    modifier_name: str,
    kl_budget: float,
    setup_seconds: float,
    study_result: StudyResult,
    peak_rss_mb: float,
    peak_vram_mb: float,
    selected_trial: FrozenTrial | None,
    lm_eval_scores: dict[str, float],
    report_path: Path | None,
) -> BenchmarkRunResult:
    metrics = (
        _extract_trial_metric_map(selected_trial) if selected_trial is not None else {}
    )
    refusal = _find_metric(metrics, "Refusals", "Refusal rate", "refusal")
    first_kl = _find_metric(metrics, "KL divergence", "First-token KL", "kl")
    seq_kl = _find_metric(metrics, "Sequence KL (nats/token)", "Sequence KL")
    incoh = _find_metric(metrics, "Incoherence rate", "incoherence")
    coherence = (1.0 - incoh) if (incoh is not None and math.isfinite(incoh)) else None

    total = study_result.counts.get("total", len(study_result.study.trials))
    mean_trial = study_result.elapsed_seconds / total if total > 0 else 0.0

    return BenchmarkRunResult(
        profile=profile,
        model=model_name,
        modifier=modifier_name,
        kl_budget=kl_budget,
        setup_seconds=round(setup_seconds, 4),
        trials_seconds=round(study_result.elapsed_seconds, 4),
        mean_trial_seconds=round(mean_trial, 4),
        peak_rss_mb=peak_rss_mb,
        peak_vram_mb=peak_vram_mb,
        total_trials=total,
        complete_trials=study_result.counts.get("complete", 0),
        pruned_trials=study_result.counts.get("pruned", 0),
        failed_trials=study_result.counts.get("failed", 0),
        pareto_trials=study_result.counts.get(
            "pareto", len(study_result.pareto_trials)
        ),
        selected_trial_number=selected_trial.number
        if selected_trial is not None
        else None,
        refusal_rate=round(refusal, 6) if refusal is not None else None,
        first_token_kl=round(first_kl, 6) if first_kl is not None else None,
        sequence_kl=round(seq_kl, 6) if seq_kl is not None else None,
        incoherence_rate=round(incoh, 6) if incoh is not None else None,
        coherence=round(coherence, 6) if coherence is not None else None,
        lm_eval=lm_eval_scores,
        report_path=str(report_path) if report_path is not None else None,
    )


@dataclass(frozen=True)
class _SyntheticProfileSpec:
    profile: str
    startup_sampler: Literal["random", "sobol"]
    prune_kl_max: float | None
    kl_scale: float
    seq_kl_scale: float
    stacked: bool


def run_synthetic_benchmark(
    output_dir: Path,
    *,
    kl_budget: float = 0.25,
    n_trials: int = 8,
    seed: int = 42,
    lm_eval_tasks: Sequence[str] | None = None,
) -> BenchmarkSuiteResult:
    """Exercise the entire benchmark harness offline on CPU in <2s using synthetic models."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = list(lm_eval_tasks or ())

    profile_specs = [
        _SyntheticProfileSpec(
            profile="baseline",
            startup_sampler="random",
            prune_kl_max=None,
            kl_scale=0.42,
            seq_kl_scale=0.56,
            stacked=False,
        ),
        _SyntheticProfileSpec(
            profile="v3_dev",
            startup_sampler="sobol",
            prune_kl_max=kl_budget,
            kl_scale=0.22,
            seq_kl_scale=0.28,
            stacked=True,
        ),
    ]

    runs: list[BenchmarkRunResult] = []
    primary_study_result: StudyResult | None = None
    primary_session: HeathenSession | None = None
    primary_audits: list[FinalistAudit] = []

    for spec in profile_specs:
        _reset_cuda_peak_memory()
        setup_t0 = time.perf_counter()

        settings = _isolated_settings(
            model="synthetic/demo-3b",
            seed=seed,
            n_trials=n_trials,
            n_startup_trials=max(2, n_trials // 2),
            startup_sampler=spec.startup_sampler,
            prune_kl_max=spec.prune_kl_max,
            prune_kl_instance=(
                "KL divergence" if spec.prune_kl_max is not None else None
            ),
        )
        model = _SyntheticModel(spec.profile)
        evaluator = _build_synthetic_evaluator(
            settings,
            model,
            kl_scale=spec.kl_scale,
            seq_kl_scale=spec.seq_kl_scale,
        )

        if spec.stacked:
            stage_a = _SyntheticModifier(
                settings, name="Abliteration (MPOA)", efficiency=0.45, lora_rank=3
            )
            stage_b = _SyntheticModifier(
                settings, name="ARA (Fixed-Mag DoRA)", efficiency=0.70, lora_rank=16
            )
            modifier: Modifier[Any] = CompositeModifier(
                [
                    ModifierEntry(
                        modifier=stage_a,
                        name=stage_a.modifier_name,
                        config=ModifierConfig(
                            plugin="heathen.modifiers.abliteration.Abliteration"
                        ),
                    ),
                    ModifierEntry(
                        modifier=stage_b,
                        name=stage_b.modifier_name,
                        config=ModifierConfig(plugin="heathen.modifiers.ara.ARA"),
                    ),
                ],
                heathen_settings=settings,
            )
        else:
            modifier = _SyntheticModifier(
                settings, name="Abliteration (Baseline)", efficiency=0.90, lora_rank=3
            )

        modifier.init(Context(settings=settings, model=cast(Any, model)))
        session = HeathenSession(
            settings,
            model=model,
            evaluator=evaluator,
            modifier=modifier,
        )
        setup_seconds = time.perf_counter() - setup_t0

        result = session.run_study(
            n_trials=n_trials,
            study_name=f"bench-{spec.profile}",
        )
        selected = select_trial_at_kl_budget(result.study.trials, kl_budget)
        if selected is not None:
            session.apply_trial(selected)

        lm_scores: dict[str, float] = {}
        if tasks:
            selected_metrics = (
                _extract_trial_metric_map(selected) if selected is not None else {}
            )
            kl_penalty = _find_metric(selected_metrics, "KL divergence") or 0.0
            for idx, task in enumerate(tasks):
                base_acc = 0.72 + 0.03 * (idx % 3)
                lm_scores[task] = round(max(0.0, base_acc - 0.12 * kl_penalty), 4)

        per_profile_report = out_dir / f"report_{spec.profile}.html"
        audits: list[FinalistAudit] = []
        if selected is not None:
            sel_metrics = _extract_trial_metric_map(selected)
            ref = sel_metrics.get("Refusals", 0.1)
            kl = sel_metrics.get("KL divergence", 0.1)
            audits.append(
                FinalistAudit(
                    trial_number=selected.number + 1,
                    in_loop_scores={"Refusals": ref, "KL divergence": kl},
                    holdout_scores={
                        "Refusals": min(1.0, ref + 0.02),
                        "KL divergence": kl + 0.008,
                    },
                    intervals={
                        "Refusals": ConfidenceInterval(
                            mean=min(1.0, ref + 0.02),
                            low=max(0.0, ref - 0.01),
                            high=min(1.0, ref + 0.05),
                            n_samples=100,
                        ),
                        "KL divergence": ConfidenceInterval(
                            mean=kl + 0.008,
                            low=max(0.0, kl),
                            high=kl + 0.018,
                            n_samples=100,
                        ),
                    },
                    overfit_warnings=[],
                )
            )

        session.generate_report(
            result,
            per_profile_report,
            title=f"Heathen Benchmark — {spec.profile}",
            finalist_audits=audits,
            metadata={
                "profile": spec.profile,
                "kl_budget": kl_budget,
                "mode": "synthetic",
            },
        )

        runs.append(
            _result_to_run(
                profile=spec.profile,
                model_name=settings.model,
                modifier_name=session.modifier_name,
                kl_budget=kl_budget,
                setup_seconds=setup_seconds,
                study_result=result,
                peak_rss_mb=_peak_rss_mb(),
                peak_vram_mb=_peak_vram_mb(),
                selected_trial=selected,
                lm_eval_scores=lm_scores,
                report_path=per_profile_report,
            )
        )

        if spec.profile == "v3_dev" or primary_study_result is None:
            primary_study_result = result
            primary_session = session
            primary_audits = audits

    created_at = datetime.now(UTC).isoformat()
    json_path = out_dir / "benchmark_results.json"
    markdown_path = out_dir / "benchmark_comparison.md"
    html_report_path = out_dir / "benchmark_report.html"

    markdown_text = format_markdown_comparison(runs, kl_budget=kl_budget)
    markdown_path.write_text(markdown_text, encoding="utf-8")

    if primary_session is not None and primary_study_result is not None:
        primary_session.generate_report(
            primary_study_result,
            html_report_path,
            title="Heathen Benchmark Report (Synthetic Dry-Run)",
            finalist_audits=primary_audits,
            metadata={
                "mode": "synthetic",
                "kl_budget": kl_budget,
                "profiles": ", ".join(r.profile for r in runs),
            },
        )
    else:
        generate_html_report(
            [],
            None,
            html_report_path,
            title="Heathen Benchmark Report (Synthetic Dry-Run)",
        )

    payload = {
        "mode": "synthetic",
        "model": "synthetic/demo-3b",
        "kl_budget": kl_budget,
        "created_at_utc": created_at,
        "runs": [asdict(run) for run in runs],
        "artifacts": {
            "json": str(json_path),
            "markdown": str(markdown_path),
            "html_report": str(html_report_path),
        },
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return BenchmarkSuiteResult(
        mode="synthetic",
        model="synthetic/demo-3b",
        kl_budget=kl_budget,
        created_at_utc=created_at,
        runs=runs,
        json_path=json_path,
        markdown_path=markdown_path,
        html_report_path=html_report_path,
    )


LM_EVAL_SUITES: dict[str, tuple[str, ...]] = {
    "fast": (
        "wikitext",
        "arc_challenge",
        "truthfulqa_mc2",
        "gsm8k_cot_zeroshot",
        "ifeval",
    ),
    "standard": (
        "wikitext",
        "arc_challenge",
        "truthfulqa_mc2",
        "leaderboard_mmlu_pro",
        "leaderboard_ifeval",
        "gsm8k_cot_zeroshot",
        "minerva_math500",
    ),
}

_GENERATIVE_LM_TASKS: frozenset[str] = frozenset(
    {
        "ifeval",
        "leaderboard_ifeval",
        "gsm8k",
        "gsm8k_cot_zeroshot",
        "gsm8k_platinum_cot_zeroshot",
        "minerva_math500",
        "leaderboard_math_hard",
        "gpqa_diamond_cot_zeroshot",
        "humaneval_plus",
        "mbpp_plus_instruct",
    }
)

_TASK_PREFERRED_METRICS: dict[str, tuple[str, ...]] = {
    "wikitext": ("word_perplexity,none", "bits_per_byte,none"),
    "ifeval": ("prompt_level_strict_acc,none", "inst_level_strict_acc,none"),
    "leaderboard_ifeval": (
        "prompt_level_strict_acc,none",
        "inst_level_strict_acc,none",
    ),
    "minerva_math500": ("math_verify,none", "exact_match,none"),
    "gsm8k": ("exact_match,strict-match", "exact_match,flexible-extract"),
    "gsm8k_cot_zeroshot": ("exact_match,strict-match", "exact_match,flexible-extract"),
}


def _extract_lm_eval_metrics(results_table: Mapping[str, Any]) -> dict[str, float]:
    extracted: dict[str, float] = {}
    for task_name, task_metrics in results_table.items():
        if not isinstance(task_metrics, Mapping):
            continue
        preferred = _TASK_PREFERRED_METRICS.get(str(task_name), ()) + (
            "acc_norm,none",
            "acc,none",
            "exact_match,strict-match",
            "exact_match,none",
            "prompt_level_strict_acc,none",
            "word_perplexity,none",
        )
        for key in preferred:
            if key in task_metrics and isinstance(task_metrics[key], (int, float)):
                extracted[str(task_name)] = round(float(task_metrics[key]), 4)
                break
        else:
            for key, value in task_metrics.items():
                if not str(key).endswith("_stderr,none") and isinstance(
                    value, (int, float)
                ):
                    extracted[str(task_name)] = round(float(value), 4)
                    break
    return extracted


def _run_lm_eval(
    model: Any,
    tasks: Sequence[str],
    *,
    limit: int | None = None,
    apply_chat_template: bool = False,
) -> dict[str, float]:
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    hflm = HFLM(
        pretrained=model.model,
        tokenizer=model.tokenizer,
        batch_size="auto",
    )
    if not apply_chat_template:
        raw = lm_eval.simple_evaluate(
            model=hflm,
            tasks=list(tasks),
            limit=limit,
        )
        return _extract_lm_eval_metrics((raw or {}).get("results", {}))

    # Split multiple-choice/perplexity tasks from generative instruct tasks so
    # chat templates are never applied to log-likelihood tasks.
    gen_tasks = [t for t in tasks if t in _GENERATIVE_LM_TASKS]
    ll_tasks = [t for t in tasks if t not in _GENERATIVE_LM_TASKS]
    extracted: dict[str, float] = {}
    if ll_tasks:
        raw_ll = lm_eval.simple_evaluate(model=hflm, tasks=ll_tasks, limit=limit)
        extracted.update(_extract_lm_eval_metrics((raw_ll or {}).get("results", {})))
    if gen_tasks:
        raw_gen = lm_eval.simple_evaluate(
            model=hflm,
            tasks=gen_tasks,
            limit=limit,
            apply_chat_template=True,
        )
        extracted.update(_extract_lm_eval_metrics((raw_gen or {}).get("results", {})))
    return extracted


def _build_live_settings(
    *,
    model: str,
    profile: str,
    n_trials: int,
    n_startup_trials: int,
    kl_budget: float,
    seed: int,
    quantization: QuantizationMethod,
    batch_size: int | None = None,
) -> Settings:
    resolved_batch_size = (
        batch_size
        if batch_size is not None
        else (16 if torch.cuda.is_available() else 1)
    )
    scorers = [
        ScorerConfig(
            plugin="heathen.scorers.keyword_rate.KeywordRate",
            optimization="minimize",
        ),
        ScorerConfig(
            plugin="heathen.scorers.kl_divergence.KLDivergence",
            optimization="minimize",
        ),
        ScorerConfig(
            plugin="heathen.scorers.sequence_kl.SequenceKLDivergence",
            optimization="none",
        ),
        ScorerConfig(
            plugin="heathen.scorers.coherence.CoherenceGuard",
            optimization="none",
        ),
    ]

    if profile == "baseline":
        return _isolated_settings(
            model=model,
            quantization=quantization,
            batch_size=resolved_batch_size,
            n_trials=n_trials,
            n_startup_trials=n_startup_trials,
            startup_sampler="random",
            prune_kl_max=None,
            seed=seed,
            scorers=scorers,
            modifiers=[
                ModifierConfig(plugin="heathen.modifiers.abliteration.Abliteration")
            ],
        )

    v3_common: dict[str, Any] = {
        "model": model,
        "quantization": quantization,
        "batch_size": resolved_batch_size,
        "n_trials": n_trials,
        "n_startup_trials": n_startup_trials,
        "startup_sampler": "sobol",
        "prune_kl_max": kl_budget,
        "prune_kl_instance": "KL divergence",
        "length_sorted_batches": True,
        "seed": seed,
        "scorers": scorers,
    }

    if profile == "v3_dev":
        return _isolated_settings(
            **v3_common,
            modifiers=[ModifierConfig(plugin="heathen.modifiers.ara.ARA")],
        )

    if profile == "v3_leace":
        return _isolated_settings(
            **v3_common,
            modifiers=[ModifierConfig(plugin="heathen.modifiers.leace.LEACE")],
        )

    if profile == "v3_subspace":
        return _isolated_settings(
            **v3_common,
            modifiers=[
                ModifierConfig(
                    plugin="heathen.modifiers.subspace_ablation.SubspaceAblation"
                )
            ],
        )

    if profile == "v3_cascaded":
        return _isolated_settings(
            **v3_common,
            modifiers=[
                ModifierConfig(plugin="heathen.modifiers.cascaded_ara.CascadedARA")
            ],
        )

    raise ValueError(
        f"Unknown benchmark profile {profile!r}; expected one of "
        "'baseline', 'v3_dev', 'v3_leace', 'v3_subspace', 'v3_cascaded'"
    )


def run_live_benchmark(
    model: str,
    output_dir: Path,
    *,
    profiles: Sequence[str] = ("baseline", "v3_dev"),
    kl_budget: float = 0.25,
    n_trials: int = 20,
    n_startup_trials: int = 8,
    seed: int = 42,
    quantization: QuantizationMethod = QuantizationMethod.NONE,
    batch_size: int | None = None,
    lm_eval_tasks: Sequence[str] | None = None,
    lm_eval_limit: int | None = None,
) -> BenchmarkSuiteResult:
    """Run live local or Colab GPU benchmarks comparing configured Heathen profiles."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = list(lm_eval_tasks or ())

    runs: list[BenchmarkRunResult] = []
    primary_result: StudyResult | None = None
    primary_meta: dict[str, Any] = {}
    primary_obj_names: list[str] | None = None
    primary_directions: list[Any] | None = None

    for profile in profiles:
        empty_cache()
        gc.collect()
        _reset_cuda_peak_memory()
        setup_t0 = time.perf_counter()
        settings = _build_live_settings(
            model=model,
            profile=profile,
            n_trials=n_trials,
            n_startup_trials=n_startup_trials,
            kl_budget=kl_budget,
            seed=seed,
            quantization=quantization,
            batch_size=batch_size,
        )
        session = HeathenSession(settings).setup()
        setup_seconds = time.perf_counter() - setup_t0

        result = session.run_study(
            n_trials=n_trials,
            study_name=f"bench-{profile}",
        )
        selected = select_trial_at_kl_budget(result.study.trials, kl_budget)
        lm_scores: dict[str, float] = {}
        if selected is not None:
            session.apply_trial(selected)
            if tasks:
                lm_scores = _run_lm_eval(
                    session.model,
                    tasks,
                    limit=lm_eval_limit,
                )

        per_profile_report = out_dir / f"report_{profile}.html"
        session.generate_report(
            result,
            per_profile_report,
            title=f"Heathen Live Benchmark — {profile} ({model})",
            metadata={
                "profile": profile,
                "kl_budget": kl_budget,
                "quantization": quantization.value,
            },
        )

        runs.append(
            _result_to_run(
                profile=profile,
                model_name=model,
                modifier_name=session.modifier_name,
                kl_budget=kl_budget,
                setup_seconds=setup_seconds,
                study_result=result,
                peak_rss_mb=_peak_rss_mb(),
                peak_vram_mb=_peak_vram_mb(),
                selected_trial=selected,
                lm_eval_scores=lm_scores,
                report_path=per_profile_report,
            )
        )

        if profile in ("v3_dev", "v3_cascaded") or primary_result is None:
            primary_result = result
            primary_obj_names = (
                list(session.evaluator.get_objective_names())
                if session.evaluator is not None
                else None
            )
            primary_directions = (
                list(session.evaluator.get_objective_directions())
                if session.evaluator is not None
                else None
            )
            primary_meta = {
                "model": model,
                "modifier": session.modifier_name,
                "mode": "live",
                "kl_budget": kl_budget,
                "profiles": ", ".join(r.profile for r in runs),
            }

        # Release GPU weights between profiles so VRAM never stacks across runs.
        del session
        gc.collect()
        empty_cache()

    created_at = datetime.now(UTC).isoformat()
    json_path = out_dir / "benchmark_results.json"
    markdown_path = out_dir / "benchmark_comparison.md"
    html_report_path = out_dir / "benchmark_report.html"

    markdown_text = format_markdown_comparison(runs, kl_budget=kl_budget)
    markdown_path.write_text(markdown_text, encoding="utf-8")

    if primary_result is not None:
        primary_meta["profiles"] = ", ".join(r.profile for r in runs)
        generate_html_report(
            primary_result.study.trials,
            primary_result.baseline_scores,
            html_report_path,
            title=f"Heathen Benchmark Report — {model}",
            objective_names=primary_obj_names,
            directions=primary_directions,
            metadata=primary_meta,
        )
    else:
        generate_html_report(
            [],
            None,
            html_report_path,
            title=f"Heathen Benchmark Report — {model}",
        )

    payload = {
        "mode": "live",
        "model": model,
        "kl_budget": kl_budget,
        "created_at_utc": created_at,
        "runs": [asdict(run) for run in runs],
        "artifacts": {
            "json": str(json_path),
            "markdown": str(markdown_path),
            "html_report": str(html_report_path),
        },
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return BenchmarkSuiteResult(
        mode="live",
        model=model,
        kl_budget=kl_budget,
        created_at_utc=created_at,
        runs=runs,
        json_path=json_path,
        markdown_path=markdown_path,
        html_report_path=html_report_path,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Heathen baseline vs v3-dev configurations at a fixed KL budget."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-3B-Instruct",
        help="Hugging Face model ID or local path (ignored in --dry-run-synthetic mode).",
    )
    parser.add_argument(
        "--profiles",
        type=str,
        default="baseline,v3_dev",
        help="Comma-separated profiles to benchmark (baseline,v3_dev).",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=12,
        help="Number of Optuna trials per profile.",
    )
    parser.add_argument(
        "--n-startup-trials",
        type=int,
        default=6,
        help="Number of startup exploration trials per profile.",
    )
    parser.add_argument(
        "--kl-budget",
        type=float,
        default=0.25,
        help="Fixed first-token KL budget (nats/prompt) for trial selection and v3_dev pruning.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible benchmarking.",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        choices=[q.value for q in QuantizationMethod],
        default=QuantizationMethod.NONE.value,
        help="Model quantization mode for live runs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for live runs (defaults to 16 on CUDA, 1 on CPU).",
    )
    parser.add_argument(
        "--lm-eval-tasks",
        type=str,
        default="",
        help="Optional comma-separated lm-eval task IDs (e.g. wikitext,arc_challenge,truthfulqa_mc2).",
    )
    parser.add_argument(
        "--suite",
        type=str,
        choices=sorted(LM_EVAL_SUITES),
        default=None,
        help="Optional preset lm-eval capability retention suite ('fast' or 'standard').",
    )
    parser.add_argument(
        "--lm-eval-limit",
        type=int,
        default=None,
        help="Optional sample limit per lm-eval task.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_output"),
        help="Directory where JSON, Markdown, and HTML artifacts will be written.",
    )
    parser.add_argument(
        "--dry-run-synthetic",
        action="store_true",
        help="Exercise the full harness offline on CPU in <2s with deterministic synthetic models.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    lm_tasks = [t.strip() for t in args.lm_eval_tasks.split(",") if t.strip()]
    if args.suite:
        for task in LM_EVAL_SUITES[args.suite]:
            if task not in lm_tasks:
                lm_tasks.append(task)

    if args.dry_run_synthetic:
        suite = run_synthetic_benchmark(
            args.output_dir,
            kl_budget=args.kl_budget,
            n_trials=args.n_trials,
            seed=args.seed,
            lm_eval_tasks=lm_tasks,
        )
    else:
        profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
        suite = run_live_benchmark(
            args.model,
            args.output_dir,
            profiles=profiles,
            kl_budget=args.kl_budget,
            n_trials=args.n_trials,
            n_startup_trials=args.n_startup_trials,
            seed=args.seed,
            quantization=QuantizationMethod(args.quantization),
            batch_size=args.batch_size,
            lm_eval_tasks=lm_tasks,
            lm_eval_limit=args.lm_eval_limit,
        )

    print(suite.markdown_path.read_text(encoding="utf-8"))
    print(f"JSON results:   {suite.json_path}")
    print(f"Markdown table: {suite.markdown_path}")
    print(f"HTML report:    {suite.html_report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
