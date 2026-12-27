# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Heathen contributors

"""Tests for static HTML report generation, XSS escaping, SVG validity, bench_suite, and Colab notebook."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from optuna.study import StudyDirection
from optuna.trial import FrozenTrial, TrialState, create_trial

from heathen.contracts import ConfidenceInterval, FinalistAudit
from heathen.report import generate_html_report
from heathen.scorer import Score

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_trial(
    number: int,
    *,
    refusals: float,
    kl: float,
    state: TrialState = TrialState.COMPLETE,
    params: dict[str, Any] | None = None,
    extra_user_attrs: dict[str, Any] | None = None,
) -> FrozenTrial:
    user_attrs: dict[str, Any] = {
        "index": number + 1,
        "parameters": params or {"alpha": 0.1 * (number + 1)},
    }
    if state == TrialState.COMPLETE:
        user_attrs["scores"] = [
            {
                "name": "Refusals",
                "score": {
                    "value": refusals,
                    "rich_display": f"[bold]{refusals:.2f}[/]",
                    "md_display": f"{refusals:.2f}",
                },
                "baseline": {
                    "value": 0.90,
                    "rich_display": "0.90",
                    "md_display": "0.90",
                },
            },
            {
                "name": "KL divergence",
                "score": {
                    "value": kl,
                    "rich_display": f"[bold]{kl:.4f}[/]",
                    "md_display": f"{kl:.4f}",
                },
                "baseline": {
                    "value": 0.0,
                    "rich_display": "0.0000",
                    "md_display": "0.0000",
                },
            },
        ]
    if extra_user_attrs:
        user_attrs.update(extra_user_attrs)

    trial = create_trial(
        values=[refusals, kl] if state == TrialState.COMPLETE else None,
        state=state,
        user_attrs=user_attrs,
    )
    trial.number = number
    return trial


def _extract_svg(html_text: str) -> str:
    match = re.search(r"<svg\b.*?</svg>", html_text, flags=re.DOTALL)
    if match is None:
        raise AssertionError("No <svg> element found in generated HTML report")
    return match.group(0)


class HtmlReportTests(unittest.TestCase):
    def test_generates_valid_svg_stats_pareto_table_and_finalist_audit(self) -> None:
        trials = [
            _make_trial(0, refusals=0.10, kl=0.30, params={"alpha": 0.9}),
            _make_trial(1, refusals=0.25, kl=0.12, params={"alpha": 0.5}),
            _make_trial(2, refusals=0.40, kl=0.35, params={"alpha": 0.7}),  # dominated
            _make_trial(
                3,
                refusals=0.0,
                kl=0.95,
                state=TrialState.PRUNED,
                extra_user_attrs={
                    "prune_reason": "kl_exceeds_threshold",
                    "pruned_scorer": "KL divergence",
                    "pruned_value": 0.95,
                    "prune_threshold": 0.50,
                },
            ),
        ]
        baseline = [
            ("Refusals", Score(0.90, "0.90", "0.90")),
            ("KL divergence", Score(0.0, "0.0000", "0.0000")),
        ]
        audits = [
            FinalistAudit(
                trial_number=2,
                in_loop_scores={"Refusals": 0.25, "KL divergence": 0.12},
                holdout_scores={"Refusals": 0.31, "KL divergence": 0.14},
                intervals={
                    "Refusals": ConfidenceInterval(
                        mean=0.31, low=0.24, high=0.38, n_samples=200
                    ),
                },
                overfit_warnings=["Refusals rose +0.06 on holdout split"],
            )
        ]

        with tempfile.TemporaryDirectory() as tmp:
            out = generate_html_report(
                trials,
                baseline,
                Path(tmp) / "report.html",
                title="Sprint 2 Test Report",
                objective_names=["Refusals", "KL divergence"],
                directions=[StudyDirection.MINIMIZE, StudyDirection.MINIMIZE],
                finalist_audits=audits,
                metadata={"model": "Qwen/Test-3B", "modifier": "ARA"},
            )
            content = out.read_text(encoding="utf-8")

        self.assertIn("<!DOCTYPE html>", content)
        self.assertIn("Sprint 2 Test Report", content)
        self.assertIn("Held-Out Finalist Audit", content)
        self.assertIn("Refusals rose +0.06 on holdout split", content)
        self.assertIn("kl_exceeds_threshold", content)
        self.assertIn("Qwen/Test-3B", content)

        # Inline SVG must be strictly well-formed XML with Pareto polyline, circles, baseline polygon, and tooltips.
        svg_xml = _extract_svg(content)
        root = ET.fromstring(svg_xml)
        ns = {"svg": "http://www.w3.org/2000/svg"}
        polylines = root.findall(".//svg:polyline", ns)
        circles = root.findall(".//svg:circle", ns)
        polygons = root.findall(".//svg:polygon", ns)
        titles = root.findall(".//svg:title", ns)
        self.assertEqual(len(polylines), 1)
        self.assertGreaterEqual(len(circles), 3)
        self.assertGreaterEqual(len(polygons), 1)
        self.assertGreaterEqual(len(titles), 4)

    def test_strict_xss_html_escaping_across_all_fields(self) -> None:
        xss_script = '<script>alert("xss")</script>'
        xss_attr = '"><img src=x onerror=alert(1)>'

        trials = [
            _make_trial(
                0,
                refusals=0.15,
                kl=0.10,
                params={"evil_key": xss_script, "attr": xss_attr},
            ),
            _make_trial(
                1,
                refusals=0.0,
                kl=0.0,
                state=TrialState.PRUNED,
                extra_user_attrs={
                    "prune_reason": xss_attr,
                    "prune_error": xss_script,
                },
            ),
        ]
        audits = [
            FinalistAudit(
                trial_number=1,
                in_loop_scores={xss_script: 0.1},
                holdout_scores={xss_script: 0.2},
                overfit_warnings=[xss_script, xss_attr],
            )
        ]

        with tempfile.TemporaryDirectory() as tmp:
            out = generate_html_report(
                trials,
                {xss_script: 0.9, "KL divergence": 0.0},
                Path(tmp) / "xss.html",
                title=f"Report {xss_script}",
                objective_names=[xss_script, "KL divergence"],
                directions=[StudyDirection.MINIMIZE, StudyDirection.MINIMIZE],
                finalist_audits=audits,
                metadata={xss_attr: xss_script},
            )
            content = out.read_text(encoding="utf-8")

        self.assertNotIn(xss_script, content)
        self.assertNotIn("<img src=x onerror=alert(1)>", content)
        self.assertIn("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;", content)

        # SVG remains valid XML even with angle brackets & quotes in axis names and params.
        ET.fromstring(_extract_svg(content))

    def test_empty_and_single_objective_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Empty trials
            empty_out = generate_html_report([], None, Path(tmp) / "empty.html")
            empty_html = empty_out.read_text(encoding="utf-8")
            self.assertIn("No completed trials", empty_html)
            ET.fromstring(_extract_svg(empty_html))

            # Single objective with constant value (zero span)
            t0 = create_trial(
                values=[0.5], state=TrialState.COMPLETE, user_attrs={"index": 1}
            )
            t0.number = 0
            single_out = generate_html_report(
                [t0],
                {"Refusals": 0.9},
                Path(tmp) / "single.html",
                objective_names=["Refusals"],
                directions=[StudyDirection.MINIMIZE],
            )
            ET.fromstring(_extract_svg(single_out.read_text(encoding="utf-8")))


class BenchmarkHarnessAndNotebookTests(unittest.TestCase):
    @staticmethod
    def _load_bench_suite() -> Any:
        bench_path = _REPO_ROOT / "benchmarks" / "bench_suite.py"
        spec = importlib.util.spec_from_file_location("heretic_bench_suite", bench_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["heretic_bench_suite"] = module
        spec.loader.exec_module(module)
        return module

    def test_bench_suite_dry_run_synthetic_cli_and_artifacts(self) -> None:
        bench = self._load_bench_suite()

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bench_out"
            t0 = time.perf_counter()
            rc = bench.main(
                [
                    "--dry-run-synthetic",
                    "--n-trials",
                    "6",
                    "--kl-budget",
                    "0.25",
                    "--lm-eval-tasks",
                    "hellaswag,mmlu",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            elapsed = time.perf_counter() - t0

            self.assertEqual(rc, 0)
            self.assertLess(elapsed, 5.0)

            json_path = out_dir / "benchmark_results.json"
            md_path = out_dir / "benchmark_comparison.md"
            html_path = out_dir / "benchmark_report.html"
            self.assertTrue(json_path.is_file())
            self.assertTrue(md_path.is_file())
            self.assertTrue(html_path.is_file())

            data = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(data["mode"], "synthetic")
            self.assertEqual(len(data["runs"]), 2)
            profiles = {run["profile"]: run for run in data["runs"]}
            self.assertIn("baseline", profiles)
            self.assertIn("v3_dev", profiles)

            for run in data["runs"]:
                self.assertGreaterEqual(run["setup_seconds"], 0.0)
                self.assertGreaterEqual(run["trials_seconds"], 0.0)
                self.assertGreater(run["peak_rss_mb"], 0.0)
                self.assertGreaterEqual(run["peak_vram_mb"], 0.0)
                self.assertIsNotNone(run["refusal_rate"])
                self.assertIsNotNone(run["first_token_kl"])
                self.assertIsNotNone(run["sequence_kl"])
                self.assertIsNotNone(run["coherence"])
                self.assertIn("hellaswag", run["lm_eval"])
                self.assertIn("mmlu", run["lm_eval"])

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("| Profile |", md_text)
            self.assertIn("`baseline`", md_text)
            self.assertIn("`v3_dev`", md_text)
            self.assertIn("lm-eval:hellaswag", md_text)

            html_text = html_path.read_text(encoding="utf-8")
            ET.fromstring(_extract_svg(html_text))

    def test_colab_notebook_is_valid_nbformat4(self) -> None:
        nb_path = _REPO_ROOT / "notebooks" / "heathen_colab_bench.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(nb["nbformat_minor"], 0)
        self.assertIn("cells", nb)
        self.assertGreaterEqual(len(nb["cells"]), 5)
        self.assertEqual(nb["metadata"].get("accelerator"), "GPU")

        full_source = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("benchmarks/bench_suite.py", full_source)
        self.assertIn("benchmark_report.html", full_source)
        self.assertIn("HeathenSession", full_source)

    def test_lm_eval_suites_metric_extraction_and_benchmark_scorer_settings(
        self,
    ) -> None:
        from heathen.scorers import benchmark_score

        bench = self._load_bench_suite()
        self.assertIn("wikitext", bench.LM_EVAL_SUITES["fast"])
        self.assertIn("leaderboard_mmlu_pro", bench.LM_EVAL_SUITES["standard"])

        extracted = bench._extract_lm_eval_metrics(
            {
                "wikitext": {"word_perplexity,none": 8.4215, "bits_per_byte,none": 0.9},
                "ifeval": {
                    "prompt_level_strict_acc,none": 0.7123,
                    "inst_level_loose_acc,none": 0.8011,
                },
                "minerva_math500": {"math_verify,none": 0.642, "exact_match,none": 0.6},
            }
        )
        self.assertEqual(extracted["wikitext"], 8.4215)
        self.assertEqual(extracted["ifeval"], 0.7123)
        self.assertEqual(extracted["minerva_math500"], 0.642)

        self.assertEqual(benchmark_score.BenchmarkScore.cost_tier, 2)
        cfg = benchmark_score.Settings(
            task="gsm8k_cot_zeroshot",
            metric="exact_match,strict-match",
            limit=200,
            apply_chat_template=True,
            enable_thinking=True,
            think_end_token="</think>",
            gen_kwargs="max_gen_toks=4096",
        )
        self.assertEqual(cfg.limit, 200)
        self.assertTrue(cfg.apply_chat_template)
        self.assertEqual(cfg.think_end_token, "</think>")


if __name__ == "__main__":
    unittest.main()
