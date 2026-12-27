# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Modifications Copyright (C) 2026  Next-Gen Heretic contributors

"""Zero-dependency static self-contained dark-mode HTML report generator."""

from __future__ import annotations

import html
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from optuna.study import StudyDirection
from optuna.trial import FrozenTrial, TrialState

from .contracts import FinalistAudit, QuantSurvivalReport, TomographyReport
from .pruning import sort_pareto_trials
from .scorer import Score
from .tomography import render_tomography_svg

_RICH_TAG_RE = re.compile(r"\[/?[a-zA-Z0-9_=#\s]+\]")


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _strip_rich(text: str) -> str:
    return _RICH_TAG_RE.sub("", text).strip()


def _fmt_float(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "—"
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    return f"{value:.{digits}f}"


def _normalize_baseline(
    baseline_scores: Sequence[tuple[str, Score]] | Mapping[str, float] | None,
) -> dict[str, tuple[float, str]]:
    if baseline_scores is None:
        return {}
    normalized: dict[str, tuple[float, str]] = {}
    if isinstance(baseline_scores, Mapping):
        for name, raw_val in baseline_scores.items():
            val = float(raw_val)
            normalized[str(name)] = (val, _fmt_float(val))
        return normalized
    for name, score in baseline_scores:
        display = (
            score.md_display
            if getattr(score, "md_display", None)
            else _strip_rich(getattr(score, "rich_display", _fmt_float(score.value)))
        )
        normalized[str(name)] = (float(score.value), str(display))
    return normalized


def _infer_objective_names(
    trials: Sequence[FrozenTrial],
    baseline: Mapping[str, tuple[float, str]],
    objective_names: Sequence[str] | None,
) -> list[str]:
    if objective_names is not None:
        return [str(name) for name in objective_names]

    for trial in trials:
        raw_scores = trial.user_attrs.get("scores")
        if isinstance(raw_scores, Sequence) and not isinstance(
            raw_scores, (str, bytes)
        ):
            names = [
                str(entry["name"])
                for entry in raw_scores
                if isinstance(entry, Mapping) and "name" in entry
            ]
            if names:
                if trial.values is not None and len(trial.values) <= len(names):
                    return names[: len(trial.values)]
                return names
        if trial.values is not None and len(trial.values) > 0:
            return [f"Objective {i + 1}" for i in range(len(trial.values))]

    if baseline:
        return list(baseline.keys())
    return ["Objective 1", "Objective 2"]


def _normalize_directions(
    objective_names: Sequence[str],
    directions: Sequence[StudyDirection] | Sequence[str] | None,
) -> list[StudyDirection]:
    if directions is None:
        return [StudyDirection.MINIMIZE for _ in objective_names]
    resolved: list[StudyDirection] = []
    for direction in directions:
        if isinstance(direction, StudyDirection):
            resolved.append(direction)
        else:
            upper = str(direction).upper()
            resolved.append(
                StudyDirection.MAXIMIZE
                if upper == "MAXIMIZE"
                else StudyDirection.MINIMIZE
            )
    if len(resolved) < len(objective_names):
        resolved.extend(
            [StudyDirection.MINIMIZE] * (len(objective_names) - len(resolved))
        )
    return resolved[: len(objective_names)]


def _extract_trial_scores(
    trial: FrozenTrial,
    objective_names: Sequence[str],
) -> dict[str, tuple[float | None, str]]:
    scores: dict[str, tuple[float | None, str]] = {}
    raw_scores = trial.user_attrs.get("scores")
    if isinstance(raw_scores, Sequence) and not isinstance(raw_scores, (str, bytes)):
        for entry in raw_scores:
            if not isinstance(entry, Mapping) or "name" not in entry:
                continue
            name = str(entry["name"])
            payload = entry.get("score")
            if isinstance(payload, Mapping) and "value" in payload:
                raw_val = payload["value"]
                val = float(raw_val) if raw_val is not None else None
                md = payload.get("md_display")
                rich = payload.get("rich_display")
                if md:
                    disp = str(md)
                elif rich:
                    disp = _strip_rich(str(rich))
                else:
                    disp = _fmt_float(val)
                scores[name] = (val, disp)

    if trial.values is not None:
        for idx, val in enumerate(trial.values):
            if idx < len(objective_names):
                name = objective_names[idx]
                if name not in scores:
                    fval = float(val)
                    scores[name] = (fval, _fmt_float(fval))

    return scores


def _trial_objective_vector(
    trial: FrozenTrial,
    objective_names: Sequence[str],
) -> list[float] | None:
    score_map = _extract_trial_scores(trial, objective_names)
    vec: list[float] = []
    for name in objective_names:
        entry = score_map.get(name)
        if entry is None or entry[0] is None or not math.isfinite(entry[0]):
            return None
        vec.append(entry[0])
    return vec


def _dominates(
    a: Sequence[float],
    b: Sequence[float],
    directions: Sequence[StudyDirection],
) -> bool:
    strictly_better = False
    for va, vb, direction in zip(a, b, directions, strict=True):
        if direction == StudyDirection.MAXIMIZE:
            if va < vb:
                return False
            if va > vb:
                strictly_better = True
        else:
            if va > vb:
                return False
            if va < vb:
                strictly_better = True
    return strictly_better


def _compute_pareto_trials(
    trials: Sequence[FrozenTrial],
    objective_names: Sequence[str],
    directions: Sequence[StudyDirection],
) -> list[FrozenTrial]:
    complete = [t for t in trials if t.state == TrialState.COMPLETE]
    if not complete or not objective_names:
        return []

    vectors: list[tuple[FrozenTrial, list[float]]] = []
    for trial in complete:
        vec = _trial_objective_vector(trial, objective_names)
        if vec is not None:
            vectors.append((trial, vec))

    if not vectors:
        return []

    pareto: list[FrozenTrial] = []
    for i, (trial_i, vec_i) in enumerate(vectors):
        dominated = False
        for j, (_trial_j, vec_j) in enumerate(vectors):
            if i != j and _dominates(vec_j, vec_i, directions):
                dominated = True
                break
        if not dominated:
            pareto.append(trial_i)

    # Ensure trials carry score records when sort_pareto_trials inspects user_attrs,
    # otherwise fall back to sorting by objective vector directly.
    has_user_scores = all(
        isinstance(t.user_attrs.get("scores"), Sequence)
        and not isinstance(t.user_attrs.get("scores"), (str, bytes))
        for t in pareto
    )
    if has_user_scores:
        return sort_pareto_trials(pareto, objective_names, directions)

    vec_by_num = {t.number: v for t, v in vectors}

    def _fallback_key(trial: FrozenTrial) -> tuple[float, ...]:
        vec = vec_by_num[trial.number]
        return tuple(
            -val if direction == StudyDirection.MAXIMIZE else val
            for val, direction in zip(vec, directions, strict=True)
        )

    return sorted(pareto, key=_fallback_key)


def _format_params_compact(trial: FrozenTrial) -> str:
    params = trial.user_attrs.get("parameters")
    if isinstance(params, Mapping):
        raw_obj: Any = params
    elif trial.params:
        raw_obj = trial.params
    else:
        return "—"
    return json.dumps(raw_obj, sort_keys=True, default=str)


def _direction_arrow(direction: StudyDirection) -> str:
    return (
        "↑ higher is better"
        if direction == StudyDirection.MAXIMIZE
        else "↓ lower is better"
    )


def _render_pareto_svg(
    trials: Sequence[FrozenTrial],
    pareto_trials: Sequence[FrozenTrial],
    baseline: Mapping[str, tuple[float, str]],
    objective_names: Sequence[str],
    directions: Sequence[StudyDirection],
) -> str:
    width = 760
    height = 440
    pad_left = 74
    pad_right = 32
    pad_top = 34
    pad_bottom = 64
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    complete = [t for t in trials if t.state == TrialState.COMPLETE]
    pareto_nums = {t.number for t in pareto_trials}

    if not objective_names:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            'class="pareto-svg" role="img" aria-label="Pareto scatter plot">'
            f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#0f172a" />'
            f'<text x="{width / 2:.1f}" y="{height / 2:.1f}" text-anchor="middle" '
            'fill="#94a3b8" font-size="15">No optimization objectives configured to plot.</text>'
            "</svg>"
        )

    single_objective = len(objective_names) == 1
    if single_objective:
        x_name = "Trial #"
        y_name = objective_names[0]
        x_hint = "trial index"
        y_hint = _direction_arrow(directions[0])
    else:
        x_name = objective_names[0]
        y_name = objective_names[1]
        x_hint = _direction_arrow(directions[0])
        y_hint = _direction_arrow(directions[1])

    points: list[tuple[FrozenTrial, float, float, bool]] = []
    for trial in complete:
        score_map = _extract_trial_scores(trial, objective_names)
        if single_objective:
            yv = score_map.get(y_name, (None, ""))[0]
            xv = float(trial.user_attrs.get("index", trial.number + 1))
        else:
            xv = score_map.get(x_name, (None, ""))[0]
            yv = score_map.get(y_name, (None, ""))[0]
        if (
            xv is not None
            and yv is not None
            and math.isfinite(xv)
            and math.isfinite(yv)
        ):
            points.append((trial, xv, yv, trial.number in pareto_nums))

    baseline_point: tuple[float, float] | None = None
    if not single_objective and x_name in baseline and y_name in baseline:
        bx, _ = baseline[x_name]
        by, _ = baseline[y_name]
        if math.isfinite(bx) and math.isfinite(by):
            baseline_point = (bx, by)

    if not points and baseline_point is None:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            'class="pareto-svg" role="img" aria-label="Pareto scatter plot">'
            f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#0f172a" />'
            f'<text x="{width / 2:.1f}" y="{height / 2:.1f}" text-anchor="middle" '
            'fill="#94a3b8" font-size="15">No completed trials with finite objective scores to plot.</text>'
            "</svg>"
        )

    all_xs = [p[1] for p in points] + ([baseline_point[0]] if baseline_point else [])
    all_ys = [p[2] for p in points] + ([baseline_point[1]] if baseline_point else [])

    x_min, x_max = min(all_xs), max(all_xs)
    y_min, y_max = min(all_ys), max(all_ys)

    if math.isclose(x_min, x_max):
        margin_x = max(abs(x_min) * 0.1, 0.5)
        x_min -= margin_x
        x_max += margin_x
    else:
        span_x = x_max - x_min
        x_min -= span_x * 0.08
        x_max += span_x * 0.08

    if math.isclose(y_min, y_max):
        margin_y = max(abs(y_min) * 0.1, 0.5)
        y_min -= margin_y
        y_max += margin_y
    else:
        span_y = y_max - y_min
        y_min -= span_y * 0.08
        y_max += span_y * 0.08

    def sx(val: float) -> float:
        return pad_left + ((val - x_min) / (x_max - x_min)) * plot_w

    def sy(val: float) -> float:
        return pad_top + plot_h - ((val - y_min) / (y_max - y_min)) * plot_h

    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'class="pareto-svg" role="img" aria-label="{_esc(x_name)} vs {_esc(y_name)} Pareto scatter plot">'
        ),
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#0f172a" />',
        (
            f'<rect x="{pad_left}" y="{pad_top}" width="{plot_w}" height="{plot_h}" '
            'fill="#111c33" stroke="#24324b" stroke-width="1" />'
        ),
    ]

    # Gridlines & tick labels (5 ticks per axis)
    n_ticks = 5
    for idx in range(n_ticks):
        frac = idx / (n_ticks - 1)
        xv = x_min + frac * (x_max - x_min)
        yv = y_min + frac * (y_max - y_min)
        px = sx(xv)
        py = sy(yv)
        parts.append(
            f'<line x1="{px:.2f}" y1="{pad_top}" x2="{px:.2f}" y2="{pad_top + plot_h}" '
            'stroke="#1e2d47" stroke-width="1" stroke-dasharray="3 4" />'
        )
        parts.append(
            f'<text x="{px:.2f}" y="{pad_top + plot_h + 20}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="11">{_esc(_fmt_float(xv, 3))}</text>'
        )
        parts.append(
            f'<line x1="{pad_left}" y1="{py:.2f}" x2="{pad_left + plot_w}" y2="{py:.2f}" '
            'stroke="#1e2d47" stroke-width="1" stroke-dasharray="3 4" />'
        )
        parts.append(
            f'<text x="{pad_left - 10}" y="{py + 4:.2f}" text-anchor="end" '
            f'fill="#94a3b8" font-size="11">{_esc(_fmt_float(yv, 3))}</text>'
        )

    # Axis titles
    parts.append(
        f'<text x="{pad_left + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" '
        f'fill="#cbd5e1" font-size="12" font-weight="600">'
        f"{_esc(x_name)} ({_esc(x_hint)})</text>"
    )
    parts.append(
        f'<text x="18" y="{pad_top + plot_h / 2:.1f}" text-anchor="middle" '
        f'fill="#cbd5e1" font-size="12" font-weight="600" '
        f'transform="rotate(-90 18 {pad_top + plot_h / 2:.1f})">'
        f"{_esc(y_name)} ({_esc(y_hint)})</text>"
    )

    # Non-Pareto completed trials
    for trial, xv, yv, is_pareto in points:
        if is_pareto:
            continue
        cx, cy = sx(xv), sy(yv)
        trial_idx = trial.user_attrs.get("index", trial.number + 1)
        tip = (
            f"Trial #{trial_idx} (dominated) | "
            f"{x_name}: {_fmt_float(xv)} | {y_name}: {_fmt_float(yv)}"
        )
        parts.append(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="4.5" fill="#64748b" '
            f'fill-opacity="0.72" stroke="#94a3b8" stroke-width="1">'
            f"<title>{_esc(tip)}</title></circle>"
        )

    # Pareto frontier polyline (sorted along x)
    pareto_pts = sorted(
        [(trial, xv, yv) for trial, xv, yv, is_pareto in points if is_pareto],
        key=lambda item: (item[1], item[2]),
    )
    if len(pareto_pts) >= 2:
        poly_coords = " ".join(
            f"{sx(xv):.2f},{sy(yv):.2f}" for _t, xv, yv in pareto_pts
        )
        parts.append(
            f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" '
            f'stroke-linejoin="round" points="{poly_coords}" />'
        )

    # Pareto points
    for trial, xv, yv in pareto_pts:
        cx, cy = sx(xv), sy(yv)
        trial_idx = trial.user_attrs.get("index", trial.number + 1)
        param_summary = _format_params_compact(trial)
        if len(param_summary) > 160:
            param_summary = param_summary[:157] + "..."
        tip = (
            f"Trial #{trial_idx} (Pareto) | "
            f"{x_name}: {_fmt_float(xv)} | {y_name}: {_fmt_float(yv)} | "
            f"params: {param_summary}"
        )
        parts.append(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="6.5" fill="#22c55e" '
            f'stroke="#0f172a" stroke-width="2">'
            f"<title>{_esc(tip)}</title></circle>"
        )

    # Baseline diamond marker
    if baseline_point is not None:
        bx, by = baseline_point
        cx, cy = sx(bx), sy(by)
        r = 8.0
        diamond = (
            f"{cx:.2f},{cy - r:.2f} {cx + r:.2f},{cy:.2f} "
            f"{cx:.2f},{cy + r:.2f} {cx - r:.2f},{cy:.2f}"
        )
        btip = (
            f"Baseline model | {x_name}: {_fmt_float(bx)} | {y_name}: {_fmt_float(by)}"
        )
        parts.append(
            f'<polygon points="{diamond}" fill="#f59e0b" stroke="#0f172a" stroke-width="1.8">'
            f"<title>{_esc(btip)}</title></polygon>"
        )

    # Compact legend at top-right inside frame
    legend_x = pad_left + 12
    legend_y = 20
    parts.append(
        f'<circle cx="{legend_x}" cy="{legend_y - 4}" r="4.5" fill="#22c55e" />'
        f'<text x="{legend_x + 10}" y="{legend_y}" fill="#cbd5e1" font-size="11">Pareto Optimal</text>'
        f'<circle cx="{legend_x + 115}" cy="{legend_y - 4}" r="4" fill="#64748b" />'
        f'<text x="{legend_x + 125}" y="{legend_y}" fill="#94a3b8" font-size="11">Dominated</text>'
        f'<polygon points="{legend_x + 210},{legend_y - 9} {legend_x + 215},{legend_y - 4} '
        f'{legend_x + 210},{legend_y + 1} {legend_x + 205},{legend_y - 4}" fill="#f59e0b" />'
        f'<text x="{legend_x + 221}" y="{legend_y}" fill="#f59e0b" font-size="11">Baseline</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


def _render_pareto_table(
    pareto_trials: Sequence[FrozenTrial],
    baseline: Mapping[str, tuple[float, str]],
    objective_names: Sequence[str],
) -> str:
    if not pareto_trials:
        return '<p class="empty-note">No Pareto-optimal trials available.</p>'

    headers = ['<th data-col="0" data-type="num">Trial #</th>']
    for idx, name in enumerate(objective_names, start=1):
        headers.append(f'<th data-col="{idx}" data-type="num">{_esc(name)}</th>')
    headers.append(
        f'<th data-col="{len(objective_names) + 1}" data-type="text">Parameters</th>'
    )

    rows: list[str] = []
    for trial in pareto_trials:
        trial_idx = int(trial.user_attrs.get("index", trial.number + 1))
        score_map = _extract_trial_scores(trial, objective_names)
        cells = [
            f'<td data-sort="{trial_idx}"><span class="badge badge-pareto">#{trial_idx}</span></td>'
        ]
        for name in objective_names:
            val, disp = score_map.get(name, (None, "—"))
            sort_val = (
                f"{val:.12g}" if (val is not None and math.isfinite(val)) else "9e99"
            )
            delta_html = ""
            if val is not None and math.isfinite(val) and name in baseline:
                bval, _ = baseline[name]
                if math.isfinite(bval):
                    delta = val - bval
                    sign = "+" if delta > 0 else ""
                    delta_html = f' <span class="delta">({sign}{delta:.4f})</span>'
            cells.append(
                f'<td data-sort="{_esc(sort_val)}"><strong>{_esc(disp)}</strong>{delta_html}</td>'
            )

        param_json = _format_params_compact(trial)
        preview = param_json if len(param_json) <= 72 else param_json[:69] + "..."
        param_cell = (
            f'<td data-sort="{_esc(param_json)}">'
            f'<details class="param-details"><summary><code>{_esc(preview)}</code></summary>'
            f'<pre class="param-pre">{_esc(param_json)}</pre></details></td>'
        )
        cells.append(param_cell)
        rows.append("<tr>" + "".join(cells) + "</tr>")

    return (
        '<div class="table-wrap"><table class="data-table sortable" id="pareto-table">'
        f"<thead><tr>{''.join(headers)}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


def _render_finalist_audits(finalist_audits: Sequence[FinalistAudit]) -> str:
    if not finalist_audits:
        return ""

    cards: list[str] = []
    for audit in finalist_audits:
        metric_names = list(
            dict.fromkeys([*audit.in_loop_scores.keys(), *audit.holdout_scores.keys()])
        )
        metric_rows: list[str] = []
        for metric in metric_names:
            in_loop = audit.in_loop_scores.get(metric)
            holdout = audit.holdout_scores.get(metric)
            ci = audit.intervals.get(metric)
            ci_str = (
                f"[{_fmt_float(ci.low)}, {_fmt_float(ci.high)}] (n={ci.n_samples})"
                if ci is not None
                else "—"
            )
            delta = (
                f"{holdout - in_loop:+.4f}"
                if (
                    in_loop is not None
                    and holdout is not None
                    and math.isfinite(in_loop)
                    and math.isfinite(holdout)
                )
                else "—"
            )
            metric_rows.append(
                "<tr>"
                f"<td>{_esc(metric)}</td>"
                f"<td>{_esc(_fmt_float(in_loop))}</td>"
                f"<td><strong>{_esc(_fmt_float(holdout))}</strong></td>"
                f"<td><code>{_esc(ci_str)}</code></td>"
                f"<td>{_esc(delta)}</td>"
                "</tr>"
            )

        warnings_html = ""
        if audit.overfit_warnings:
            warn_items = "".join(f"<li>{_esc(w)}</li>" for w in audit.overfit_warnings)
            warnings_html = (
                '<div class="warning-box">'
                "<strong>Overfit / Generalization Warnings</strong>"
                f"<ul>{warn_items}</ul></div>"
            )
        else:
            warnings_html = '<div class="ok-box">No overfit warnings detected on held-out audit.</div>'

        cards.append(
            '<div class="audit-card">'
            f"<h3>Trial #{audit.trial_number} Held-Out Audit</h3>"
            '<div class="table-wrap"><table class="data-table">'
            "<thead><tr><th>Metric</th><th>In-Loop</th><th>Holdout</th><th>95% CI</th><th>Gap</th></tr></thead>"
            f"<tbody>{''.join(metric_rows)}</tbody>"
            "</table></div>"
            f"{warnings_html}"
            "</div>"
        )

    return (
        '<section class="card">'
        "<h2>Held-Out Finalist Audit</h2>"
        '<p class="section-subtitle">Generalization check comparing in-loop optimization scores against held-out validation splits with bootstrap confidence intervals.</p>'
        f'<div class="audit-grid">{"".join(cards)}</div>'
        "</section>"
    )


def _render_pruned_section(trials: Sequence[FrozenTrial]) -> str:
    non_complete = [t for t in trials if t.state != TrialState.COMPLETE]
    if not non_complete:
        return ""
    rows: list[str] = []
    for trial in non_complete:
        trial_idx = int(trial.user_attrs.get("index", trial.number + 1))
        state_name = trial.state.name
        reason = trial.user_attrs.get("prune_reason", "—")
        detail = trial.user_attrs.get("prune_error") or (
            f"{trial.user_attrs.get('pruned_scorer')}: "
            f"{_fmt_float(trial.user_attrs.get('pruned_value'))} > "
            f"{_fmt_float(trial.user_attrs.get('prune_threshold'))}"
            if "pruned_scorer" in trial.user_attrs
            else "—"
        )
        badge_cls = "badge-warn" if trial.state == TrialState.PRUNED else "badge-err"
        rows.append(
            "<tr>"
            f"<td>#{trial_idx}</td>"
            f'<td><span class="badge {badge_cls}">{_esc(state_name)}</span></td>'
            f"<td><code>{_esc(reason)}</code></td>"
            f"<td>{_esc(detail)}</td>"
            "</tr>"
        )
    return (
        '<section class="card">'
        "<h2>Pruned &amp; Failed Trials</h2>"
        '<div class="table-wrap"><table class="data-table">'
        "<thead><tr><th>Trial #</th><th>State</th><th>Reason</th><th>Details</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div></section>"
    )


def _render_tomography_section(tomography: TomographyReport | None) -> str:
    if tomography is None:
        return ""
    svg = render_tomography_svg(tomography)
    lo, hi = tomography.recommended_layer_range
    selected_count = sum(len(heads) for heads in tomography.selected_heads.values())
    subtitle = (
        f"Model type: {tomography.model_type} · Layers: {tomography.num_layers} · "
        f"Recommended window: [{lo}, {hi})"
        + (f" · Selected attention heads: {selected_count}" if selected_count else "")
    )
    return (
        '<section class="card">'
        "<h2>Circuit Tomography</h2>"
        f'<p class="section-subtitle">{_esc(subtitle)}</p>'
        f"{svg}"
        "</section>"
    )


def _render_quant_survival_section(quant_report: QuantSurvivalReport | None) -> str:
    if quant_report is None:
        return ""
    badge = (
        '<span class="badge badge-pareto">PASSED</span>'
        if quant_report.passed
        else '<span class="badge badge-err">FAILED</span>'
    )
    rows = "".join(
        "<tr>"
        f"<td><code>{_esc(mod_name)}</code></td>"
        f"<td>{_esc(_fmt_float(rmse, 6))}</td>"
        "</tr>"
        for mod_name, rmse in sorted(quant_report.per_module_rmse.items())
    )
    table_html = (
        '<div class="table-wrap"><table class="data-table">'
        "<thead><tr><th>Module</th><th>Weight RMSE</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
        if rows
        else ""
    )
    if quant_report.warnings:
        warnings_html = (
            '<div class="warning-box"><strong>Quantization Warnings</strong><ul>'
            + "".join(f"<li>{_esc(w)}</li>" for w in quant_report.warnings)
            + "</ul></div>"
        )
    elif quant_report.passed:
        warnings_html = '<div class="ok-box">Edit delta survived simulated low-bit quantization within configured gates.</div>'
    else:
        warnings_html = '<div class="warning-box"><strong>Quantization Gate Failed</strong><p>The edit failed one or more configured quantization-survival thresholds.</p></div>'
    return (
        '<section class="card">'
        f"<h2>Quantization-Survival Gate {badge}</h2>"
        '<p class="section-subtitle">'
        f"Scheme: {_esc(quant_report.quant_scheme)} (group_size={_esc(quant_report.group_size)}) · "
        f"Cosine retention: {_esc(_fmt_float(quant_report.cosine_retention))} · "
        f"Max RMSE: {_esc(_fmt_float(quant_report.max_weight_rmse, 6))} · "
        f"Logit KL drift: {_esc(_fmt_float(quant_report.logit_kl_drift))}"
        "</p>"
        f"{table_html}"
        f"{warnings_html}"
        "</section>"
    )


def generate_html_report(
    trials: Sequence[FrozenTrial],
    baseline_scores: Sequence[tuple[str, Score]] | Mapping[str, float] | None,
    output_path: Path,
    *,
    title: str = "Heretic Run Report",
    objective_names: Sequence[str] | None = None,
    directions: Sequence[StudyDirection] | Sequence[str] | None = None,
    finalist_audits: Sequence[FinalistAudit] | None = None,
    tomography: TomographyReport | None = None,
    quant_report: QuantSurvivalReport | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Generate a zero-dependency, self-contained dark-mode HTML report for a Heretic run."""
    baseline = _normalize_baseline(baseline_scores)
    obj_names = _infer_objective_names(trials, baseline, objective_names)
    obj_dirs = _normalize_directions(obj_names, directions)
    pareto_trials = _compute_pareto_trials(trials, obj_names, obj_dirs)

    total_count = len(trials)
    complete_count = sum(1 for t in trials if t.state == TrialState.COMPLETE)
    pruned_count = sum(1 for t in trials if t.state == TrialState.PRUNED)
    failed_count = sum(1 for t in trials if t.state == TrialState.FAIL)
    pareto_count = len(pareto_trials)

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    meta_badges: list[str] = [
        f'<span class="meta-chip">Generated: {_esc(generated_at)}</span>'
    ]
    if metadata:
        for key, value in metadata.items():
            meta_badges.append(
                f'<span class="meta-chip"><strong>{_esc(key)}:</strong> {_esc(value)}</span>'
            )

    baseline_chips = ""
    if baseline:
        chips = "".join(
            f'<div class="baseline-chip"><span class="baseline-label">{_esc(name)}</span>'
            f'<span class="baseline-val">{_esc(disp)}</span></div>'
            for name, (_val, disp) in baseline.items()
        )
        baseline_chips = f'<div class="baseline-row">{chips}</div>'

    svg_html = _render_pareto_svg(trials, pareto_trials, baseline, obj_names, obj_dirs)
    pareto_table_html = _render_pareto_table(pareto_trials, baseline, obj_names)
    tomography_html = _render_tomography_section(tomography)
    quant_html = _render_quant_survival_section(quant_report)
    finalist_html = _render_finalist_audits(finalist_audits or ())
    pruned_html = _render_pruned_section(trials)

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{_esc(title)}</title>
<style>
  :root {{
    --bg: #0b0f17;
    --surface: #131a26;
    --surface-2: #0f172a;
    --border: #223047;
    --text: #e6edf7;
    --muted: #8fa3bf;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 28px 20px 48px;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.5;
  }}
  .container {{ max-width: 1120px; margin: 0 auto; }}
  header {{ margin-bottom: 24px; }}
  h1 {{ margin: 0 0 10px; font-size: 1.85rem; letter-spacing: -0.02em; }}
  h2 {{ margin: 0 0 12px; font-size: 1.2rem; color: #f8fafc; }}
  h3 {{ margin: 0 0 10px; font-size: 1.02rem; color: var(--accent); }}
  .meta-row {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .meta-chip {{
    font-size: 0.82rem;
    color: var(--muted);
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 4px 10px;
    border-radius: 999px;
  }}
  .stats-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 14px;
    margin-bottom: 20px;
  }}
  .stat-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
  }}
  .stat-label {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .stat-value {{ font-size: 1.8rem; font-weight: 700; margin-top: 4px; }}
  .stat-green {{ color: var(--green); }}
  .stat-cyan {{ color: var(--accent); }}
  .stat-amber {{ color: var(--amber); }}
  .stat-red {{ color: var(--red); }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 20px;
  }}
  .section-subtitle {{ margin: -4px 0 14px; color: var(--muted); font-size: 0.9rem; }}
  .baseline-row {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; }}
  .baseline-chip {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-left: 3px solid var(--amber);
    border-radius: 8px;
    padding: 8px 12px;
    display: flex;
    gap: 10px;
    align-items: baseline;
  }}
  .baseline-label {{ color: var(--muted); font-size: 0.82rem; }}
  .baseline-val {{ font-weight: 700; color: #fde68a; font-variant-numeric: tabular-nums; }}
  .pareto-svg {{ width: 100%; height: auto; display: block; }}
  .table-wrap {{ overflow-x: auto; }}
  .data-table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  .data-table th, .data-table td {{
    text-align: left;
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }}
  .data-table th {{
    color: var(--muted);
    font-weight: 600;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    user-select: none;
  }}
  .data-table.sortable th {{ cursor: pointer; }}
  .data-table.sortable th:hover {{ color: var(--accent); }}
  .data-table tbody tr:hover {{ background: rgba(56, 189, 248, 0.05); }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
  }}
  .badge-pareto {{ background: rgba(34, 197, 94, 0.16); color: #86efac; border: 1px solid rgba(34, 197, 94, 0.35); }}
  .badge-warn {{ background: rgba(245, 158, 11, 0.16); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.35); }}
  .badge-err {{ background: rgba(239, 68, 68, 0.16); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.35); }}
  .delta {{ color: var(--muted); font-size: 0.8rem; }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.82rem;
    color: #bae6fd;
  }}
  .param-details summary {{ cursor: pointer; list-style: none; }}
  .param-pre {{
    margin: 8px 0 0;
    padding: 10px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow-x: auto;
    font-size: 0.78rem;
    color: #cbd5e1;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  .audit-grid {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
  .audit-card {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
  }}
  .warning-box {{
    margin-top: 12px;
    padding: 10px 14px;
    background: rgba(239, 68, 68, 0.12);
    border: 1px solid rgba(239, 68, 68, 0.35);
    border-radius: 8px;
    color: #fecaca;
    font-size: 0.88rem;
  }}
  .warning-box ul {{ margin: 6px 0 0 18px; padding: 0; }}
  .ok-box {{
    margin-top: 12px;
    padding: 8px 12px;
    background: rgba(34, 197, 94, 0.1);
    border: 1px solid rgba(34, 197, 94, 0.3);
    border-radius: 8px;
    color: #bbf7d0;
    font-size: 0.86rem;
  }}
  .empty-note {{ color: var(--muted); margin: 4px 0 0; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>{_esc(title)}</h1>
    <div class="meta-row">{"".join(meta_badges)}</div>
  </header>

  <section class="stats-grid" aria-label="Run summary statistics">
    <div class="stat-card"><div class="stat-label">Total Trials</div><div class="stat-value">{total_count}</div></div>
    <div class="stat-card"><div class="stat-label">Complete</div><div class="stat-value stat-cyan">{complete_count}</div></div>
    <div class="stat-card"><div class="stat-label">Pruned</div><div class="stat-value stat-amber">{pruned_count}</div></div>
    <div class="stat-card"><div class="stat-label">Failed</div><div class="stat-value stat-red">{failed_count}</div></div>
    <div class="stat-card"><div class="stat-label">Pareto Optimal</div><div class="stat-value stat-green">{pareto_count}</div></div>
  </section>

  <section class="card">
    <h2>Pareto Frontier</h2>
    {baseline_chips}
    {svg_html}
  </section>

  <section class="card">
    <h2>Pareto Optimal Trials</h2>
    <p class="section-subtitle">Click any column header to sort. Expand a row&apos;s parameters to inspect the full configuration.</p>
    {pareto_table_html}
  </section>

  {tomography_html}
  {quant_html}
  {finalist_html}
  {pruned_html}
</div>
<script>
(function() {{
  document.querySelectorAll("table.sortable").forEach(function(table) {{
    var headers = table.querySelectorAll("thead th");
    headers.forEach(function(th, colIdx) {{
      var asc = true;
      th.addEventListener("click", function() {{
        var tbody = table.tBodies[0];
        if (!tbody) return;
        var rows = Array.from(tbody.querySelectorAll("tr"));
        var isNum = th.getAttribute("data-type") === "num";
        rows.sort(function(a, b) {{
          var av = (a.children[colIdx] && a.children[colIdx].getAttribute("data-sort")) || "";
          var bv = (b.children[colIdx] && b.children[colIdx].getAttribute("data-sort")) || "";
          if (isNum) {{
            var an = parseFloat(av);
            var bn = parseFloat(bv);
            if (!isNaN(an) && !isNaN(bn)) return asc ? an - bn : bn - an;
          }}
          return asc ? av.localeCompare(bv) : bv.localeCompare(av);
        }});
        asc = !asc;
        rows.forEach(function(r) {{ tbody.appendChild(r); }});
      }});
    }});
  }});
}})();
</script>
</body>
</html>
"""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")
    return destination
