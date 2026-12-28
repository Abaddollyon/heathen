# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""FP32 scoring, probe fitting and gated low-rank composition."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor

TokenMode = Literal["per_token", "last_prompt_token", "streaming"]
PhaseMode = Literal["always", "inside_think"]
GateMode = Literal["per_layer", "sticky_max", "sensor"]
GateScorer = Literal["cosine", "linear_probe"]

_NORM_EPS = 1e-12


@dataclass(frozen=True)
class LayerGateConfig:
    """Gate hyperparameters for a single transformer layer."""

    threshold: float
    temperature: float
    deadzone: float


@dataclass(frozen=True)
class GatedDeltaSpec:
    """Standalone low-rank delta ``scaling * (lora_b @ lora_a)`` with optional gated row scale."""

    module_name: str
    layer_index: int
    lora_a: Tensor
    lora_b: Tensor
    scaling: float = 1.0
    row_scale: Tensor | None = None


def _normalize_condition_bank(vectors: Tensor) -> Tensor:
    """Normalize a 1D (H,) or 2D (K, H) condition tensor to unit rows in FP32."""
    if vectors.ndim == 1:
        bank = vectors.detach().to(device="cpu", dtype=torch.float32).unsqueeze(0)
    elif vectors.ndim == 2:
        bank = vectors.detach().to(device="cpu", dtype=torch.float32)
    else:
        raise ValueError(
            f"Condition vector must be 1D or 2D, got shape {tuple(vectors.shape)}"
        )
    if bank.shape[1] == 0:
        raise ValueError("Condition vector hidden dimension must be positive")
    if not torch.isfinite(bank).all():
        raise ValueError("Condition vectors must be finite")
    if bank.shape[0] == 0:
        raise ValueError("Condition bank must contain at least one row")
    norms = torch.linalg.vector_norm(bank, dim=-1, keepdim=True)
    safe = norms.clamp_min(_NORM_EPS)
    normalized = torch.where(norms > _NORM_EPS, bank / safe, torch.zeros_like(bank))
    return normalized.contiguous()


def _validate_probe_bank(vectors: Tensor) -> Tensor:
    """Validate a 1D (H,) or 2D (K, H) linear-probe bank in FP32 without normalizing."""
    if vectors.ndim == 1:
        bank = vectors.detach().to(device="cpu", dtype=torch.float32).unsqueeze(0)
    elif vectors.ndim == 2:
        bank = vectors.detach().to(device="cpu", dtype=torch.float32)
    else:
        raise ValueError(
            f"Linear probe weight must be 1D or 2D, got shape {tuple(vectors.shape)}"
        )
    if bank.shape[0] == 0:
        raise ValueError("Linear probe bank must contain at least one row")
    if bank.shape[1] == 0:
        raise ValueError("Linear probe hidden dimension must be positive")
    if not torch.isfinite(bank).all():
        raise ValueError("Linear probe weights must be finite")
    return bank.contiguous()


def _validate_probe_bias(value: Any, layer_idx: int) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"Probe bias for layer {layer_idx} must be a finite number, got {value!r}"
        )
    return float(value)


class _NonFiniteProbeError(RuntimeError):
    """Internal sentinel raised when linear-probe L-BFGS hits a non-finite iterate."""


def compute_linear_probe(
    good: Tensor,
    bad: Tensor,
    *,
    center: Tensor | None = None,
    l2_reg: float = 0.01,
    max_iter: int = 50,
) -> tuple[Tensor, float]:
    """Fit an exact SVD-reduced L2-regularized logistic linear probe in pure PyTorch.

    Applies scale-invariant RMS normalization and Representer-Theorem SVD reduction to
    solve the exact convex N-invariant balanced logistic regression objective in FP64
    using L-BFGS. Returns ``(weight, bias)`` with ``weight`` shaped ``(1, H)`` in FP32.
    """
    if good.ndim != 2 or bad.ndim != 2 or good.shape[1] != bad.shape[1]:
        raise ValueError("Linear probe requires two 2D matrices of equal width")
    hidden_dim = int(good.shape[1])
    if hidden_dim <= 0:
        raise ValueError("Linear probe hidden dimension must be positive")
    if good.shape[0] == 0 or bad.shape[0] == 0:
        raise ValueError("Linear probe requires non-empty good and bad residuals")
    if (
        isinstance(l2_reg, bool)
        or not isinstance(l2_reg, (int, float))
        or not math.isfinite(l2_reg)
        or l2_reg <= 0.0
    ):
        raise ValueError(f"l2_reg must be positive and finite, got {l2_reg!r}")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}")

    with torch.inference_mode(False):
        good64 = good.detach().to(device="cpu", dtype=torch.float64).clone()
        bad64 = bad.detach().to(device="cpu", dtype=torch.float64).clone()
        if not (torch.isfinite(good64).all() and torch.isfinite(bad64).all()):
            raise ValueError("Linear probe residuals must be finite")

        if center is not None:
            center64 = center.detach().to(device="cpu", dtype=torch.float64).clone()
            if center64.ndim != 1 or center64.shape[0] != hidden_dim:
                raise ValueError(
                    f"Linear probe center must have shape ({hidden_dim},), "
                    f"got {tuple(center64.shape)}"
                )
            if not torch.isfinite(center64).all():
                raise ValueError("Linear probe center must be finite")
            good64 = good64 - center64
            bad64 = bad64 - center64

        mu_g = good64.mean(dim=0)
        mu_b = bad64.mean(dim=0)
        noise = 4 * torch.finfo(torch.float32).eps * (mu_g.norm() + mu_b.norm())
        if float((mu_b - mu_g).norm().item()) <= max(float(noise), _NORM_EPS):
            return torch.zeros((1, hidden_dim), dtype=torch.float32), 0.0

        # Always center internally around the class midpoint before RMS scaling and SVD
        # so uncentered inputs with large DC offsets (residual sinks when center=None)
        # do not crush contrast variance; fold the shift back into the returned bias.
        internal_mu = 0.5 * (mu_g + mu_b)
        n_g = int(good64.shape[0])
        n_b = int(bad64.shape[0])
        n_total = n_g + n_b
        x_all = torch.cat((good64 - internal_mu, bad64 - internal_mu), dim=0)
        rms = torch.sqrt(x_all.square().sum(dim=-1).mean())
        if not torch.isfinite(rms) or float(rms.item()) <= _NORM_EPS:
            return torch.zeros((1, hidden_dim), dtype=torch.float32), 0.0

        z = x_all / rms
        u, s, vh = torch.linalg.svd(z, full_matrices=False)
        if (
            s.numel() == 0
            or not torch.isfinite(s).all()
            or float(s[0].item()) <= _NORM_EPS
        ):
            return torch.zeros((1, hidden_dim), dtype=torch.float32), 0.0
        keep = s > (1e-12 * s[0])
        if not keep.any():
            return torch.zeros((1, hidden_dim), dtype=torch.float32), 0.0

        z_red = (u[:, keep] * s[keep]).contiguous()
        v_red = vh[keep].T.contiguous()
        rank = int(z_red.shape[1])

        y = torch.cat(
            (
                torch.zeros(n_g, dtype=torch.float64),
                torch.ones(n_b, dtype=torch.float64),
            )
        )
        sample_weights = torch.cat(
            (
                torch.full((n_g,), 0.5 * n_total / n_g, dtype=torch.float64),
                torch.full((n_b,), 0.5 * n_total / n_b, dtype=torch.float64),
            )
        )

        reg = float(l2_reg)
        alpha = torch.zeros(rank, dtype=torch.float64, requires_grad=True)
        bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
        best_loss = math.inf
        best_alpha = alpha.detach().clone()
        best_bias = bias.detach().clone()

        optimizer = torch.optim.LBFGS(
            [alpha, bias],
            lr=1.0,
            max_iter=max_iter,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            nonlocal best_loss, best_alpha, best_bias
            optimizer.zero_grad(set_to_none=True)
            if not (torch.isfinite(alpha).all() and torch.isfinite(bias)):
                raise _NonFiniteProbeError("Non-finite linear probe parameters")
            logits = z_red @ alpha + bias
            data_loss = (
                sample_weights
                * F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            ).mean()
            loss = data_loss + 0.5 * reg * alpha.square().sum()
            if not torch.isfinite(loss):
                raise _NonFiniteProbeError("Non-finite linear probe loss")
            loss_val = float(loss.item())
            loss.backward()
            if (
                alpha.grad is None
                or bias.grad is None
                or not (torch.isfinite(alpha.grad).all() and torch.isfinite(bias.grad))
            ):
                raise _NonFiniteProbeError("Non-finite linear probe gradients")
            if loss_val < best_loss:
                best_loss = loss_val
                best_alpha = alpha.detach().clone()
                best_bias = bias.detach().clone()
            return loss

        with torch.enable_grad():
            try:
                optimizer.step(closure)
            except _NonFiniteProbeError:
                with torch.no_grad():
                    alpha.copy_(best_alpha)
                    bias.copy_(best_bias)

        if torch.isfinite(alpha).all() and torch.isfinite(bias):
            final_alpha = alpha.detach()
            final_bias = bias.detach()
        else:
            final_alpha = best_alpha
            final_bias = best_bias

        w = (v_red @ final_alpha) / rms
        w_f32 = w.to(torch.float32)
        bias_val = float((final_bias - (w_f32.double() @ internal_mu)).item())
        if not (torch.isfinite(w_f32).all() and math.isfinite(bias_val)):
            raise ValueError("Linear probe optimization produced non-finite values")
        return w_f32.unsqueeze(0).contiguous(), bias_val


def compute_linear_probe_score(
    hidden: Tensor,
    weight: Tensor,
    *,
    bias: float = 0.0,
    center: Tensor | None = None,
) -> Tensor:
    """Compute ``tanh``-squashed linear probe score in ``[-1.0, +1.0]``."""
    if (
        isinstance(bias, bool)
        or not isinstance(bias, (int, float))
        or not math.isfinite(bias)
    ):
        raise ValueError(f"bias must be a finite number, got {bias!r}")
    with torch.amp.autocast(hidden.device.type, enabled=False):
        h_f32 = hidden.to(torch.float32)
        if center is not None:
            h_f32 = h_f32 - center.to(device=h_f32.device, dtype=torch.float32)
        w_f32 = weight.to(device=h_f32.device, dtype=torch.float32)
        if w_f32.ndim == 1:
            w_f32 = w_f32.unsqueeze(0)
        logits = F.linear(h_f32, w_f32) + float(bias)
        return torch.tanh(logits).max(dim=-1).values


def compute_condition_vectors(
    good: Tensor,
    bad: Tensor,
    *,
    bank_size: int = 1,
    orthogonalize_good: bool = False,
) -> Tensor:
    """Compute a unit-normalized condition bank of shape ``(K, H)`` from contrastive residuals.

    Row 0 is always the normalized difference of means ``normalize(mu_bad - mu_good)``
    (optionally orthogonalized against ``mu_good``). When ``bank_size > 1``, additional
    rows are top principal contrast directions from ``compute_contrast_subspace``.
    """
    if good.ndim != 2 or bad.ndim != 2 or good.shape[1] != bad.shape[1]:
        raise ValueError("Condition vectors require two 2D matrices of equal width")
    if good.shape[0] == 0 or bad.shape[0] == 0:
        raise ValueError("Condition vectors require non-empty good and bad residuals")
    if bank_size < 1:
        raise ValueError(f"bank_size must be >= 1, got {bank_size}")

    good64 = good.detach().to(device="cpu", dtype=torch.float64)
    bad64 = bad.detach().to(device="cpu", dtype=torch.float64)
    if not (torch.isfinite(good64).all() and torch.isfinite(bad64).all()):
        raise ValueError("Condition vector residuals must be finite")

    # A singular vector is free to flip sign. The directional cosine gate isn't.
    mu_good, mu_bad = good64.mean(0), bad64.mean(0)
    diff = mu_bad - mu_good
    noise = 4 * torch.finfo(torch.float32).eps * (mu_good.norm() + mu_bad.norm())
    if orthogonalize_good and mu_good.norm() > noise:
        unit = mu_good / mu_good.norm()
        diff = diff - (diff @ unit) * unit
    norm = diff.norm()
    if norm <= max(float(noise), _NORM_EPS):
        return torch.zeros((1, good64.shape[1]), dtype=torch.float32)
    primary = (diff / norm).unsqueeze(0)
    if bank_size == 1:
        return primary.float()

    from heathen.modifiers.subspace_ablation import compute_contrast_subspace

    basis = compute_contrast_subspace(
        good64, bad64, rank=bank_size, orthogonalize_direction=orthogonalize_good
    )
    return torch.cat((primary, basis[1:])).float().contiguous()


def compute_cosine_similarity(
    hidden: Tensor,
    condition_bank: Tensor,
    *,
    center: Tensor | None = None,
) -> Tensor:
    """Compute max cosine similarity across a unit-normalized condition bank ``(K, H)``."""
    with torch.amp.autocast(hidden.device.type, enabled=False):
        h_f32 = hidden.to(torch.float32)
        if center is not None:
            h_f32 = h_f32 - center.to(device=h_f32.device, dtype=torch.float32)
        h_norm = torch.linalg.vector_norm(h_f32, dim=-1, keepdim=True)
        h_unit = torch.where(
            h_norm > _NORM_EPS,
            h_f32 / h_norm.clamp_min(_NORM_EPS),
            torch.zeros_like(h_f32),
        )
        sims = torch.matmul(
            h_unit, condition_bank.to(device=h_f32.device, dtype=torch.float32).T
        )
        return sims.max(dim=-1).values


def compute_gate(
    similarity: Tensor,
    *,
    threshold: float,
    temperature: float,
    deadzone: float,
) -> Tensor:
    """Compute deadzoned smooth sigmoid gate with exact ``0.0`` floor below ``deadzone``."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(
            f"temperature must be positive and finite, got {temperature!r}"
        )
    if not (math.isfinite(threshold) and math.isfinite(deadzone)):
        raise ValueError("threshold and deadzone must be finite")
    if not 0 <= deadzone <= threshold:
        raise ValueError("Expected 0 <= deadzone <= threshold")
    with torch.amp.autocast(similarity.device.type, enabled=False):
        sim_f32 = similarity.to(torch.float32)
        smooth = torch.sigmoid((sim_f32 - threshold) / temperature)
        return torch.where(sim_f32 <= deadzone, torch.zeros_like(smooth), smooth)


def _broadcast_gate(gate: Tensor, target: Tensor) -> Tensor:
    """Align gate tensor shape with a linear module output tensor."""
    if gate.ndim == 3 and target.ndim == 2:
        rows = gate.shape[0] * gate.shape[1]
        if rows != target.shape[0]:
            raise ValueError(
                f"Expected {rows} flattened token rows, got {target.shape[0]}. "
                "Routed expert subsets require token indices for gating."
            )
        gate = gate.reshape(rows, 1)
    if gate.shape[:-1] != target.shape[:-1]:
        raise ValueError(
            f"Gate shape {gate.shape} incompatible with output {target.shape}"
        )
    return gate.to(device=target.device)


def _last_unmasked(hidden: Tensor, mask: Tensor | None) -> Tensor:
    if mask is None:
        return hidden[..., -1, :]
    if mask.ndim == 4:
        # The last causal query sees every unmasked key. Additive masks use
        # zero for visible tokens, boolean masks use True.
        mask = mask[:, 0, -1, :]
        if mask.is_floating_point():
            mask = mask >= 0
    batch = hidden if hidden.ndim == 3 else hidden.unsqueeze(0)
    if (
        mask.ndim != 2
        or mask.shape[-1] < hidden.shape[-2]
        or mask.shape[0] not in (1, batch.shape[0])
    ):
        raise ValueError("Expected a padding mask covering the prompt")
    valid = mask[:, -hidden.shape[-2] :].to(device=hidden.device, dtype=torch.bool)
    positions = torch.arange(hidden.shape[-2], device=hidden.device)
    last = torch.where(valid, positions, -1).amax(dim=-1)
    probe = batch[torch.arange(batch.shape[0], device=hidden.device), last]
    probe = torch.where(last[:, None] >= 0, probe, 0.0)
    return probe if hidden.ndim == 3 else probe.squeeze(0)


def scale_rows(value: Tensor, bias: Tensor | None, scale: Tensor) -> Tensor:
    """Scale the unbiased part of a writer in FP32."""
    if bias is None:
        return value * scale
    b = bias.detach().to(device=value.device, dtype=torch.float32)
    return b + (value - b) * scale


def compose_gated_deltas(
    output: Tensor,
    bias: Tensor | None,
    contributions: Iterable[tuple[Tensor, Tensor, Tensor | None]],
) -> Tensor:
    """Apply (gate, scaled delta, row scale) triples in canonical gate ID order.

    All corrections refer to the same untouched output. Accumulate in FP32
    without materializing a [cartridges, batch, tokens, width] tensor.
    """
    original = output.float()
    active = multiple = scale_change = correction = single = None
    for gate, delta, row_scale in contributions:
        g = gate.float()
        on = g != 0
        # CPU can skip an entire inactive writer without a device barrier.
        if g.device.type == "cpu" and not on.any():
            continue
        change = (
            torch.zeros_like(g) if row_scale is None else g * (row_scale.float() - 1)
        )
        change = torch.where(on, change, 0.0)
        gated = torch.where(on, g * delta.float(), 0.0)
        r = 1.0 + change
        # Preserve the legacy operation order for a lone active cartridge.
        one = original + gated
        if row_scale is not None:
            one = scale_rows(one, bias, r)
        if active is None:
            active, single = on, one
            scale_change, correction = change, r * gated
        else:
            assert (
                scale_change is not None
                and correction is not None
                and single is not None
            )
            multiple = active & on if multiple is None else multiple | (active & on)
            single = torch.where(on, one, single)
            active = active | on
            scale_change = scale_change + change
            correction = correction + r * gated
    if active is None:
        return output
    assert single is not None
    if multiple is not None:
        assert scale_change is not None and correction is not None
        combined = scale_rows(original, bias, 1.0 + scale_change) + correction
        single = torch.where(multiple, combined, single)
    return torch.where(active, single.to(output.dtype), output)


@dataclass(frozen=True)
class StreamingPolicy:
    ema_alpha: float = 0.25
    trigger_hits: int = 2
    release_low_hits: int | None = None
    phase_mode: PhaseMode = "always"
    hold_after_phase_close: bool = False

    def __post_init__(self) -> None:
        if self.phase_mode not in ("always", "inside_think"):
            raise ValueError(f"Unknown phase_mode {self.phase_mode!r}")
        if not isinstance(self.hold_after_phase_close, bool):
            raise TypeError("hold_after_phase_close must be a boolean")
        if (
            isinstance(self.ema_alpha, bool)
            or not isinstance(self.ema_alpha, (int, float))
            or not 0 < self.ema_alpha <= 1
        ):
            raise ValueError("ema_alpha must be in (0, 1]")
        for name, value in (
            ("trigger_hits", self.trigger_hits),
            ("release_low_hits", self.release_low_hits),
        ):
            if name == "release_low_hits" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StreamingPolicy:
        return cls(**data)


@dataclass(frozen=True)
class StreamingState:
    ema: Tensor
    initialized: Tensor
    high: Tensor
    low: Tensor
    held: Tensor


def advance_streaming(
    score: Tensor,
    eligible: Tensor,
    state: StreamingState | None,
    policy: StreamingPolicy,
    cfg: LayerGateConfig,
    *,
    live: Tensor | None = None,
) -> StreamingState:
    """Advance one token per row.

    With phase hold, finite ineligible rows pause until sensing resumes or the
    row finishes; non-finite scores fail closed and reset their row state.
    Omitting ``live`` treats all rows as live.
    """
    score_f = score.float()
    phase_eligible = eligible.to(dtype=torch.bool)
    finite = torch.isfinite(score_f)
    active = phase_eligible & finite
    safe_score = torch.where(active, score_f, 0.0)
    if state is None:
        zeros = torch.zeros_like(safe_score)
        counts = torch.zeros_like(safe_score, dtype=torch.long)
        state = StreamingState(
            zeros, torch.zeros_like(phase_eligible), counts, counts, zeros
        )
    ema = torch.where(
        state.initialized,
        (1 - policy.ema_alpha) * state.ema + policy.ema_alpha * safe_score,
        safe_score,
    )
    high = torch.where((ema > cfg.deadzone) & (ema >= cfg.threshold), state.high + 1, 0)
    low = torch.where(ema <= cfg.deadzone, state.low + 1, 0)
    gate = compute_gate(
        ema,
        threshold=cfg.threshold,
        temperature=cfg.temperature,
        deadzone=cfg.deadzone,
    )
    latched = (high >= policy.trigger_hits) | (state.held > 0)
    held = torch.where(latched, torch.maximum(state.held, gate), 0.0)
    initialized = active
    if policy.hold_after_phase_close:
        # Finite out-of-phase rows pause without evidence; non-finite rows fail closed.
        paused = (~phase_eligible) & finite
        ema = torch.where(paused, state.ema, ema)
        high = torch.where(paused, state.high, high)
        low = torch.where(paused, state.low, low)
        held = torch.where(paused, state.held, held)
        initialized = active | (paused & state.initialized)
    if live is not None:
        initialized = initialized & live.to(dtype=torch.bool)
    if policy.release_low_hits is not None:
        released = active & (state.held > 0) & (low >= policy.release_low_hits)
        initialized = initialized & ~released
    return StreamingState(
        torch.where(initialized, ema, 0.0),
        initialized,
        torch.where(initialized, high, 0),
        torch.where(initialized, low, 0),
        torch.where(initialized, held, 0.0),
    )
