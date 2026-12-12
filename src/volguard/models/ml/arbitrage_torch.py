"""Differentiable fixed-k arbitrage penalties mirroring ``check_model_grid``."""

from __future__ import annotations

import torch

_W_MIN = 1e-8
_ATM_COLUMN = 4
_CALENDAR_POINTS = 9


def forecast_geometry(w: torch.Tensor, d_grid: torch.Tensor) -> torch.Tensor:
    """Detached ``k_ij = d_j * sqrt(w_i,ATM)`` for ``w`` shaped (B, 6, 9)."""
    atm = w[..., _ATM_COLUMN].detach().clamp_min(_W_MIN)
    return atm.sqrt().unsqueeze(-1) * d_grid


def normalised_call(k: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Forward-normalised Black-76 call ``Phi(d1) - e^k Phi(d2)`` in total variance."""
    sw = w.clamp_min(_W_MIN).sqrt()
    d1 = -k / sw + 0.5 * sw
    d2 = d1 - sw
    cdf = torch.special.ndtr
    return cdf(d1) - torch.exp(k) * cdf(d2)


def butterfly_vertical_penalty(w: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Per-sample sum of convexity and call-spread-slope violations."""
    w, k = w.double(), k.double()
    calls = normalised_call(k, w)
    strikes = torch.exp(k)
    slopes = (calls[..., 1:] - calls[..., :-1]) / (strikes[..., 1:] - strikes[..., :-1])
    butterfly = torch.relu(slopes[..., :-1] - slopes[..., 1:]).sum(dim=(-1, -2))
    vertical = (torch.relu(slopes) + torch.relu(-1.0 - slopes)).sum(dim=(-1, -2))
    return butterfly + vertical


def _interp_rows(k: torch.Tensor, w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Linear interpolation (no extrapolation needed: ``x`` lies within ``k``)."""
    idx = torch.searchsorted(k.contiguous(), x.contiguous(), right=True)
    idx = idx.clamp(1, k.shape[-1] - 1)
    x0, x1 = k.gather(-1, idx - 1), k.gather(-1, idx)
    w0, w1 = w.gather(-1, idx - 1), w.gather(-1, idx)
    t = (x - x0) / (x1 - x0)
    return w0 + (w1 - w0) * t


def calendar_penalty(w: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Per-sample ``sum relu(w_i - w_{i+1})`` on each adjacent pair's shared k."""
    w, k = w.double(), k.double()
    grid = torch.linspace(0.0, 1.0, _CALENDAR_POINTS, dtype=torch.float64, device=w.device)
    total = torch.zeros(w.shape[0], dtype=torch.float64, device=w.device)
    for i in range(w.shape[1] - 1):
        lo = torch.maximum(k[:, i, 0], k[:, i + 1, 0])
        hi = torch.minimum(k[:, i, -1], k[:, i + 1, -1])
        valid = (hi - lo) > 0.0
        shared = lo.unsqueeze(-1) + (hi - lo).unsqueeze(-1) * grid
        w_short = _interp_rows(k[:, i], w[:, i], shared)
        w_long = _interp_rows(k[:, i + 1], w[:, i + 1], shared)
        pair = torch.relu(w_short - w_long).sum(dim=-1)
        total = total + torch.where(valid, pair, torch.zeros_like(pair))
    return total


def arbitrage_penalties(w: torch.Tensor, d_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch-mean ``(P_bfly, P_cal)`` for forecasts ``w`` shaped (B, 6, 9)."""
    k = forecast_geometry(w, d_grid.to(w.dtype))
    return (
        butterfly_vertical_penalty(w, k).mean(),
        calendar_penalty(w, k).mean(),
    )
