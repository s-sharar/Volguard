"""Model B: constrained eSSVI decoder (arbitrage-free by construction) + anchors."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.optimize import least_squares
from torch import nn

from volguard.models.ml.config import MLModelConfig
from volguard.models.ml.data import N_CELLS
from volguard.models.ml.model_a import SequenceTrunk, zero_init_

FloatArray = NDArray[np.float64]

N_TENORS = 6
N_RAW = 3 * N_TENORS
_THETA_EPS = 1e-8
_CAP = 0.999
_PSI_MAX = 2.0
_RHO_PSI_FLOOR = 1e-10
_ATM_COLUMN = 4


def essvi_map(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map 18 unconstrained numbers to ``(theta, psi, p)`` with shape (B, 6) each.

    Layout is ``raw = [a_1..a_6, b_1..b_6, c_1..c_6]``. Constructed so that
    theta increases, psi increases, ``phi = psi / theta`` decreases, |dp| <= dpsi
    and the Gatheral-Jacquier butterfly caps hold for any |rho| < 1.
    """
    a, b, c = raw[:, :N_TENORS], raw[:, N_TENORS : 2 * N_TENORS], raw[:, 2 * N_TENORS :]
    inc = torch.nn.functional.softplus(a) + _THETA_EPS
    theta = torch.cumsum(inc, dim=1)
    gate = torch.sigmoid(b)
    psis = []
    ps = []
    psi_prev = p_prev = torch.zeros_like(theta[:, 0])
    for i in range(N_TENORS):
        cap = _CAP * torch.minimum(
            torch.full_like(theta[:, i], _PSI_MAX), torch.sqrt(2.0 * theta[:, i])
        )
        if i == 0:
            psi = gate[:, 0] * cap
            p = _CAP * psi * torch.tanh(c[:, 0])
        else:
            upper = torch.minimum(psi_prev * theta[:, i] / theta[:, i - 1], cap)
            psi = psi_prev + gate[:, i] * (upper - psi_prev)
            dpsi = psi - psi_prev
            lo = torch.maximum(p_prev - dpsi, -_CAP * psi)
            hi = torch.minimum(p_prev + dpsi, _CAP * psi)
            p = lo + torch.sigmoid(c[:, i]) * (hi - lo)
        psis.append(psi)
        ps.append(p)
        psi_prev, p_prev = psi, p
    return theta, torch.stack(psis, dim=1), torch.stack(ps, dim=1)


def essvi_total_variance(
    theta: torch.Tensor, psi: torch.Tensor, p: torch.Tensor, k: torch.Tensor
) -> torch.Tensor:
    """eSSVI slices ``w_i(k)`` for ``k`` shaped (B, 6, 9)."""
    th, ps, pp = theta.unsqueeze(-1), psi.unsqueeze(-1), p.unsqueeze(-1)
    rho = pp / ps.clamp_min(_RHO_PSI_FLOOR)
    root = ((ps * k + rho * th) ** 2 + th**2 * (1.0 - rho**2).clamp_min(0.0)).sqrt()
    return 0.5 * (th + pp * k + root)


def decode_grid(raw: torch.Tensor, d_grid: torch.Tensor) -> torch.Tensor:
    """Decoded 6x9 grid on the forecast geometry ``k_ij = d_j sqrt(theta_i)``."""
    theta, psi, p = essvi_map(raw)
    k = theta.sqrt().unsqueeze(-1) * d_grid
    return essvi_total_variance(theta, psi, p, k)


class ModelB(nn.Module):
    """``raw = anchor + net(h)``; zero-init head => eSSVI persistence in parameter space."""

    d_grid: torch.Tensor
    s_cell: torch.Tensor

    def __init__(
        self, in_dim: int, cfg: MLModelConfig, d_grid: torch.Tensor, s_cell: FloatArray
    ) -> None:
        super().__init__()
        self.trunk = SequenceTrunk(in_dim, cfg)
        self.decoder = nn.Sequential(
            nn.Linear(cfg.gru_hidden, cfg.decoder_hidden),
            nn.GELU(),
            zero_init_(nn.Linear(cfg.decoder_hidden, N_RAW)),
        )
        self.register_buffer("d_grid", d_grid.to(torch.float64))
        self.register_buffer("s_cell", torch.as_tensor(s_cell, dtype=torch.float64))

    def forward(self, x: torch.Tensor, w_last: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        del w_last
        grid = decode_grid(anchor + self.decoder(self.trunk(x)), self.d_grid)
        return grid.reshape(-1, N_CELLS)


def _inverse_softplus(x: FloatArray) -> FloatArray:
    return np.log(np.expm1(np.maximum(x, 1e-6)))


def _initial_raw(w_obs: FloatArray) -> FloatArray:
    theta = np.maximum.accumulate(np.maximum(w_obs[:, _ATM_COLUMN], 1e-6))
    inc = np.diff(theta, prepend=0.0)
    raw = np.zeros(N_RAW)
    raw[:N_TENORS] = _inverse_softplus(np.maximum(inc - _THETA_EPS, 1e-6))
    return raw


def calibrate_essvi(
    w_obs: FloatArray,
    k_obs: FloatArray,
    weight: FloatArray,
    max_nfev: int = 200,
    rmse_weight: FloatArray | None = None,
) -> tuple[FloatArray, float]:
    """Vega-weighted eSSVI fit to one observed 6x9 grid.

    Returns the 18 unconstrained numbers and the pure-vega-weighted RMSE in
    total variance of the calibrated surface at the observed ``k``.
    """
    k_t = torch.as_tensor(k_obs, dtype=torch.float64).unsqueeze(0)
    root_w = np.sqrt(weight.reshape(-1))

    def surface(raw: FloatArray) -> FloatArray:
        with torch.no_grad():
            theta, psi, p = essvi_map(torch.as_tensor(raw, dtype=torch.float64).unsqueeze(0))
            return essvi_total_variance(theta, psi, p, k_t)[0].numpy()

    def residual(raw: FloatArray) -> FloatArray:
        return root_w * (surface(raw) - w_obs).reshape(-1)

    fit = least_squares(residual, _initial_raw(w_obs), method="trf", max_nfev=max_nfev)
    err = (surface(fit.x) - w_obs).reshape(-1)
    rw = (weight if rmse_weight is None else rmse_weight).reshape(-1)
    denom = float(rw.sum())
    rmse = float(np.sqrt((rw * err**2).sum() / denom)) if denom > 0 else 0.0
    return np.asarray(fit.x, dtype=np.float64), rmse
