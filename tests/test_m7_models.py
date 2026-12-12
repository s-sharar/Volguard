"""M7 models: zero-init persistence, eSSVI constraints, penalty/checker agreement."""

from __future__ import annotations

import numpy as np
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from volguard.features.surface_quality import check_model_grid
from volguard.models.ml.arbitrage_torch import (
    arbitrage_penalties,
    butterfly_vertical_penalty,
    calendar_penalty,
    forecast_geometry,
)
from volguard.models.ml.config import MLModelConfig, SearchGrid
from volguard.models.ml.data import Scalers
from volguard.models.ml.model_a import ModelA
from volguard.models.ml.model_b import (
    ModelB,
    calibrate_essvi,
    decode_grid,
    essvi_map,
    essvi_total_variance,
)
from volguard.surface.repair import forecast_geometry_k

D_GRID = np.linspace(-2.0, 2.0, 9)
TAUS = np.asarray([7, 14, 30, 60, 90, 180]) / 365.0


def _scalers() -> Scalers:
    return Scalers(
        grid_mean=np.zeros(54),
        grid_std=np.ones(54),
        q_mean=np.zeros(5),
        q_std=np.ones(5),
        feat_keep=np.zeros(0, dtype=np.intp),
        feat_median=np.zeros(0),
        feat_iqr=np.ones(0),
        s_cell=np.full(54, 0.01),
    )


def _cfg(**kw: object) -> MLModelConfig:
    base = {
        "lookback_days": 4,
        "latent_dim": 4,
        "gru_hidden": 6,
        "encoder_hidden": 8,
        "decoder_hidden": 8,
    }
    return MLModelConfig.model_validate({**base, **kw})


def _smile_surface(rng: np.random.Generator, noise: float) -> np.ndarray:
    atm = rng.uniform(0.003, 0.05) * (TAUS / TAUS[0]) ** rng.uniform(0.6, 1.0)
    skew = rng.uniform(-0.03, 0.03)
    w = atm[:, None] * (1.0 + rng.uniform(0.0, 0.08) * D_GRID**2 + skew * D_GRID)
    return np.maximum(w * (1.0 + noise * rng.standard_normal(w.shape)), 1e-6)


def test_untrained_model_a_residual_forecast_is_exactly_persistence() -> None:
    model = ModelA(10, _cfg(), _scalers(), torch.as_tensor(np.repeat(TAUS, 9))).double()
    x = torch.randn(5, 4, 10, dtype=torch.float64)
    w_last = torch.rand(5, 54, dtype=torch.float64) * 0.1 + 0.01
    out = model(x, w_last, torch.zeros(5, 18, dtype=torch.float64))
    assert torch.equal(out, w_last)


def test_untrained_model_a_level_target_is_train_mean_surface() -> None:
    model = ModelA(10, _cfg(target="level"), _scalers(), torch.as_tensor(np.repeat(TAUS, 9)))
    out = model.double()(
        torch.randn(2, 4, 10).double(), torch.zeros(2, 54).double(), torch.zeros(2, 18).double()
    )
    expected = torch.as_tensor(np.repeat(TAUS, 9))
    torch.testing.assert_close(out[0], expected)


def test_essvi_map_is_monotone_and_within_caps() -> None:
    rng = np.random.default_rng(0)
    raw = torch.as_tensor(rng.normal(0.0, 3.0, size=(500, 18)))
    theta, psi, p = essvi_map(raw)
    assert torch.all(torch.diff(theta, dim=1) > 0)
    assert torch.all(torch.diff(psi, dim=1) >= -1e-12)
    assert torch.all(torch.diff(psi / theta, dim=1) <= 1e-9)
    assert torch.all(torch.diff(p, dim=1).abs() <= torch.diff(psi, dim=1) + 1e-12)
    assert torch.all(p.abs() <= 0.999 * psi + 1e-15)
    assert torch.all(psi * psi <= 4.0 * theta)
    atm = essvi_total_variance(theta, psi, p, torch.zeros(500, 6, 1))
    torch.testing.assert_close(atm[..., 0], theta)


def test_decoded_essvi_grids_pass_the_model_grid_checker() -> None:
    rng = np.random.default_rng(1)
    failures = 0
    draws = 300
    for _ in range(draws):
        raw = rng.normal(0.0, 2.0, size=(1, 18))
        raw[0, :6] += rng.uniform(-6.0, -2.0)
        grid = decode_grid(torch.as_tensor(raw), torch.as_tensor(D_GRID))[0].numpy()
        k = forecast_geometry_k(D_GRID, grid)
        failures += int(not check_model_grid(k, grid, TAUS, eps=1e-10).ok)
    assert failures == 0, f"{failures}/{draws} decoded grids violated the checker"


def test_model_b_zero_init_returns_the_anchor_surface() -> None:
    model = ModelB(10, _cfg(kind="b"), torch.as_tensor(D_GRID), np.full(54, 0.01)).double()
    anchor = torch.randn(3, 18, dtype=torch.float64)
    out = model(torch.randn(3, 4, 10).double(), torch.zeros(3, 54).double(), anchor)
    expected = decode_grid(anchor, torch.as_tensor(D_GRID)).reshape(3, 54)
    assert torch.equal(out, expected)


def test_calibration_recovers_an_essvi_surface() -> None:
    raw = torch.zeros(1, 18, dtype=torch.float64)
    raw[0, :6] = torch.as_tensor([-5.0, -5.5, -5.0, -4.5, -4.5, -4.0])
    raw[0, 6:12] = 0.5
    raw[0, 12:] = torch.as_tensor([-0.5, 0.0, 0.0, 0.3, 0.2, 0.0])
    theta, psi, p = essvi_map(raw)
    k = theta.sqrt().unsqueeze(-1) * torch.as_tensor(D_GRID)
    w = essvi_total_variance(theta, psi, p, k)[0].numpy()
    _, rmse = calibrate_essvi(w, k[0].numpy(), np.ones((6, 9)))
    assert rmse < 1e-5


@given(
    seed=st.integers(0, 10_000),
    noise=st.sampled_from([0.0, 1e-5, 1e-3, 3e-2, 0.3]),
)
@settings(max_examples=60, deadline=None)
def test_penalties_agree_with_the_checker(seed: int, noise: float) -> None:
    w = _smile_surface(np.random.default_rng(seed), noise)
    k = forecast_geometry_k(D_GRID, w)
    w_t = torch.as_tensor(w).unsqueeze(0)
    k_t = forecast_geometry(w_t, torch.as_tensor(D_GRID))
    np.testing.assert_allclose(k_t[0].numpy(), k)
    penalty = float(butterfly_vertical_penalty(w_t, k_t) + calendar_penalty(w_t, k_t))
    exact = check_model_grid(k, w, TAUS, eps=0.0)
    if exact.ok:
        assert penalty <= 1e-12
    violated = check_model_grid(k, w, TAUS, eps=1e-9)
    if not violated.ok:
        assert penalty > 0.0


def test_penalties_are_differentiable_and_batch_averaged() -> None:
    rng = np.random.default_rng(4)
    w = torch.as_tensor(np.stack([_smile_surface(rng, 0.2) for _ in range(4)])).requires_grad_()
    p_bfly, p_cal = arbitrage_penalties(w, torch.as_tensor(D_GRID))
    (p_bfly + p_cal).backward()
    assert w.grad is not None
    assert torch.isfinite(w.grad).all()
    assert (p_bfly + p_cal).item() > 0.0


def test_search_grid_half_fraction_and_tied_axes() -> None:
    grid = SearchGrid(
        axes={
            "learning_rate": [1e-3, 3e-3],
            "latent_dim": [8, 16],
            "gru_hidden": [32, 64],
            "weight_decay": [0.0, 1e-4],
            "lambda_butterfly": [0.1, 1.0],
        },
        tied=[["lambda_butterfly", "lambda_calendar"]],
    )
    candidates = grid.candidates()
    assert len(candidates) == 16
    assert all(c["lambda_butterfly"] == c["lambda_calendar"] for c in candidates)
    assert len({tuple(sorted(c.items())) for c in candidates}) == 16
