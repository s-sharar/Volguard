"""Mathematical oracles and tuning/leakage checks for baselines B0-B4."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from volguard.config import BaselineConfig, EvalConfig
from volguard.datasets.splits import build_split_manifest
from volguard.datasets.types import Fold
from volguard.models.baselines import (
    EWMABaseline,
    PCAVARBaseline,
    PersistenceBaseline,
    RidgeBaseline,
    SVIARBaseline,
    get_baseline,
)
from volguard.models.baselines import (
    b2 as b2_module,
)
from volguard.models.baselines.b2 import _reconstruct_svi_on_standardized_grid
from volguard.models.baselines.common import ewma_forecast
from volguard.models.fold_runner import build_fold_context, run_fold_forecasts
from volguard.models.inputs import BASELINE_FEATURE_NAMES, EvalPanel
from volguard.models.types import GridSpec
from volguard.surface.svi import SVIParams, svi_total_variance

_SIGNATURE = "test-grid-signature"
_TENORS = (7.0, 14.0, 30.0, 60.0, 90.0, 180.0)
_MONEY = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)


def _fold(n_train: int = 12, n_val: int = 4, n_test: int = 4) -> Fold:
    start = date(2024, 1, 1)
    train_end = start + timedelta(days=n_train)
    val_end = train_end + timedelta(days=n_val)
    test_end = val_end + timedelta(days=n_test)
    return Fold(
        fold_id=0,
        train_start=start,
        train_end=train_end,
        validation_start=train_end,
        validation_end=val_end,
        test_start=val_end,
        test_end=test_end,
        tune_hyperparameters=True,
    )


def _panel_from_grids(
    grids: np.ndarray,
    *,
    features: np.ndarray | None = None,
    reliability: np.ndarray | None = None,
) -> EvalPanel:
    n = grids.shape[0]
    dates = tuple(date(2024, 1, 1) + timedelta(days=i) for i in range(n))
    if features is None:
        features = np.column_stack(
            [
                np.full(n, 0.2),
                np.full(n, 0.21),
                np.full(n, 0.22),
                np.linspace(0.4, 0.4 + 0.01 * (n - 1), n),
                np.full(n, 0.01),
            ]
        )
    k = np.zeros_like(grids)
    for j, d in enumerate(_MONEY):
        # Approximate native k ~ d * sqrt(w_ATM); ATM col index 4.
        k[:, :, j] = d * np.sqrt(np.maximum(grids[:, :, 4], 1e-8))
    # Ensure strictly increasing k within each row.
    for t in range(n):
        for j in range(6):
            k[t, j] = np.linspace(k[t, j, 0], k[t, j, -1] + 1e-6, 9)
    if reliability is None:
        reliability = np.ones_like(grids) * 0.8

    fold = _fold(n_train=max(n // 2, 4), n_val=max(n // 4, 2), n_test=max(n - n // 2 - n // 4, 2))
    # Clamp fold end to data span.
    data_end = dates[-1] + timedelta(days=1)
    fold = Fold(
        fold_id=0,
        train_start=dates[0],
        train_end=min(fold.train_end, dates[max(2, n // 2)]),
        validation_start=min(fold.train_end, dates[max(2, n // 2)]),
        validation_end=min(fold.validation_end, dates[max(3, (3 * n) // 4)]),
        test_start=min(fold.validation_end, dates[max(3, (3 * n) // 4)]),
        test_end=data_end,
        tune_hyperparameters=True,
    )
    manifest = build_split_manifest(list(dates), (fold,))
    return EvalPanel(
        dates=dates,
        grid_spec=GridSpec.from_axes(tenors_days=_TENORS, moneyness=_MONEY, signature=_SIGNATURE),
        grid_w=grids,
        grid_k=k,
        reliability=reliability,
        dvol=features[:, 3],
        features=features,
        feature_names=BASELINE_FEATURE_NAMES,
        split_manifest=manifest,
    )


def test_get_baseline_resolves_ids() -> None:
    assert get_baseline("b0").model_id == "b0"
    assert get_baseline("b1").model_id == "b1"
    assert get_baseline("b4").model_id == "b4"
    with pytest.raises(ValueError, match="unknown"):
        get_baseline("b9")


def test_b0_is_exact_persistence() -> None:
    rng = np.random.default_rng(0)
    grids = 0.04 + 0.01 * rng.random((20, 6, 9))
    panel = _panel_from_grids(grids)
    cfg = EvalConfig()
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[10],
        validation_start=panel.dates[10],
        validation_end=panel.dates[14],
        test_start=panel.dates[14],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    batch = run_fold_forecasts(PersistenceBaseline(), build_fold_context(panel, fold, cfg), cfg=cfg)
    for rec in batch.records:
        issue_idx = panel.dates.index(rec.issue_date)
        np.testing.assert_allclose(rec.raw_w, panel.grid_w[issue_idx])


def test_b1_recovers_true_lambda_on_ewma_process() -> None:
    true_lam = 0.40
    rng = np.random.default_rng(1)
    innov = 0.002 * rng.normal(size=(40, 6, 9))
    grids = np.zeros((40, 6, 9))
    grids[0] = 0.05
    # Realized process itself is EWMA recursion with shocks (inverse: x_t = s_t when
    # forecast state tracks). Construct path where one-step EWMA at true_lam is exact:
    # set x_{t+1} = ewma_forecast(x_0..x_t, true_lam).
    for t in range(40 - 1):
        grids[t + 1] = ewma_forecast(grids[: t + 1], true_lam) + innov[t + 1]
        grids[t + 1] = np.maximum(grids[t + 1], 1e-4)

    panel = _panel_from_grids(grids)
    cfg = EvalConfig(baselines=BaselineConfig(ewma_lambdas=[0.05, 0.10, 0.20, 0.40, 0.70, 1.0]))
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[28],
        validation_start=panel.dates[28],
        validation_end=panel.dates[34],
        test_start=panel.dates[34],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    ctx = build_fold_context(panel, fold, cfg)
    fitted = EWMABaseline().fit(ctx, cfg=cfg, tune=True, frozen_hyperparameters=None)
    lambda_grid = np.asarray(fitted.hyperparameters["lambda"], dtype=float)
    assert lambda_grid.shape == (6, 9)
    # With independent cell noise, the generating lambda remains the modal
    # cellwise choice rather than being forced globally onto every cell.
    values, counts = np.unique(lambda_grid, return_counts=True)
    assert values[int(np.argmax(counts))] == pytest.approx(true_lam)


def test_b1_tunes_cellwise_lambda_grid() -> None:
    candidates = [0.1, 0.7]
    true_lambdas = np.where(np.indices((6, 9)).sum(axis=0) % 2 == 0, 0.1, 0.7)
    grids = np.zeros((36, 6, 9), dtype=float)
    grids[0] = 0.05
    grids[1] = 0.04 + 0.02 * np.arange(54, dtype=float).reshape(6, 9) / 53.0
    for t in range(1, grids.shape[0] - 1):
        state = grids[0].copy()
        for realized in grids[1 : t + 1]:
            state = true_lambdas * realized + (1.0 - true_lambdas) * state
        grids[t + 1] = state

    panel = _panel_from_grids(grids)
    cfg = EvalConfig(baselines=BaselineConfig(ewma_lambdas=candidates))
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[28],
        validation_start=panel.dates[28],
        validation_end=panel.dates[32],
        test_start=panel.dates[32],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    ctx = build_fold_context(panel, fold, cfg)
    model = EWMABaseline()
    fitted = model.fit(ctx, cfg=cfg, tune=True, frozen_hyperparameters=None)
    np.testing.assert_allclose(np.asarray(fitted.hyperparameters["lambda"]), true_lambdas)

    pred = model.predict_next(
        fitted,
        ctx=ctx,
        history_end=28,
        issue_date=panel.dates[27],
        target_date=panel.dates[28],
        cfg=cfg,
    )
    np.testing.assert_allclose(pred, panel.grid_w[28], atol=1e-12)


def test_b1_frozen_hyperparameters_override_tune() -> None:
    grids = np.maximum(0.04 + 0.001 * np.arange(16)[:, None, None] * np.ones((16, 6, 9)), 0.01)
    panel = _panel_from_grids(grids)
    cfg = EvalConfig()
    fold = Fold(
        fold_id=2,
        train_start=panel.dates[0],
        train_end=panel.dates[8],
        validation_start=panel.dates[8],
        validation_end=panel.dates[12],
        test_start=panel.dates[12],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=False,
    )
    ctx = build_fold_context(panel, fold, cfg)
    fitted = EWMABaseline().fit(ctx, cfg=cfg, tune=False, frozen_hyperparameters={"lambda": 0.70})
    np.testing.assert_allclose(np.asarray(fitted.hyperparameters["lambda"]), 0.70)


def test_b3_recovers_low_rank_var_process() -> None:
    rng = np.random.default_rng(2)
    n_components = 3
    mean = 0.05 * np.ones(54)
    raw = rng.normal(size=(n_components, 54))
    q, _ = np.linalg.qr(raw.T)
    components = q[:, :n_components].T
    a_mat = 0.95 * np.eye(n_components)
    c = np.zeros(n_components)
    scores = np.zeros((30, n_components))
    scores[0] = rng.normal(size=n_components) * 0.02
    for t in range(29):
        scores[t + 1] = c + a_mat @ scores[t]
    grids = (mean + scores @ components).reshape(30, 6, 9)
    grids = np.maximum(grids, 1e-4)

    panel = _panel_from_grids(grids)
    cfg = EvalConfig(baselines=BaselineConfig(pca_components=[3, 4, 5]))
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[20],
        validation_start=panel.dates[20],
        validation_end=panel.dates[24],
        test_start=panel.dates[24],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    ctx = build_fold_context(panel, fold, cfg)
    model = PCAVARBaseline()
    # Oracle: with the true component count frozen, reconstructions are exact.
    fitted = model.fit(ctx, cfg=cfg, tune=False, frozen_hyperparameters={"n_components": 3})
    assert fitted.hyperparameters["n_components"] == 3
    pred = model.predict_next(
        fitted,
        ctx=ctx,
        history_end=20,
        issue_date=panel.dates[19],
        target_date=panel.dates[20],
        cfg=cfg,
    )
    persist = panel.grid_w[19]
    target = panel.grid_w[20]
    pred_mse = float(np.mean((pred - target) ** 2))
    persist_mse = float(np.mean((persist - target) ** 2))
    assert pred_mse < persist_mse
    np.testing.assert_allclose(pred, target, rtol=5e-2, atol=5e-3)

    tuned = model.fit(ctx, cfg=cfg, tune=True, frozen_hyperparameters=None)
    assert tuned.hyperparameters["n_components"] in {3, 4, 5}


def test_b4_recovers_declared_ridge_design() -> None:
    # Construct a process: each cell is alpha-stable ridge of known features.
    n = 36
    # Use a simpler exact linear map: next flat grid = 0.9 * current flat + 0.01 * dvol.
    grids = np.zeros((n, 6, 9))
    grids[0] = 0.05
    dvol = np.linspace(0.4, 0.7, n)
    for t in range(n - 1):
        grids[t + 1] = 0.9 * grids[t] + 0.01 * dvol[t]
        grids[t + 1] = np.maximum(grids[t + 1], 1e-4)
    features = np.column_stack(
        [
            np.full(n, 0.2),
            np.full(n, 0.21),
            np.full(n, 0.22),
            dvol,
            np.full(n, 0.0),
        ]
    )
    panel = _panel_from_grids(grids, features=features)
    cfg = EvalConfig(
        baselines=BaselineConfig(
            ridge_alphas=[1e-6, 1e-4, 1e-2, 1.0, 100.0],
            ridge_mean_windows=[5, 22],
        )
    )
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[24],
        validation_start=panel.dates[24],
        validation_end=panel.dates[30],
        test_start=panel.dates[30],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    ctx = build_fold_context(panel, fold, cfg)
    model = RidgeBaseline()
    fitted = model.fit(ctx, cfg=cfg, tune=True, frozen_hyperparameters=None)
    # Small alpha should win on this near-linear process.
    assert fitted.hyperparameters["alpha"] in {1e-6, 1e-4, 1e-2}
    pred = model.predict_next(
        fitted,
        ctx=ctx,
        history_end=24,
        issue_date=panel.dates[23],
        target_date=panel.dates[24],
        cfg=cfg,
    )
    np.testing.assert_allclose(pred, panel.grid_w[24], rtol=5e-2, atol=5e-3)


def test_b4_cell_head_cannot_use_other_surface_cells() -> None:
    rng = np.random.default_rng(41)
    grids = 0.04 + 0.01 * rng.random((24, 6, 9))
    altered = grids.copy()
    altered[:, 5, 8] = np.linspace(0.1, 25.0, altered.shape[0])
    clean_panel = _panel_from_grids(grids)
    altered_panel = _panel_from_grids(altered)
    cfg = EvalConfig(baselines=BaselineConfig(ridge_alphas=[1e-4]))
    fold = Fold(
        fold_id=0,
        train_start=clean_panel.dates[0],
        train_end=clean_panel.dates[16],
        validation_start=clean_panel.dates[16],
        validation_end=clean_panel.dates[20],
        test_start=clean_panel.dates[20],
        test_end=clean_panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    model = RidgeBaseline()
    clean_ctx = build_fold_context(clean_panel, fold, cfg)
    altered_ctx = build_fold_context(altered_panel, fold, cfg)
    frozen = {"alpha": 1e-4}
    clean_fit = model.fit(clean_ctx, cfg=cfg, tune=False, frozen_hyperparameters=frozen)
    altered_fit = model.fit(altered_ctx, cfg=cfg, tune=False, frozen_hyperparameters=frozen)
    clean_pred = model.predict_next(
        clean_fit,
        ctx=clean_ctx,
        history_end=16,
        issue_date=clean_panel.dates[15],
        target_date=clean_panel.dates[16],
        cfg=cfg,
    )
    altered_pred = model.predict_next(
        altered_fit,
        ctx=altered_ctx,
        history_end=16,
        issue_date=altered_panel.dates[15],
        target_date=altered_panel.dates[16],
        cfg=cfg,
    )
    assert altered_pred[0, 0] == pytest.approx(clean_pred[0, 0], abs=1e-12)


def test_b4_zero_weight_head_falls_back_and_records_cell() -> None:
    rng = np.random.default_rng(84)
    grids = 0.04 + 0.01 * rng.random((24, 6, 9))
    reliability = np.full_like(grids, 0.8)
    reliability[:, 2, 3] = 0.0
    panel = _panel_from_grids(grids, reliability=reliability)
    cfg = EvalConfig(baselines=BaselineConfig(ridge_alphas=[1e-4]))
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[16],
        validation_start=panel.dates[16],
        validation_end=panel.dates[20],
        test_start=panel.dates[20],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )

    fitted = RidgeBaseline().fit(
        build_fold_context(panel, fold, cfg),
        cfg=cfg,
        tune=False,
        frozen_hyperparameters={"alpha": 1e-4},
    )

    assert fitted.state["zero_weight_fallback_cells"] == [2 * 9 + 3]
    assert np.all(np.isfinite(np.asarray(fitted.state["betas"])))


def test_b2_fits_and_forecasts_without_raising() -> None:
    # Mild smiles across tenors — enough for SVI fits to succeed most days.
    n = 18
    grids = np.zeros((n, 6, 9))
    for t in range(n):
        for j in range(6):
            atm = 0.04 + 0.001 * t + 0.01 * j
            smile = atm * (1.0 + 0.05 * np.asarray(_MONEY) ** 2)
            grids[t, j] = smile
    panel = _panel_from_grids(grids)
    cfg = EvalConfig()
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[10],
        validation_start=panel.dates[10],
        validation_end=panel.dates[14],
        test_start=panel.dates[14],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    ctx = build_fold_context(panel, fold, cfg)
    model = SVIARBaseline()
    fitted = model.fit(ctx, cfg=cfg, tune=True, frozen_hyperparameters=None)
    pred = model.predict_next(
        fitted,
        ctx=ctx,
        history_end=10,
        issue_date=panel.dates[9],
        target_date=panel.dates[10],
        cfg=cfg,
    )
    assert pred.shape == (6, 9)
    assert np.all(np.isfinite(pred))
    assert np.all(pred >= 0.0)
    assert "fallback_tenors" in model.last_diagnostics


def test_b2_reconstructs_on_geometry_from_predicted_atm() -> None:
    params = SVIParams(a=0.04, b=0.12, rho=-0.2, m=0.1, sigma=0.25)
    d_grid = np.asarray(_MONEY, dtype=float)
    actual = _reconstruct_svi_on_standardized_grid(params, d_grid)
    predicted_atm = float(svi_total_variance(params, np.asarray([0.0]))[0])
    expected_k = d_grid * np.sqrt(predicted_atm)
    expected = svi_total_variance(params, expected_k)
    np.testing.assert_allclose(actual, expected)


def test_b2_ar_uses_only_consecutive_valid_fit_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    values = np.array([0.0, 1.0, 50.0, 100.0, 101.0, 102.0])
    grids = np.broadcast_to(values[:, None, None], (values.size, 6, 9)).copy() + 0.04
    panel = _panel_from_grids(grids)
    cfg = EvalConfig()
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[-1] + timedelta(days=1),
        validation_start=panel.dates[-1] + timedelta(days=1),
        validation_end=panel.dates[-1] + timedelta(days=2),
        test_start=panel.dates[-1] + timedelta(days=2),
        test_end=panel.dates[-1] + timedelta(days=3),
        tune_hyperparameters=True,
    )
    ctx = build_fold_context(panel, fold, cfg)

    def fake_fit(_k: np.ndarray, w: np.ndarray, _tau: float) -> tuple[SVIParams | None, bool]:
        marker = float(w[0] - 0.04)
        if marker == pytest.approx(50.0):
            return None, False
        return SVIParams(a=0.04, b=0.1, rho=0.0, m=marker, sigma=0.2), True

    monkeypatch.setattr(b2_module, "_fit_slice_from_grid", fake_fit)
    monkeypatch.setattr(
        b2_module,
        "_pack",
        lambda params: np.full(5, params.m, dtype=np.float64),
    )

    fitted = SVIARBaseline().fit(ctx, cfg=cfg, tune=True, frozen_hyperparameters=None)
    coeffs = fitted.state["ar1_coeffs"][0]
    assert coeffs is not None
    for intercept, phi in coeffs:
        assert intercept == pytest.approx(1.0)
        assert phi == pytest.approx(1.0)
    assert fitted.state["ar1_transition_counts"][0] == 3


@pytest.mark.parametrize("failure", ["raises", "nonfinite"])
def test_b2_reconstruction_failure_falls_back_to_b0(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    grids = np.full((18, 6, 9), 0.04)
    panel = _panel_from_grids(grids)
    cfg = EvalConfig()
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[10],
        validation_start=panel.dates[10],
        validation_end=panel.dates[14],
        test_start=panel.dates[14],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    ctx = build_fold_context(panel, fold, cfg)
    model = SVIARBaseline()
    fitted = model.fit(ctx, cfg=cfg, tune=True, frozen_hyperparameters=None)

    def bad_reconstruction(_params: SVIParams, _d: np.ndarray) -> np.ndarray:
        if failure == "raises":
            raise RuntimeError("synthetic reconstruction failure")
        return np.full(9, np.nan)

    monkeypatch.setattr(b2_module, "_reconstruct_svi_on_standardized_grid", bad_reconstruction)
    predicted = model.predict_next(
        fitted,
        ctx=ctx,
        history_end=10,
        issue_date=panel.dates[9],
        target_date=panel.dates[10],
        cfg=cfg,
    )

    np.testing.assert_allclose(predicted, panel.grid_w[9])
    assert model.last_diagnostics["fallback_tenors"] == 6


def test_future_poison_does_not_change_earlier_b1_forecasts() -> None:
    grids = np.maximum(0.04 + 0.001 * np.arange(20)[:, None, None] * np.ones((20, 6, 9)), 0.01)
    clean = _panel_from_grids(grids)
    poisoned_grids = grids.copy()
    poisoned_grids[-1] += 5.0
    poisoned = _panel_from_grids(poisoned_grids)
    fold = Fold(
        fold_id=0,
        train_start=clean.dates[0],
        train_end=clean.dates[10],
        validation_start=clean.dates[10],
        validation_end=clean.dates[14],
        test_start=clean.dates[14],
        test_end=clean.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    cfg = EvalConfig()
    model = EWMABaseline()
    a = run_fold_forecasts(model, build_fold_context(clean, fold, cfg), cfg=cfg)
    b = run_fold_forecasts(model, build_fold_context(poisoned, fold, cfg), cfg=cfg)
    for ra, rb in zip(a.records, b.records, strict=True):
        if ra.target_date < clean.dates[-1]:
            np.testing.assert_allclose(ra.raw_w, rb.raw_w)


def test_b2_slice_cache_is_bit_identical() -> None:
    from volguard.models.baselines import b2  # noqa: PLC0415

    k = np.linspace(-0.3, 0.3, 9)
    w = 0.02 + 0.05 * k**2 + 0.01 * k
    b2._SLICE_CACHE.clear()
    uncached = b2._fit_slice_uncached(k, w, 30 / 365)
    first = b2._fit_slice_from_grid(k, w, 30 / 365)
    second = b2._fit_slice_from_grid(k.copy(), w.copy(), 30 / 365)
    assert first == uncached
    assert second is first
    assert len(b2._SLICE_CACHE) == 1
