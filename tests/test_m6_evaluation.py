"""Metric oracles, DM/HLN/BH, regime labels, and evaluation harness tests."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from volguard.config import EvalConfig, SignificanceConfig
from volguard.datasets.splits import build_split_manifest
from volguard.datasets.types import Fold
from volguard.evaluation import harness
from volguard.evaluation.dm import benjamini_hochberg, diebold_mariano
from volguard.evaluation.harness import evaluate_fold
from volguard.evaluation.metrics import (
    aggregate_from_atomic,
    skill_score,
    weighted_surface_loss,
)
from volguard.evaluation.regimes import label_regime
from volguard.evaluation.weights import metric_weights, total_variance_to_iv
from volguard.features.surface_quality import SurfaceDomainQuality
from volguard.models.baselines import PersistenceBaseline
from volguard.models.fold_runner import build_fold_context, run_fold_forecasts
from volguard.models.inputs import BASELINE_FEATURE_NAMES, EvalPanel
from volguard.models.types import FittedBaseline, ForecastBatch, ForecastRecord, GridSpec
from volguard.surface.repair import RepairConvergenceError, RepairResult

_SIGNATURE = "eval-grid-signature"
_TENORS = (7.0, 14.0, 30.0, 60.0, 90.0, 180.0)
_MONEY = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)


def test_total_variance_to_iv_oracle() -> None:
    taus = np.array([0.25, 0.5, 1.0, 1.0, 1.0, 1.0])
    w = np.full((6, 9), 0.04)
    iv = total_variance_to_iv(w, taus)
    np.testing.assert_allclose(iv[0], 0.4)  # sqrt(0.04/0.25)
    np.testing.assert_allclose(iv[1], np.sqrt(0.08))


def test_weighted_surface_loss_oracle() -> None:
    pred = np.ones((6, 9)) * 0.05
    actual = np.ones((6, 9)) * 0.04
    weights = np.ones((6, 9))
    loss = weighted_surface_loss(pred, actual, weights)
    assert loss.mse == pytest.approx(0.0001)
    assert loss.mae == pytest.approx(0.01)
    assert loss.rmse == pytest.approx(0.01)


def test_aggregate_from_atomics_not_mean_of_rmses() -> None:
    # Two folds with different sizes — mean of RMSEs != RMSE of pooled atomics.
    fold1_sq = np.full(10, 0.01)
    fold2_sq = np.full(90, 0.0001)
    fold1_abs = np.sqrt(fold1_sq)
    fold2_abs = np.sqrt(fold2_sq)
    w1 = np.ones(10)
    w2 = np.ones(90)
    pooled = aggregate_from_atomic(
        np.concatenate([fold1_sq, fold2_sq]),
        np.concatenate([fold1_abs, fold2_abs]),
        np.concatenate([w1, w2]),
    )
    rmse1 = float(np.sqrt(np.mean(fold1_sq)))
    rmse2 = float(np.sqrt(np.mean(fold2_sq)))
    mean_rmse = 0.5 * (rmse1 + rmse2)
    assert pooled.rmse != pytest.approx(mean_rmse)
    assert pooled.mse == pytest.approx((10 * 0.01 + 90 * 0.0001) / 100)


def test_skill_score_oracle() -> None:
    assert skill_score(0.5, 1.0) == pytest.approx(0.5)
    assert skill_score(0.0, 0.0) == 0.0
    assert skill_score(1.0, 0.0) == float("-inf")


def test_regime_labels() -> None:
    assert label_regime(0.5, 0.8) == "calm"
    assert label_regime(0.9, 0.8) == "stress"
    assert label_regime(float("nan"), 0.8) == "unknown"
    assert label_regime(0.9, None) == "unknown"


def test_diebold_mariano_hln_and_identical_series() -> None:
    rng = np.random.default_rng(0)
    bench = rng.normal(size=50)
    model = bench.copy()
    result = diebold_mariano(model, bench, lag=0, hln_correction=True)
    assert result.mean_loss_diff == pytest.approx(0.0)
    assert result.p_value == pytest.approx(1.0)
    assert result.hln_correction is True

    better = bench - 0.5
    result2 = diebold_mariano(better, bench, lag=0, hln_correction=True)
    assert result2.mean_loss_diff < 0.0
    assert result2.p_value < 0.05


def test_diebold_mariano_lag0_matches_hand_calculation() -> None:
    diff = np.array([1.0, 2.0, 0.5, 3.0, 1.5])
    bench = np.zeros(5)
    n = diff.size
    expected = diff.mean() / np.sqrt(diff.var(ddof=1) / n) * np.sqrt((n - 1) / n)
    result = diebold_mariano(diff, bench, lag=0)
    assert result.statistic == pytest.approx(expected)
    assert result.lag == 0


def test_diebold_mariano_hac_shrinks_statistic_for_autocorrelated_diff() -> None:
    rng = np.random.default_rng(123)
    n, phi = 500, 0.7
    eps = rng.normal(size=n)
    diff = np.empty(n)
    diff[0] = eps[0]
    for t in range(1, n):
        diff[t] = phi * diff[t - 1] + eps[t]
    diff = diff + 0.2
    bench = np.zeros(n)
    stat0 = diebold_mariano(diff, bench, lag=0).statistic
    stat5 = diebold_mariano(diff, bench, lag=5).statistic
    assert abs(stat5) < abs(stat0)


def test_diebold_mariano_newey_west_variance_hand_computed() -> None:
    diff = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
    n, lag = diff.size, 2
    c = diff - diff.mean()
    g = [float(np.dot(c[j:], c[: n - j]) / n) for j in range(lag + 1)]
    hac = g[0] + 2 * ((1 - 1 / 3) * g[1] + (1 - 2 / 3) * g[2])
    assert hac > 0.0
    expected = diff.mean() / np.sqrt(hac / n) * np.sqrt((n - 1) / n)
    result = diebold_mariano(diff, np.zeros(n), lag=lag)
    assert result.statistic == pytest.approx(expected)


def test_diebold_mariano_lag_validation_and_clamp() -> None:
    x = np.array([0.3, -0.1, 0.4, 0.2, 0.5])
    with pytest.raises(ValueError, match="lag"):
        diebold_mariano(x, np.zeros(5), lag=-1)
    clamped = diebold_mariano(x, np.zeros(5), lag=50)
    explicit = diebold_mariano(x, np.zeros(5), lag=4)
    assert clamped.lag == 4
    assert clamped.statistic == pytest.approx(explicit.statistic)


def test_benjamini_hochberg_monotone() -> None:
    raw = np.array([0.001, 0.01, 0.04, 0.2, 0.5])
    adjusted = benjamini_hochberg(raw, alpha=0.05)
    assert adjusted.shape == raw.shape
    assert np.all(adjusted >= raw - 1e-15)
    assert np.all(np.diff(adjusted[np.argsort(raw)]) >= -1e-15)


def _panel(n: int = 16) -> EvalPanel:
    dates = tuple(date(2024, 1, 1) + timedelta(days=i) for i in range(n))
    grids = np.maximum(0.04 + 0.001 * np.arange(n)[:, None, None] * np.ones((n, 6, 9)), 0.01)
    k = np.zeros_like(grids)
    for t in range(n):
        for j in range(6):
            k[t, j] = np.linspace(-1.0, 1.0, 9)
    features = np.column_stack(
        [
            np.full(n, 0.2),
            np.full(n, 0.21),
            np.full(n, 0.22),
            np.linspace(0.3, 1.0, n),
            np.full(n, 0.01),
        ]
    )
    fold = Fold(
        fold_id=0,
        train_start=dates[0],
        train_end=dates[8],
        validation_start=dates[8],
        validation_end=dates[12],
        test_start=dates[12],
        test_end=dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    return EvalPanel(
        dates=dates,
        grid_spec=GridSpec.from_axes(tenors_days=_TENORS, moneyness=_MONEY, signature=_SIGNATURE),
        grid_w=grids,
        grid_k=k,
        reliability=np.ones_like(grids) * 0.9,
        dvol=features[:, 3],
        features=features,
        feature_names=BASELINE_FEATURE_NAMES,
        split_manifest=build_split_manifest(list(dates), (fold,)),
    )


def test_evaluate_fold_emits_metrics_skill_regimes_and_diagnostics() -> None:
    panel = _panel()
    cfg = EvalConfig(significance=SignificanceConfig(dm_lag=0))
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[8],
        validation_start=panel.dates[8],
        validation_end=panel.dates[12],
        test_start=panel.dates[12],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    ctx = build_fold_context(panel, fold, cfg)
    model = PersistenceBaseline()
    batch = run_fold_forecasts(model, ctx, cfg=cfg)
    # Synthetic "alternative" model = persistence + constant bias.
    biased_records = []
    for rec in batch.records:
        biased_records.append(
            ForecastRecord(
                model_id="b_bias",
                fold_id=rec.fold_id,
                split=rec.split,
                issue_date=rec.issue_date,
                target_date=rec.target_date,
                raw_w=np.maximum(rec.raw_w + 0.01, 0.0),
                pre_floor_negative_count=0,
                pre_floor_min=0.0,
            )
        )
    biased = ForecastBatch(
        model_id="b_bias",
        fold_id=0,
        records=tuple(biased_records),
        fitted=FittedBaseline(
            model_id="b_bias",
            fold_id=0,
            train_start=fold.train_start,
            train_end=fold.train_end,
            hyperparameters={},
            state={},
        ),
    )
    result = evaluate_fold(biased, ctx, cfg=cfg, b0_batch=batch, apply_repair=False)
    names = {m.metric for m in result.metrics}
    assert "mse_w" in names
    assert "rmse_iv" in names
    assert "mae_w" in names
    assert "skill_mse_w_full" in names
    skill = next(m for m in result.metrics if m.metric == "skill_mse_w_full")
    assert skill.value < 0.0  # biased worse than B0
    assert any(m.scope == "regime" for m in result.metrics)
    assert any(m.scope == "tenor" for m in result.metrics)
    assert any(m.scope == "cell" for m in result.metrics)
    assert result.dm_vs_b0
    assert result.dm_vs_b0[0].p_value < 0.05
    assert result.cell_dm_pvalues is not None
    assert result.cell_dm_pvalues_bh is not None
    kinds = {d.kind for d in result.diagnostics}
    assert "butterfly" in kinds
    assert "pre_floor_negative" in kinds


def test_evaluate_fold_keeps_validation_diagnostic_but_headlines_test_only() -> None:
    panel = _panel()
    cfg = EvalConfig(significance=SignificanceConfig(dm_lag=0))
    fold = panel.split_manifest.select("fold_id").unique().item()
    assert fold == 0
    ctx = build_fold_context(
        panel,
        Fold(
            fold_id=0,
            train_start=panel.dates[0],
            train_end=panel.dates[8],
            validation_start=panel.dates[8],
            validation_end=panel.dates[12],
            test_start=panel.dates[12],
            test_end=panel.dates[-1] + timedelta(days=1),
            tune_hyperparameters=True,
        ),
        cfg,
    )
    b0 = run_fold_forecasts(PersistenceBaseline(), ctx, cfg=cfg)
    result = evaluate_fold(b0, ctx, cfg=cfg, b0_batch=b0, apply_repair=False)

    overall_splits = {row.split for row in result.metrics if row.scope == "overall"}
    assert overall_splits == {"validation", "test"}
    headline_scopes = {"regime", "tenor", "moneyness", "cell"}
    assert all(row.split == "test" for row in result.metrics if row.scope in headline_scopes)
    assert all(
        row.split == "test" for row in result.metrics if row.metric.startswith("skill_mse_w")
    )
    assert result.significance
    assert {row.split for row in result.significance} == {"test"}


def test_repair_uses_forecast_derived_geometry_and_eps(monkeypatch: pytest.MonkeyPatch) -> None:
    panel = _panel()
    cfg = EvalConfig(significance=SignificanceConfig(dm_lag=0))
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[8],
        validation_start=panel.dates[8],
        validation_end=panel.dates[12],
        test_start=panel.dates[12],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    ctx = build_fold_context(panel, fold, cfg)
    base = run_fold_forecasts(PersistenceBaseline(), ctx, cfg=cfg)
    rec = base.records[-1]
    raw = np.array(rec.raw_w, copy=True)
    raw[:, 4] = np.linspace(0.01, 0.06, 6)
    record = ForecastRecord(
        model_id="geometry",
        fold_id=0,
        split="test",
        issue_date=rec.issue_date,
        target_date=rec.target_date,
        raw_w=raw,
        pre_floor_negative_count=0,
        pre_floor_min=0.0,
    )
    batch = ForecastBatch(
        model_id="geometry",
        fold_id=0,
        records=(record,),
        fitted=FittedBaseline(
            model_id="geometry",
            fold_id=0,
            train_start=fold.train_start,
            train_end=fold.train_end,
            hyperparameters={},
            state={},
        ),
    )
    seen: list[tuple[np.ndarray, float]] = []

    def fake_repair(
        k_by_tenor: np.ndarray, w: np.ndarray, taus: np.ndarray, **kwargs: float
    ) -> RepairResult:
        del taus
        seen.append((np.array(k_by_tenor, copy=True), float(kwargs["eps"])))
        return RepairResult(
            repaired_w=np.array(w, copy=True),
            status="optimal",
            iterations=0,
            max_move=0.0,
            repair_distance_l2=0.0,
            repair_distance_linf=0.0,
            arbitrage_report=SurfaceDomainQuality(),
        )

    monkeypatch.setattr(harness, "repair_surface_native", fake_repair)
    evaluate_fold(batch, ctx, cfg=cfg, apply_repair=True)

    expected = np.outer(np.sqrt(raw[:, 4]), np.asarray(_MONEY))
    np.testing.assert_allclose(seen[0][0], expected)
    assert seen[0][1] == cfg.repair.eps
    assert not np.allclose(seen[0][0], ctx.grid_k[ctx.dates.index(record.issue_date)])


def test_atomics_pair_raw_and_repaired_on_repair_success_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = _panel()
    cfg = EvalConfig(significance=SignificanceConfig(dm_lag=0))
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[8],
        validation_start=panel.dates[8],
        validation_end=panel.dates[12],
        test_start=panel.dates[12],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    ctx = build_fold_context(panel, fold, cfg)
    batch = run_fold_forecasts(PersistenceBaseline(), ctx, cfg=cfg)
    validation_calls = len([record for record in batch.records if record.split == "validation"])
    calls = 0

    def sometimes_repair(
        k_by_tenor: np.ndarray, w: np.ndarray, taus: np.ndarray, **kwargs: float
    ) -> RepairResult:
        del k_by_tenor, taus, kwargs
        nonlocal calls
        calls += 1
        if calls <= validation_calls:
            raise RepairConvergenceError("synthetic failure")
        return RepairResult(
            repaired_w=np.array(w, copy=True),
            status="optimal",
            iterations=0,
            max_move=0.0,
            repair_distance_l2=0.0,
            repair_distance_linf=0.0,
            arbitrage_report=SurfaceDomainQuality(),
        )

    monkeypatch.setattr(harness, "repair_surface_native", sometimes_repair)
    result = evaluate_fold(batch, ctx, cfg=cfg, apply_repair=True)

    paired = [atom for atom in result.atomic_errors if atom.sample == "repair_paired"]
    assert paired
    assert {atom.split for atom in paired} == {"test"}
    assert {atom.variant for atom in paired} == {"raw", "repaired"}
    full_raw = [atom for atom in result.atomic_errors if atom.sample == "full"]
    assert {atom.split for atom in full_raw} == {"validation", "test"}
    paired_metrics = [row for row in result.metrics if row.metric.endswith("_repair_paired")]
    assert {row.variant for row in paired_metrics} == {"raw", "repaired"}


def test_arbitrage_diagnostics_have_opportunity_incidence_and_magnitudes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = _panel()
    cfg = EvalConfig(significance=SignificanceConfig(dm_lag=0))
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[8],
        validation_start=panel.dates[8],
        validation_end=panel.dates[12],
        test_start=panel.dates[12],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    ctx = build_fold_context(panel, fold, cfg)
    batch = run_fold_forecasts(PersistenceBaseline(), ctx, cfg=cfg)

    def fake_check(*args: object, **kwargs: object) -> SurfaceDomainQuality:
        del args, kwargs
        return SurfaceDomainQuality(
            butterfly_violations=2,
            vertical_violations=1,
            calendar_violations=3,
            max_butterfly_magnitude=0.4,
            max_vertical_magnitude=0.2,
            max_calendar_magnitude=0.3,
            integrated_butterfly_magnitude=0.8,
            integrated_vertical_magnitude=0.5,
            integrated_calendar_magnitude=0.7,
        )

    monkeypatch.setattr(harness, "check_model_grid", fake_check)
    result = evaluate_fold(batch, ctx, cfg=cfg, apply_repair=False)
    test_diags = [d for d in result.diagnostics if d.split == "test" and d.kind == "butterfly"]
    by_scope = {d.scope_key: d for d in test_diags}
    assert by_scope["violation_rate"].denominator == 6 * (9 - 2) * len(ctx.test_indices)
    assert by_scope["surface_incidence"].value == 1.0
    assert by_scope["max_magnitude"].value == pytest.approx(0.4)
    assert by_scope["integrated_magnitude"].value == pytest.approx(0.8)


def test_skill_and_dm_name_full_and_exact_joint_repair_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = _panel()
    cfg = EvalConfig(significance=SignificanceConfig(dm_lag=0))
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[8],
        validation_start=panel.dates[8],
        validation_end=panel.dates[12],
        test_start=panel.dates[12],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    ctx = build_fold_context(panel, fold, cfg)
    b0 = run_fold_forecasts(PersistenceBaseline(), ctx, cfg=cfg)
    model_records = tuple(
        ForecastRecord(
            model_id="paired-model",
            fold_id=record.fold_id,
            split=record.split,
            issue_date=record.issue_date,
            target_date=record.target_date,
            raw_w=record.raw_w + 0.002 * (offset + 1),
            pre_floor_negative_count=0,
            pre_floor_min=0.0,
        )
        for offset, record in enumerate(b0.records)
    )
    model = ForecastBatch(
        model_id="paired-model",
        fold_id=0,
        records=model_records,
        fitted=FittedBaseline(
            model_id="paired-model",
            fold_id=0,
            train_start=fold.train_start,
            train_end=fold.train_end,
            hyperparameters={},
            state={},
        ),
    )
    test_dates = [record.target_date for record in model.records if record.split == "test"]
    b0_ok = set(test_dates[1:])
    model_ok = {test_dates[0], *test_dates[2:]}

    def selective_repair(
        _ctx: object,
        record: ForecastRecord,
        _cfg: EvalConfig,
    ) -> tuple[np.ndarray | None, str, float | None, float | None]:
        allowed = b0_ok if record.model_id == "b0" else model_ok
        if record.target_date not in allowed:
            return None, "failed", None, None
        return np.array(record.raw_w, copy=True), "ok", 0.0, 0.0

    monkeypatch.setattr(harness, "_try_repair", selective_repair)
    result = evaluate_fold(model, ctx, cfg=cfg, b0_batch=b0, apply_repair=True)

    skills = {
        (row.variant, row.metric): row
        for row in result.metrics
        if row.scope == "overall" and row.metric.startswith("skill_mse_w")
    }
    assert skills[("raw", "skill_mse_w_full")].n == 4 * 54
    assert skills[("raw", "skill_mse_w_repair_paired")].n == 2 * 54
    assert skills[("repaired", "skill_mse_w_repair_paired")].n == 2 * 54
    overall_significance = [row for row in result.significance if row.scope == "overall"]
    assert {(row.variant, row.sample, row.n) for row in overall_significance} == {
        ("raw", "full", 4),
        ("raw", "repair_paired", 2),
        ("repaired", "repair_paired", 2),
    }
    repaired_slices = [
        row
        for row in result.metrics
        if row.variant == "repaired"
        and row.scope in {"tenor", "moneyness", "cell", "regime"}
        and row.metric.startswith("mse_")
    ]
    assert repaired_slices
    assert {row.metric for row in repaired_slices} == {"mse_w_repair_paired"}


def test_significance_is_omitted_for_one_paired_observation() -> None:
    panel = _panel()
    cfg = EvalConfig(significance=SignificanceConfig(dm_lag=0))
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[8],
        validation_start=panel.dates[8],
        validation_end=panel.dates[12],
        test_start=panel.dates[12],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    ctx = build_fold_context(panel, fold, cfg)
    full_b0 = run_fold_forecasts(PersistenceBaseline(), ctx, cfg=cfg)
    one = next(record for record in full_b0.records if record.split == "test")
    b0 = ForecastBatch(
        model_id="b0",
        fold_id=0,
        records=(one,),
        fitted=full_b0.fitted,
    )

    result = evaluate_fold(b0, ctx, cfg=cfg, b0_batch=b0, apply_repair=False)

    assert result.significance == ()
    assert any(row.metric == "skill_mse_w_full" for row in result.metrics)


def test_zero_atm_geometry_keeps_accuracy_and_records_failures() -> None:
    panel = _panel()
    cfg = EvalConfig(significance=SignificanceConfig(dm_lag=0))
    fold = Fold(
        fold_id=0,
        train_start=panel.dates[0],
        train_end=panel.dates[8],
        validation_start=panel.dates[8],
        validation_end=panel.dates[12],
        test_start=panel.dates[12],
        test_end=panel.dates[-1] + timedelta(days=1),
        tune_hyperparameters=True,
    )
    ctx = build_fold_context(panel, fold, cfg)
    base = run_fold_forecasts(PersistenceBaseline(), ctx, cfg=cfg)
    source = next(record for record in base.records if record.split == "test")
    zero_atm = np.array(source.raw_w, copy=True)
    zero_atm[:, 4] = 0.0
    record = ForecastRecord(
        model_id="zero-atm",
        fold_id=0,
        split="test",
        issue_date=source.issue_date,
        target_date=source.target_date,
        raw_w=zero_atm,
        pre_floor_negative_count=0,
        pre_floor_min=0.0,
    )
    batch = ForecastBatch(
        model_id="zero-atm",
        fold_id=0,
        records=(record,),
        fitted=FittedBaseline(
            model_id="zero-atm",
            fold_id=0,
            train_start=fold.train_start,
            train_end=fold.train_end,
            hyperparameters={},
            state={},
        ),
    )

    result = evaluate_fold(batch, ctx, cfg=cfg, apply_repair=True)

    assert any(row.metric == "mse_w" for row in result.metrics)
    assert result.days[0].repair_status == "failed"
    geometry = next(row for row in result.diagnostics if row.kind == "invalid_geometry")
    repair = next(row for row in result.diagnostics if row.kind == "repair_failure")
    assert geometry.numerator == 1.0
    assert geometry.denominator == 1.0
    assert repair.numerator == 1.0


def test_metric_weights_schemes_differ() -> None:
    k = np.linspace(-1, 1, 9)[None, :].repeat(6, axis=0)
    w = np.full((6, 9), 0.04)
    taus = np.array([d / 365.0 for d in _TENORS])
    rel = np.ones((6, 9))
    rel[:, 0] = 0.1
    u = metric_weights(scheme="uniform", reliability=rel, k_grid=k, w_grid=w, taus=taus)
    v = metric_weights(scheme="vega", reliability=rel, k_grid=k, w_grid=w, taus=taus)
    vr = metric_weights(scheme="vega_reliability", reliability=rel, k_grid=k, w_grid=w, taus=taus)
    assert np.allclose(u, 1.0)
    assert not np.allclose(v, u)
    assert np.allclose(vr[:, 0], v[:, 0] * 0.1)
