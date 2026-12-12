"""M7 data layer: window integrity, train-only scalers, loss weights."""

from __future__ import annotations

import dataclasses
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from volguard.models.fold_runner import folds_from_manifest
from volguard.models.inputs import _read_daily_features, load_eval_panel
from volguard.models.ml.data import (
    FoldData,
    assert_window_integrity,
    black76_vega_cells,
    build_fold_data,
    fit_scalers,
    make_tensors,
)

LOOKBACK = 3


def _fold_data(features: Path, fold_id: int = 0) -> FoldData:
    panel = load_eval_panel(features)
    fold = next(f for f in folds_from_manifest(panel) if f.fold_id == fold_id)
    taus = np.asarray(panel.grid_spec.tenors_days) / 365.0
    return build_fold_data(
        _read_daily_features(features), fold, lookback_days=LOOKBACK, taus=taus, n_pca=2
    )


def test_every_window_ends_the_day_before_its_target(synthetic_features: Path) -> None:
    fd = _fold_data(synthetic_features)
    assert len(fd.ds.target_dates) > 20
    for target, inputs in zip(fd.ds.target_dates, fd.ds.input_dates, strict=True):
        assert inputs[-1] == target - timedelta(days=1)
        assert all(day < target for day in inputs)
        assert len(inputs) == LOOKBACK


def test_integrity_check_rejects_newer_source_data(synthetic_features: Path) -> None:
    fd = _fold_data(synthetic_features)
    daily = _read_daily_features(synthetic_features)
    lookup = {
        r["snap_date"]: (np.zeros(54), r["snap_ts"])
        for r in daily.select(["snap_date", "snap_ts"]).iter_rows(named=True)
    }
    assert_window_integrity(fd.ds, lookup)
    late = tuple(ts + timedelta(days=5) for ts in fd.ds.max_source_ts)
    with pytest.raises(ValueError, match="newer than the issue snapshot"):
        assert_window_integrity(dataclasses.replace(fd.ds, max_source_ts=late), lookup)


def test_scalers_depend_on_train_samples_only(synthetic_features: Path) -> None:
    fd = _fold_data(synthetic_features)
    train_idx = fd.indices("train")
    base = fit_scalers(fd, train_idx)
    other = np.concatenate((fd.indices("validation"), fd.indices("test")))
    x_grid = np.array(fd.ds.x_grid)
    x_grid[other] *= 50.0
    y_grid = np.array(fd.ds.y_grid)
    y_grid[other] *= 50.0
    feats = np.array(fd.ds.x_features)
    feats[other] = 1e6
    mutated = dataclasses.replace(
        fd,
        ds=dataclasses.replace(fd.ds, x_grid=x_grid, y_grid=y_grid, x_features=feats),
    )
    again = fit_scalers(mutated, train_idx)
    for name in base.__slots__:
        np.testing.assert_array_equal(getattr(base, name), getattr(again, name))
    assert np.all(base.s_cell >= 1e-6)


def test_all_nan_features_are_dropped_and_mask_channel_added(synthetic_features: Path) -> None:
    fd = _fold_data(synthetic_features)
    scalers = fit_scalers(fd, fd.indices("train"))
    names = np.asarray(fd.ds.feature_names)
    kept = names[scalers.feat_keep]
    assert "all_nan_feature" not in set(kept)
    idx = fd.indices("validation")
    full = make_tensors(fd, scalers, idx, use_features=True, use_quality=True)
    grid_only = make_tensors(fd, scalers, idx, use_features=False, use_quality=False)
    assert full.x.shape[2] == 54 + 270 + 2 * scalers.feat_keep.size
    assert grid_only.x.shape[2] == 54
    assert np.all(np.isfinite(full.x))
    np.testing.assert_allclose(full.weight.mean(axis=1), 1.0)


def test_vega_cells_match_scalar_baseline_helper() -> None:
    from volguard.models.baselines.common import black76_vega_grid  # noqa: PLC0415

    d = np.linspace(-2, 2, 9)
    taus = np.asarray([7, 14, 30, 60, 90, 180]) / 365.0
    w = (0.04 * taus / taus[0])[:, None] * np.ones((6, 9))
    k = np.sqrt(w[:, 4:5]) * d
    np.testing.assert_allclose(black76_vega_cells(k, w, taus), black76_vega_grid(k, w, taus))
