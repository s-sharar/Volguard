"""Leakage-safe per-fold tensors, train-only scalers and loss weights."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.stats import norm

from volguard.datasets.pca import fit_surface_pca
from volguard.datasets.types import Fold, Split, WindowedDataset
from volguard.datasets.windows import make_supervised_windows

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]

N_CELLS = 54
N_QUALITY = 5
_W_FLOOR = 1e-8
_STD_FLOOR = 1e-6
_MIN_VEGA_W = 1e-12


@dataclass(frozen=True, slots=True)
class FoldData:
    """Windows for one fold plus target geometry and loss weights."""

    fold_id: int
    ds: WindowedDataset
    y_k: FloatArray  # (N, 6, 9) target native k (used only for loss weights)
    vega: FloatArray  # (N, 54) Black-76 vega at target (k, w)
    reliability: FloatArray  # (N, 54)
    taus: FloatArray

    def indices(self, split: Split) -> IntArray:
        return np.asarray([i for i, s in enumerate(self.ds.splits) if s == split], dtype=np.intp)


@dataclass(frozen=True, slots=True)
class Scalers:
    """Train-only scalers; frozen before val/test rows are transformed."""

    grid_mean: FloatArray
    grid_std: FloatArray
    q_mean: FloatArray
    q_std: FloatArray
    feat_keep: IntArray
    feat_median: FloatArray
    feat_iqr: FloatArray
    s_cell: FloatArray

    def to_npz(self, path: Path) -> None:
        np.savez(path, **{name: getattr(self, name) for name in self.__slots__})

    @classmethod
    def from_npz(cls, path: Path) -> Scalers:
        with np.load(path, allow_pickle=False) as arrays:
            return cls(**{name: arrays[name] for name in cls.__slots__})


@dataclass(frozen=True, slots=True)
class ModelTensors:
    """Float64 model inputs for a set of samples."""

    x: FloatArray  # (N, L, D)
    w_last: FloatArray  # (N, 54)
    y: FloatArray  # (N, 54)
    weight: FloatArray  # (N, 54) vega*reliability, mean 1 per sample
    vega: FloatArray  # (N, 54) pure vega (validation metric)
    anchor: FloatArray  # (N, 18) eSSVI anchors (Model B), else zeros

    def take(self, idx: IntArray) -> ModelTensors:
        return ModelTensors(*(getattr(self, f)[idx] for f in self.__slots__))


def black76_vega_cells(k: FloatArray, w: FloatArray, taus: FloatArray) -> FloatArray:
    """Vectorised normalised-forward Black-76 vega, ``k, w`` shaped (..., 6, 9)."""
    w_safe = np.maximum(w, _W_FLOOR)
    d1 = (-k + 0.5 * w_safe) / np.sqrt(w_safe)
    return np.asarray(norm.pdf(d1) * np.sqrt(taus)[:, None], dtype=np.float64)


def _daily_lookup(daily: pl.DataFrame) -> dict[date, tuple[FloatArray, object]]:
    return {
        row["snap_date"]: (np.asarray(row["grid_k"], dtype=np.float64), row["snap_ts"])
        for row in daily.select(["snap_date", "grid_k", "snap_ts"]).iter_rows(named=True)
    }


def assert_window_integrity(
    ds: WindowedDataset, lookup: dict[date, tuple[FloatArray, object]]
) -> None:
    """Hard per-sample leakage checks: window ends the day before the target."""
    for target, inputs, source_ts in zip(
        ds.target_dates, ds.input_dates, ds.max_source_ts, strict=True
    ):
        if inputs[-1] != target - timedelta(days=1):
            raise ValueError(f"window for {target} does not end on the previous day")
        if any(day >= target for day in inputs):
            raise ValueError(f"window for {target} contains rows at/after the target")
        issue_ts = lookup[inputs[-1]][1]
        if source_ts > issue_ts:  # type: ignore[operator]
            raise ValueError(f"window for {target} uses data newer than the issue snapshot")


def build_fold_data(
    daily: pl.DataFrame,
    fold: Fold,
    *,
    lookback_days: int,
    taus: FloatArray,
    n_pca: int = 3,
) -> FoldData:
    """Windows + PCA (fit on this fold's train target grids only) + loss weights."""
    train_rows = [
        (row["snap_date"], row["grid_w"])
        for row in daily.select(["snap_date", "grid_w"]).iter_rows(named=True)
        if fold.split_for(row["snap_date"]) == "train"
    ]
    if not train_rows:
        raise ValueError(f"fold {fold.fold_id} has no training rows")
    pca = fit_surface_pca(
        np.asarray([r[1] for r in train_rows], dtype=np.float64),
        n_components=n_pca,
        fit_dates=[r[0] for r in train_rows],
    )
    ds = make_supervised_windows(daily, fold, pca, lookback_days=lookback_days, horizon_days=1)
    if len(ds.target_dates) == 0:
        raise ValueError(f"fold {fold.fold_id} produced no supervised windows")
    lookup = _daily_lookup(daily)
    assert_window_integrity(ds, lookup)
    y_k = np.stack([lookup[d][0].reshape(6, 9) for d in ds.target_dates])
    vega = black76_vega_cells(y_k, ds.y_grid, taus).reshape(-1, N_CELLS)
    return FoldData(
        fold_id=fold.fold_id,
        ds=ds,
        y_k=y_k,
        vega=vega,
        reliability=np.asarray(ds.y_grid_weight, dtype=np.float64).reshape(-1, N_CELLS),
        taus=np.asarray(taus, dtype=np.float64),
    )


def _tau_cells(taus: FloatArray) -> FloatArray:
    return np.repeat(np.asarray(taus, dtype=np.float64), 9)


def grid_transform(w: FloatArray, taus: FloatArray) -> FloatArray:
    """Implied-variance transform ``z = log(w / tau)`` on flattened cells."""
    return np.log(np.maximum(w, _W_FLOOR) / _tau_cells(taus))


def fit_scalers(fd: FoldData, train_idx: IntArray) -> Scalers:
    """Fit every scaler on training samples only."""
    ds = fd.ds
    z = grid_transform(ds.x_grid[train_idx].reshape(-1, N_CELLS), fd.taus)
    quality = ds.x_grid_quality[train_idx].reshape(-1, N_QUALITY)
    feats = ds.x_features[train_idx].reshape(-1, ds.x_features.shape[2])
    finite = np.isfinite(feats)
    keep = np.flatnonzero(finite.any(axis=0)).astype(np.intp)
    kept = feats[:, keep]
    median = np.nanmedian(kept, axis=0) if keep.size else np.zeros(0)
    iqr = (
        np.nanpercentile(kept, 75, axis=0) - np.nanpercentile(kept, 25, axis=0)
        if keep.size
        else np.zeros(0)
    )
    iqr = np.where(iqr > 0.0, iqr, 1.0)
    delta = (ds.y_grid[train_idx] - ds.x_grid[train_idx, -1]).reshape(-1, N_CELLS)
    return Scalers(
        grid_mean=z.mean(axis=0),
        grid_std=np.maximum(z.std(axis=0), _STD_FLOOR),
        q_mean=quality.mean(axis=0),
        q_std=np.maximum(quality.std(axis=0), _STD_FLOOR),
        feat_keep=keep,
        feat_median=np.asarray(median, dtype=np.float64),
        feat_iqr=np.asarray(iqr, dtype=np.float64),
        s_cell=np.maximum(delta.std(axis=0), _STD_FLOOR),
    )


def _normalised_weights(vega: FloatArray, reliability: FloatArray) -> FloatArray:
    raw = vega * reliability
    mean = raw.mean(axis=1, keepdims=True)
    safe = np.where(mean > _MIN_VEGA_W, mean, 1.0)
    return np.where(mean > _MIN_VEGA_W, raw / safe, 1.0)


def make_tensors(
    fd: FoldData,
    scalers: Scalers,
    idx: IntArray,
    *,
    use_features: bool,
    use_quality: bool,
    anchors: FloatArray | None = None,
) -> ModelTensors:
    """Transform samples ``idx`` with the frozen train scalers."""
    ds = fd.ds
    n, length = len(idx), ds.x_grid.shape[1]
    z = grid_transform(ds.x_grid[idx].reshape(n, length, N_CELLS), fd.taus)
    parts = [(z - scalers.grid_mean) / scalers.grid_std]
    if use_quality:
        q = (ds.x_grid_quality[idx].reshape(n, length, N_CELLS, N_QUALITY) - scalers.q_mean) / (
            scalers.q_std
        )
        parts.append(q.reshape(n, length, N_CELLS * N_QUALITY))
    if use_features and scalers.feat_keep.size:
        raw = ds.x_features[idx][:, :, scalers.feat_keep]
        scaled = (raw - scalers.feat_median) / scalers.feat_iqr
        parts.append(np.where(np.isfinite(scaled), scaled, 0.0))
        parts.append(np.isfinite(raw).astype(np.float64))
    x = np.concatenate(parts, axis=2)
    return ModelTensors(
        x=np.ascontiguousarray(x, dtype=np.float64),
        w_last=ds.x_grid[idx, -1].reshape(n, N_CELLS).astype(np.float64),
        y=ds.y_grid[idx].reshape(n, N_CELLS).astype(np.float64),
        weight=_normalised_weights(fd.vega[idx], fd.reliability[idx]),
        vega=fd.vega[idx],
        anchor=np.zeros((n, 18)) if anchors is None else anchors[idx],
    )
