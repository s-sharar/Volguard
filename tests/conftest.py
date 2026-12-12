"""Shared synthetic-panel fixtures for the M7 tests (no real data)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from volguard.datasets.splits import build_split_manifest
from volguard.datasets.types import Fold

_SIGNATURE = "tenors=7,14,30,60,90,180|moneyness=-2,-1.5,-1,-0.5,0,0.5,1,1.5,2"
_D_GRID = np.linspace(-2.0, 2.0, 9)
_TAUS = np.asarray([7, 14, 30, 60, 90, 180], dtype=float) / 365.0
_START = date(2024, 1, 1)
N_SYNTH_DAYS = 70


def synthetic_folds() -> tuple[Fold, ...]:
    def fold(fold_id: int, train_end: date, val_days: int, test_days: int, tune: bool) -> Fold:
        val_end = train_end + timedelta(days=val_days)
        return Fold(
            fold_id=fold_id,
            train_start=_START,
            train_end=train_end,
            validation_start=train_end,
            validation_end=val_end,
            test_start=val_end,
            test_end=val_end + timedelta(days=test_days),
            tune_hyperparameters=tune,
        )

    return (
        fold(0, date(2024, 2, 5), 7, 7, True),
        fold(1, date(2024, 2, 12), 7, 7, True),
    )


def synthetic_row(index: int, rng: np.random.Generator) -> dict[str, object]:
    day = _START + timedelta(days=index)
    ts = datetime(day.year, day.month, day.day, 8, 5, tzinfo=UTC)
    level = 0.045 + 0.004 * np.sin(index / 6.0) + 0.0005 * rng.standard_normal()
    atm = level * (_TAUS / _TAUS[0]) ** 0.85
    w = atm[:, None] * (1.0 + 0.04 * _D_GRID**2 - 0.01 * _D_GRID)
    k = np.sqrt(atm)[:, None] * _D_GRID
    return {
        "snap_date": day,
        "snap_ts": ts,
        "max_source_ts": ts - timedelta(minutes=5),
        "grid_signature": _SIGNATURE,
        "grid_w": w.reshape(-1).tolist(),
        "grid_k": k.reshape(-1).tolist(),
        "grid_cell_n_obs": [5 + (c % 3) for c in range(54)],
        "grid_interp_flag": [c % 7 == 0 for c in range(54)],
        "grid_extrap_flag": [c % 11 == 0 for c in range(54)],
        "grid_fit_rmse": [0.001] * 54,
        "grid_quality_weight": [0.8 + 0.1 * ((c + index) % 2) for c in range(54)],
        "surface_quality_flags": [],
        "dvol": 0.45 + 0.01 * (index % 5),
        "dvol_change_5d": None if index < 5 else 0.01,
        "rv_parkinson_1d": 0.2,
        "rv_parkinson_5d": 0.21,
        "rv_parkinson_22d": 0.22,
        "all_nan_feature": None,
    }


def write_synthetic_features(root: Path) -> Path:
    rng = np.random.default_rng(3)
    features = root / "features"
    days = []
    for i in range(N_SYNTH_DAYS):
        row = synthetic_row(i, rng)
        days.append(row["snap_date"])
        part = features / "daily" / f"date={row['snap_date']}" / "part.parquet"
        part.parent.mkdir(parents=True, exist_ok=True)
        schema = {"all_nan_feature": pl.Float64}
        pl.DataFrame([row], schema_overrides=schema).write_parquet(part)
    splits = features / "splits" / "part.parquet"
    splits.parent.mkdir(parents=True, exist_ok=True)
    build_split_manifest(days, synthetic_folds()).write_parquet(splits)  # type: ignore[arg-type]
    return features


@pytest.fixture(scope="session")
def synthetic_features(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_synthetic_features(tmp_path_factory.mktemp("m7_synth"))
