"""Synthetic fixtures shared by the M8 backtest tests (no real data)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from volguard.config import ArtifactPathsConfig, DataConfig, EvalConfig
from volguard.datasets.splits import build_split_manifest
from volguard.datasets.types import Fold

SIGNATURE = "tenors=7,14,30,60,90,180|moneyness=-2,-1.5,-1,-0.5,0,0.5,1,1.5,2"
TENORS = (7, 14, 30, 60, 90, 180)
MONEYNESS = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
START = date(2024, 1, 1)


def synthetic_surface(level: float, tilt: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Calendar/butterfly-clean ``(grid_w, grid_k)`` with ``k = d * sqrt(w_atm)``."""
    taus = np.asarray(TENORS, dtype=float) / 365.0
    d = np.asarray(MONEYNESS)
    atm = level + tilt * np.log(np.asarray(TENORS) / 30.0)
    iv = atm[:, None] * (1.0 - 0.04 * d[None, :] + 0.02 * d[None, :] ** 2)
    w = iv**2 * taus[:, None]
    k = d[None, :] * np.sqrt(w[:, 4])[:, None]
    return w, k


def write_panel(tmp_path: Path, n: int = 24) -> Path:
    features = tmp_path / "features"
    rng = np.random.default_rng(7)
    for i in range(n):
        snap = START + timedelta(days=i)
        ts = datetime(snap.year, snap.month, snap.day, 8, 5, tzinfo=UTC)
        w, k = synthetic_surface(0.55 + 0.03 * np.sin(i / 2.0) + 0.005 * rng.normal(), 0.02)
        row = {
            "snap_date": snap,
            "snap_ts": ts,
            "grid_signature": SIGNATURE,
            "grid_w": w.ravel().tolist(),
            "grid_k": k.ravel().tolist(),
            "grid_quality_weight": [0.85] * 54,
            "dvol": 0.45 + 0.01 * (i % 5),
            "dvol_change_5d": 0.0 if i < 5 else 0.01,
            "rv_parkinson_1d": 0.2,
            "rv_parkinson_5d": 0.21,
            "rv_parkinson_22d": 0.22,
            "surface_mean_fit_rmse": 0.01 + 0.0005 * (i % 4),
            "surface_min_slice_n_obs": 20 + (i % 3),
            "surface_age_s": 300.0,
            "surface_available": True,
            "max_source_ts": ts,
        }
        part = features / "daily" / f"date={snap.isoformat()}" / "part.parquet"
        part.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame([row]).write_parquet(part)
    folds = (
        Fold(0, START, date(2024, 1, 10), date(2024, 1, 10), date(2024, 1, 14),
             date(2024, 1, 14), date(2024, 1, 18), True),
        Fold(1, START, date(2024, 1, 14), date(2024, 1, 14), date(2024, 1, 18),
             date(2024, 1, 18), date(2024, 1, 22), True),
        Fold(2, START, date(2024, 1, 18), date(2024, 1, 18), date(2024, 1, 21),
             date(2024, 1, 21), date(2024, 1, 25), False),
    )  # fmt: skip
    dates = [START + timedelta(days=i) for i in range(n)]
    splits = features / "splits" / "part.parquet"
    splits.parent.mkdir(parents=True, exist_ok=True)
    build_split_manifest(dates, folds).write_parquet(splits)
    return features


def synthetic_forwards(n: int = 24) -> dict[date, float]:
    rng = np.random.default_rng(11)
    path = 40_000.0 * np.exp(np.cumsum(0.01 * rng.normal(size=n)))
    return {START + timedelta(days=i): float(path[i]) for i in range(n)}


def write_index_ohlc(raw_dir: Path, forwards: dict[date, float]) -> None:
    """Hourly perpetual bars so the as-of join finds the 07:00 bar for every snap."""
    rows = []
    for day, price in forwards.items():
        for hour in range(24):
            ts = datetime(day.year, day.month, day.day, hour, tzinfo=UTC)
            rows.append({"ts": ts, "instrument": "BTC-PERPETUAL", "close": price})
    frame = pl.DataFrame(rows).with_columns(pl.col("ts").dt.cast_time_unit("ms"))
    path = raw_dir / "index_ohlc" / "instrument=BTC-PERPETUAL" / "part.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)


def spread_frame(days: tuple[date, ...], spread: float = 0.02) -> pl.DataFrame:
    rows = [
        {
            "date": day,
            "tenor_days": float(tenor),
            "d_bucket": bucket,
            "spread_iv_median": spread,
            "spread_iv_p75": spread * 1.2,
            "spread_btc_median": 0.001,
            "n": 20,
        }
        for day in days
        for tenor in TENORS
        for bucket in range(4)
    ]
    return pl.DataFrame(rows)


def make_cfgs(tmp_path: Path) -> tuple[EvalConfig, DataConfig]:
    log_path = tmp_path / "experiment-log.md"
    log_path.write_text("# Experiment Log\n", encoding="utf-8")
    eval_cfg = EvalConfig(
        artifacts=ArtifactPathsConfig(
            experiments_dir=tmp_path / "experiments", experiment_log_path=log_path
        )
    )
    data_cfg = DataConfig(
        features_dir=tmp_path / "features",
        raw_dir=tmp_path / "raw",
        curated_dir=tmp_path / "curated",
    )
    return eval_cfg, data_cfg
