"""Market-state loaders for the backtest: forward proxy, surface quality, surface views."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from volguard.backtest.pricing import SurfaceView
from volguard.models.inputs import EvalPanel
from volguard.surface.repair import forecast_geometry_k

FloatArray = NDArray[np.float64]
logger = logging.getLogger(__name__)

QUALITY_COLUMNS = (
    "snap_date",
    "snap_ts",
    "surface_mean_fit_rmse",
    "surface_min_slice_n_obs",
    "surface_age_s",
    "surface_available",
)


def load_forward_proxy(
    raw_dir: Path, snap_ts: dict[date, object], *, bar_minutes: int = 60
) -> dict[date, float]:
    """Forward proxy F_t: last perpetual close with ``bar_ts + resolution <= snap_ts``.

    Reads ``data/raw/index_ohlc`` (the underlying index/perp series used by the
    features; the feature table itself carries no price level).
    """
    path = raw_dir / "index_ohlc"
    bars = (
        pl.scan_parquet(str(path / "**" / "*.parquet"))
        .select("ts", "close")
        .drop_nulls()
        .with_columns(
            (pl.col("ts") + pl.duration(minutes=bar_minutes))
            .dt.cast_time_unit("ms")
            .alias("available_ts")
        )
        .sort("available_ts")
        .collect()
    )
    queries = (
        pl.DataFrame({"snap_date": list(snap_ts), "snap_ts": list(snap_ts.values())})
        .with_columns(pl.col("snap_ts").dt.cast_time_unit("ms"))
        .sort("snap_ts")
    )
    joined = queries.join_asof(
        bars.select("available_ts", "close"),
        left_on="snap_ts",
        right_on="available_ts",
        strategy="backward",
        tolerance=timedelta(hours=6),
    )
    out = {
        row["snap_date"]: float(row["close"])
        for row in joined.iter_rows(named=True)
        if row["close"] is not None and row["close"] > 0.0
    }
    missing = len(snap_ts) - len(out)
    if missing:
        logger.warning("forward proxy missing for %d snap dates", missing)
    return out


def load_quality_table(features_dir: Path) -> pl.DataFrame:
    """Per-date surface-quality columns from ``data/features/daily`` (projection only)."""
    parts = sorted((features_dir / "daily").glob("date=*/part.parquet"))
    if not parts:
        raise FileNotFoundError(f"no daily feature partitions under {features_dir / 'daily'}")
    frames = []
    for part in parts:
        available = pl.read_parquet_schema(part)
        columns = [c for c in QUALITY_COLUMNS if c in available]
        frames.append(pl.read_parquet(part, columns=columns))
    return pl.concat(frames, how="diagonal_relaxed").sort("snap_date")


def market_surface(panel: EvalPanel, index: int) -> SurfaceView:
    """Realised (M5 grid) surface for panel row ``index``."""
    taus = np.asarray(panel.grid_spec.tenors_days, dtype=np.float64) / 365.0
    return SurfaceView(taus=taus, k=panel.grid_k[index], w=panel.grid_w[index])


def forecast_surface(panel: EvalPanel, w: FloatArray) -> SurfaceView:
    """Forecast surface with native ``k = d * sqrt(w_atm)`` (no target-day leakage)."""
    taus = np.asarray(panel.grid_spec.tenors_days, dtype=np.float64) / 365.0
    k = forecast_geometry_k(np.asarray(panel.grid_spec.moneyness, dtype=np.float64), w)
    return SurfaceView(taus=taus, k=k, w=w)
