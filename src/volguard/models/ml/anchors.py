"""Per-date eSSVI anchor calibration cache (Model B "persistence in parameter space")."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from volguard.models.ml.data import black76_vega_cells
from volguard.models.ml.model_b import N_RAW, calibrate_essvi

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
_MIN_REL = 1e-3


@dataclass(frozen=True, slots=True)
class AnchorTable:
    """Calibrated unconstrained eSSVI numbers and fit RMSE, indexed by snap date."""

    dates: tuple[date, ...]
    raw: FloatArray
    rmse: FloatArray

    def lookup(self, days: list[date]) -> FloatArray:
        index = {d: i for i, d in enumerate(self.dates)}
        try:
            return self.raw[[index[d] for d in days]]
        except KeyError as exc:
            raise KeyError(f"no eSSVI anchor for {exc.args[0]}") from exc


def _read_cache(path: Path) -> dict[date, tuple[FloatArray, float]]:
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as arrays:
        days = [date.fromisoformat(str(s)) for s in arrays["dates"]]
        return {d: (arrays["raw"][i], float(arrays["rmse"][i])) for i, d in enumerate(days)}


def _write_cache(path: Path, cache: dict[date, tuple[FloatArray, float]]) -> None:
    ordered = sorted(cache)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez(
        temporary,
        dates=np.asarray([d.isoformat() for d in ordered]),
        raw=np.stack([cache[d][0] for d in ordered]),
        rmse=np.asarray([cache[d][1] for d in ordered]),
    )
    temporary.replace(path)


def load_or_calibrate_anchors(
    daily: pl.DataFrame, cache_dir: Path, taus: FloatArray
) -> AnchorTable:
    """Calibrate eSSVI to every date's observed grid once; resume from the cache."""
    path = cache_dir / "anchors.npz"
    cache = _read_cache(path)
    todo = [row for row in daily.iter_rows(named=True) if row["snap_date"] not in cache]
    for count, row in enumerate(todo, start=1):
        w = np.asarray(row["grid_w"], dtype=np.float64).reshape(6, 9)
        k = np.asarray(row["grid_k"], dtype=np.float64).reshape(6, 9)
        rel = np.asarray(row["grid_quality_weight"], dtype=np.float64).reshape(6, 9)
        vega = black76_vega_cells(k, w, taus)
        # Fit with vega x reliability; report the pure-vega RMSE (the harness metric).
        raw, rmse = calibrate_essvi(w, k, vega * np.maximum(rel, _MIN_REL), rmse_weight=vega)
        cache[row["snap_date"]] = (raw, rmse)
        if count % 200 == 0:
            _write_cache(path, cache)
            logger.info("calibrated %d/%d anchors", count, len(todo))
    if todo:
        _write_cache(path, cache)
    ordered = sorted(cache)
    table = AnchorTable(
        dates=tuple(ordered),
        raw=np.stack([cache[d][0] for d in ordered]).reshape(-1, N_RAW),
        rmse=np.asarray([cache[d][1] for d in ordered]),
    )
    summary = {
        "n_dates": len(ordered),
        "rmse_mean": float(table.rmse.mean()),
        "rmse_median": float(np.median(table.rmse)),
        "rmse_p95": float(np.quantile(table.rmse, 0.95)),
        "rmse_max": float(table.rmse.max()),
    }
    (cache_dir / "calibration.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return table
