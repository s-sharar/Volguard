"""Turn stored M6/M7 forecast batches into repaired ``DayForecast`` rows and sequences."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from itertools import groupby

import numpy as np

from volguard.backtest.types import DayForecast, FoldStats
from volguard.config import EvalConfig
from volguard.models.fold_runner import FoldContext
from volguard.models.types import ForecastBatch
from volguard.surface.repair import (
    RepairConvergenceError,
    forecast_geometry_k,
    repair_surface_native,
)

logger = logging.getLogger(__name__)
_DVOL_HALVE_Q = 0.90
_DVOL_P95_Q = 0.95


def fold_stats(ctx: FoldContext) -> FoldStats:
    """Train-only DVOL thresholds (regime label / size halving / stress windows)."""
    train = np.asarray([ctx.dvol[i] for i in ctx.train_indices], dtype=np.float64)
    train = train[np.isfinite(train)]
    if train.size == 0:
        return FoldStats(ctx.fold.fold_id, ctx.dvol_stress_threshold, None, None)
    return FoldStats(
        ctx.fold.fold_id,
        ctx.dvol_stress_threshold,
        float(np.quantile(train, _DVOL_HALVE_Q)),
        float(np.quantile(train, _DVOL_P95_Q)),
    )


def _repair(
    ctx: FoldContext, raw_w: np.ndarray, cfg: EvalConfig
) -> tuple[np.ndarray | None, float | None]:
    try:
        k = forecast_geometry_k(np.asarray(ctx.grid_spec.moneyness, dtype=np.float64), raw_w)
        result = repair_surface_native(
            k,
            raw_w,
            ctx.taus,
            max_iter=cfg.repair.max_iter,
            move_tol=cfg.repair.move_tol,
            calendar_points=cfg.repair.calendar_points,
            eps=cfg.repair.eps,
        )
    except (RepairConvergenceError, ValueError):
        return None, None
    return result.repaired_w, result.repair_distance_l2


def day_forecasts(
    batch: ForecastBatch, ctx: FoldContext, cfg: EvalConfig, *, apply_repair: bool = True
) -> list[DayForecast]:
    """One ``DayForecast`` per stored record (validation and test), repaired when possible."""
    out: list[DayForecast] = []
    for rec in batch.records:
        repaired, dist = _repair(ctx, rec.raw_w, cfg) if apply_repair else (None, None)
        out.append(
            DayForecast(
                model_id=rec.model_id,
                fold_id=rec.fold_id,
                split=rec.split,
                issue_date=rec.issue_date,
                target_date=rec.target_date,
                issue_index=ctx.dates.index(rec.issue_date),
                target_index=ctx.dates.index(rec.target_date),
                raw_w=np.asarray(rec.raw_w, dtype=np.float64),
                repaired_w=repaired,
                repair_distance_l2=dist,
            )
        )
    return out


def contiguous_sequences(
    forecasts: Iterable[DayForecast], forwards: Mapping[date, float]
) -> list[list[DayForecast]]:
    """Split into runs of consecutive (issue == previous target) days with forwards available."""
    sequences: list[list[DayForecast]] = []
    ordered = sorted(forecasts, key=lambda f: (f.model_id, f.fold_id, f.split, f.issue_date))
    for _, group in groupby(ordered, key=lambda f: (f.model_id, f.fold_id, f.split)):
        current: list[DayForecast] = []
        for fc in group:
            usable = fc.issue_date in forwards and fc.target_date in forwards
            if current and (not usable or fc.issue_date != current[-1].target_date):
                sequences.append(current)
                current = []
            if usable:
                current.append(fc)
        if current:
            sequences.append(current)
    return sequences


def validation_distances(forecasts: Sequence[DayForecast]) -> list[float]:
    return [
        f.repair_distance_l2
        for f in forecasts
        if f.split == "validation" and f.repair_distance_l2 is not None
    ]


__all__ = [
    "FoldStats",
    "contiguous_sequences",
    "day_forecasts",
    "fold_stats",
    "validation_distances",
]
