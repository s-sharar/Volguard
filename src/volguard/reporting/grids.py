"""Realized and forecast IV grids for the forecast-vs-realized and evolution figures."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from volguard.experiments.store import RunStore
from volguard.models.inputs import EvalPanel

logger = logging.getLogger(__name__)
GRID_SCHEMA = {
    "date": pl.Date,
    "model_id": pl.Utf8,
    "tenor_index": pl.Int64,
    "moneyness_index": pl.Int64,
    "iv": pl.Float64,
}
REALIZED = "realized"


def _long(day: date, model_id: str, iv: np.ndarray) -> pl.DataFrame:
    n_t, n_m = iv.shape
    return pl.DataFrame(
        {
            "date": [day] * (n_t * n_m),
            "model_id": [model_id] * (n_t * n_m),
            "tenor_index": np.repeat(np.arange(n_t), n_m).tolist(),
            "moneyness_index": np.tile(np.arange(n_m), n_t).tolist(),
            "iv": iv.reshape(-1).tolist(),
        },
        schema=GRID_SCHEMA,
    )


def _taus(panel: EvalPanel) -> np.ndarray:
    return np.asarray(panel.grid_spec.tenors_days, dtype=np.float64)[:, None] / 365.0


def realized_iv(panel: EvalPanel, dates: Sequence[date]) -> pl.DataFrame:
    """Realized IV (sqrt(w / tau)) of the target days, long format."""
    index = {d: i for i, d in enumerate(panel.dates)}
    taus = _taus(panel)
    parts = [
        _long(d, REALIZED, np.sqrt(np.maximum(panel.grid_w[index[d]], 0.0) / taus))
        for d in dates
        if d in index
    ]
    return pl.concat(parts) if parts else pl.DataFrame(schema=GRID_SCHEMA)


def forecast_iv(
    runs_dir: Path,
    owners: pl.DataFrame,
    models: Sequence[str],
    regimes: pl.DataFrame,
    panel: EvalPanel,
    dates: Sequence[date],
) -> pl.DataFrame:
    """Raw forecast IV for ``dates`` from stored batches; ``owners`` maps (model, fold) to a run."""
    store = RunStore(runs_dir)
    taus = _taus(panel)
    test = regimes.filter(pl.col("split") == "test")
    parts: list[pl.DataFrame] = []
    for day in dates:
        fold_ids = test.filter(pl.col("target_date") == day)["fold_id"].to_list()
        if not fold_ids:
            continue
        for model_id in models:
            run_ids = owners.filter(
                (pl.col("model_id") == model_id) & (pl.col("fold_id") == int(fold_ids[0]))
            )["run_id"]
            if run_ids.is_empty():
                continue
            run_id = run_ids[0]
            try:
                batch = store.load_forecast_batch(run_id, model_id, int(fold_ids[0]))
            except (FileNotFoundError, KeyError, ValueError) as exc:
                logger.warning("no forecast for %s/%s on %s: %s", run_id, model_id, day, exc)
                continue
            for rec in batch.records:
                if rec.target_date == day and rec.split == "test":
                    iv = np.sqrt(np.maximum(rec.raw_w, 0.0) / taus)
                    parts.append(_long(day, model_id, iv))
    return pl.concat(parts) if parts else pl.DataFrame(schema=GRID_SCHEMA)


def pick_showcase_dates(regimes: pl.DataFrame) -> dict[str, date]:
    """Deterministic calm (median-DVOL calm day) and stress (max-DVOL) test dates."""
    test = regimes.filter((pl.col("split") == "test") & pl.col("dvol").is_finite())
    out: dict[str, date] = {}
    calm = test.filter(pl.col("regime") == "calm").sort(["dvol", "target_date"])
    if calm.height:
        out["calm"] = calm["target_date"][(calm.height - 1) // 2]
    if test.height:
        out["stress"] = test.sort(["dvol", "target_date"], descending=[True, False])["target_date"][
            0
        ]
    return out
