"""Forecast vs realized: 30d smile and ATM term structure on a calm and a stress day."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from volguard.viz.style import model_color, new_figure, save_figure

VOL_PTS = 100.0
SMILE_TENOR_DAYS = 30.0


def _curve(frame: pl.DataFrame, day: date, model: str, *, fix: str, idx: int) -> pl.DataFrame:
    other = "moneyness_index" if fix == "tenor_index" else "tenor_index"
    return frame.filter(
        (pl.col("date") == day) & (pl.col("model_id") == model) & (pl.col(fix) == idx)
    ).sort(other)


def plot_forecast_vs_realized(
    grids: pl.DataFrame,
    path: Path,
    *,
    days: Mapping[str, date],
    tenors_days: Sequence[float],
    moneyness: Sequence[float],
    models: Sequence[str],
) -> Path:
    """Rows: showcase days (calm/stress). Cols: 30d smile, ATM term structure."""
    labels = list(days)
    fig, axes = new_figure(max(1, len(labels)), 2, size=(11, 4.2 * max(1, len(labels))))
    t30 = int(np.argmin(np.abs(np.asarray(tenors_days) - SMILE_TENOR_DAYS)))
    atm = int(np.argmin(np.abs(np.asarray(moneyness))))
    for i, label in enumerate(labels):
        day = days[label]
        for model in ("realized", *models):
            style = {"color": model_color(model), "lw": 2.4 if model == "realized" else 1.4}
            if model != "realized":
                style["ls"] = "--"
            smile = _curve(grids, day, model, fix="tenor_index", idx=t30)
            term = _curve(grids, day, model, fix="moneyness_index", idx=atm)
            if smile.is_empty():
                continue
            kw = {**style, "label": model, "marker": "o", "ms": 3}
            axes[i][0].plot(np.asarray(moneyness), smile["iv"].to_numpy() * VOL_PTS, **kw)
            axes[i][1].plot(np.asarray(tenors_days), term["iv"].to_numpy() * VOL_PTS, **kw)
        axes[i][0].set_title(f"{label} day {day}: {tenors_days[t30]:g}d smile", fontsize=10)
        axes[i][1].set_title(
            f"{label} day {day}: ATM (d={moneyness[atm]:g}) term structure", fontsize=10
        )
        axes[i][0].set_xlabel("d (standardized log-moneyness)")
        axes[i][1].set_xlabel("tenor (days)")
        axes[i][1].set_xscale("log")
        for ax in axes[i]:
            ax.set_ylabel("IV (vol points)")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Realized vs 1-day-ahead raw forecasts | split=test", fontsize=11)
    return save_figure(fig, path)
