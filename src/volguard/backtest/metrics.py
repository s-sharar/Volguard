"""T2 performance summaries: Sharpe, drawdown, turnover, regimes, structures, stress windows."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import polars as pl

ANNUALISATION_DAYS = 365
STRESS_WINDOWS: dict[str, tuple[date, date]] = {
    "ftx_2022_11": (date(2022, 11, 6), date(2022, 11, 30)),
    "etf_2024_01": (date(2024, 1, 5), date(2024, 1, 31)),
}
_MIN_SHARPE_N = 2


def sharpe(pnl: np.ndarray) -> float:
    """Annualised (sqrt 365) Sharpe of daily P&L; NaN when undefined."""
    if pnl.size < _MIN_SHARPE_N:
        return math.nan
    std = float(np.std(pnl, ddof=1))
    return math.nan if std <= 0.0 else float(np.mean(pnl)) / std * math.sqrt(ANNUALISATION_DAYS)


def max_drawdown(pnl: np.ndarray) -> float:
    """Largest peak-to-trough fall of cumulative P&L (USD, non-negative)."""
    if pnl.size == 0:
        return 0.0
    cumulative = np.concatenate([[0.0], np.cumsum(pnl)])
    return float(np.max(np.maximum.accumulate(cumulative) - cumulative))


def _window_pnl(frame: pl.DataFrame, start: date, end: date) -> float:
    inside = frame.filter(pl.col("date").is_between(start, end))
    return float(inside["pnl_net"].sum() or 0.0)


def summarise_group(frame: pl.DataFrame) -> dict[str, object]:
    """Headline metrics for one (model, variant, scenario, split) daily P&L series."""
    ordered = frame.sort("date")
    net = ordered["pnl_net"].to_numpy()
    out: dict[str, object] = {
        "n_days": int(net.size),
        "total_pnl": float(net.sum()),
        "total_pnl_gross": float(ordered["pnl_gross"].sum()),
        "total_cost": float(
            (ordered["exec_cost"] + ordered["fee_cost"] + ordered["hedge_cost"]).sum()
        ),
        "sharpe": sharpe(net),
        "max_drawdown": max_drawdown(net),
        "turnover_changes_per_day": float(np.mean(ordered["changes"].to_numpy()))
        if net.size
        else 0.0,
        "avg_abs_net_vega": float(np.mean(np.abs(ordered["net_vega"].to_numpy())))
        if net.size
        else 0.0,
        "pnl_by_regime": {
            str(row["regime"]): float(row["pnl_net"])
            for row in ordered.group_by("regime").agg(pl.col("pnl_net").sum()).iter_rows(named=True)
        },
        "stress_windows": {
            name: _window_pnl(ordered, lo, hi) for name, (lo, hi) in STRESS_WINDOWS.items()
        },
    }
    if "dvol_gt_p95" in ordered.columns:
        flagged = ordered.filter(pl.col("dvol_gt_p95"))
        out["stress_windows"]["dvol_gt_train_p95"] = float(flagged["pnl_net"].sum())  # type: ignore[index]
        out["n_dvol_gt_train_p95_days"] = flagged.height
    return out


def summarise_t2(daily: pl.DataFrame, by_structure: pl.DataFrame) -> list[dict[str, object]]:
    """One summary dict per (model, variant, scenario, split)."""
    keys = ("model_id", "variant", "scenario", "lag", "split")
    out: list[dict[str, object]] = []
    for key, group in daily.group_by(keys, maintain_order=True):
        base = dict(zip(keys, key, strict=True))
        summary = summarise_group(group)
        sub = (
            by_structure.filter(
                (pl.col("model_id") == base["model_id"])
                & (pl.col("variant") == base["variant"])
                & (pl.col("scenario") == base["scenario"])
                & (pl.col("lag") == base["lag"])
                & (pl.col("split") == base["split"])
            )
            if by_structure.height
            else by_structure
        )
        summary["pnl_by_structure"] = (
            {}
            if sub.is_empty()
            else {
                str(row["structure"]): float(row["pnl_gross"] - row["cost"])
                for row in sub.group_by("structure")
                .agg(pl.col("pnl_gross").sum(), pl.col("cost").sum())
                .iter_rows(named=True)
            }
        )
        out.append({**base, **summary})
    return out
