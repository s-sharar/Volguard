"""Economic evaluation figures: T2 cumulative P&L and T1 hedging variance reduction."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl

from volguard.viz.style import SIGNIFICANCE, model_color, new_figure, save_figure

USD_PER_MILLION = 1e6
SCENARIOS = ("optimistic", "base", "stressed")


LAG_LABELS = {
    0: "lag 0 (upper bound: trades the fitted surface the signal is measured on)",
    1: "lag 1 (conservative headline: signal from previous-day forecast)",
}


def lag_label(lag: int | None) -> str:
    """Human label of an execution lag (``None`` when the frame has no lag column)."""
    return "" if lag is None else LAG_LABELS.get(lag, f"lag {lag}")


def _lags(frame: pl.DataFrame) -> list[int | None]:
    if "lag" not in frame.columns:
        return [None]
    return sorted((int(x) for x in frame["lag"].unique().to_list()), reverse=True)  # type: ignore[return-value]


def plot_pnl_t2(
    t2_daily: pl.DataFrame,
    path: Path,
    *,
    models: Sequence[str],
    variant: str = "raw",
    split: str = "test",
) -> Path:
    """Cumulative net P&L (USD million): rows = execution lag, columns = cost scenario."""
    sel = t2_daily.filter((pl.col("split") == split) & (pl.col("variant") == variant))
    lags = _lags(sel)
    fig, axes = new_figure(len(lags), len(SCENARIOS), size=(15, 4.4 * len(lags)), sharey="row")
    for r, lag in enumerate(lags):
        rows = sel if lag is None else sel.filter(pl.col("lag") == lag)
        for ax, scenario in zip(axes[r], SCENARIOS, strict=True):
            for m in models:
                part = rows.filter((pl.col("scenario") == scenario) & (pl.col("model_id") == m))
                if part.is_empty():
                    continue
                part = part.sort("date").with_columns(
                    (pl.col("pnl_net").cum_sum() / USD_PER_MILLION).alias("cum")
                )
                ax.plot(part["date"], part["cum"], color=model_color(m), label=m, lw=1.3)
            ax.axhline(0.0, color="black", linewidth=0.7)
            ax.set_title(f"{scenario} costs\n{lag_label(lag)}", fontsize=9)
            ax.tick_params(axis="x", rotation=30)
        axes[r][0].set_ylabel("cumulative net P&L (USD million)")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"T2 relative-value strategy | split={split}, forecasts: {variant}", fontsize=11)
    return save_figure(fig, path)


def plot_t1_hedging(
    t1: pl.DataFrame, path: Path, *, models: Sequence[str], split: str = "test"
) -> Path:
    """Variance reduction of the unexplained P&L vs the persistence forecast (pooled)."""
    fig, axes = new_figure(1, 2, size=(11, 4.2), sharey=True)
    sel = t1.filter(
        (pl.col("scope") == "pooled")
        & (pl.col("split") == split)
        & pl.col("skill_var").is_not_null()
    )
    for ax, variant in zip(axes[0], ("raw", "repaired"), strict=True):
        part = sel.filter(pl.col("variant") == variant)
        present = [m for m in models if m in set(part["model_id"].to_list())]
        for x, m in enumerate(present):
            row = part.filter(pl.col("model_id") == m)
            ax.bar(x, row["skill_var"][0], color=model_color(m))
            p = row["dm_p_value"][0] if "dm_p_value" in row.columns else None
            if p is not None and p < SIGNIFICANCE:
                ax.annotate("*", (x, row["skill_var"][0]), ha="center", fontsize=12)
        ax.set_xticks(range(len(present)), labels=present)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(f"{variant} forecasts", fontsize=10)
    axes[0][0].set_ylabel("variance reduction vs persistence (1 - Var/Var_b0)")
    fig.suptitle(f"T1 hedging: unexplained P&L | split={split}; * = DM p<0.05", fontsize=11)
    return save_figure(fig, path)
