"""Static-arbitrage violation rates, raw vs repaired."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl

from volguard.viz.style import model_color, new_figure, save_figure

KINDS = ("butterfly", "calendar", "vertical")
SCOPES = (
    ("violation_rate", "share of checked grid points violating"),
    ("surface_incidence", "share of surfaces with >= 1 violation"),
)
_WIDTH = 0.38


def plot_arb_violations(
    agg: pl.DataFrame, path: Path, *, models: Sequence[str], split: str = "test"
) -> Path:
    """Violation rate / surface incidence per model: solid = raw, hatched = repaired."""
    fig, axes = new_figure(2, 3, size=(13, 7), sharex=True)
    sel = agg.filter(pl.col("split") == split)
    coverage = {
        r["model_id"]: r["n_folds"]
        for r in sel.group_by("model_id").agg(pl.col("n_folds").max()).iter_rows(named=True)
    }
    present = [m for m in models if m in coverage]
    for i, (scope, label) in enumerate(SCOPES):
        for j, kind in enumerate(KINDS):
            ax = axes[i][j]
            part = sel.filter((pl.col("kind") == kind) & (pl.col("scope_key") == scope))
            for k, variant in enumerate(("raw", "repaired")):
                for x, m in enumerate(present):
                    row = part.filter((pl.col("model_id") == m) & (pl.col("variant") == variant))
                    if row.is_empty() or row["value"][0] is None:
                        continue
                    ax.bar(
                        x + (k - 0.5) * _WIDTH,
                        row["value"][0],
                        _WIDTH,
                        color=model_color(m),
                        hatch="//" if variant == "repaired" else None,
                        edgecolor="white" if variant == "raw" else "black",
                    )
            ax.set_title(kind, fontsize=10)
            if j == 0:
                ax.set_ylabel(label, fontsize=8)
            ax.set_xticks(
                range(len(present)),
                labels=[f"{m} ({coverage[m]}f)" for m in present],
                rotation=25,
                ha="right",
                fontsize=8,
            )
    fig.suptitle(
        f"Static-arbitrage violations | split={split}; solid = raw forecast, hatched = repaired; "
        "label: model / number of folds",
        fontsize=11,
    )
    return save_figure(fig, path)
