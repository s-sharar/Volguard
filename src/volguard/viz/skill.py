"""Skill-vs-reference bars, regime split and per-fold skill lines."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl
from matplotlib.axes import Axes
from matplotlib.patches import Patch

from volguard.viz.style import SIGNIFICANCE, model_color, new_figure, save_figure

_SUBSETS = ("full", "core")
_VARIANTS = ("raw", "repaired")


def _select(
    frame: pl.DataFrame, *, domain: str, weight_scheme: str, split: str, models: Sequence[str]
) -> pl.DataFrame:
    return frame.filter(
        (pl.col("domain") == domain)
        & (pl.col("weight_scheme") == weight_scheme)
        & (pl.col("split") == split)
        & pl.col("model_id").is_in(list(models))
        & pl.col("skill").is_not_null()
    )


def _skill_bars(ax: Axes, sel: pl.DataFrame, models: Sequence[str]) -> None:
    rows = {r["model_id"]: r for r in sel.iter_rows(named=True)}
    present = [m for m in models if m in rows]
    if not present:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        return
    ypos = list(range(len(present)))[::-1]
    values = [rows[m]["skill"] for m in present]
    ax.barh(ypos, values, color=[model_color(m) for m in present])
    ax.set_yticks(ypos, labels=present)
    ax.axvline(0.0, color="black", linewidth=0.8)
    for y, m, v in zip(ypos, present, values, strict=True):
        p = rows[m].get("dm_p")
        star = "*" if p is not None and p < SIGNIFICANCE else ""
        ax.annotate(
            f"{v:+.3f}{star}",
            (v, y),
            xytext=(4 if v >= 0 else -4, 0),
            textcoords="offset points",
            ha="left" if v >= 0 else "right",
            va="center",
            fontsize=8,
        )
    ax.margins(x=0.25)


def plot_skill_vs_reference(
    skill: pl.DataFrame,
    path: Path,
    *,
    reference: str,
    models: Sequence[str],
    domain: str = "w",
    weight_scheme: str = "vega",
    split: str = "test",
) -> Path:
    """2x2 horizontal skill bars (full/core x raw/repaired); * marks DM p < 0.05."""
    fig, axes = new_figure(2, 2, size=(11, 2.0 + 0.45 * len(models) * 2), sharex=True)
    sel = _select(skill, domain=domain, weight_scheme=weight_scheme, split=split, models=models)
    for i, subset in enumerate(_SUBSETS):
        for j, variant in enumerate(_VARIANTS):
            part = sel.filter((pl.col("subset") == subset) & (pl.col("variant") == variant))
            ax = axes[i][j]
            _skill_bars(ax, part, models)
            ax.set_title(f"{subset} grid, {variant}", fontsize=10)
            if i == 1:
                ax.set_xlabel(f"skill = 1 - MSE / MSE({reference}), matched atoms")
    fig.suptitle(
        f"Skill vs {reference} | split={split}, domain={domain} (total variance), "
        f"weights={weight_scheme}; * = DM p<0.05 (HLN, HAC)",
        fontsize=11,
    )
    return save_figure(fig, path)


def plot_skill_by_regime(
    by_regime: pl.DataFrame,
    path: Path,
    *,
    reference: str,
    models: Sequence[str],
    domain: str = "w",
    weight_scheme: str = "vega",
    split: str = "test",
    variant: str = "raw",
) -> Path:
    """Calm vs stress skill (grouped bars); one panel per subset."""
    fig, axes = new_figure(1, 2, size=(11, 4.2), sharey=True)
    sel = _select(by_regime, domain=domain, weight_scheme=weight_scheme, split=split, models=models)
    sel = sel.filter(pl.col("variant") == variant)
    width = 0.38
    for j, subset in enumerate(_SUBSETS):
        ax = axes[0][j]
        part = sel.filter(pl.col("subset") == subset)
        present = [m for m in models if m in set(part["model_id"].to_list())]
        for k, regime in enumerate(("calm", "stress")):
            for i, m in enumerate(present):
                row = part.filter((pl.col("model_id") == m) & (pl.col("regime") == regime))
                if row.is_empty():
                    continue
                ax.bar(
                    i + (k - 0.5) * width,
                    row["skill"][0],
                    width,
                    color=model_color(m),
                    alpha=0.45 if regime == "calm" else 1.0,
                )
        ax.set_xticks(range(len(present)), labels=present)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(f"{subset} grid", fontsize=10)
        ax.set_ylabel(f"skill vs {reference}")
    handles = [
        Patch(facecolor="#555555", alpha=0.45, label="calm"),
        Patch(facecolor="#555555", label="stress"),
    ]
    axes[0][1].legend(handles=handles, loc="best")
    fig.suptitle(
        f"Skill by DVOL regime | split={split}, {variant}, domain={domain}, "
        f"weights={weight_scheme}",
        fontsize=11,
    )
    return save_figure(fig, path)


def plot_skill_by_fold(
    by_fold: pl.DataFrame,
    fold_starts: pl.DataFrame,
    path: Path,
    *,
    reference: str,
    models: Sequence[str],
    domain: str = "w",
    weight_scheme: str = "vega",
    split: str = "test",
    variant: str = "raw",
    subset: str = "full",
) -> Path:
    """Skill vs fold test-window start date, one line per model."""
    fig, axes = new_figure(1, 1, size=(10, 4.5))
    ax = axes[0][0]
    sel = _select(by_fold, domain=domain, weight_scheme=weight_scheme, split=split, models=models)
    sel = sel.filter((pl.col("variant") == variant) & (pl.col("subset") == subset))
    sel = sel.join(fold_starts, on="fold_id").sort("test_start")
    for m in models:
        part = sel.filter(pl.col("model_id") == m)
        if part.height:
            ax.plot(
                part["test_start"], part["skill"], marker="o", ms=3, color=model_color(m), label=m
            )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("fold test-window start")
    ax.set_ylabel(f"skill vs {reference}")
    ax.legend(ncols=3, fontsize=8)
    fig.autofmt_xdate()
    ax.set_title(
        f"Per-fold skill | split={split}, {variant}, {subset} grid, domain={domain}, "
        f"weights={weight_scheme}",
        fontsize=10,
    )
    return save_figure(fig, path)
