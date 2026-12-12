"""6x9 grid heatmaps: per-cell skill, b0 error map, and the realized-surface animation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.artist import Artist
from matplotlib.axes import Axes

from volguard.viz.style import D_LABELS, TENOR_LABELS, new_figure, save_figure

N_T, N_M = 6, 9
SKILL_CLIP = 0.5
MAX_GIF_BYTES = 5_000_000
MAX_GIF_FRAMES = 120
VOL_PTS = 100.0
LUMINANCE_SPLIT = 0.5


def to_matrix(frame: pl.DataFrame, value: str) -> np.ndarray:
    """Pivot a (tenor_index, moneyness_index, value) frame to a 6x9 array (NaN if missing)."""
    out = np.full((N_T, N_M), np.nan)
    for t, m, v in frame.select("tenor_index", "moneyness_index", value).iter_rows():
        out[int(t), int(m)] = np.nan if v is None else float(v)
    return out


def _draw_grid(ax: Axes, mat: np.ndarray, *, cmap: str, vmin: float, vmax: float, fmt: str):  # type: ignore[no-untyped-def]
    im = ax.imshow(mat, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(N_M), labels=D_LABELS, fontsize=7)
    ax.set_yticks(range(N_T), labels=TENOR_LABELS, fontsize=7)
    for t in range(N_T):
        for m in range(N_M):
            if np.isfinite(mat[t, m]):
                r, g, b, _ = im.cmap(im.norm(mat[t, m]))
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                ax.text(
                    m, t, format(mat[t, m], fmt), ha="center", va="center", fontsize=5.5,
                    color="black" if lum > LUMINANCE_SPLIT else "white",
                )  # fmt: skip
    return im


def plot_skill_heatmaps(
    by_cell: pl.DataFrame,
    path: Path,
    *,
    reference: str,
    models: Sequence[str],
    domain: str = "w",
    weight_scheme: str = "vega",
    split: str = "test",
    variant: str = "raw",
) -> Path:
    """Small multiples of per-cell skill vs the reference (diverging, clipped to +-0.5)."""
    sel = by_cell.filter(
        (pl.col("domain") == domain)
        & (pl.col("weight_scheme") == weight_scheme)
        & (pl.col("split") == split)
        & (pl.col("variant") == variant)
    )
    present = [m for m in models if m in set(sel["model_id"].to_list())]
    ncols = min(3, max(1, len(present)))
    nrows = max(1, math.ceil(len(present) / ncols))
    fig, axes = new_figure(nrows, ncols, size=(4.2 * ncols, 3.3 * nrows))
    im = None
    for ax in axes.ravel():
        ax.set_visible(False)
    for ax, m in zip(axes.ravel(), present, strict=False):
        ax.set_visible(True)
        mat = to_matrix(sel.filter(pl.col("model_id") == m), "skill")
        im = _draw_grid(ax, mat, cmap="RdBu", vmin=-SKILL_CLIP, vmax=SKILL_CLIP, fmt="+.2f")
        ax.set_title(m, fontsize=10)
        ax.set_xlabel("d (standardized log-moneyness)", fontsize=8)
        ax.set_ylabel("tenor", fontsize=8)
    if im is not None:
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label=f"skill vs {reference}")
    fig.suptitle(
        f"Per-cell skill vs {reference} | split={split}, {variant}, domain={domain}, "
        f"weights={weight_scheme}; blue = better, colors clipped to +-{SKILL_CLIP}",
        fontsize=10,
    )
    return save_figure(fig, path)


def plot_error_heatmap(
    cell_rmse: pl.DataFrame, path: Path, *, model_id: str, split: str = "test", variant: str = "raw"
) -> Path:
    """Per-cell RMSE of one model in IV vol points (unweighted over test days)."""
    fig, axes = new_figure(1, 1, size=(6.5, 4.4))
    ax = axes[0][0]
    mat = to_matrix(cell_rmse, "rmse") * VOL_PTS
    finite = mat[np.isfinite(mat)]
    vmax = float(np.nanpercentile(finite, 98)) if finite.size else 1.0
    im = _draw_grid(ax, mat, cmap="viridis", vmin=0.0, vmax=vmax, fmt=".1f")
    fig.colorbar(im, ax=ax, label="RMSE (IV vol points)")
    ax.set_xlabel("d (standardized log-moneyness)")
    ax.set_ylabel("tenor")
    ax.set_title(f"{model_id} 1-day-ahead RMSE per cell | split={split}, {variant}, IV domain")
    return save_figure(fig, path)


def _frames(realized: pl.DataFrame, step: int) -> tuple[list[object], list[np.ndarray]]:
    dates = sorted(realized["date"].unique().to_list())
    stride = max(step, math.ceil(len(dates) / MAX_GIF_FRAMES))
    picked = dates[::stride]
    mats = [to_matrix(realized.filter(pl.col("date") == d), "iv") * VOL_PTS for d in picked]
    return list(picked), mats


def _write_gif(dates: list[object], mats: list[np.ndarray], path: Path, dpi: int, fps: int) -> None:
    stack = np.stack(mats)
    vmin, vmax = (float(x) for x in np.nanpercentile(stack, [2, 98]))
    fig, axes = new_figure(1, 1, size=(4.6, 3.4))
    ax = axes[0][0]
    im = ax.imshow(mats[0], origin="lower", aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(N_M), labels=D_LABELS, fontsize=7)
    ax.set_yticks(range(N_T), labels=TENOR_LABELS, fontsize=7)
    ax.set_xlabel("d (standardized log-moneyness)", fontsize=8)
    ax.set_ylabel("tenor", fontsize=8)
    fig.colorbar(im, ax=ax, label="realized IV (vol pts)")
    title = ax.set_title(str(dates[0]), fontsize=9)

    def update(i: int) -> list[Artist]:
        im.set_data(mats[i])
        title.set_text(f"Realized IV surface | {dates[i]}")
        return [im, title]

    anim = FuncAnimation(fig, update, frames=len(mats), blit=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    import matplotlib.pyplot as plt  # noqa: PLC0415

    plt.close(fig)


def plot_surface_evolution(
    realized: pl.DataFrame, path: Path, *, step: int = 5, fps: int = 8
) -> Path:
    """Animated realized IV grid (every ``step``-th date, fixed color scale), < 5 MB."""
    stride, dpi = step, 60
    for _ in range(4):
        dates, mats = _frames(realized, stride)
        _write_gif(dates, mats, path, dpi, fps)
        if path.stat().st_size <= MAX_GIF_BYTES:
            break
        stride, dpi = stride * 2, max(40, dpi - 10)
    return path
