"""Shared matplotlib style: Agg backend, colorblind-safe per-model palette, save helper."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

TENOR_LABELS = ("7d", "14d", "30d", "60d", "90d", "180d")
D_LABELS = tuple(f"{-2.0 + 0.5 * i:g}" for i in range(9))
SIGNIFICANCE = 0.05
REALIZED_COLOR = "#000000"

# Okabe-Ito for baselines and ML families; Paul Tol (muted) for the ablations.
_COLORS: dict[str, str] = {
    "b0": "#7F7F7F",
    "b1": "#56B4E9",
    "b2": "#009E73",
    "b3": "#E69F00",
    "b4": "#0072B2",
    "model_a": "#D55E00",
    "model_b": "#CC79A7",
    "abl_nopen": "#882255",
    "abl_level": "#44AA99",
    "abl_nofeat": "#999933",
    "abl_L5": "#AA4499",
    "abl_L40": "#117733",
    "abl_lat4": "#88CCEE",
    "abl_lat64": "#DDCC77",
}
_FALLBACK = "#444444"
_SUFFIX = re.compile(r"(_s\d+|_ens)$")


def model_color(model_id: str) -> str:
    """Fixed color per model id; seed/ensemble variants share their family color."""
    if model_id == "realized":
        return REALIZED_COLOR
    return _COLORS.get(_SUFFIX.sub("", model_id), _FALLBACK)


def new_figure(nrows: int, ncols: int, *, size: tuple[float, float], **kwargs: object):  # type: ignore[no-untyped-def]
    """Create a constrained-layout figure and axes grid."""
    return plt.subplots(nrows, ncols, figsize=size, layout="constrained", squeeze=False, **kwargs)  # type: ignore[arg-type]


def save_figure(fig: Figure, path: Path, *, dpi: int = 130) -> Path:
    """Write the figure to ``path`` (creating parents) and release it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
