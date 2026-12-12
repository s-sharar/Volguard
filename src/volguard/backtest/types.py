"""Shared immutable value types for the M8 backtest."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from volguard.datasets.types import Split

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class DayForecast:
    """One issue-date -> target-date forecast with its (optional) certified repair."""

    model_id: str
    fold_id: int
    split: Split
    issue_date: date
    target_date: date
    issue_index: int
    target_index: int
    raw_w: FloatArray
    repaired_w: FloatArray | None
    repair_distance_l2: float | None

    def w_for(self, variant: str) -> FloatArray | None:
        """Forecast grid for ``variant``; ``None`` when the repaired variant failed."""
        if variant == "raw":
            return self.raw_w
        if variant == "repaired":
            return self.repaired_w
        raise ValueError(f"unknown variant: {variant!r}")


@dataclass(frozen=True, slots=True)
class FoldStats:
    """Train-only statistics for one fold (no look-ahead into validation/test)."""

    fold_id: int
    dvol_stress: float | None  # train p80 (regime label + stressed cost scenario)
    dvol_halve: float | None  # train p90 (size halving)
    dvol_p95: float | None  # train p95 (stress windows)
