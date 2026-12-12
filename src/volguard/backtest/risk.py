"""Risk gates for the T2 strategy (spec section 6). All data-driven thresholds are
fitted on train/validation only; every trigger is counted per gate."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import polars as pl

from volguard.backtest.config import RiskConfig

GATE_NAMES = (
    "poor_surface_quality",
    "stale_surface",
    "repair_distance",
    "repair_failed",
    "no_cost_estimate",
    "net_vega_cap",
    "tenor_vega_cap",
    "gamma_cap",
    "turnover_cap",
    "dvol_size_halved",
    "kill_switch",
)


def _quantile(values: Iterable[float], q: float) -> float | None:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    return None if arr.size == 0 else float(np.quantile(arr, q))


@dataclass(frozen=True, slots=True)
class GateThresholds:
    """Per-fold thresholds; ``None`` disables the corresponding data-driven gate."""

    rmse_max: float | None
    min_n_floor: float | None
    repair_distance_max: float | None
    dvol_halve: float | None
    max_surface_age_s: float
    net_vega_cap: float
    tenor_vega_cap: float
    gamma_cap: float
    max_changes_per_day: int
    capital: float
    kill_drawdown_frac: float


def fit_thresholds(
    cfg: RiskConfig,
    *,
    vega_budget: float,
    n_structures: int,
    quality: pl.DataFrame,
    train_dates: Iterable[date],
    validation_repair_distances: Iterable[float],
    dvol_halve: float | None,
) -> GateThresholds:
    """Fit gate thresholds using train dates (quality) and validation forecasts (repair)."""
    train = set(train_dates)
    rows = quality.filter(pl.col("snap_date").is_in(list(train)))
    rmse = (
        rows["surface_mean_fit_rmse"].to_list() if "surface_mean_fit_rmse" in rows.columns else []
    )
    min_n = (
        rows["surface_min_slice_n_obs"].to_list()
        if "surface_min_slice_n_obs" in rows.columns
        else []
    )
    return GateThresholds(
        rmse_max=_quantile(rmse, cfg.quality_rmse_quantile),
        min_n_floor=_quantile(min_n, cfg.quality_min_n_quantile),
        repair_distance_max=_quantile(validation_repair_distances, cfg.repair_distance_quantile),
        dvol_halve=dvol_halve,
        max_surface_age_s=cfg.max_surface_age_s,
        net_vega_cap=cfg.net_vega_cap_mult * vega_budget,
        tenor_vega_cap=cfg.tenor_vega_cap_mult * vega_budget,
        gamma_cap=cfg.gamma_cap_mult * vega_budget,
        max_changes_per_day=cfg.max_changes_per_day,
        capital=n_structures * vega_budget * cfg.capital_per_vega_usd,
        kill_drawdown_frac=cfg.kill_drawdown_frac,
    )


def day_gates(
    th: GateThresholds, quality_row: Mapping[str, object] | None, repair_distance: float | None
) -> list[str]:
    """Gates that block *all* new trading on an issue day (empty list = tradable)."""
    fired: list[str] = []
    if quality_row is None:
        return ["stale_surface"]
    rmse = quality_row.get("surface_mean_fit_rmse")
    min_n = quality_row.get("surface_min_slice_n_obs")
    if (th.rmse_max is not None and isinstance(rmse, float) and rmse > th.rmse_max) or (
        th.min_n_floor is not None and isinstance(min_n, int | float) and min_n < th.min_n_floor
    ):
        fired.append("poor_surface_quality")
    age = quality_row.get("surface_age_s")
    if quality_row.get("surface_available") is False or (
        isinstance(age, float) and age > th.max_surface_age_s
    ):
        fired.append("stale_surface")
    if repair_distance is None:
        fired.append("repair_failed")
    elif th.repair_distance_max is not None and repair_distance > th.repair_distance_max:
        fired.append("repair_distance")
    return fired


@dataclass(slots=True)
class Exposure:
    """Signed book exposure: USD vega (per 1.00 vol), per-tenor vega, dollar gamma (1% move)."""

    net_vega: float = 0.0
    gamma: float = 0.0
    tenor_vega: dict[int, float] = field(default_factory=dict)

    def plus(self, other: Exposure) -> Exposure:
        tenors = dict(self.tenor_vega)
        for tenor, vega in other.tenor_vega.items():
            tenors[tenor] = tenors.get(tenor, 0.0) + vega
        return Exposure(self.net_vega + other.net_vega, self.gamma + other.gamma, tenors)


def exposure_breach(th: GateThresholds, exposure: Exposure) -> str | None:
    """Name of the first violated exposure cap (budget is USD per vol point = 0.01)."""
    if abs(exposure.net_vega) * 0.01 > th.net_vega_cap + 1e-9:
        return "net_vega_cap"
    if any(abs(v) * 0.01 > th.tenor_vega_cap + 1e-9 for v in exposure.tenor_vega.values()):
        return "tenor_vega_cap"
    if abs(exposure.gamma) > th.gamma_cap + 1e-9:
        return "gamma_cap"
    return None


@dataclass(slots=True)
class KillSwitch:
    """Halts the strategy once cumulative drawdown exceeds a share of capital."""

    limit: float
    cumulative: float = 0.0
    peak: float = 0.0
    halted: bool = False

    def update(self, pnl: float) -> bool:
        self.cumulative += pnl
        self.peak = max(self.peak, self.cumulative)
        if self.peak - self.cumulative > self.limit:
            self.halted = True
        return self.halted


def new_counter() -> Counter[str]:
    return Counter({name: 0 for name in GATE_NAMES})


def size_scale(th: GateThresholds, dvol: float) -> float:
    """0.5 when DVOL is above the train-only p90, else 1."""
    if th.dvol_halve is not None and np.isfinite(dvol) and dvol > th.dvol_halve:
        return 0.5
    return 1.0
