"""As-of spread lookup and per-leg execution cost / fee arithmetic (M8, spec section 3)."""

from __future__ import annotations

from bisect import bisect_right
from datetime import date

import numpy as np
import polars as pl

from volguard.backtest.config import CostsConfig


def d_bucket_of(abs_d: float, edges: list[float]) -> int:
    """Index of the ``|d|`` bucket: ``[0,e0) [e0,e1) ... [e_last, inf)``."""
    return int(np.searchsorted(np.asarray(edges, dtype=np.float64), abs_d, side="right"))


class SpreadTable:
    """Per-(free day, tenor, |d| bucket) IV spread medians with strict as-of lookup."""

    def __init__(self, frame: pl.DataFrame, cfg: CostsConfig) -> None:
        self._cfg = cfg
        self._by_day: dict[date, dict[tuple[float, int], tuple[float, int]]] = {}
        for row in frame.iter_rows(named=True):
            key = (float(row["tenor_days"]), int(row["d_bucket"]))
            day = self._by_day.setdefault(row["date"], {})
            day[key] = (float(row["spread_iv_median"]), int(row["n"]))
        self._days = sorted(self._by_day)

    @property
    def free_days(self) -> list[date]:
        return list(self._days)

    def window_days(self, asof: date) -> list[date]:
        """The most recent ``asof_free_days`` free days on or before ``asof``."""
        end = bisect_right(self._days, asof)
        return self._days[max(0, end - self._cfg.asof_free_days) : end]

    def _bucket(self, days: list[date], tenor: float, bucket: int) -> float | None:
        medians: list[float] = []
        total = 0
        for day in days:
            hit = self._by_day[day].get((tenor, bucket))
            if hit is not None:
                medians.append(hit[0])
                total += hit[1]
        if total < self._cfg.min_bucket_n:
            return None
        return float(np.median(medians))

    def lookup(self, asof: date, tenor_days: float, d_bucket: int) -> float | None:
        """Median IV spread (fraction) for the bucket; nearest tenor if ``n`` is too small."""
        days = self.window_days(asof)
        if not days:
            return None
        tenors = sorted({t for d in days for (t, _) in self._by_day[d]})
        for tenor in sorted(tenors, key=lambda t: (abs(t - tenor_days), t)):
            value = self._bucket(days, tenor, d_bucket)
            if value is not None:
                return value
        return None


def scenario_multiplier(cfg: CostsConfig, scenario: str, *, stressed_day: bool) -> float:
    """Execution multiplier; the stressed scenario doubles only on stressed days."""
    if scenario == "stressed":
        return cfg.cost_mult["stressed"] if stressed_day else cfg.cost_mult["base"]
    return cfg.cost_mult[scenario]


def leg_execution_cost(vega_usd: float, qty: float, spread_iv: float, mult: float) -> float:
    """``mult * spread_iv / 2`` IV points times USD vega, for ``|qty|`` units."""
    return mult * spread_iv / 2.0 * abs(vega_usd) * abs(qty)


def option_fee(cfg: CostsConfig, premium_usd: float, forward: float, qty: float) -> float:
    """Taker fee per leg: ``option_fee_btc`` BTC per unit, capped at a premium fraction."""
    uncapped = cfg.option_fee_btc * forward * abs(qty)
    return min(uncapped, cfg.option_fee_cap_frac * abs(premium_usd) * abs(qty))


def hedge_fee(cfg: CostsConfig, notional_usd: float) -> float:
    """Perpetual taker fee on traded hedge notional."""
    return cfg.hedge_fee_frac * abs(notional_usd)
