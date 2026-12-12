"""T1 - hedging / P&L-explain study (spec section 4).

Book: short one synthetic ATM straddle (K = F_t, expiry t + tenor) opened every day and
delta-hedged in the forward. Realised next-day P&L

    R_t = -[V(S_{t+1}) - V(S_t)] + Delta_t * (F_{t+1} - F_t)

with ``V`` priced on the realised surface. The predicted P&L ``P_t^X`` replaces
``V(S_{t+1})`` by the value on a surface source ``X`` (model forecast or the B0
persistence surface ``w_t``) at the *realised* ``F_{t+1}``. Attribution error is
``e_t^X = R_t - P_t^X``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import polars as pl

from volguard.backtest.market import forecast_surface, market_surface
from volguard.backtest.pricing import OptionSpec, OptionValue, SurfaceView, value_option
from volguard.backtest.types import DayForecast, FoldStats
from volguard.evaluation.dm import diebold_mariano
from volguard.evaluation.regimes import label_regime
from volguard.models.inputs import EvalPanel

logger = logging.getLogger(__name__)
_MIN_DM_N = 10
_MIN_VAR_N = 3


@dataclass(frozen=True, slots=True)
class Straddle:
    call: OptionSpec
    put: OptionSpec


def make_straddle(forward: float, asof: date, tenor_days: int) -> Straddle:
    expiry = asof + timedelta(days=tenor_days)
    return Straddle(OptionSpec(forward, expiry, 1), OptionSpec(forward, expiry, -1))


def straddle_value(book: Straddle, surface: SurfaceView, forward: float, asof: date) -> OptionValue:
    """Long-straddle price and greeks (sum of the two legs)."""
    c = value_option(book.call, surface, forward, asof)
    p = value_option(book.put, surface, forward, asof)
    return OptionValue(c.price + p.price, c.delta + p.delta, c.gamma + p.gamma, c.vega + p.vega)


def realised_pnl(
    book: Straddle,
    *,
    s_t: SurfaceView,
    f_t: float,
    s_next: SurfaceView,
    f_next: float,
    d_t: date,
    d_next: date,
    delta_hedge: float | None = None,
) -> float:
    """``R`` for the *short* straddle; hedge delta defaults to the market delta at ``t``."""
    v_t = straddle_value(book, s_t, f_t, d_t)
    v_next = straddle_value(book, s_next, f_next, d_next)
    delta = v_t.delta if delta_hedge is None else delta_hedge
    return -(v_next.price - v_t.price) + delta * (f_next - f_t)


def attribution_error(
    book: Straddle,
    *,
    s_t: SurfaceView,
    f_t: float,
    s_real: SurfaceView,
    s_source: SurfaceView,
    f_next: float,
    d_t: date,
    d_next: date,
) -> tuple[float, float, float]:
    """Return ``(R, P_X, e_X)`` for surface source ``s_source``."""
    r = realised_pnl(book, s_t=s_t, f_t=f_t, s_next=s_real, f_next=f_next, d_t=d_t, d_next=d_next)
    p = realised_pnl(book, s_t=s_t, f_t=f_t, s_next=s_source, f_next=f_next, d_t=d_t, d_next=d_next)
    return r, p, r - p


def run_t1(
    panel: EvalPanel,
    forwards: Mapping[date, float],
    forecasts: Iterable[DayForecast],
    stats: Mapping[int, FoldStats],
    *,
    tenor_days: int,
    variants: tuple[str, ...],
) -> pl.DataFrame:
    """Daily T1 table for every forecast/variant (validation and test rows both kept)."""
    rows: list[dict[str, object]] = []
    for fc in forecasts:
        f_t = forwards.get(fc.issue_date)
        f_next = forwards.get(fc.target_date)
        if f_t is None or f_next is None:
            continue
        s_t = market_surface(panel, fc.issue_index)
        s_real = market_surface(panel, fc.target_index)
        book = make_straddle(f_t, fc.issue_date, tenor_days)
        market_delta = straddle_value(book, s_t, f_t, fc.issue_date).delta
        regime = label_regime(float(panel.dvol[fc.target_index]), stats[fc.fold_id].dvol_stress)
        r, p0, e0 = attribution_error(
            book, s_t=s_t, f_t=f_t, s_real=s_real, s_source=s_t, f_next=f_next,
            d_t=fc.issue_date, d_next=fc.target_date,
        )  # fmt: skip
        for variant in variants:
            w = fc.w_for(variant)
            if w is None:
                continue
            s_fc = forecast_surface(panel, w)
            _, p, e = attribution_error(
                book, s_t=s_t, f_t=f_t, s_real=s_real, s_source=s_fc, f_next=f_next,
                d_t=fc.issue_date, d_next=fc.target_date,
            )  # fmt: skip
            model_delta = straddle_value(book, s_fc, f_t, fc.issue_date).delta
            r_model_delta = realised_pnl(
                book, s_t=s_t, f_t=f_t, s_next=s_real, f_next=f_next,
                d_t=fc.issue_date, d_next=fc.target_date, delta_hedge=model_delta,
            )  # fmt: skip
            rows.append(
                {
                    "model_id": fc.model_id,
                    "variant": variant,
                    "fold_id": fc.fold_id,
                    "split": fc.split,
                    "issue_date": fc.issue_date,
                    "target_date": fc.target_date,
                    "regime": regime,
                    "realised_pnl": r,
                    "predicted_pnl_model": p,
                    "predicted_pnl_b0": p0,
                    "error_model": e,
                    "error_b0": e0,
                    "hedge_pnl_market_delta": r,
                    "hedge_pnl_model_delta": r_model_delta,
                    "market_delta": market_delta,
                    "model_delta": model_delta,
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None)


def _skill(var_model: float, var_b0: float) -> float:
    return float("nan") if var_b0 <= 0.0 else 1.0 - var_model / var_b0


def _group_summary(frame: pl.DataFrame) -> dict[str, float | int]:
    e_m = frame["error_model"].to_numpy()
    e_b = frame["error_b0"].to_numpy()
    n = int(e_m.size)
    out: dict[str, float | int] = {"n": n}
    if n < _MIN_VAR_N:
        return out
    out["mse_model"] = float(np.mean(e_m**2))
    out["mse_b0"] = float(np.mean(e_b**2))
    out["skill_mse"] = _skill(out["mse_model"], out["mse_b0"])
    out["skill_var"] = _skill(float(np.var(e_m, ddof=1)), float(np.var(e_b, ddof=1)))
    out["hedge_std_market_delta"] = float(
        np.std(frame["hedge_pnl_market_delta"].to_numpy(), ddof=1)
    )
    out["hedge_std_model_delta"] = float(np.std(frame["hedge_pnl_model_delta"].to_numpy(), ddof=1))
    out["hedge_mean_market_delta"] = float(frame["hedge_pnl_market_delta"].mean())  # type: ignore[arg-type]
    out["hedge_mean_model_delta"] = float(frame["hedge_pnl_model_delta"].mean())  # type: ignore[arg-type]
    if n >= _MIN_DM_N:
        dm = diebold_mariano(e_m**2, e_b**2)
        out["dm_stat"] = dm.statistic
        out["dm_p_value"] = dm.p_value
    return out


def summarise_t1(daily: pl.DataFrame) -> list[dict[str, object]]:
    """Skill / DM summary per (model, variant, split) pooled, per fold, and per regime."""
    if daily.is_empty():
        return []
    out: list[dict[str, object]] = []
    keys = ("model_id", "variant", "split")
    for key, group in daily.group_by(keys, maintain_order=True):
        base = dict(zip(keys, key, strict=True))
        out.append({**base, "scope": "pooled", "scope_key": "all", **_group_summary(group)})
        for (fold_id,), sub in group.group_by(["fold_id"], maintain_order=True):
            out.append({**base, "scope": "fold", "scope_key": str(fold_id), **_group_summary(sub)})
        for (regime,), sub in group.group_by(["regime"], maintain_order=True):
            out.append({**base, "scope": "regime", "scope_key": str(regime), **_group_summary(sub)})
    return out
