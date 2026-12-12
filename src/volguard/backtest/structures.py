"""T2 candidate structures: definitions, forecast signals, vega-neutral sizing, valuation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
from numpy.typing import NDArray

from volguard.backtest.config import CostsConfig, T2Config
from volguard.backtest.cost_model import SpreadTable, d_bucket_of, option_fee
from volguard.backtest.pricing import OptionSpec, SurfaceView, value_option
from volguard.backtest.risk import Exposure

FloatArray = NDArray[np.float64]
VOLPT = 0.01
_GAMMA_MOVE = 0.01


@dataclass(frozen=True, slots=True)
class StructureDef:
    """``calendar``: long far / short near ATM straddle. ``rr``: long put / short call."""

    name: str
    kind: str
    tenors: tuple[int, ...]  # (near, far) for a calendar, (tenor,) for a risk reversal
    abs_d: float = 0.0


@dataclass(frozen=True, slots=True)
class Leg:
    """One option leg: signed units (+long), spread bucket tag and exposure tenor tag."""

    spec: OptionSpec
    qty: float
    tenor_days: int
    d_bucket: int


@dataclass(frozen=True, slots=True)
class Position:
    structure: str
    sign: int
    entry_date: date
    legs: tuple[Leg, ...]
    days_held: int = 0

    def aged(self, days: int) -> Position:
        return Position(
            self.structure, self.sign, self.entry_date, self.legs, self.days_held + days
        )


def build_structures(cfg: T2Config) -> tuple[StructureDef, ...]:
    out = [StructureDef(f"cal_{a}_{b}", "calendar", (a, b)) for a, b in cfg.calendars]
    out += [StructureDef(f"rr_{t}", "rr", (t,), cfg.rr_abs_d) for t in cfg.rr_tenors]
    return tuple(out)


def _iv(w: FloatArray, taus: FloatArray, row: int, col: int) -> float:
    return math.sqrt(max(float(w[row, col]), 0.0) / float(taus[row]))


def structure_spread(
    s: StructureDef, w: FloatArray, tenors_days: tuple[float, ...], moneyness: tuple[float, ...]
) -> float:
    """Structure IV spread read off a 6x9 total-variance grid (fraction of vol)."""
    taus = np.asarray(tenors_days, dtype=np.float64) / 365.0
    atm = moneyness.index(0.0)
    if s.kind == "calendar":
        near, far = (tenors_days.index(t) for t in s.tenors)
        return _iv(w, taus, far, atm) - _iv(w, taus, near, atm)
    row = tenors_days.index(s.tenors[0])
    put_col, call_col = moneyness.index(-s.abs_d), moneyness.index(s.abs_d)
    return _iv(w, taus, row, put_col) - _iv(w, taus, row, call_col)


def _unit_qty(budget: float, vega_per_unit: float) -> float:
    """Units whose vega equals ``budget`` USD per vol point."""
    return budget / (abs(vega_per_unit) * VOLPT)


def _straddle(forward: float, asof: date, tenor: int) -> tuple[OptionSpec, OptionSpec]:
    expiry = asof + timedelta(days=tenor)
    return OptionSpec(forward, expiry, 1), OptionSpec(forward, expiry, -1)


def _straddle_vega(surface: SurfaceView, forward: float, asof: date, tenor: int) -> float:
    return sum(
        value_option(o, surface, forward, asof).vega for o in _straddle(forward, asof, tenor)
    )


def build_legs(
    s: StructureDef,
    surface: SurfaceView,
    forward: float,
    asof: date,
    *,
    budget: float,
    edges: list[float],
) -> tuple[Leg, ...]:
    """Unit-sign (``sign=+1``) vega-neutral legs; the long leg carries ``budget`` vega."""
    legs: list[Leg] = []
    if s.kind == "calendar":
        near, far = s.tenors
        v_far = _straddle_vega(surface, forward, asof, far)
        v_near = _straddle_vega(surface, forward, asof, near)
        q_far = _unit_qty(budget, v_far)
        q_near = q_far * v_far / v_near
        bucket = d_bucket_of(0.0, edges)
        for spec in _straddle(forward, asof, far):
            legs.append(Leg(spec, q_far, far, bucket))
        for spec in _straddle(forward, asof, near):
            legs.append(Leg(spec, -q_near, near, bucket))
        return tuple(legs)
    tenor = s.tenors[0]
    tau = tenor / 365.0
    half_width = s.abs_d * math.sqrt(surface.total_variance(0.0, tau))
    expiry = asof + timedelta(days=tenor)
    put = OptionSpec(forward * math.exp(-half_width), expiry, -1)
    call = OptionSpec(forward * math.exp(half_width), expiry, 1)
    v_put = value_option(put, surface, forward, asof).vega
    v_call = value_option(call, surface, forward, asof).vega
    q_put = _unit_qty(budget, v_put)
    bucket = d_bucket_of(s.abs_d, edges)
    return (
        Leg(put, q_put, tenor, bucket),
        Leg(call, -q_put * v_put / v_call, tenor, bucket),
    )


def signed_legs(position: Position) -> tuple[Leg, ...]:
    return tuple(
        Leg(leg.spec, leg.qty * position.sign, leg.tenor_days, leg.d_bucket)
        for leg in position.legs
    )


@dataclass(frozen=True, slots=True)
class Valuation:
    """Aggregated value / delta / dollar gamma / vega of a set of signed legs."""

    price: float
    delta: float
    exposure: Exposure


def value_legs(
    legs: tuple[Leg, ...], surface: SurfaceView, forward: float, asof: date
) -> Valuation:
    price = delta = gamma = vega = 0.0
    tenor_vega: dict[int, float] = {}
    for leg in legs:
        v = value_option(leg.spec, surface, forward, asof)
        price += leg.qty * v.price
        delta += leg.qty * v.delta
        gamma += leg.qty * v.gamma * forward**2 * _GAMMA_MOVE
        vega += leg.qty * v.vega
        tenor_vega[leg.tenor_days] = tenor_vega.get(leg.tenor_days, 0.0) + leg.qty * v.vega
    return Valuation(price, delta, Exposure(vega, gamma, tenor_vega))


def _current_bucket(
    leg: Leg, surface: SurfaceView, forward: float, asof: date, edges: list[float]
) -> tuple[float, int]:
    """Spread bucket of ``leg`` as it trades on ``asof``: remaining tenor and current |d|.

    On the entry day this is the bucket stored on the leg; on a later exit the option has
    less time left and may have moved into another moneyness bucket.
    """
    days = (leg.spec.expiry - asof).days
    if days == leg.tenor_days or days <= 0:
        return float(leg.tenor_days), leg.d_bucket
    w_atm = surface.total_variance(0.0, days / 365.0)
    if w_atm <= 0.0:
        return float(days), leg.d_bucket
    d = math.log(leg.spec.strike / forward) / math.sqrt(w_atm)
    return float(days), d_bucket_of(abs(d), edges)


def trade_cost(
    legs: tuple[Leg, ...],
    surface: SurfaceView,
    forward: float,
    asof: date,
    *,
    table: SpreadTable,
    costs: CostsConfig,
    mult: float,
    scale: float = 1.0,
) -> tuple[float, float] | None:
    """One-way ``(execution, fees)`` USD to trade ``legs`` at ``scale``; ``None`` if no spread."""
    execution = fees = 0.0
    for leg in legs:
        tenor, bucket = _current_bucket(leg, surface, forward, asof, costs.d_bucket_edges)
        spread = table.lookup(asof, tenor, bucket)
        if spread is None:
            return None
        v = value_option(leg.spec, surface, forward, asof)
        qty = abs(leg.qty) * scale
        execution += mult * spread / 2.0 * abs(v.vega) * qty
        fees += option_fee(costs, v.price, forward, qty)
    return execution, fees
