"""T2 - relative-value strategy engine (spec section 5), gated per section 6.

Each issue day the engine (1) exits positions (signal flip / below threshold / max hold),
(2) enters the top-N structures by ``|signal| / round-trip cost`` when
``|signal| > mult * round-trip cost``, (3) re-hedges the book delta in the forward and
(4) marks everything on the next day's realised surface. Costs are paid on position
changes (option legs, fees) plus the perpetual hedge fee on hedge changes.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from volguard.backtest.config import CostsConfig, T2Config
from volguard.backtest.cost_model import SpreadTable, hedge_fee, scenario_multiplier
from volguard.backtest.market import market_surface
from volguard.backtest.pricing import SurfaceView
from volguard.backtest.risk import (
    Exposure,
    GateThresholds,
    KillSwitch,
    day_gates,
    exposure_breach,
    new_counter,
    size_scale,
)
from volguard.backtest.structures import (
    Leg,
    Position,
    build_legs,
    build_structures,
    signed_legs,
    structure_spread,
    trade_cost,
    value_legs,
)
from volguard.backtest.types import DayForecast, FoldStats
from volguard.evaluation.regimes import label_regime
from volguard.models.inputs import EvalPanel

logger = logging.getLogger(__name__)
_VOL_PER_UNIT = 100.0  # fraction of vol -> vol points
_SURFACE_GATES = frozenset({"poor_surface_quality", "stale_surface"})


@dataclass(frozen=True, slots=True)
class Template:
    """A structure sized to the vega budget on one day's market surface (``sign=+1``)."""

    legs: tuple[Leg, ...]
    exec_unit: float | None  # one-way execution cost at mult=1, scale=1
    fees_unit: float | None


class TemplateCache:
    """Per-date structure templates; independent of model, variant and scenario."""

    def __init__(
        self,
        panel: EvalPanel,
        forwards: Mapping[date, float],
        table: SpreadTable,
        costs: CostsConfig,
        t2: T2Config,
    ) -> None:
        self._panel, self._forwards, self._table = panel, forwards, table
        self._costs, self._t2 = costs, t2
        self.structures = build_structures(t2)
        self._cache: dict[int, dict[str, Template]] = {}

    def get(self, index: int) -> dict[str, Template]:
        if index not in self._cache:
            self._cache[index] = self._build(index)
        return self._cache[index]

    def _build(self, index: int) -> dict[str, Template]:
        asof = self._panel.dates[index]
        forward = self._forwards[asof]
        surface = market_surface(self._panel, index)
        out: dict[str, Template] = {}
        for s in self.structures:
            legs = build_legs(
                s, surface, forward, asof,
                budget=self._t2.vega_budget_usd_per_volpt, edges=self._costs.d_bucket_edges,
            )  # fmt: skip
            cost = trade_cost(
                legs, surface, forward, asof, table=self._table, costs=self._costs, mult=1.0
            )
            out[s.name] = Template(legs, *(cost if cost is not None else (None, None)))
        return out


@dataclass(frozen=True, slots=True)
class T2Setup:
    panel: EvalPanel
    forwards: Mapping[date, float]
    quality: Mapping[date, Mapping[str, object]]
    table: SpreadTable
    costs: CostsConfig
    t2: T2Config
    thresholds: GateThresholds
    stats: FoldStats
    cache: TemplateCache
    scenario: str
    variant: str
    lag: int = 0  # 0 = signal formed on the trading day; 1 = signal from the previous forecast


@dataclass(slots=True)
class SequenceResult:
    daily: list[dict[str, Any]] = field(default_factory=list)
    by_structure: list[dict[str, Any]] = field(default_factory=list)
    gates: Counter[str] = field(default_factory=new_counter)


class _Engine:
    def __init__(self, setup: T2Setup) -> None:
        self.s = setup
        self.positions: list[Position] = []
        self.hedge = 0.0
        self.kill = KillSwitch(setup.thresholds.capital * setup.thresholds.kill_drawdown_frac)
        self.out = SequenceResult()

    # -- decisions -----------------------------------------------------------
    def _round_trip_iv(self, tpl: Template, mult: float) -> float | None:
        if tpl.exec_unit is None or tpl.fees_unit is None:
            return None
        budget = self.s.t2.vega_budget_usd_per_volpt
        return 2.0 * (tpl.exec_unit * mult + tpl.fees_unit) / (budget * _VOL_PER_UNIT)

    def _signals(self, sig_fc: DayForecast, w: object) -> dict[str, float]:
        spec = self.s.panel.grid_spec
        today = self.s.panel.grid_w[sig_fc.issue_index]
        return {
            st.name: structure_spread(st, w, spec.tenors_days, spec.moneyness)  # type: ignore[arg-type]
            - structure_spread(st, today, spec.tenors_days, spec.moneyness)
            for st in self.s.cache.structures
        }

    def _exit_names(
        self, blocked: bool, signals: Mapping[str, float], thr: Mapping[str, float | None]
    ) -> set[str]:
        out: set[str] = set()
        for pos in self.positions:
            if pos.days_held >= self.s.t2.max_hold_days:
                out.add(pos.structure)
            elif not blocked:
                sig, limit = signals[pos.structure], thr[pos.structure]
                flipped = sig * pos.sign <= 0.0
                if flipped or (limit is not None and abs(sig) <= limit):
                    out.add(pos.structure)
        return out

    # -- accounting ----------------------------------------------------------
    def _trade_costs(
        self, legs: tuple[Leg, ...], idx_surface: SurfaceView, f: float, d: date, mult: float
    ) -> tuple[float, float]:
        cost = trade_cost(
            legs, idx_surface, f, d, table=self.s.table, costs=self.s.costs, mult=mult
        )
        if cost is None:
            self.out.gates["no_cost_estimate"] += 1
            return 0.0, 0.0
        return cost

    def _gate_signal(self, fc: DayForecast, sig: DayForecast | None) -> list[str]:
        """Gates for the signal forecast ``sig``; at lag 1 quality/stale also apply to ``fc``."""
        s = self.s
        if sig is None:
            return []
        fired = day_gates(s.thresholds, s.quality.get(sig.issue_date), sig.repair_distance_l2)
        if sig is not fc:
            trading = day_gates(s.thresholds, s.quality.get(fc.issue_date), 0.0)
            fired += [g for g in trading if g in _SURFACE_GATES and g not in fired]
        return fired

    def step(  # noqa: PLR0915
        self, fc: DayForecast, *, last: bool, sig: DayForecast | None = None
    ) -> None:
        s = self.s
        d, d1 = fc.issue_date, fc.target_date
        f0, f1 = s.forwards[d], s.forwards[d1]
        s0, s1 = market_surface(s.panel, fc.issue_index), market_surface(s.panel, fc.target_index)
        dvol = float(s.panel.dvol[fc.issue_index])
        stress_thr = s.stats.dvol_stress
        mult = scenario_multiplier(
            s.costs, s.scenario, stressed_day=stress_thr is not None and dvol > stress_thr
        )
        templates = s.cache.get(fc.issue_index)
        w = sig.w_for(s.variant) if sig is not None else None
        fired = self._gate_signal(fc, sig)
        if sig is not None and w is None and "repair_failed" not in fired:
            fired.append("repair_failed")
        blocked = bool(fired) or sig is None
        for gate in fired:
            self.out.gates[gate] += 1
        halted = self.kill.halted
        if halted:
            self.out.gates["kill_switch"] += 1

        signals = (
            self._signals(sig, w) if (sig is not None and w is not None and not blocked) else {}
        )
        thr = {
            n: (
                None if (rt := self._round_trip_iv(t, mult)) is None else s.t2.signal_cost_mult * rt
            )
            for n, t in templates.items()
        }
        if signals:
            exits = self._exit_names(False, signals, thr)
        else:
            exits = self._exit_names(True, {}, thr)
        if halted:
            exits = {p.structure for p in self.positions}

        exec_cost = fee_cost = 0.0
        by_struct_cost: dict[str, float] = {}
        for pos in [p for p in self.positions if p.structure in exits]:
            e, fe = self._trade_costs(signed_legs(pos), s0, f0, d, mult)
            exec_cost, fee_cost = exec_cost + e, fee_cost + fe
            by_struct_cost[pos.structure] = by_struct_cost.get(pos.structure, 0.0) + e + fe
        kept = [p for p in self.positions if p.structure not in exits]
        changes = len(exits)
        entered: list[Position] = []
        if signals and not halted:
            entered, e, fe, changes = self._enter(
                fc, kept, exits, signals, thr, templates, s0, f0, mult, changes, by_struct_cost
            )
            exec_cost, fee_cost = exec_cost + e, fee_cost + fe
        self.positions = [*kept, *entered]

        # Hedge to zero net delta on the market surface, then mark on the realised surface.
        val0 = {p.structure: value_legs(signed_legs(p), s0, f0, d) for p in self.positions}
        hedge_new = -sum(v.delta for v in val0.values())
        hedge_cost = hedge_fee(s.costs, (hedge_new - self.hedge) * f0)
        gross = 0.0
        exposure = Exposure()
        struct_pnl: dict[str, float] = {}
        for p in self.positions:
            v1 = value_legs(signed_legs(p), s1, f1, d1)
            pnl = v1.price - val0[p.structure].price - val0[p.structure].delta * (f1 - f0)
            struct_pnl[p.structure] = pnl
            gross += pnl
            exposure = exposure.plus(val0[p.structure].exposure)
        n_open = len(self.positions)
        if last and self.positions:
            for p in self.positions:
                e, fe = self._trade_costs(signed_legs(p), s1, f1, d1, mult)
                exec_cost, fee_cost = exec_cost + e, fee_cost + fe
                by_struct_cost[p.structure] = by_struct_cost.get(p.structure, 0.0) + e + fe
            hedge_cost += hedge_fee(s.costs, hedge_new * f1)
            changes += len(self.positions)
            self.positions = []
            hedge_new = 0.0
        self.hedge = hedge_new
        net = gross - exec_cost - fee_cost - hedge_cost
        self.kill.update(net)
        self.positions = [p.aged(1) for p in self.positions]
        self._record(
            fc, struct_pnl, by_struct_cost, gross, exec_cost, fee_cost, hedge_cost, net,
            n_open, changes, exposure, blocked, dvol, mult,
        )  # fmt: skip

    def _enter(
        self,
        fc: DayForecast,
        kept: list[Position],
        exits: set[str],
        signals: Mapping[str, float],
        thr: Mapping[str, float | None],
        templates: Mapping[str, Template],
        s0: SurfaceView,
        f0: float,
        mult: float,
        changes: int,
        by_struct_cost: dict[str, float],
    ) -> tuple[list[Position], float, float, int]:
        s, th = self.s, self.s.thresholds
        held = {p.structure for p in kept}
        scores: list[tuple[float, str]] = []
        for name, tpl in templates.items():
            rt = self._round_trip_iv(tpl, mult)
            if rt is None:
                self.out.gates["no_cost_estimate"] += 1
                continue
            limit = thr[name]
            if name in held or name in exits or limit is None or abs(signals[name]) <= limit:
                continue
            scores.append((abs(signals[name]) / rt if rt > 0.0 else float("inf"), name))
        scores.sort(key=lambda x: (-x[0], x[1]))
        exposure = Exposure()
        for p in kept:
            exposure = exposure.plus(value_legs(signed_legs(p), s0, f0, fc.issue_date).exposure)
        scale = size_scale(th, float(s.panel.dvol[fc.issue_index]))
        entered: list[Position] = []
        exec_cost = fee_cost = 0.0
        for _, name in scores:
            if len(kept) + len(entered) >= s.t2.top_n:
                break
            if changes >= th.max_changes_per_day:
                self.out.gates["turnover_cap"] += 1
                break
            tpl = templates[name]
            sign = 1 if signals[name] > 0.0 else -1
            legs = tuple(Leg(g.spec, g.qty * scale, g.tenor_days, g.d_bucket) for g in tpl.legs)
            pos = Position(name, sign, fc.issue_date, legs)
            cand = exposure.plus(value_legs(signed_legs(pos), s0, f0, fc.issue_date).exposure)
            breach = exposure_breach(th, cand)
            if breach is not None:
                self.out.gates[breach] += 1
                continue
            if scale < 1.0:
                self.out.gates["dvol_size_halved"] += 1
            exposure = cand
            entered.append(pos)
            changes += 1
            e = (tpl.exec_unit or 0.0) * mult * scale
            fe = (tpl.fees_unit or 0.0) * scale
            exec_cost, fee_cost = exec_cost + e, fee_cost + fe
            by_struct_cost[name] = by_struct_cost.get(name, 0.0) + e + fe
        return entered, exec_cost, fee_cost, changes

    def _record(
        self,
        fc: DayForecast,
        struct_pnl: Mapping[str, float],
        struct_cost: Mapping[str, float],
        gross: float,
        exec_cost: float,
        fee_cost: float,
        hedge_cost: float,
        net: float,
        n_open: int,
        changes: int,
        exposure: Exposure,
        blocked: bool,
        dvol: float,
        mult: float,
    ) -> None:
        regime = label_regime(float(self.s.panel.dvol[fc.target_index]), self.s.stats.dvol_stress)
        row: dict[str, object] = {
            "issue_date": fc.issue_date,
            "date": fc.target_date,
            "fold_id": fc.fold_id,
            "split": fc.split,
            "regime": regime,
            "pnl_gross": gross,
            "exec_cost": exec_cost,
            "fee_cost": fee_cost,
            "hedge_cost": hedge_cost,
            "pnl_net": net,
            "n_positions": n_open,
            "changes": changes,
            "net_vega": exposure.net_vega,
            "dollar_gamma": exposure.gamma,
            "blocked": blocked,
            "cost_mult": mult,
            "dvol": dvol,
        }
        for tenor in self.s.panel.grid_spec.tenors_days:
            row[f"vega_{int(tenor)}d"] = exposure.tenor_vega.get(int(tenor), 0.0)
        self.out.daily.append(row)
        for name in sorted(set(struct_pnl) | set(struct_cost)):
            self.out.by_structure.append(
                {
                    "date": fc.target_date,
                    "structure": name,
                    "pnl_gross": struct_pnl.get(name, 0.0),
                    "cost": struct_cost.get(name, 0.0),
                }
            )


def _signal_forecast(lag: int, forecasts: Sequence[DayForecast], i: int) -> DayForecast | None:
    """Forecast whose signal is traded on market day ``i`` (None = no new signals)."""
    if lag == 0:
        return forecasts[i]
    if i == 0 or forecasts[i - 1].target_index != forecasts[i].issue_index:
        return None
    return forecasts[i - 1]


def run_sequence(setup: T2Setup, forecasts: Sequence[DayForecast]) -> SequenceResult:
    """Run the strategy over one contiguous forecast sequence (flat start, flat end)."""
    engine = _Engine(setup)
    for i, fc in enumerate(forecasts):
        engine.step(fc, last=i == len(forecasts) - 1, sig=_signal_forecast(setup.lag, forecasts, i))
    return engine.out
