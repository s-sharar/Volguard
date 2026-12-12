from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from m8_support import START, TENORS, spread_frame, synthetic_forwards, write_panel
from volguard.backtest.config import CostsConfig, RiskConfig, T2Config
from volguard.backtest.cost_model import SpreadTable
from volguard.backtest.market import market_surface
from volguard.backtest.pricing import OptionSpec, value_option
from volguard.backtest.relative_value import T2Setup, TemplateCache, run_sequence
from volguard.backtest.risk import (
    Exposure,
    GateThresholds,
    KillSwitch,
    day_gates,
    exposure_breach,
    fit_thresholds,
)
from volguard.backtest.structures import StructureDef, build_legs, build_structures
from volguard.backtest.types import DayForecast, FoldStats
from volguard.models.inputs import EvalPanel, load_eval_panel

ZERO = CostsConfig(
    cost_mult={"optimistic": 0.0, "base": 0.0, "stressed": 0.0},
    option_fee_btc=0.0,
    hedge_fee_frac=0.0,
)
GOOD_QUALITY = {
    "surface_mean_fit_rmse": 0.01,
    "surface_min_slice_n_obs": 20,
    "surface_age_s": 300.0,
    "surface_available": True,
}
THRESHOLDS = GateThresholds(
    rmse_max=0.05, min_n_floor=5.0, repair_distance_max=1.0, dvol_halve=None,
    max_surface_age_s=21600.0, net_vega_cap=1e9, tenor_vega_cap=1e9, gamma_cap=1e12,
    max_changes_per_day=10, capital=1e9, kill_drawdown_frac=0.2,
)  # fmt: skip


def _panel(tmp_path: Path, *, constant: bool = False) -> EvalPanel:
    panel = load_eval_panel(write_panel(tmp_path))
    if constant:
        panel = replace(
            panel,
            grid_w=np.repeat(panel.grid_w[:1], panel.grid_w.shape[0], axis=0),
            grid_k=np.repeat(panel.grid_k[:1], panel.grid_k.shape[0], axis=0),
        )
    return panel


def _fc(panel: EvalPanel, i: int, w: np.ndarray, *, dist: float | None = 0.0) -> DayForecast:
    return DayForecast("m", 0, "test", panel.dates[i], panel.dates[i + 1], i, i + 1, w, w, dist)


def _row_scaled(panel: EvalPanel, i: int, row: int, factor: float) -> np.ndarray:
    w = np.array(panel.grid_w[i])
    w[row] *= factor
    return w


def _setup(
    panel: EvalPanel,
    *,
    costs: CostsConfig = ZERO,
    spread: float = 0.002,
    t2: T2Config | None = None,
    th: GateThresholds = THRESHOLDS,
    quality: dict | None = None,
    forwards: dict[date, float] | None = None,
    scenario: str = "base",
) -> T2Setup:
    t2 = t2 or T2Config(calendars=[(30, 60)], rr_tenors=[])
    fwd = forwards or synthetic_forwards()
    table = SpreadTable(spread_frame((START - timedelta(days=30),), spread), costs)
    cache = TemplateCache(panel, fwd, table, costs, t2)
    q = quality if quality is not None else {d: GOOD_QUALITY for d in panel.dates}
    return T2Setup(
        panel, fwd, q, table, costs, t2, th, FoldStats(0, None, None, None), cache, scenario, "raw"
    )


def test_b0_forecasts_with_zero_costs_never_trade(tmp_path: Path) -> None:
    panel = _panel(tmp_path)
    fcs = [_fc(panel, i, np.array(panel.grid_w[i])) for i in range(5, 15)]
    res = run_sequence(_setup(panel, t2=T2Config()), fcs)
    assert len(res.daily) == 10
    assert all(r["pnl_net"] == 0.0 and r["n_positions"] == 0 for r in res.daily)
    assert not res.by_structure


def test_toy_scenario_matches_independent_pnl(tmp_path: Path) -> None:
    panel = _panel(tmp_path, constant=True)
    fwd = {d: 40_000.0 for d in panel.dates}
    i = 5
    fc = _fc(panel, i, _row_scaled(panel, i, 3, 1.2))  # 60d vol up -> long calendar 30/60
    res = run_sequence(_setup(panel, forwards=fwd), [fc])
    row = res.daily[0]
    assert row["n_positions"] == 1

    surface = market_surface(panel, i)
    d0, d1 = panel.dates[i], panel.dates[i + 1]
    expected = 0.0
    for tenor, qty in ((60, far_qty(surface, d0)), (30, -near_qty(surface, d0))):
        for cp in (1, -1):
            spec = OptionSpec(40_000.0, d0 + timedelta(days=tenor), cp)  # type: ignore[arg-type]
            v0 = value_option(spec, surface, 40_000.0, d0)
            v1 = value_option(spec, surface, 40_000.0, d1)
            expected += qty * (v1.price - v0.price)
    assert row["pnl_gross"] == pytest.approx(expected, rel=1e-9)
    assert row["pnl_net"] == pytest.approx(expected)  # zero costs, constant forward
    assert abs(row["net_vega"]) < 1e-6  # vega neutral
    assert row["vega_60d"] == pytest.approx(1000.0 / 0.01)


def far_vega_total(surface, d0: date, tenor: int) -> float:  # type: ignore[no-untyped-def]
    return sum(
        value_option(
            OptionSpec(40_000.0, d0 + timedelta(days=tenor), cp), surface, 40_000.0, d0
        ).vega  # type: ignore[arg-type]
        for cp in (1, -1)
    )


def far_qty(surface, d0: date) -> float:  # type: ignore[no-untyped-def]
    return 1000.0 / (far_vega_total(surface, d0, 60) * 0.01)


def near_qty(surface, d0: date) -> float:  # type: ignore[no-untyped-def]
    return far_qty(surface, d0) * far_vega_total(surface, d0, 60) / far_vega_total(surface, d0, 30)


def test_costs_strictly_reduce_pnl_and_are_accounted(tmp_path: Path) -> None:
    panel = _panel(tmp_path, constant=True)
    fwd = {d: 40_000.0 for d in panel.dates}
    fc = _fc(panel, 5, _row_scaled(panel, 5, 3, 1.2))
    free = run_sequence(_setup(panel, forwards=fwd), [fc]).daily[0]
    paid = run_sequence(_setup(panel, forwards=fwd, costs=CostsConfig(), spread=0.002), [fc]).daily[
        0
    ]
    assert paid["n_positions"] == 1
    assert paid["pnl_net"] < free["pnl_net"]
    total = paid["exec_cost"] + paid["fee_cost"] + paid["hedge_cost"]
    assert free["pnl_net"] - paid["pnl_net"] == pytest.approx(total)
    assert paid["exec_cost"] > 0.0 and paid["fee_cost"] > 0.0 and paid["hedge_cost"] > 0.0
    optimistic = run_sequence(
        _setup(panel, forwards=fwd, costs=CostsConfig(), scenario="optimistic"), [fc]
    ).daily[0]
    assert optimistic["exec_cost"] == pytest.approx(paid["exec_cost"] * 0.5)


def test_risk_reversal_and_calendar_legs_are_vega_neutral(tmp_path: Path) -> None:
    panel = _panel(tmp_path)
    surface = market_surface(panel, 3)
    d0 = panel.dates[3]
    for s in build_structures(T2Config()):
        legs = build_legs(s, surface, 40_000.0, d0, budget=1000.0, edges=[0.5, 1.0, 1.5])
        vegas = [leg.qty * value_option(leg.spec, surface, 40_000.0, d0).vega for leg in legs]
        assert sum(vegas) == pytest.approx(0.0, abs=1e-6)
        longs = sum(v for v in vegas if v > 0)
        assert longs == pytest.approx(1000.0 / 0.01, rel=1e-9)


def _first_day_result(tmp_path: Path, **kw):  # type: ignore[no-untyped-def]
    panel = _panel(tmp_path, constant=True)
    fwd = {d: 40_000.0 for d in panel.dates}
    dist = kw.pop("dist", 0.0)
    fc = _fc(panel, 5, _row_scaled(panel, 5, 3, 1.2), dist=dist)
    return run_sequence(_setup(panel, forwards=fwd, **kw), [fc])


def test_gates_block_new_trades_and_are_counted(tmp_path: Path) -> None:
    stale = _first_day_result(
        tmp_path / "a", quality={d: {**GOOD_QUALITY, "surface_available": False} for d in
        [START + timedelta(days=i) for i in range(24)]},
    )  # fmt: skip
    assert stale.daily[0]["n_positions"] == 0 and stale.gates["stale_surface"] == 1

    poor = _first_day_result(
        tmp_path / "b", quality={d: {**GOOD_QUALITY, "surface_mean_fit_rmse": 9.0} for d in
        [START + timedelta(days=i) for i in range(24)]},
    )  # fmt: skip
    assert poor.daily[0]["n_positions"] == 0 and poor.gates["poor_surface_quality"] == 1

    far = _first_day_result(tmp_path / "c", dist=50.0)
    assert far.daily[0]["n_positions"] == 0 and far.gates["repair_distance"] == 1

    failed = _first_day_result(tmp_path / "d", dist=None)
    assert failed.gates["repair_failed"] == 1 and failed.daily[0]["n_positions"] == 0


def test_exposure_cap_blocks_entry(tmp_path: Path) -> None:
    res = _first_day_result(tmp_path, th=replace(THRESHOLDS, tenor_vega_cap=10.0))
    assert res.daily[0]["n_positions"] == 0
    assert res.gates["tenor_vega_cap"] == 1
    res = _first_day_result(tmp_path / "g", th=replace(THRESHOLDS, gamma_cap=1.0))
    assert res.gates["gamma_cap"] == 1


def test_dvol_halves_size_and_turnover_cap(tmp_path: Path) -> None:
    res = _first_day_result(tmp_path, th=replace(THRESHOLDS, dvol_halve=0.0))
    assert res.gates["dvol_size_halved"] == 1
    assert res.daily[0]["vega_60d"] == pytest.approx(500.0 / 0.01)

    panel = _panel(tmp_path / "t", constant=True)
    fwd = {d: 40_000.0 for d in panel.dates}
    w = _row_scaled(panel, 5, 3, 1.2)
    w[4] *= 1.1
    t2 = T2Config(calendars=[(30, 60), (60, 90), (14, 30)], rr_tenors=[])
    capped = run_sequence(
        _setup(panel, t2=t2, forwards=fwd, th=replace(THRESHOLDS, max_changes_per_day=1)),
        [_fc(panel, 5, w)],
    )
    assert capped.gates["turnover_cap"] >= 1
    assert capped.daily[0]["n_positions"] <= 1


def test_positions_exit_after_max_hold(tmp_path: Path) -> None:
    panel = _panel(tmp_path, constant=True)
    fwd = {d: 40_000.0 for d in panel.dates}
    fcs = [_fc(panel, i, _row_scaled(panel, i, 3, 1.2)) for i in range(5, 15)]
    res = run_sequence(_setup(panel, forwards=fwd), fcs)
    held = [r["n_positions"] for r in res.daily]
    assert max(held) == 1
    assert all(r["changes"] <= 2 for r in res.daily)  # at most exit + re-entry
    assert res.daily[-1]["n_positions"] == 1  # marked before the forced final liquidation


def test_kill_switch_unit_and_engine(tmp_path: Path) -> None:
    ks = KillSwitch(limit=100.0)
    assert not ks.update(50.0)
    assert not ks.update(-100.0)  # drawdown exactly at the limit
    assert ks.update(-1.0) and ks.halted

    th = replace(THRESHOLDS, capital=1.0, kill_drawdown_frac=1e-9)
    panel = _panel(tmp_path, constant=True)
    fwd = {d: 40_000.0 for d in panel.dates}
    fcs = [_fc(panel, i, _row_scaled(panel, i, 3, 1.3)) for i in range(5, 12)]
    res = run_sequence(_setup(panel, forwards=fwd, th=th, costs=CostsConfig(), spread=0.01), fcs)
    assert res.gates["kill_switch"] >= 1
    assert res.daily[-1]["n_positions"] == 0


def test_fit_thresholds_use_train_and_validation_only(tmp_path: Path) -> None:
    import polars as pl  # noqa: PLC0415

    frame = pl.DataFrame(
        {
            "snap_date": [date(2024, 1, d) for d in range(1, 11)],
            "surface_mean_fit_rmse": [0.01] * 5 + [9.0] * 5,
            "surface_min_slice_n_obs": [30] * 5 + [1] * 5,
        }
    )
    train = [date(2024, 1, d) for d in range(1, 6)]
    th = fit_thresholds(
        RiskConfig(), vega_budget=1000.0, n_structures=8, quality=frame, train_dates=train,
        validation_repair_distances=[1.0, 2.0, 3.0], dvol_halve=0.6,
    )  # fmt: skip
    assert th.rmse_max == pytest.approx(0.01) and th.min_n_floor == pytest.approx(30.0)
    assert th.repair_distance_max == pytest.approx(np.quantile([1, 2, 3], 0.95))
    assert th.capital == pytest.approx(8 * 1000.0 * 50.0)
    assert day_gates(th, GOOD_QUALITY, 0.5) == ["poor_surface_quality"]
    assert exposure_breach(th, Exposure(net_vega=1e9)) == "net_vega_cap"
    assert len(TENORS) == 6 and StructureDef("x", "rr", (14,), 1.0).name == "x"
