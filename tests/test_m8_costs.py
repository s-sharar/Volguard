from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from m8_support import TENORS, synthetic_surface
from volguard.backtest.config import CostsConfig
from volguard.backtest.cost_model import (
    SpreadTable,
    d_bucket_of,
    hedge_fee,
    leg_execution_cost,
    option_fee,
    scenario_multiplier,
)
from volguard.backtest.costs import build_costs
from volguard.backtest.pricing import OptionSpec, SurfaceView, value_option
from volguard.backtest.structures import Leg, trade_cost
from volguard.config import DataConfig

CFG = CostsConfig()
SNAP = datetime(2024, 1, 1, 8, 5, tzinfo=UTC)
US = 1_000_000


def _us(ts: datetime) -> int:
    return int(ts.timestamp()) * US


def _quote(
    symbol: str, minutes_before: float, bid_iv, ask_iv, strike: float, mark_iv: float = 50.0
):  # type: ignore[no-untyped-def]
    return {
        "symbol": symbol,
        "timestamp": _us(SNAP) - int(minutes_before * 60 * US),
        "bid_iv": bid_iv,
        "ask_iv": ask_iv,
        "bid_price": 0.010,
        "ask_price": 0.012,
        "mark_iv": mark_iv,
        "underlying_price": 40_000.0,
        "expiration": _us(SNAP + timedelta(days=30)),
        "strike_price": strike,
    }


def _write_tardis(root: Path) -> None:
    atm_width = 0.5 * (30 / 365.0) ** 0.5
    import math  # noqa: PLC0415

    k_d1 = 40_000.0 * math.exp(atm_width)
    k_d2 = 40_000.0 * math.exp(2.1 * atm_width)
    rows = [
        _quote("BTC-31JAN24-40000-C", 12, 40.0, 60.0, 40_000.0),  # superseded by later quote
        _quote("BTC-31JAN24-40000-C", 3, 49.0, 51.0, 40_000.0),
        _quote("BTC-31JAN24-45000-C", 2, 50.0, 54.0, k_d1),
        _quote("BTC-31JAN24-60000-C", 1, 50.0, 56.0, k_d2),
        _quote("BTC-31JAN24-41000-C", 1, 55.0, 50.0, 41_000.0),  # ask < bid -> invalid
        _quote("BTC-31JAN24-42000-C", 1, None, 50.0, 42_000.0),  # one-sided -> invalid
        _quote("BTC-31JAN24-43000-C", 20, 50.0, 52.0, 43_000.0),  # outside the window
        _quote("ETH-31JAN24-40000-C", 1, 49.0, 51.0, 40_000.0),  # not BTC
        {**_quote("BTC-31JAN24-44000-C", -2, 50.0, 52.0, 44_000.0)},  # after the snap
    ]
    path = root / "tardis_chain" / "date=2024-01-01" / "part.parquet"
    path.parent.mkdir(parents=True)
    pl.DataFrame(rows).write_parquet(path)


def test_build_costs_takes_last_btc_quote_in_window(tmp_path: Path) -> None:
    _write_tardis(tmp_path / "raw")
    data_cfg = DataConfig(raw_dir=tmp_path / "raw", curated_dir=tmp_path / "curated")
    table, reports = build_costs(data_cfg, CFG)
    assert len(reports) == 1
    assert (tmp_path / "curated" / "spreads" / "part.parquet").exists()
    got = {(r["tenor_days"], r["d_bucket"]): r for r in table.iter_rows(named=True)}
    assert set(got) == {(30.0, 0), (30.0, 2), (30.0, 3)}
    assert got[(30.0, 0)]["spread_iv_median"] == pytest.approx(0.02)  # last quote, not 0.20
    assert got[(30.0, 2)]["spread_iv_median"] == pytest.approx(0.04)
    assert got[(30.0, 3)]["spread_iv_median"] == pytest.approx(0.06)
    assert got[(30.0, 0)]["spread_btc_median"] == pytest.approx(0.002)
    assert all(r["n"] == 1 for r in got.values())


def test_d_bucket_edges() -> None:
    edges = CFG.d_bucket_edges
    assert [d_bucket_of(x, edges) for x in (0.0, 0.49, 0.5, 0.99, 1.0, 1.49, 1.5, 9.0)] == [
        0, 0, 1, 1, 2, 2, 3, 3,
    ]  # fmt: skip


def _table(days_values: dict[date, float], n: int = 20, tenor: float = 30.0) -> SpreadTable:
    rows = [
        {"date": d, "tenor_days": tenor, "d_bucket": 0, "spread_iv_median": v,
         "spread_iv_p75": v, "spread_btc_median": 0.0, "n": n}
        for d, v in days_values.items()
    ]  # fmt: skip
    return SpreadTable(pl.DataFrame(rows), CFG)


def test_asof_lookup_never_uses_a_later_free_day() -> None:
    table = _table({date(2023, 1, 1): 0.01, date(2023, 2, 1): 0.02, date(2023, 3, 1): 99.0})
    assert table.lookup(date(2022, 12, 31), 30.0, 0) is None
    assert table.lookup(date(2023, 1, 1), 30.0, 0) == pytest.approx(0.01)
    assert table.lookup(date(2023, 2, 15), 30.0, 0) == pytest.approx(0.015)  # median of two
    assert table.lookup(date(2023, 2, 28), 30.0, 0) == pytest.approx(0.015)
    assert table.window_days(date(2023, 2, 28)) == [date(2023, 1, 1), date(2023, 2, 1)]


def test_asof_window_is_the_last_six_free_days() -> None:
    days = {date(2023, m, 1): 0.01 * m for m in range(1, 10)}
    table = _table(days)
    assert table.window_days(date(2023, 9, 30)) == [date(2023, m, 1) for m in range(4, 10)]
    assert table.lookup(date(2023, 9, 30), 30.0, 0) == pytest.approx(0.065)


def test_small_buckets_fall_back_to_nearest_tenor() -> None:
    rows = [
        {"date": date(2023, 1, 1), "tenor_days": t, "d_bucket": 0, "spread_iv_median": v,
         "spread_iv_p75": v, "spread_btc_median": 0.0, "n": n}
        for t, v, n in ((30.0, 0.5, 2), (60.0, 0.03, 50), (14.0, 0.01, 50))
    ]  # fmt: skip
    table = SpreadTable(pl.DataFrame(rows), CFG)
    # 30d has n=2 < 5 -> nearest tenor with enough quotes (14d and 60d: 14d is 16 away, 60d 30)
    assert table.lookup(date(2023, 1, 5), 30.0, 0) == pytest.approx(0.01)


def test_execution_cost_fee_and_scenarios() -> None:
    assert leg_execution_cost(1000.0, -2.0, 0.02, 1.0) == pytest.approx(20.0)
    assert leg_execution_cost(1000.0, 2.0, 0.02, 0.0) == 0.0
    assert option_fee(CFG, 10_000.0, 40_000.0, 1.0) == pytest.approx(12.0)  # 0.0003 BTC
    assert option_fee(CFG, 50.0, 40_000.0, 1.0) == pytest.approx(6.25)  # 12.5% premium cap
    assert hedge_fee(CFG, -1_000_000.0) == pytest.approx(500.0)
    assert scenario_multiplier(CFG, "optimistic", stressed_day=True) == 0.5
    assert scenario_multiplier(CFG, "stressed", stressed_day=False) == 1.0
    assert scenario_multiplier(CFG, "stressed", stressed_day=True) == 2.0


def test_exit_cost_uses_the_remaining_tenor_and_current_moneyness() -> None:
    w, k = synthetic_surface(0.55, 0.0)
    surface = SurfaceView(np.asarray(TENORS, dtype=float) / 365.0, k, w)
    rows = [
        {"date": date(2024, 1, 1), "tenor_days": t, "d_bucket": b, "spread_iv_median": v,
         "spread_iv_p75": v, "spread_btc_median": 0.0, "n": 20}
        for t, b, v in ((7.0, 0, 0.10), (14.0, 0, 0.01), (7.0, 3, 0.40), (14.0, 3, 0.04))
    ]  # fmt: skip
    table = SpreadTable(pl.DataFrame(rows), CFG)
    entry, forward = date(2024, 1, 2), 40_000.0
    leg = Leg(OptionSpec(forward, entry + timedelta(days=14), 1), 1.0, 14, 0)

    def spread_used(asof: date, fwd: float) -> float:
        cost = trade_cost((leg,), surface, fwd, asof, table=table, costs=CFG, mult=1.0)
        assert cost is not None
        vega = value_option(leg.spec, surface, fwd, asof).vega
        return cost[0] / (0.5 * abs(vega))

    later = entry + timedelta(days=7)
    assert spread_used(entry, forward) == pytest.approx(0.01)  # entry: stored 14d ATM bucket
    assert spread_used(later, forward) == pytest.approx(0.10)  # 7 days left -> 7d bucket
    assert spread_used(later, forward * 2.0) == pytest.approx(0.40)  # moved to the |d|>=1.5 wing
