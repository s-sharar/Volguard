from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from m8_support import synthetic_forwards, write_panel
from volguard.backtest.hedging import make_straddle, run_t1, straddle_value, summarise_t1
from volguard.backtest.market import market_surface
from volguard.backtest.types import DayForecast, FoldStats
from volguard.models.inputs import load_eval_panel


def _forecasts(panel, *, perfect: bool, scale: float = 1.0) -> list[DayForecast]:  # type: ignore[no-untyped-def]
    out = []
    for i in range(5, 20):
        w = panel.grid_w[i + 1] if perfect else panel.grid_w[i] * scale
        out.append(
            DayForecast(
                model_id="m", fold_id=0, split="test",
                issue_date=panel.dates[i], target_date=panel.dates[i + 1],
                issue_index=i, target_index=i + 1,
                raw_w=np.asarray(w), repaired_w=np.asarray(w), repair_distance_l2=0.0,
            )
        )  # fmt: skip
    return out


def _run(tmp_path: Path, **kw):  # type: ignore[no-untyped-def]
    panel = load_eval_panel(write_panel(tmp_path))
    stats = {0: FoldStats(0, 0.47, 0.5, 0.52)}
    daily = run_t1(
        panel, synthetic_forwards(), _forecasts(panel, **kw), stats, tenor_days=30,
        variants=("raw", "repaired"),
    )  # fmt: skip
    return panel, daily


def test_perfect_foresight_has_zero_attribution_error(tmp_path: Path) -> None:
    _, daily = _run(tmp_path, perfect=True)
    assert daily.height == 30
    assert np.max(np.abs(daily["error_model"].to_numpy())) < 1e-6
    assert np.max(np.abs(daily["error_b0"].to_numpy())) > 1.0  # B0 is not perfect
    summary = [r for r in summarise_t1(daily) if r["scope"] == "pooled"]
    assert summary[0]["skill_mse"] == pytest.approx(1.0)
    assert summary[0]["skill_var"] == pytest.approx(1.0)


def test_b0_forecast_has_zero_skill_and_identical_hedges(tmp_path: Path) -> None:
    _, daily = _run(tmp_path, perfect=False)
    assert np.allclose(daily["error_model"].to_numpy(), daily["error_b0"].to_numpy())
    pooled = next(r for r in summarise_t1(daily) if r["scope"] == "pooled")
    assert pooled["skill_mse"] == pytest.approx(0.0)
    assert np.allclose(
        daily["hedge_pnl_market_delta"].to_numpy(), daily["hedge_pnl_model_delta"].to_numpy()
    )


def test_realised_pnl_identity_for_short_straddle(tmp_path: Path) -> None:
    panel, daily = _run(tmp_path, perfect=True)
    row = daily.row(0, named=True)
    i = panel.dates.index(row["issue_date"])
    fwd = synthetic_forwards()
    book = make_straddle(fwd[panel.dates[i]], panel.dates[i], 30)
    v0 = straddle_value(book, market_surface(panel, i), fwd[panel.dates[i]], panel.dates[i])
    v1 = straddle_value(
        book, market_surface(panel, i + 1), fwd[panel.dates[i + 1]], panel.dates[i + 1]
    )
    expected = -(v1.price - v0.price) + v0.delta * (fwd[panel.dates[i + 1]] - fwd[panel.dates[i]])
    assert row["realised_pnl"] == pytest.approx(expected)
