"""T2 implementation-lag variant: lag 0 regression and the noise-harvesting diagnostic."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from m8_support import START, synthetic_surface, write_panel
from test_m8_t2 import ZERO, _fc, _panel, _row_scaled, _setup
from volguard.backtest.config import CostsConfig, T2Config
from volguard.backtest.relative_value import SequenceResult, run_sequence
from volguard.models.inputs import EvalPanel, load_eval_panel

N_DAYS = 400
NOISE_SD = 0.05


def _noisy_panel(tmp_path: Path, seed: int = 3) -> tuple[EvalPanel, np.ndarray]:
    """Constant arbitrage-free surface x exp(row noise); returns (panel, noiseless w)."""
    panel = load_eval_panel(write_panel(tmp_path, n=N_DAYS))
    w0, k0 = synthetic_surface(0.55, 0.02)
    rng = np.random.default_rng(seed)
    factors = np.exp(NOISE_SD * rng.normal(size=(N_DAYS, w0.shape[0], 1)))
    grid_w = w0[None] * factors
    grid_k = np.repeat(k0[None], N_DAYS, axis=0)
    return replace(panel, grid_w=grid_w, grid_k=grid_k), w0


def _forwards(n: int = N_DAYS) -> dict:
    return {START + timedelta(days=i): 40_000.0 for i in range(n)}


def _run(panel: EvalPanel, forecasts: list, lag: int, **kw) -> SequenceResult:  # type: ignore[no-untyped-def]
    setup = replace(_setup(panel, forwards=kw.pop("forwards", _forwards()), **kw), lag=lag)
    return run_sequence(setup, forecasts)


def _gross(res: SequenceResult) -> np.ndarray:
    return np.asarray([r["pnl_gross"] for r in res.daily])


def test_lag0_matches_pre_lag_engine(tmp_path: Path) -> None:
    """Totals pinned from the pre-lag engine (git HEAD) on this fixture."""
    panel = _panel(tmp_path)
    fcs = [_fc(panel, i, _row_scaled(panel, i, 3, 1.0 + 0.1 * ((i % 3) - 1))) for i in range(3, 21)]
    res = run_sequence(_setup(panel, costs=CostsConfig(), t2=T2Config()), fcs)
    assert sum(r["pnl_gross"] for r in res.daily) == pytest.approx(PINNED_GROSS, rel=1e-12)
    assert sum(r["pnl_net"] for r in res.daily) == pytest.approx(PINNED_NET, rel=1e-12)
    assert sum(r["changes"] for r in res.daily) == PINNED_CHANGES


PINNED_GROSS = 1278.1509605702274
PINNED_NET = -15326.023113761092
PINNED_CHANGES = 28


def test_noise_harvesting_is_removed_by_lag_one(tmp_path: Path) -> None:
    panel, w0 = _noisy_panel(tmp_path)
    fcs = [_fc(panel, i, w0) for i in range(N_DAYS - 1)]
    t2 = T2Config()
    lag0 = _gross(_run(panel, fcs, 0, costs=ZERO, t2=t2))
    lag1 = _gross(_run(panel, fcs, 1, costs=ZERO, t2=t2))
    se0 = lag0.std(ddof=1) / np.sqrt(lag0.size)
    se1 = lag1.std(ddof=1) / np.sqrt(lag1.size)
    assert lag0.mean() > 5.0 * se0  # an oracle denoiser "earns" by trading the fit noise
    assert abs(lag1.mean()) < 3.0 * se1  # but nothing is tradable with a one-day lag


@pytest.mark.parametrize("lag", [0, 1])
def test_persistence_forecast_with_zero_costs_has_zero_pnl(tmp_path: Path, lag: int) -> None:
    panel, _ = _noisy_panel(tmp_path)
    fcs = [_fc(panel, i, np.array(panel.grid_w[i])) for i in range(60)]
    res = _run(panel, fcs, lag, costs=ZERO, t2=T2Config())
    assert all(r["pnl_net"] == 0.0 and r["n_positions"] == 0 for r in res.daily)


def test_lag1_skips_signals_when_previous_forecast_is_not_consecutive(tmp_path: Path) -> None:
    panel = _panel(tmp_path, constant=True)
    fwd = {d: 40_000.0 for d in panel.dates}
    fcs = [_fc(panel, i, _row_scaled(panel, i, 3, 1.2)) for i in (5, 7)]
    gap = _run(panel, fcs, 1, forwards=fwd)
    assert [r["n_positions"] for r in gap.daily] == [0, 0]
    assert [r["blocked"] for r in gap.daily] == [True, True]
    assert _run(panel, fcs, 0, forwards=fwd).daily[0]["n_positions"] == 1

    consecutive = _run(panel, [_fc(panel, i, _row_scaled(panel, i, 3, 1.2)) for i in (5, 6)], 1,
                       forwards=fwd)  # fmt: skip
    assert [r["blocked"] for r in consecutive.daily] == [True, False]
    assert [r["n_positions"] for r in consecutive.daily] == [0, 1]


def test_lag1_repair_gate_uses_the_signal_forecast(tmp_path: Path) -> None:
    panel = _panel(tmp_path, constant=True)
    fwd = {d: 40_000.0 for d in panel.dates}
    far = _fc(panel, 5, _row_scaled(panel, 5, 3, 1.2), dist=50.0)  # repair distance too large
    ok = _fc(panel, 6, _row_scaled(panel, 6, 3, 1.2), dist=0.0)
    res = _run(panel, [far, ok], 1, forwards=fwd)
    assert res.gates["repair_distance"] == 1
    assert res.daily[1]["n_positions"] == 0
