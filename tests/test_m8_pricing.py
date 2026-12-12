from __future__ import annotations

import math
from datetime import date
from itertools import pairwise

import numpy as np
import pytest

from m8_support import MONEYNESS, TENORS, synthetic_surface
from volguard.backtest.pricing import OptionSpec, SurfaceView, value_option
from volguard.curate.blackiv import black76_greeks, black76_price

TAUS = np.asarray(TENORS, dtype=float) / 365.0


def _surface() -> SurfaceView:
    w, k = synthetic_surface(0.55, 0.02)
    return SurfaceView(TAUS, k, w)


def test_interpolation_reproduces_grid_nodes() -> None:
    s = _surface()
    for j, tau in enumerate(TAUS):
        for i in range(len(MONEYNESS)):
            assert s.total_variance(float(s.k[j, i]), float(tau)) == pytest.approx(s.w[j, i])


def test_total_variance_monotone_in_tau_on_clean_grid() -> None:
    s = _surface()
    taus = np.linspace(TAUS[0], TAUS[-1], 60)
    for k in (-0.2, 0.0, 0.15):
        w = [s.total_variance(k, float(t)) for t in taus]
        assert all(b >= a - 1e-12 for a, b in pairwise(w))


def test_flat_vol_extrapolation_in_k_and_tau() -> None:
    s = _surface()
    tau = float(TAUS[2])
    edge_iv = s.implied_vol(float(s.k[2, -1]), tau)
    assert s.implied_vol(float(s.k[2, -1]) + 5.0, tau) == pytest.approx(edge_iv)
    # flat vol in tau beyond both ends
    assert s.implied_vol(0.0, 2.0 / 365.0) == pytest.approx(s.implied_vol(0.0, float(TAUS[0])))
    assert s.implied_vol(0.0, 400.0 / 365.0) == pytest.approx(s.implied_vol(0.0, float(TAUS[-1])))


def test_option_value_matches_normalised_black76() -> None:
    s = _surface()
    asof, expiry = date(2024, 1, 1), date(2024, 1, 31)
    forward, strike = 40_000.0, 42_000.0
    tau = 30 / 365.0
    k = math.log(strike / forward)
    sigma = s.implied_vol(k, tau)
    for cp in (1, -1):
        got = value_option(OptionSpec(strike, expiry, cp), s, forward, asof)  # type: ignore[arg-type]
        assert got.price == pytest.approx(
            forward * black76_price(1.0, strike / forward, tau, sigma, cp)
        )  # type: ignore[arg-type]
        g = black76_greeks(1.0, strike / forward, tau, sigma, cp)  # type: ignore[arg-type]
        assert got.delta == pytest.approx(g["delta"])
        assert got.vega == pytest.approx(g["vega"] * forward)


def test_usd_greeks_match_finite_differences() -> None:
    asof, expiry = date(2024, 1, 1), date(2024, 2, 15)
    spec = OptionSpec(40_000.0, expiry, 1)
    f, h = 40_000.0, 1.0
    # the surface lookup depends on k, so compare with a flat surface for a clean delta check
    flat = SurfaceView(
        TAUS, np.tile(np.linspace(-1, 1, 9), (6, 1)), np.tile(0.3**2 * TAUS[:, None], (1, 9))
    )
    up = value_option(spec, flat, f + h, asof).price
    dn = value_option(spec, flat, f - h, asof).price
    assert (up - dn) / (2 * h) == pytest.approx(value_option(spec, flat, f, asof).delta, rel=1e-4)


def test_expired_option_is_intrinsic() -> None:
    s = _surface()
    spec = OptionSpec(39_000.0, date(2024, 1, 1), 1)
    v = value_option(spec, s, 40_000.0, date(2024, 1, 1))
    assert v.price == pytest.approx(1_000.0)
    assert v.vega == 0.0
