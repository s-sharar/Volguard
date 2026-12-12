"""Surface lookup ``w(k, tau)`` and USD pricing of synthetic European options (M8).

Pricing is normalised-forward Black-76: ``price = F * c(K/F, sigma)`` with the repo's
``curate.blackiv`` functions. Greeks are converted back to USD by homogeneity
(``delta`` unchanged, ``gamma / F``, ``vega * F``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from volguard.curate.blackiv import CallPut, black76_greeks, black76_price

FloatArray = NDArray[np.float64]
DAYS_PER_YEAR = 365.0
_MIN_TAU = 1e-9


@dataclass(frozen=True, slots=True)
class SurfaceView:
    """A 6x9 native surface: per-tenor strike axis ``k`` and total variance ``w``."""

    taus: FloatArray
    k: FloatArray
    w: FloatArray

    def __post_init__(self) -> None:
        taus = np.asarray(self.taus, dtype=np.float64)
        k = np.asarray(self.k, dtype=np.float64)
        w = np.asarray(self.w, dtype=np.float64)
        if k.shape != w.shape or k.ndim != 2 or taus.shape != (k.shape[0],):  # noqa: PLR2004
            raise ValueError("taus/k/w shapes are inconsistent")
        if np.any(np.diff(taus) <= 0.0):
            raise ValueError("taus must be strictly increasing")
        order = np.argsort(k, axis=1, kind="stable")
        object.__setattr__(self, "taus", taus)
        object.__setattr__(self, "k", np.take_along_axis(k, order, axis=1))
        object.__setattr__(self, "w", np.take_along_axis(w, order, axis=1))

    def w_by_tenor(self, k: float) -> FloatArray:
        """Per-tenor total variance at ``k``: linear in ``k``, flat-IV beyond the row range.

        Within a row ``tau`` is constant, so flat implied vol is flat total variance.
        """
        return np.array(
            [np.interp(k, self.k[j], self.w[j]) for j in range(self.k.shape[0])],
            dtype=np.float64,
        )

    def total_variance(self, k: float, tau: float) -> float:
        """``w(k, tau)``: row interpolation in ``k``, linear-in-tau at fixed ``k``.

        Outside ``[tau_min, tau_max]`` the nearest row's implied vol is held flat.
        """
        rows = self.w_by_tenor(k)
        if tau <= self.taus[0]:
            return float(rows[0] * tau / self.taus[0])
        if tau >= self.taus[-1]:
            return float(rows[-1] * tau / self.taus[-1])
        return float(np.interp(tau, self.taus, rows))

    def implied_vol(self, k: float, tau: float) -> float:
        return math.sqrt(max(self.total_variance(k, tau), 0.0) / tau)


@dataclass(frozen=True, slots=True)
class OptionSpec:
    """Synthetic European option fixed at entry by strike and expiry date."""

    strike: float
    expiry: date
    cp: CallPut

    def tau(self, asof: date) -> float:
        return (self.expiry - asof).days / DAYS_PER_YEAR


@dataclass(frozen=True, slots=True)
class OptionValue:
    """USD price and greeks of one unit (1 BTC notional) of an option."""

    price: float
    delta: float
    gamma: float
    vega: float  # USD per 1.00 of implied vol


def value_option(spec: OptionSpec, surface: SurfaceView, forward: float, asof: date) -> OptionValue:
    """Price ``spec`` on ``surface`` at forward ``forward`` as of ``asof``."""
    if forward <= 0.0 or spec.strike <= 0.0:
        raise ValueError("forward and strike must be positive")
    tau = spec.tau(asof)
    if tau <= _MIN_TAU:
        intrinsic = max(spec.cp * (forward - spec.strike), 0.0)
        in_the_money = spec.cp * (forward - spec.strike) > 0.0
        return OptionValue(intrinsic, float(spec.cp) if in_the_money else 0.0, 0.0, 0.0)
    moneyness = spec.strike / forward
    sigma = surface.implied_vol(math.log(moneyness), tau)
    unit = black76_price(1.0, moneyness, tau, sigma, spec.cp)
    greeks = black76_greeks(1.0, moneyness, tau, sigma, spec.cp)
    return OptionValue(
        price=forward * unit,
        delta=greeks["delta"],
        gamma=greeks["gamma"] / forward,
        vega=greeks["vega"] * forward,
    )
