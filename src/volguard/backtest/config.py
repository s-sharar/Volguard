"""Typed configs for the M8 cost model and backtest (``configs/costs.yaml``, ``backtest.yaml``)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCENARIOS = ("optimistic", "base", "stressed")


class CostsConfig(BaseModel):
    """Spread-table construction, as-of lookup and fee schedule."""

    model_config = ConfigDict(extra="forbid")

    snap_hour_utc: int = 8
    snap_minute_utc: int = 5
    quote_window_minutes: int = Field(default=15, gt=0)
    min_tenor_days: float = 2.0
    max_tenor_days: float = 270.0
    grid_tenors_days: list[float] = Field(default_factory=lambda: [7, 14, 30, 60, 90, 180])
    d_bucket_edges: list[float] = Field(default_factory=lambda: [0.5, 1.0, 1.5])
    asof_free_days: int = Field(default=6, ge=1)
    min_bucket_n: int = Field(default=5, ge=1)
    cost_mult: dict[str, float] = Field(
        default_factory=lambda: {"optimistic": 0.5, "base": 1.0, "stressed": 2.0}
    )
    option_fee_btc: float = Field(default=0.0003, ge=0.0)
    option_fee_cap_frac: float = Field(default=0.125, ge=0.0)
    hedge_fee_frac: float = Field(default=0.0005, ge=0.0)

    @model_validator(mode="after")
    def _check(self) -> CostsConfig:
        if set(self.cost_mult) != set(SCENARIOS):
            raise ValueError(f"cost_mult must define exactly {SCENARIOS}")
        if self.d_bucket_edges != sorted(self.d_bucket_edges):
            raise ValueError("d_bucket_edges must be increasing")
        return self


class T1Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenor_days: int = Field(default=30, gt=0)
    variants: list[str] = Field(default_factory=lambda: ["raw", "repaired"])


class T2Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vega_budget_usd_per_volpt: float = Field(default=1000.0, gt=0.0)
    top_n: int = Field(default=3, ge=1)
    signal_cost_mult: float = Field(default=1.5, gt=0.0)
    max_hold_days: int = Field(default=5, ge=1)
    calendars: list[tuple[int, int]] = Field(
        default_factory=lambda: [(7, 14), (14, 30), (30, 60), (60, 90), (90, 180)]
    )
    rr_tenors: list[int] = Field(default_factory=lambda: [14, 30, 60])
    rr_abs_d: float = Field(default=1.0, gt=0.0)
    execution_lags: list[int] = Field(default_factory=lambda: [0, 1])

    @field_validator("execution_lags")
    @classmethod
    def _check_lags(cls, v: list[int]) -> list[int]:
        if not v or any(lag not in (0, 1) for lag in v):
            raise ValueError("execution_lags must be a non-empty subset of {0, 1}")
        return v


class RiskConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    net_vega_cap_mult: float = Field(default=2.0, gt=0.0)
    tenor_vega_cap_mult: float = Field(default=2.0, gt=0.0)
    gamma_cap_mult: float = Field(default=40.0, gt=0.0)
    max_changes_per_day: int = Field(default=4, ge=1)
    quality_rmse_quantile: float = Field(default=0.95, gt=0.0, lt=1.0)
    quality_min_n_quantile: float = Field(default=0.05, gt=0.0, lt=1.0)
    repair_distance_quantile: float = Field(default=0.95, gt=0.0, lt=1.0)
    dvol_halve_quantile: float = Field(default=0.90, gt=0.0, lt=1.0)
    max_surface_age_s: float = Field(default=21600.0, gt=0.0)
    capital_per_vega_usd: float = Field(default=50.0, gt=0.0)
    kill_drawdown_frac: float = Field(default=0.20, gt=0.0, lt=1.0)


class BacktestConfig(BaseModel):
    """Top-level backtest parameters."""

    model_config = ConfigDict(extra="forbid")

    t1: T1Config = Field(default_factory=T1Config)
    t2: T2Config = Field(default_factory=T2Config)
    risk: RiskConfig = Field(default_factory=RiskConfig)
