"""Normalized atomic-error and significance records for M6 artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

from volguard.datasets.types import Split
from volguard.evaluation.dm import DMResult
from volguard.models.types import ForecastBatch, ForecastVariant

ErrorDomain = Literal["w", "iv"]
ErrorSample = Literal["full", "repair_paired"]
SignificanceScope = Literal["overall", "cell"]


@dataclass(frozen=True, slots=True)
class AtomicErrorRecord:
    """One persistable cell error and weight used by metric aggregation."""

    model_id: str
    fold_id: int
    split: Split
    variant: ForecastVariant
    target_date: date
    tenor_index: int
    moneyness_index: int
    domain: ErrorDomain
    weight_scheme: str
    sample: ErrorSample
    squared_error: float
    absolute_error: float
    weight: float


@dataclass(frozen=True, slots=True)
class SignificanceRecord:
    """A persistable DM/HLN result, including optional BH cell adjustment."""

    model_id: str
    fold_id: int | None
    split: Split
    variant: ForecastVariant
    sample: ErrorSample
    scope: SignificanceScope
    scope_key: str | None
    statistic: float
    p_value: float
    p_value_bh: float | None
    mean_loss_diff: float
    n: int
    lag: int
    hln_correction: bool


def significance_record(
    batch: ForecastBatch,
    split: Split,
    variant: Literal["raw", "repaired"],
    sample: ErrorSample,
    scope: SignificanceScope,
    scope_key: str | None,
    result: DMResult,
    p_value_bh: float | None = None,
) -> SignificanceRecord:
    """Build a persistable significance record for one forecast batch."""
    return SignificanceRecord(
        model_id=batch.model_id,
        fold_id=batch.fold_id,
        split=split,
        variant=variant,
        sample=sample,
        scope=scope,
        scope_key=scope_key,
        statistic=result.statistic,
        p_value=result.p_value,
        p_value_bh=p_value_bh,
        mean_loss_diff=result.mean_loss_diff,
        n=result.n,
        lag=result.lag,
        hln_correction=result.hln_correction,
    )
