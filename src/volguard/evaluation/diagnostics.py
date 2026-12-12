"""Arbitrage / repair / pre-floor diagnostic rows with explicit denominators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from volguard.datasets.types import Split
from volguard.features.surface_quality import SurfaceDomainQuality
from volguard.models.types import ForecastBatch

DiagKind = Literal[
    "butterfly",
    "vertical",
    "calendar",
    "pre_floor_negative",
    "repair_failure",
    "repair_distance_l2",
    "repair_distance_linf",
    "repair_coverage",
    "invalid_geometry",
]


@dataclass(frozen=True, slots=True)
class DiagnosticRecord:
    """One diagnostic with an explicit count or magnitude and denominator."""

    model_id: str
    fold_id: int | None
    split: str
    variant: str
    kind: DiagKind
    value: float
    numerator: float
    denominator: float
    scope_key: str | None = None


def _arb_diagnostics(
    batch: ForecastBatch,
    split: Split,
    variant: Literal["raw", "repaired"],
    reports: list[SurfaceDomainQuality],
    calendar_points: int,
) -> list[DiagnosticRecord]:
    """Aggregate incidence, opportunity rates, and magnitudes without conflating them."""
    if not reports:
        return []
    opportunities = {
        "butterfly": 6 * (9 - 2),
        "vertical": 6 * (9 - 1),
        "calendar": (6 - 1) * calendar_points,
    }
    rows: list[DiagnosticRecord] = []
    for kind in ("butterfly", "vertical", "calendar"):
        counts = [int(getattr(report, f"{kind}_violations")) for report in reports]
        maxima = [float(getattr(report, f"max_{kind}_magnitude")) for report in reports]
        integrated = [float(getattr(report, f"integrated_{kind}_magnitude")) for report in reports]
        count_sum = sum(counts)
        denominator = opportunities[kind] * len(reports)
        incidence = sum(count > 0 for count in counts)
        for scope_key, value, numerator, denom in (
            ("violation_rate", count_sum / denominator, float(count_sum), float(denominator)),
            ("surface_incidence", incidence / len(reports), float(incidence), float(len(reports))),
            ("max_magnitude", max(maxima), max(maxima), 1.0),
            (
                "integrated_magnitude",
                float(np.mean(integrated)),
                float(np.sum(integrated)),
                float(len(reports)),
            ),
        ):
            rows.append(
                DiagnosticRecord(
                    model_id=batch.model_id,
                    fold_id=batch.fold_id,
                    split=split,
                    variant=variant,
                    kind=kind,  # type: ignore[arg-type]
                    value=value,
                    numerator=numerator,
                    denominator=denom,
                    scope_key=scope_key,
                )
            )
    return rows


def build_split_diagnostics(
    batch: ForecastBatch,
    split: Split,
    *,
    n_days: int,
    calendar_points: int,
    raw_arb: list[SurfaceDomainQuality],
    repaired_arb: list[SurfaceDomainQuality],
    pre_floor_neg: int,
    repair_fail: int,
    repair_ok: int,
    dist_l2: list[float],
    dist_linf: list[float],
    invalid_geometry: int,
) -> list[DiagnosticRecord]:
    """Build complete split diagnostics with explicit, meaningful denominators."""
    if n_days <= 0:
        raise ValueError("n_days must be positive")
    rows = _arb_diagnostics(batch, split, "raw", raw_arb, calendar_points)
    rows.extend(_arb_diagnostics(batch, split, "repaired", repaired_arb, calendar_points))
    rows.extend(
        (
            DiagnosticRecord(
                model_id=batch.model_id,
                fold_id=batch.fold_id,
                split=split,
                variant="raw",
                kind="pre_floor_negative",
                value=pre_floor_neg / (n_days * 54),
                numerator=float(pre_floor_neg),
                denominator=float(n_days * 54),
            ),
            DiagnosticRecord(
                model_id=batch.model_id,
                fold_id=batch.fold_id,
                split=split,
                variant="repaired",
                kind="repair_failure",
                value=repair_fail / n_days,
                numerator=float(repair_fail),
                denominator=float(n_days),
            ),
            DiagnosticRecord(
                model_id=batch.model_id,
                fold_id=batch.fold_id,
                split=split,
                variant="repaired",
                kind="repair_coverage",
                value=repair_ok / n_days,
                numerator=float(repair_ok),
                denominator=float(n_days),
            ),
            DiagnosticRecord(
                model_id=batch.model_id,
                fold_id=batch.fold_id,
                split=split,
                variant="raw",
                kind="invalid_geometry",
                value=invalid_geometry / n_days,
                numerator=float(invalid_geometry),
                denominator=float(n_days),
            ),
        )
    )
    for kind, values in (("repair_distance_l2", dist_l2), ("repair_distance_linf", dist_linf)):
        if values:
            rows.append(
                DiagnosticRecord(
                    model_id=batch.model_id,
                    fold_id=batch.fold_id,
                    split=split,
                    variant="repaired",
                    kind=kind,  # type: ignore[arg-type]
                    value=float(np.mean(values)),
                    numerator=float(np.sum(values)),
                    denominator=float(len(values)),
                )
            )
    return rows
