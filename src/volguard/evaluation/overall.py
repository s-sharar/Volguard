"""Cross-fold evaluation aggregation from persisted atomic errors."""

from __future__ import annotations

from datetime import date

import numpy as np

from volguard.config import EvalConfig
from volguard.evaluation.dm import DMResult, benjamini_hochberg, diebold_mariano
from volguard.evaluation.harness import EvaluationResult
from volguard.evaluation.records import (
    AtomicErrorRecord,
    ErrorSample,
    SignificanceRecord,
    SignificanceScope,
)
from volguard.models.types import ForecastVariant, MetricRecord

AtomKey = tuple[int, date, int, int]
DayKey = tuple[int, date]
Comparison = tuple[ForecastVariant, ErrorSample]
_MIN_DM_OBSERVATIONS = 2


def cross_fold_metric_records(
    evaluations: dict[str, list[EvaluationResult]],
) -> list[MetricRecord]:
    """Pool test-only atomic errors into true cross-fold headline metrics."""
    grouped: dict[tuple[str, str, str, str, str], list[AtomicErrorRecord]] = {}
    for fold_results in evaluations.values():
        for result in fold_results:
            for atom in result.atomic_errors:
                if atom.split != "test":
                    continue
                key = (
                    atom.model_id,
                    atom.variant,
                    atom.sample,
                    atom.domain,
                    atom.weight_scheme,
                )
                grouped.setdefault(key, []).append(atom)

    rows: list[MetricRecord] = []
    for key in sorted(grouped):
        atoms = grouped[key]
        total_weight = sum(atom.weight for atom in atoms)
        if total_weight <= 0.0:
            continue
        mse = sum(atom.squared_error * atom.weight for atom in atoms) / total_weight
        mae = sum(atom.absolute_error * atom.weight for atom in atoms) / total_weight
        exemplar = atoms[0]
        suffix = "" if exemplar.sample == "full" else "_repair_paired"
        for name, value in (("mse", mse), ("rmse", np.sqrt(mse)), ("mae", mae)):
            rows.append(
                MetricRecord(
                    model_id=exemplar.model_id,
                    fold_id=None,
                    split="test",
                    variant=exemplar.variant,
                    scope="overall",
                    metric=f"{name}_{exemplar.domain}{suffix}",
                    value=float(value),
                    n=len(atoms),
                    weight_scheme=exemplar.weight_scheme,
                )
            )
    return rows


def _significance_atom_index(
    evaluations: dict[str, list[EvaluationResult]],
    *,
    model_id: str,
    variant: ForecastVariant,
    sample: ErrorSample,
) -> dict[AtomKey, AtomicErrorRecord]:
    return {
        (atom.fold_id, atom.target_date, atom.tenor_index, atom.moneyness_index): atom
        for result in evaluations.get(model_id, ())
        for atom in result.atomic_errors
        if atom.split == "test"
        and atom.variant == variant
        and atom.sample == sample
        and atom.domain == "w"
        and atom.weight_scheme == "vega"
    }


def _daily_losses(
    shared: set[AtomKey],
    model_atoms: dict[AtomKey, AtomicErrorRecord],
    b0_atoms: dict[AtomKey, AtomicErrorRecord],
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], list[AtomKey]]]:
    model_numerator: dict[DayKey, float] = {}
    b0_numerator: dict[DayKey, float] = {}
    weights: dict[DayKey, float] = {}
    cell_keys: dict[tuple[int, int], list[AtomKey]] = {}
    for atom_key in shared:
        model_atom = model_atoms[atom_key]
        b0_atom = b0_atoms[atom_key]
        day_key = (atom_key[0], atom_key[1])
        model_numerator[day_key] = model_numerator.get(day_key, 0.0) + (
            model_atom.squared_error * model_atom.weight
        )
        b0_numerator[day_key] = b0_numerator.get(day_key, 0.0) + (
            b0_atom.squared_error * model_atom.weight
        )
        weights[day_key] = weights.get(day_key, 0.0) + model_atom.weight
        cell_keys.setdefault((atom_key[2], atom_key[3]), []).append(atom_key)

    ordered = sorted(weights, key=lambda key: (key[1], key[0]))
    valid = [key for key in ordered if weights[key] > 0.0]
    model_daily = np.asarray([model_numerator[key] / weights[key] for key in valid])
    b0_daily = np.asarray([b0_numerator[key] / weights[key] for key in valid])
    return model_daily, b0_daily, cell_keys


def _record(
    *,
    model_id: str,
    variant: ForecastVariant,
    sample: ErrorSample,
    scope: SignificanceScope,
    scope_key: str | None,
    result: DMResult,
    p_value_bh: float | None = None,
) -> SignificanceRecord:
    return SignificanceRecord(
        model_id=model_id,
        fold_id=None,
        split="test",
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


def cross_fold_significance_records(
    evaluations: dict[str, list[EvaluationResult]],
    cfg: EvalConfig,
) -> list[SignificanceRecord]:
    """Run pooled test-only DM/HLN tests against atomically matched B0 losses."""
    rows: list[SignificanceRecord] = []
    comparisons: tuple[Comparison, ...] = (
        ("raw", "full"),
        ("raw", "repair_paired"),
        ("repaired", "repair_paired"),
    )
    benchmark: dict[Comparison, dict[AtomKey, AtomicErrorRecord]] = {
        comparison: _significance_atom_index(
            evaluations,
            model_id="b0",
            variant=comparison[0],
            sample=comparison[1],
        )
        for comparison in comparisons
    }
    for model_id in sorted(model for model in evaluations if model != "b0"):
        for variant, sample in comparisons:
            model_atoms = _significance_atom_index(
                evaluations,
                model_id=model_id,
                variant=variant,
                sample=sample,
            )
            b0_atoms = benchmark[(variant, sample)]
            shared = model_atoms.keys() & b0_atoms.keys()
            if not shared:
                continue
            model_daily, b0_daily, cell_keys = _daily_losses(shared, model_atoms, b0_atoms)
            if model_daily.size >= _MIN_DM_OBSERVATIONS:
                result = diebold_mariano(
                    model_daily,
                    b0_daily,
                    lag=cfg.significance.dm_lag,
                    hln_correction=cfg.significance.hln_correction,
                    two_sided=cfg.significance.two_sided,
                )
                rows.append(
                    _record(
                        model_id=model_id,
                        variant=variant,
                        sample=sample,
                        scope="overall",
                        scope_key=None,
                        result=result,
                    )
                )

            cell_results = []
            for (tenor_index, moneyness_index), keys in sorted(cell_keys.items()):
                ordered = sorted(keys, key=lambda key: (key[1], key[0]))
                if len(ordered) < _MIN_DM_OBSERVATIONS:
                    continue
                result = diebold_mariano(
                    np.asarray([model_atoms[key].squared_error for key in ordered]),
                    np.asarray([b0_atoms[key].squared_error for key in ordered]),
                    lag=cfg.significance.dm_lag,
                    hln_correction=cfg.significance.hln_correction,
                    two_sided=cfg.significance.two_sided,
                )
                cell_results.append((tenor_index, moneyness_index, result))
            adjusted = (
                benjamini_hochberg(
                    np.asarray([result.p_value for _, _, result in cell_results]),
                    alpha=cfg.significance.alpha,
                )
                if cfg.significance.bh_adjust_cells and cell_results
                else None
            )
            for index, (tenor_index, moneyness_index, result) in enumerate(cell_results):
                rows.append(
                    _record(
                        model_id=model_id,
                        variant=variant,
                        sample=sample,
                        scope="cell",
                        scope_key=f"{tenor_index}:{moneyness_index}",
                        result=result,
                        p_value_bh=None if adjusted is None else float(adjusted[index]),
                    )
                )
    return rows
