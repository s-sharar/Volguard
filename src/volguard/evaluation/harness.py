from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from volguard.config import EvalConfig
from volguard.datasets.types import Split
from volguard.evaluation.diagnostics import DiagnosticRecord, build_split_diagnostics
from volguard.evaluation.dm import DMResult, benjamini_hochberg, diebold_mariano
from volguard.evaluation.metrics import (
    aggregate_from_atomic,
    cell_abs_errors,
    cell_squared_errors,
    skill_score,
    weighted_surface_loss,
)
from volguard.evaluation.records import (
    AtomicErrorRecord,
    ErrorSample,
    SignificanceRecord,
    significance_record,
)
from volguard.evaluation.regimes import RegimeLabel, label_regime
from volguard.evaluation.weights import (
    metric_schemes,
    metric_weights,
    total_variance_to_iv,
    vega_weights_for_target,
)
from volguard.features.surface_quality import SurfaceDomainQuality, check_model_grid
from volguard.models.fold_runner import FoldContext
from volguard.models.types import ForecastBatch, ForecastRecord, MetricRecord
from volguard.surface.repair import (
    RepairConvergenceError,
    RepairResult,
    forecast_geometry_k,
    repair_surface_native,
)

FloatArray = NDArray[np.float64]
RepairStatus = Literal["ok", "failed", "skipped"]
AtomKey = tuple[str, str, str, str]  # variant, scheme, domain, sample
_MIN_DM_OBSERVATIONS = 2


@dataclass(frozen=True, slots=True)
class DayEvaluation:
    """Per-day raw (and optional repaired) evaluation payload."""

    record: ForecastRecord
    target_w: FloatArray
    target_iv: FloatArray
    pred_iv: FloatArray
    regime: RegimeLabel
    daily_mse_w_vega: float
    daily_mse_iv_vega: float
    repaired_w: FloatArray | None
    repaired_iv: FloatArray | None
    repair_status: RepairStatus
    repair_distance_l2: float | None
    repair_distance_linf: float | None
    pre_floor_negative_count: int
    pre_floor_min: float


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Full evaluation for one model fold (optionally vs B0)."""

    model_id: str
    fold_id: int
    days: tuple[DayEvaluation, ...]
    metrics: tuple[MetricRecord, ...]
    diagnostics: tuple[DiagnosticRecord, ...]
    atomic_errors: tuple[AtomicErrorRecord, ...] = ()
    significance: tuple[SignificanceRecord, ...] = ()
    dm_vs_b0: tuple[DMResult, ...] = ()
    cell_dm_pvalues: FloatArray | None = None
    cell_dm_pvalues_bh: FloatArray | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class _SplitAccumulator:
    atom_sq: dict[AtomKey, list[FloatArray]] = field(default_factory=dict)
    atom_abs: dict[AtomKey, list[FloatArray]] = field(default_factory=dict)
    atom_w: dict[AtomKey, list[FloatArray]] = field(default_factory=dict)
    atomic_errors: list[AtomicErrorRecord] = field(default_factory=list)
    daily_model_mse: list[float] = field(default_factory=list)
    daily_b0_mse: list[float] = field(default_factory=list)
    cell_loss_model: list[FloatArray] = field(default_factory=list)
    cell_loss_b0: list[FloatArray] = field(default_factory=list)
    skill_weights: list[FloatArray] = field(default_factory=list)
    daily_model_mse_raw_paired: list[float] = field(default_factory=list)
    daily_b0_mse_raw_paired: list[float] = field(default_factory=list)
    cell_loss_model_raw_paired: list[FloatArray] = field(default_factory=list)
    cell_loss_b0_raw_paired: list[FloatArray] = field(default_factory=list)
    skill_weights_raw_paired: list[FloatArray] = field(default_factory=list)
    daily_model_mse_rep: list[float] = field(default_factory=list)
    daily_b0_mse_rep: list[float] = field(default_factory=list)
    cell_loss_model_rep: list[FloatArray] = field(default_factory=list)
    cell_loss_b0_rep: list[FloatArray] = field(default_factory=list)
    skill_weights_rep: list[FloatArray] = field(default_factory=list)
    repair_fail: int = 0
    repair_ok: int = 0
    pre_floor_neg: int = 0
    dist_l2: list[float] = field(default_factory=list)
    dist_linf: list[float] = field(default_factory=list)
    raw_arb: list[SurfaceDomainQuality] = field(default_factory=list)
    repaired_arb: list[SurfaceDomainQuality] = field(default_factory=list)
    invalid_geometry: int = 0


def _forecast_k(ctx: FoldContext, w: FloatArray) -> FloatArray:
    return forecast_geometry_k(np.asarray(ctx.grid_spec.moneyness, dtype=np.float64), w)


def _try_repair(
    ctx: FoldContext,
    record: ForecastRecord,
    cfg: EvalConfig,
) -> tuple[FloatArray | None, RepairStatus, float | None, float | None]:
    try:
        result: RepairResult = repair_surface_native(
            _forecast_k(ctx, record.raw_w),
            record.raw_w,
            ctx.taus,
            max_iter=cfg.repair.max_iter,
            move_tol=cfg.repair.move_tol,
            calendar_points=cfg.repair.calendar_points,
            eps=cfg.repair.eps,
        )
        return (
            result.repaired_w,
            "ok",
            result.repair_distance_l2,
            result.repair_distance_linf,
        )
    except (RepairConvergenceError, ValueError):
        return None, "failed", None, None


def _append_atoms(
    acc: _SplitAccumulator,
    *,
    record: ForecastRecord,
    variant: Literal["raw", "repaired"],
    sample: Literal["full", "repair_paired"],
    schemes: tuple[str, ...],
    reliability: FloatArray,
    target_k: FloatArray,
    target_w: FloatArray,
    target_iv: FloatArray,
    pred_w: FloatArray,
    pred_iv: FloatArray,
    taus: FloatArray,
) -> None:
    for scheme in schemes:
        weights = metric_weights(
            scheme=scheme,
            reliability=reliability,
            k_grid=target_k,
            w_grid=target_w,
            taus=taus,
        )
        for domain, pred, actual in (("w", pred_w, target_w), ("iv", pred_iv, target_iv)):
            squared = cell_squared_errors(pred, actual)
            absolute = cell_abs_errors(pred, actual)
            key: AtomKey = (variant, scheme, domain, sample)
            acc.atom_sq.setdefault(key, []).append(squared)
            acc.atom_abs.setdefault(key, []).append(absolute)
            acc.atom_w.setdefault(key, []).append(weights)
            for tenor_index, moneyness_index in np.ndindex(squared.shape):
                acc.atomic_errors.append(
                    AtomicErrorRecord(
                        model_id=record.model_id,
                        fold_id=record.fold_id,
                        split=record.split,
                        variant=variant,
                        target_date=record.target_date,
                        tenor_index=tenor_index,
                        moneyness_index=moneyness_index,
                        domain=domain,  # type: ignore[arg-type]
                        weight_scheme=scheme,
                        sample=sample,
                        squared_error=float(squared[tenor_index, moneyness_index]),
                        absolute_error=float(absolute[tenor_index, moneyness_index]),
                        weight=float(weights[tenor_index, moneyness_index]),
                    )
                )


def _check_arbitrage(
    ctx: FoldContext,
    forecast_k: FloatArray,
    w_grid: FloatArray,
    cfg: EvalConfig,
) -> SurfaceDomainQuality:
    return check_model_grid(
        forecast_k,
        w_grid,
        ctx.taus,
        calendar_points=cfg.repair.calendar_points,
        eps=cfg.repair.eps,
    )


def _raw_day_forecast(day: DayEvaluation) -> FloatArray:
    return day.record.raw_w


def _repaired_day_forecast(day: DayEvaluation) -> FloatArray:
    if day.repaired_w is None:
        raise ValueError("repaired forecast requested for a repair-failure day")
    return day.repaired_w


def _evaluate_one_day(  # noqa: PLR0915 - coordinates one atomic day evaluation
    record: ForecastRecord,
    ctx: FoldContext,
    *,
    cfg: EvalConfig,
    schemes: tuple[str, ...],
    b0_by_target: dict,
    b0_repaired: dict,
    apply_repair: bool,
    acc: _SplitAccumulator,
) -> DayEvaluation:
    target_idx = ctx.dates.index(record.target_date)
    target_w = ctx.grid_w[target_idx]
    target_k = ctx.grid_k[target_idx]
    reliability = ctx.reliability[target_idx]
    target_iv = total_variance_to_iv(target_w, ctx.taus)
    pred_iv = total_variance_to_iv(record.raw_w, ctx.taus)
    regime = label_regime(float(ctx.dvol[target_idx]), ctx.dvol_stress_threshold)

    repaired_w = repaired_iv = None
    repair_status: RepairStatus = "skipped"
    dist_l2_v = dist_linf_v = None
    if apply_repair:
        repaired_w, repair_status, dist_l2_v, dist_linf_v = _try_repair(ctx, record, cfg)
        if repair_status == "ok" and repaired_w is not None:
            acc.repair_ok += 1
            repaired_iv = total_variance_to_iv(repaired_w, ctx.taus)
            if dist_l2_v is not None:
                acc.dist_l2.append(dist_l2_v)
            if dist_linf_v is not None:
                acc.dist_linf.append(dist_linf_v)
        elif repair_status == "failed":
            acc.repair_fail += 1

    acc.pre_floor_neg += record.pre_floor_negative_count
    try:
        forecast_k = _forecast_k(ctx, record.raw_w)
        acc.raw_arb.append(_check_arbitrage(ctx, forecast_k, record.raw_w, cfg))
        if repaired_w is not None:
            acc.repaired_arb.append(_check_arbitrage(ctx, forecast_k, repaired_w, cfg))
    except ValueError:
        acc.invalid_geometry += 1

    vega_w = vega_weights_for_target(ctx, target_idx, target_w)
    loss_w = weighted_surface_loss(record.raw_w, target_w, vega_w)
    loss_iv = weighted_surface_loss(pred_iv, target_iv, vega_w)
    if record.target_date in b0_by_target:
        b0_rec = b0_by_target[record.target_date]
        acc.daily_model_mse.append(loss_w.mse)
        acc.daily_b0_mse.append(weighted_surface_loss(b0_rec.raw_w, target_w, vega_w).mse)
        acc.cell_loss_model.append(cell_squared_errors(record.raw_w, target_w))
        acc.cell_loss_b0.append(cell_squared_errors(b0_rec.raw_w, target_w))
        acc.skill_weights.append(vega_w)

    _append_atoms(
        acc,
        record=record,
        variant="raw",
        sample="full",
        schemes=schemes,
        reliability=reliability,
        target_k=target_k,
        target_w=target_w,
        target_iv=target_iv,
        pred_w=record.raw_w,
        pred_iv=pred_iv,
        taus=ctx.taus,
    )
    if repaired_w is not None and repaired_iv is not None:
        for variant, pred_w, pred_iv_value in (
            ("raw", record.raw_w, pred_iv),
            ("repaired", repaired_w, repaired_iv),
        ):
            _append_atoms(
                acc,
                record=record,
                variant=variant,  # type: ignore[arg-type]
                sample="repair_paired",
                schemes=schemes,
                reliability=reliability,
                target_k=target_k,
                target_w=target_w,
                target_iv=target_iv,
                pred_w=pred_w,
                pred_iv=pred_iv_value,
                taus=ctx.taus,
            )
        if record.target_date in b0_repaired:
            b0_rep_w = b0_repaired[record.target_date]
            b0_raw_w = b0_by_target[record.target_date].raw_w
            acc.daily_model_mse_raw_paired.append(loss_w.mse)
            acc.daily_b0_mse_raw_paired.append(
                weighted_surface_loss(b0_raw_w, target_w, vega_w).mse
            )
            acc.cell_loss_model_raw_paired.append(cell_squared_errors(record.raw_w, target_w))
            acc.cell_loss_b0_raw_paired.append(cell_squared_errors(b0_raw_w, target_w))
            acc.skill_weights_raw_paired.append(vega_w)
            acc.daily_model_mse_rep.append(weighted_surface_loss(repaired_w, target_w, vega_w).mse)
            acc.daily_b0_mse_rep.append(weighted_surface_loss(b0_rep_w, target_w, vega_w).mse)
            acc.cell_loss_model_rep.append(cell_squared_errors(repaired_w, target_w))
            acc.cell_loss_b0_rep.append(cell_squared_errors(b0_rep_w, target_w))
            acc.skill_weights_rep.append(vega_w)

    return DayEvaluation(
        record=record,
        target_w=target_w,
        target_iv=target_iv,
        pred_iv=pred_iv,
        regime=regime,
        daily_mse_w_vega=loss_w.mse,
        daily_mse_iv_vega=loss_iv.mse,
        repaired_w=repaired_w,
        repaired_iv=repaired_iv,
        repair_status=repair_status,
        repair_distance_l2=dist_l2_v,
        repair_distance_linf=dist_linf_v,
        pre_floor_negative_count=record.pre_floor_negative_count,
        pre_floor_min=record.pre_floor_min,
    )


def _metric_row(
    batch: ForecastBatch,
    split: Split,
    *,
    variant: Literal["raw", "repaired"],
    scope: Literal["overall", "fold", "tenor", "moneyness", "cell", "regime"],
    metric: str,
    value: float,
    n: int,
    weight_scheme: str,
    scope_key: str | None = None,
) -> MetricRecord:
    return MetricRecord(
        model_id=batch.model_id,
        fold_id=batch.fold_id,
        split=split,
        variant=variant,
        scope=scope,
        metric=metric,
        value=value,
        n=n,
        weight_scheme=weight_scheme,
        scope_key=scope_key,
    )


def _overall_metrics(
    batch: ForecastBatch,
    split: Split,
    acc: _SplitAccumulator,
) -> list[MetricRecord]:
    rows: list[MetricRecord] = []
    for (variant, scheme, domain, sample), sq_list in acc.atom_sq.items():
        agg = aggregate_from_atomic(
            np.stack(sq_list),
            np.stack(acc.atom_abs[(variant, scheme, domain, sample)]),
            np.stack(acc.atom_w[(variant, scheme, domain, sample)]),
        )
        suffix = "" if sample == "full" else "_repair_paired"
        for name, value in (("mse", agg.mse), ("rmse", agg.rmse), ("mae", agg.mae)):
            rows.append(
                _metric_row(
                    batch,
                    split,
                    variant=variant,  # type: ignore[arg-type]
                    scope="overall",
                    metric=f"{name}_{domain}{suffix}",
                    value=value,
                    n=agg.n_cells,
                    weight_scheme=scheme,
                )
            )
    return rows


def _regime_metrics(
    batch: ForecastBatch,
    split: Split,
    days: list[DayEvaluation],
    ctx: FoldContext,
    b0_by_target: dict,
    b0_repaired: dict,
) -> list[MetricRecord]:
    rows: list[MetricRecord] = []
    for regime_name in ("calm", "stress", "unknown"):
        subset = [day for day in days if day.regime == regime_name]
        if not subset:
            continue
        repair_days = [day for day in subset if day.repaired_w is not None]
        variants = (
            ("raw", "mse_w", subset, _raw_day_forecast),
            ("raw", "mse_w_repair_paired", repair_days, _raw_day_forecast),
            ("repaired", "mse_w_repair_paired", repair_days, _repaired_day_forecast),
        )
        for variant, metric_name, variant_days, forecast in variants:
            if not variant_days:
                continue
            squared = np.stack(
                [cell_squared_errors(forecast(day), day.target_w) for day in variant_days]
            )
            weights = np.stack(
                [
                    vega_weights_for_target(
                        ctx, ctx.dates.index(day.record.target_date), day.target_w
                    )
                    for day in variant_days
                ]
            )
            aggregate = aggregate_from_atomic(squared, np.sqrt(squared), weights)
            rows.append(
                _metric_row(
                    batch,
                    split,
                    variant=variant,  # type: ignore[arg-type]
                    scope="regime",
                    metric=metric_name,
                    value=aggregate.mse,
                    n=aggregate.n_cells,
                    weight_scheme="vega",
                    scope_key=regime_name,
                )
            )

        comparisons = (
            (
                "raw",
                "full",
                [day for day in subset if day.record.target_date in b0_by_target],
                _raw_day_forecast,
                lambda day: b0_by_target[day.record.target_date].raw_w,
            ),
            (
                "raw",
                "repair_paired",
                [day for day in repair_days if day.record.target_date in b0_repaired],
                _raw_day_forecast,
                lambda day: b0_by_target[day.record.target_date].raw_w,
            ),
            (
                "repaired",
                "repair_paired",
                [day for day in repair_days if day.record.target_date in b0_repaired],
                _repaired_day_forecast,
                lambda day: b0_repaired[day.record.target_date],
            ),
        )
        for variant, sample, paired, forecast, benchmark in comparisons:
            if not paired:
                continue
            model_sq = np.stack(
                [cell_squared_errors(forecast(day), day.target_w) for day in paired]
            )
            b0_sq = np.stack([cell_squared_errors(benchmark(day), day.target_w) for day in paired])
            paired_weights = np.stack(
                [
                    vega_weights_for_target(
                        ctx, ctx.dates.index(day.record.target_date), day.target_w
                    )
                    for day in paired
                ]
            )
            model_mse = aggregate_from_atomic(model_sq, np.sqrt(model_sq), paired_weights).mse
            b0_mse = aggregate_from_atomic(b0_sq, np.sqrt(b0_sq), paired_weights).mse
            rows.append(
                _metric_row(
                    batch,
                    split,
                    variant=variant,  # type: ignore[arg-type]
                    scope="regime",
                    metric=(
                        "skill_mse_w_full" if sample == "full" else "skill_mse_w_repair_paired"
                    ),
                    value=skill_score(model_mse, b0_mse),
                    n=int(model_sq.size),
                    weight_scheme="vega",
                    scope_key=regime_name,
                )
            )
    return rows


def _skill_significance(
    batch: ForecastBatch,
    split: Split,
    cfg: EvalConfig,
    acc: _SplitAccumulator,
) -> tuple[
    list[MetricRecord],
    list[DMResult],
    list[SignificanceRecord],
    FloatArray | None,
    FloatArray | None,
]:
    metrics: list[MetricRecord] = []
    dm_results: list[DMResult] = []
    significance: list[SignificanceRecord] = []
    cell_p = cell_p_bh = None
    variants = (
        (
            "raw",
            "full",
            acc.daily_model_mse,
            acc.daily_b0_mse,
            acc.cell_loss_model,
            acc.cell_loss_b0,
            acc.skill_weights,
        ),
        (
            "raw",
            "repair_paired",
            acc.daily_model_mse_raw_paired,
            acc.daily_b0_mse_raw_paired,
            acc.cell_loss_model_raw_paired,
            acc.cell_loss_b0_raw_paired,
            acc.skill_weights_raw_paired,
        ),
        (
            "repaired",
            "repair_paired",
            acc.daily_model_mse_rep,
            acc.daily_b0_mse_rep,
            acc.cell_loss_model_rep,
            acc.cell_loss_b0_rep,
            acc.skill_weights_rep,
        ),
    )
    for variant, sample, daily_model, daily_b0, cell_model, cell_b0, weights in variants:
        if not daily_model or len(daily_model) != len(daily_b0):
            continue
        model_cells = np.stack(cell_model)
        b0_cells = np.stack(cell_b0)
        stacked_weights = np.stack(weights)
        model_mse = aggregate_from_atomic(model_cells, np.sqrt(model_cells), stacked_weights).mse
        b0_mse = aggregate_from_atomic(b0_cells, np.sqrt(b0_cells), stacked_weights).mse
        metrics.append(
            _metric_row(
                batch,
                split,
                variant=variant,  # type: ignore[arg-type]
                scope="overall",
                metric=("skill_mse_w_full" if sample == "full" else "skill_mse_w_repair_paired"),
                value=skill_score(model_mse, b0_mse),
                n=int(model_cells.size),
                weight_scheme="vega",
            )
        )
        if len(daily_model) < _MIN_DM_OBSERVATIONS:
            continue
        overall_dm = diebold_mariano(
            np.asarray(daily_model),
            np.asarray(daily_b0),
            lag=cfg.significance.dm_lag,
            hln_correction=cfg.significance.hln_correction,
            two_sided=cfg.significance.two_sided,
        )
        dm_results.append(overall_dm)
        significance.append(
            significance_record(
                batch,
                split,
                cast(Literal["raw", "repaired"], variant),
                cast(ErrorSample, sample),
                "overall",
                None,
                overall_dm,
            )
        )
        pvalues = np.ones((6, 9), dtype=np.float64)
        cell_results: dict[tuple[int, int], DMResult] = {}
        for tenor_index, moneyness_index in np.ndindex((6, 9)):
            try:
                cell_result = diebold_mariano(
                    model_cells[:, tenor_index, moneyness_index],
                    b0_cells[:, tenor_index, moneyness_index],
                    lag=cfg.significance.dm_lag,
                    hln_correction=cfg.significance.hln_correction,
                    two_sided=cfg.significance.two_sided,
                )
            except ValueError:
                continue
            cell_results[(tenor_index, moneyness_index)] = cell_result
            pvalues[tenor_index, moneyness_index] = cell_result.p_value
        adjusted = (
            benjamini_hochberg(pvalues.ravel(), alpha=cfg.significance.alpha).reshape(6, 9)
            if cfg.significance.bh_adjust_cells
            else None
        )
        for (tenor_index, moneyness_index), cell_result in cell_results.items():
            significance.append(
                significance_record(
                    batch,
                    split,
                    variant,  # type: ignore[arg-type]
                    sample,  # type: ignore[arg-type]
                    "cell",
                    f"{tenor_index}:{moneyness_index}",
                    cell_result,
                    None if adjusted is None else float(adjusted[tenor_index, moneyness_index]),
                )
            )
        if variant == "raw" and sample == "full":
            cell_p = pvalues
            cell_p_bh = adjusted
    return metrics, dm_results, significance, cell_p, cell_p_bh


def _slice_metrics(
    batch: ForecastBatch,
    split: Split,
    days: list[DayEvaluation],
    ctx: FoldContext,
) -> list[MetricRecord]:
    if not days:
        return []
    rows: list[MetricRecord] = []
    repair_days = [day for day in days if day.repaired_w is not None]
    variants = (
        ("raw", "mse_w", days, _raw_day_forecast),
        ("raw", "mse_w_repair_paired", repair_days, _raw_day_forecast),
        ("repaired", "mse_w_repair_paired", repair_days, _repaired_day_forecast),
    )
    for variant, metric_name, variant_days, forecast in variants:
        if not variant_days:
            continue
        squared = np.stack(
            [cell_squared_errors(forecast(day), day.target_w) for day in variant_days]
        )
        weights = np.stack(
            [
                vega_weights_for_target(ctx, ctx.dates.index(day.record.target_date), day.target_w)
                for day in variant_days
            ]
        )
        slices = (
            (
                "tenor",
                (
                    (str(tenor), squared[:, index, :], weights[:, index, :])
                    for index, tenor in enumerate(ctx.grid_spec.tenors_days)
                ),
            ),
            (
                "moneyness",
                (
                    (str(money), squared[:, :, index], weights[:, :, index])
                    for index, money in enumerate(ctx.grid_spec.moneyness)
                ),
            ),
            (
                "cell",
                ((f"{j}:{i}", squared[:, j, i], weights[:, j, i]) for j, i in np.ndindex((6, 9))),
            ),
        )
        for scope, items in slices:
            for scope_key, sq_slice, weight_slice in items:
                aggregate = aggregate_from_atomic(sq_slice, np.sqrt(sq_slice), weight_slice)
                rows.append(
                    _metric_row(
                        batch,
                        split,
                        variant=variant,  # type: ignore[arg-type]
                        scope=scope,  # type: ignore[arg-type]
                        metric=metric_name,
                        value=aggregate.mse,
                        n=aggregate.n_cells,
                        weight_scheme="vega",
                        scope_key=scope_key,
                    )
                )
    return rows


def evaluate_fold(
    batch: ForecastBatch,
    ctx: FoldContext,
    *,
    cfg: EvalConfig,
    b0_batch: ForecastBatch | None = None,
    apply_repair: bool = True,
) -> EvaluationResult:
    """Score validation diagnostics and test-only headline forecasts."""
    if batch.fold_id != ctx.fold.fold_id:
        raise ValueError("ForecastBatch fold_id must match FoldContext")
    if b0_batch is not None and b0_batch.fold_id != batch.fold_id:
        raise ValueError("B0 batch must match fold_id")

    b0_by_target = {record.target_date: record for record in b0_batch.records} if b0_batch else {}
    b0_repaired: dict = {}
    if apply_repair:
        for target_date, b0_record in b0_by_target.items():
            repaired, status, _, _ = _try_repair(ctx, b0_record, cfg)
            if status == "ok" and repaired is not None:
                b0_repaired[target_date] = repaired

    all_days: list[DayEvaluation] = []
    metrics: list[MetricRecord] = []
    diagnostics: list[DiagnosticRecord] = []
    atomic_errors: list[AtomicErrorRecord] = []
    significance: list[SignificanceRecord] = []
    dm_results: list[DMResult] = []
    cell_p = cell_p_bh = None
    schemes = metric_schemes(cfg)
    for split in ("validation", "test"):
        records = [record for record in batch.records if record.split == split]
        if not records:
            continue
        acc = _SplitAccumulator()
        days = [
            _evaluate_one_day(
                record,
                ctx,
                cfg=cfg,
                schemes=schemes,
                b0_by_target=b0_by_target,
                b0_repaired=b0_repaired,
                apply_repair=apply_repair,
                acc=acc,
            )
            for record in records
        ]
        all_days.extend(days)
        metrics.extend(_overall_metrics(batch, split, acc))
        diagnostics.extend(
            build_split_diagnostics(
                batch,
                split,
                n_days=len(days),
                calendar_points=cfg.repair.calendar_points,
                raw_arb=acc.raw_arb,
                repaired_arb=acc.repaired_arb,
                pre_floor_neg=acc.pre_floor_neg,
                repair_fail=acc.repair_fail,
                repair_ok=acc.repair_ok,
                dist_l2=acc.dist_l2,
                dist_linf=acc.dist_linf,
                invalid_geometry=acc.invalid_geometry,
            )
        )
        atomic_errors.extend(acc.atomic_errors)
        if split != "test":
            continue
        metrics.extend(_regime_metrics(batch, split, days, ctx, b0_by_target, b0_repaired))
        skill, dm, sig, cell_p, cell_p_bh = _skill_significance(batch, split, cfg, acc)
        metrics.extend(skill)
        dm_results.extend(dm)
        significance.extend(sig)
        metrics.extend(_slice_metrics(batch, split, days, ctx))

    return EvaluationResult(
        model_id=batch.model_id,
        fold_id=batch.fold_id,
        days=tuple(all_days),
        metrics=tuple(metrics),
        diagnostics=tuple(diagnostics),
        atomic_errors=tuple(atomic_errors),
        significance=tuple(significance),
        dm_vs_b0=tuple(dm_results),
        cell_dm_pvalues=cell_p,
        cell_dm_pvalues_bh=cell_p_bh,
    )
