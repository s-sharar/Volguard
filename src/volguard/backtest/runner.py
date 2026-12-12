"""Backtest orchestration: ``volguard backtest --run-id ID`` (T1 hedging + T2 relative value)."""

from __future__ import annotations

import itertools
import logging
import os
import shutil
import time
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from volguard.backtest.config import SCENARIOS, BacktestConfig, CostsConfig
from volguard.backtest.cost_model import SpreadTable
from volguard.backtest.costs import read_spread_table
from volguard.backtest.forecasts import (
    contiguous_sequences,
    day_forecasts,
    fold_stats,
    validation_distances,
)
from volguard.backtest.hedging import run_t1, summarise_t1
from volguard.backtest.market import load_forward_proxy, load_quality_table
from volguard.backtest.metrics import summarise_t2
from volguard.backtest.relative_value import T2Setup, TemplateCache, run_sequence
from volguard.backtest.risk import GATE_NAMES, fit_thresholds
from volguard.backtest.types import DayForecast, FoldStats
from volguard.config import DataConfig, EvalConfig, load_config
from volguard.experiments.provenance import sha256_file
from volguard.experiments.registry import ExperimentRegistry
from volguard.experiments.store import RunStore
from volguard.models.fold_runner import build_fold_context, folds_from_manifest
from volguard.models.inputs import fingerprint_eval_inputs, load_eval_panel

logger = logging.getLogger(__name__)
HEADLINE_SPLIT = "test"


@dataclass(frozen=True, slots=True)
class BacktestResult:
    run_id: str
    out_dir: Path
    summary: dict[str, Any]


def _write_json(path: Path, payload: Any) -> None:
    import json  # noqa: PLC0415

    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )


def _tag(rows: list[dict[str, object]], **cols: object) -> pl.DataFrame:
    return pl.DataFrame(rows, infer_schema_length=None).with_columns(
        [pl.lit(v).alias(k) for k, v in cols.items()]
    )


def _run_t2(
    *,
    forecasts: list[DayForecast],
    panel: Any,
    forwards: Mapping[date, float],
    quality: Mapping[date, Mapping[str, object]],
    table: SpreadTable,
    costs: CostsConfig,
    bt: BacktestConfig,
    stats: Mapping[int, FoldStats],
    quality_frame: pl.DataFrame,
    train_dates: Mapping[int, list[date]],
    variants: tuple[str, ...],
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    cache = TemplateCache(panel, forwards, table, costs, bt.t2)
    n_struct = len(cache.structures)
    by_model: dict[str, list[DayForecast]] = defaultdict(list)
    for fc in forecasts:
        by_model[fc.model_id].append(fc)
    daily: list[pl.DataFrame] = []
    structs: list[pl.DataFrame] = []
    gates: list[dict[str, object]] = []
    for model_id, fcs in by_model.items():
        for fold_id in sorted({f.fold_id for f in fcs}):
            fold_fcs = [f for f in fcs if f.fold_id == fold_id]
            th = fit_thresholds(
                bt.risk,
                vega_budget=bt.t2.vega_budget_usd_per_volpt,
                n_structures=n_struct,
                quality=quality_frame,
                train_dates=train_dates[fold_id],
                validation_repair_distances=validation_distances(fold_fcs),
                dvol_halve=stats[fold_id].dvol_halve,
            )
            sequences = contiguous_sequences(fold_fcs, forwards)
            for variant in variants:
                for scenario, lag in itertools.product(SCENARIOS, bt.t2.execution_lags):
                    setup = T2Setup(
                        panel, forwards, quality, table, costs, bt.t2, th, stats[fold_id],
                        cache, scenario, variant, lag,
                    )  # fmt: skip
                    for seq in sequences:
                        res = run_sequence(setup, seq)
                        ctx = {
                            "model_id": model_id, "variant": variant, "scenario": scenario,
                            "lag": lag,
                        }  # fmt: skip
                        if res.daily:
                            daily.append(_tag(res.daily, **ctx))
                        if res.by_structure:
                            structs.append(_tag(res.by_structure, split=seq[0].split, **ctx))
                        gates.append(
                            {
                                **ctx,
                                "fold_id": fold_id,
                                **{g: int(res.gates[g]) for g in GATE_NAMES},
                            }
                        )
    if not daily:
        raise ValueError("T2 produced no trading days; check forecasts, forwards and spread table")
    daily_frame = pl.concat(daily, how="diagonal_relaxed")
    p95 = {fid: s.dvol_p95 for fid, s in stats.items() if s.dvol_p95 is not None}
    flag = pl.DataFrame({"fold_id": list(p95), "_p95": list(p95.values())}).cast(
        {"fold_id": daily_frame.schema["fold_id"]}
    )
    daily_frame = (
        daily_frame.join(flag, on="fold_id", how="left")
        .with_columns((pl.col("dvol") > pl.col("_p95")).fill_null(False).alias("dvol_gt_p95"))
        .drop("_p95")
    )
    struct_frame = pl.concat(structs, how="diagonal_relaxed") if structs else pl.DataFrame()
    return daily_frame, struct_frame, pl.DataFrame(gates)


def _publish(staging: Path, final: Path) -> None:
    if final.exists():
        raise FileExistsError(f"backtest output already exists: {final}")
    os.replace(staging, final)


def run_backtest(  # noqa: PLR0915
    *,
    run_id: str | None = None,
    models: tuple[str, ...] | None = None,
    eval_cfg: EvalConfig | None = None,
    data_cfg: DataConfig | None = None,
    costs_cfg: CostsConfig | None = None,
    bt_cfg: BacktestConfig | None = None,
    forwards: Mapping[date, float] | None = None,
    spreads: pl.DataFrame | None = None,
) -> BacktestResult:
    """Run T1 + T2 for a stored run; write ``experiments/backtests/<run_id>/`` and register it."""
    started = time.perf_counter()
    eval_cfg = eval_cfg or load_config("eval", EvalConfig)
    data_cfg = data_cfg or load_config("data", DataConfig)
    costs = costs_cfg or load_config("costs", CostsConfig)
    bt = bt_cfg or load_config("backtest", BacktestConfig)

    with ExperimentRegistry(eval_cfg.artifacts.registry_path) as registry:
        rid = run_id or registry.latest_successful_run_id()
        if rid is None or registry.get_run(rid) is None:
            raise ValueError(f"unknown run_id: {run_id!r}")
        store = RunStore(eval_cfg.artifacts.runs_dir)
        manifest = store.read_json(rid, "run_manifest.json")
        panel = load_eval_panel(Path(data_cfg.features_dir))
        if fingerprint_eval_inputs(panel) != manifest["data_fingerprint"]:
            raise ValueError(
                "feature data changed since the run was trained (fingerprint mismatch)"
            )
        batches = store.load_all_batches(rid)
        wanted = tuple(batches) if models is None else models
        missing = [m for m in wanted if m not in batches]
        if missing:
            raise ValueError(f"models not in run {rid}: {missing}")

        quality_frame = load_quality_table(Path(data_cfg.features_dir))
        quality = {r["snap_date"]: r for r in quality_frame.iter_rows(named=True)}
        if forwards is None:
            snaps = {r["snap_date"]: r["snap_ts"] for r in quality_frame.iter_rows(named=True)}
            forwards = load_forward_proxy(Path(data_cfg.raw_dir), snaps)
        table = SpreadTable(spreads if spreads is not None else read_spread_table(data_cfg), costs)

        stats: dict[int, FoldStats] = {}
        train_dates: dict[int, list[date]] = {}
        forecasts: list[DayForecast] = []
        for fold in folds_from_manifest(panel):
            ctx = build_fold_context(panel, fold, eval_cfg)
            stats[fold.fold_id] = fold_stats(ctx)
            train_dates[fold.fold_id] = [ctx.dates[i] for i in ctx.train_indices]
            for model_id in wanted:
                for batch in batches[model_id]:
                    if batch.fold_id == fold.fold_id:
                        forecasts += day_forecasts(batch, ctx, eval_cfg)
        logger.info("backtest %s: %d forecasts, %d models", rid, len(forecasts), len(wanted))

        variants = tuple(bt.t1.variants)
        t1_daily = run_t1(
            panel, forwards, forecasts, stats, tenor_days=bt.t1.tenor_days, variants=variants
        )
        daily, by_struct, gates = _run_t2(
            forecasts=forecasts, panel=panel, forwards=forwards, quality=quality, table=table,
            costs=costs, bt=bt, stats=stats, quality_frame=quality_frame,
            train_dates=train_dates, variants=variants,
        )  # fmt: skip
        t2_summary = summarise_t2(daily, by_struct)

        backtests = Path(eval_cfg.artifacts.experiments_dir) / "backtests"
        backtests.mkdir(parents=True, exist_ok=True)
        final = backtests / rid
        staging = backtests / f".{rid}.tmp"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
        t1_daily.write_parquet(staging / "t1_daily.parquet", compression="zstd")
        daily.write_parquet(staging / "t2_daily.parquet", compression="zstd")
        exposure_cols = [
            c for c in daily.columns if c.startswith(("vega_", "net_vega", "dollar_gamma"))
        ]
        daily.select(
            ["model_id", "variant", "scenario", "lag", "split", "date", *exposure_cols]
        ).write_parquet(staging / "t2_exposure.parquet", compression="zstd")
        by_struct.write_parquet(staging / "t2_by_structure.parquet", compression="zstd")
        gates.write_parquet(staging / "t2_gates.parquet", compression="zstd")
        summary: dict[str, Any] = {
            "run_id": rid,
            "headline_split": HEADLINE_SPLIT,
            "models": list(wanted),
            "t1": summarise_t1(t1_daily),
            "t2": t2_summary,
            "gate_counts": {g: int(gates[g].sum()) for g in GATE_NAMES if g in gates.columns},
            "config": {
                "costs": costs.model_dump(mode="json"),
                "backtest": bt.model_dump(mode="json"),
            },
            "spread_free_days": len(table.free_days),
            "seconds": time.perf_counter() - started,
        }
        _write_json(staging / "summary.json", summary)
        _publish(staging, final)
        for artifact in sorted(final.glob("*")):
            registry.register_artifact(
                run_id=rid,
                kind="backtest",
                relative_path=f"backtests/{artifact.name}",
                sha256=sha256_file(artifact),
            )
        registry.log_event(
            rid, "backtest_completed", {"out_dir": str(final), "models": list(wanted)}
        )
    logger.info("backtest %s done in %.1fs -> %s", rid, time.perf_counter() - started, final)
    return BacktestResult(run_id=rid, out_dir=final, summary=summary)


__all__ = ["BacktestResult", "run_backtest"]
