"""Train baselines and evaluate runs end-to-end."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from volguard.config import DataConfig, EvalConfig, load_config
from volguard.evaluation.harness import EvaluationResult, evaluate_fold
from volguard.evaluation.overall import (
    cross_fold_metric_records as _cross_fold_metric_records,
)
from volguard.evaluation.overall import (
    cross_fold_significance_records as _cross_fold_significance_records,
)
from volguard.experiments.provenance import (
    config_hash,
    dependency_versions,
    git_commit,
    lockfile_hash,
    new_run_id,
    platform_info,
    sha256_json,
)
from volguard.experiments.registry import ExperimentRegistry
from volguard.experiments.store import RunStore
from volguard.models.baselines import get_baseline
from volguard.models.fold_runner import (
    HyperParams,
    build_fold_context,
    folds_from_manifest,
    run_fold_forecasts,
)
from volguard.models.inputs import fingerprint_eval_inputs, load_eval_panel
from volguard.models.types import ForecastBatch, MetricRecord, RunManifest

logger = logging.getLogger(__name__)

BASELINE_IDS = ("b0", "b1", "b2", "b3", "b4")
_FREEZE_START_FOLD = 2


@dataclass(frozen=True, slots=True)
class TrainResult:
    run_id: str
    model_ids: tuple[str, ...]
    run_dir: Path
    manifest: RunManifest
    batches: dict[str, list[ForecastBatch]]


@dataclass(frozen=True, slots=True)
class EvaluateResult:
    run_id: str
    attempt_id: str
    evaluation_dir: Path
    evaluations: dict[str, list[EvaluationResult]]
    metrics: tuple[MetricRecord, ...]
    summary: dict[str, Any]
    repair_failures: int


def _split_fingerprint(panel) -> str:
    rows = (
        panel.split_manifest.select(["fold_id", "target_date", "split", "tune_hyperparameters"])
        .sort(["fold_id", "target_date"])
        .to_dicts()
    )
    return sha256_json(rows)


def _resolve_model_ids(model: str) -> tuple[str, ...]:
    key = model.strip().lower()
    if key in ("baselines", "all"):
        return BASELINE_IDS
    if key in BASELINE_IDS:
        return (key,)
    raise ValueError(f"unknown model id for M6 train: {model}")


def _serialize_state(state: dict[str, Any]) -> dict[str, Any]:
    def _default(value: object) -> object:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if hasattr(value, "isoformat"):
            return value.isoformat()  # type: ignore[no-any-return]
        raise TypeError(f"Object of type {type(value)!r} is not JSON serializable")

    return json.loads(json.dumps(state, default=_default))


def _should_pass_frozen(fold_id: int, frozen: HyperParams | None) -> HyperParams | None:
    """Fold 0 and 1 may tune; later folds always receive frozen hyperparameters."""
    if fold_id >= _FREEZE_START_FOLD:
        if frozen is None:
            raise ValueError("folds 2+ require frozen hyperparameters from fold 0/1")
        return frozen
    return None


def _persist_fold_artifacts(
    *,
    store: RunStore,
    registry: ExperimentRegistry,
    rid: str,
    fold,
    mid: str,
    batch: ForecastBatch,
    freeze: HyperParams | None,
    tuning_trace: list[dict[str, Any]],
) -> None:
    tuning_trace.append(
        {
            "model_id": mid,
            "fold_id": fold.fold_id,
            "tune": fold.tune_hyperparameters and freeze is None,
            "hyperparameters": dict(batch.fitted.hyperparameters),
        }
    )
    state_rel = f"models/{mid}/fold_{fold.fold_id}.json"
    store.write_json(
        rid,
        state_rel,
        {
            "model_id": mid,
            "fold_id": fold.fold_id,
            "hyperparameters": dict(batch.fitted.hyperparameters),
            "state": _serialize_state(dict(batch.fitted.state)),
            "train_start": batch.fitted.train_start.isoformat(),
            "train_end": batch.fitted.train_end.isoformat(),
        },
    )
    store.save_forecast_batch(rid, batch)
    registry.upsert_fold(
        run_id=rid,
        fold_id=fold.fold_id,
        model_id=mid,
        train_start=fold.train_start,
        train_end=fold.train_end,
        validation_start=fold.validation_start,
        validation_end=fold.validation_end,
        test_start=fold.test_start,
        test_end=fold.test_end,
        tune_hyperparameters=fold.tune_hyperparameters,
    )
    registry.upsert_fit(
        run_id=rid,
        fold_id=fold.fold_id,
        model_id=mid,
        hyperparameters=dict(batch.fitted.hyperparameters),
        artifact_path=state_rel,
    )
    registry.log_event(
        rid,
        "fold_trained",
        {"model_id": mid, "fold_id": fold.fold_id, "n_forecasts": len(batch.records)},
    )
    logger.info("trained %s fold %s (%s forecasts)", mid, fold.fold_id, len(batch.records))


def train_baselines(  # noqa: PLR0915
    *,
    model: str = "baselines",
    eval_cfg: EvalConfig | None = None,
    data_cfg: DataConfig | None = None,
    features_dir: Path | None = None,
    seed: int | None = None,
    run_id: str | None = None,
) -> TrainResult:
    """Fit / forecast requested baselines over all folds; persist artifacts + registry."""
    eval_cfg = eval_cfg or load_config("eval", EvalConfig)
    data_cfg = data_cfg or load_config("data", DataConfig)
    features_root = Path(features_dir or data_cfg.features_dir)
    model_ids = _resolve_model_ids(model)
    seed_value = int(eval_cfg.seeds[0] if seed is None else seed)

    panel = load_eval_panel(features_root)
    fingerprint = fingerprint_eval_inputs(panel)
    split_fingerprint = _split_fingerprint(panel)
    folds = folds_from_manifest(panel)
    if not folds:
        raise ValueError("split manifest contains no folds")

    rid = run_id or new_run_id()
    store = RunStore(eval_cfg.artifacts.runs_dir)
    store.create_run_dir(rid)
    registry = ExperimentRegistry(eval_cfg.artifacts.registry_path)

    cfg_hash = config_hash(eval_cfg)
    commit = git_commit()
    lock_hash = lockfile_hash()
    plat = platform_info()
    deps = dependency_versions()

    manifest = RunManifest(
        run_id=rid,
        created_at=datetime.now(UTC),
        model_ids=model_ids,
        config_hash=cfg_hash,
        data_fingerprint=fingerprint,
        git_commit=commit,
        seed=seed_value,
    )

    # Always train B0 alongside so skill comparisons have a matched benchmark.
    train_order = model_ids if "b0" in model_ids else ("b0", *model_ids)
    batches: dict[str, list[ForecastBatch]] = {mid: [] for mid in train_order}
    frozen: dict[str, HyperParams | None] = dict.fromkeys(train_order)
    tuning_trace: list[dict[str, Any]] = []

    try:
        registry.register_run(
            run_id=rid,
            model_ids=train_order,
            config_hash=cfg_hash,
            data_fingerprint=fingerprint,
            git_commit=commit,
            lockfile_hash=lock_hash,
            seed=seed_value,
            platform=plat,
            dependencies=deps,
            status="started",
        )
        registry.log_event(rid, "train_started", {"model_ids": list(model_ids)})

        store.write_yaml(rid, "config.yaml", eval_cfg.model_dump(mode="json"))
        store.write_json(
            rid,
            "input_manifest.json",
            {
                "features_dir": str(features_root),
                "data_fingerprint": fingerprint,
                "n_dates": len(panel.dates),
                "date_start": panel.dates[0].isoformat(),
                "date_end": panel.dates[-1].isoformat(),
                "grid_signature": panel.grid_spec.signature,
                "split_fingerprint": split_fingerprint,
                "n_folds": len(folds),
            },
        )
        store.write_json(
            rid,
            "provenance.json",
            {
                "git_commit": commit,
                "lockfile_hash": lock_hash,
                "config_hash": cfg_hash,
                "platform": plat,
                "dependencies": deps,
                "seed": seed_value,
                "repair": eval_cfg.repair.model_dump(mode="json"),
            },
        )
        store.write_json(
            rid,
            "run_manifest.json",
            {
                "run_id": manifest.run_id,
                "created_at": manifest.created_at.isoformat(),
                "model_ids": list(train_order),
                "requested_model_ids": list(model_ids),
                "materialized_model_ids": list(train_order),
                "config_hash": manifest.config_hash,
                "data_fingerprint": manifest.data_fingerprint,
                "grid_signature": panel.grid_spec.signature,
                "split_fingerprint": split_fingerprint,
                "git_commit": manifest.git_commit,
                "seed": manifest.seed,
            },
        )

        for fold in folds:
            ctx = build_fold_context(panel, fold, eval_cfg)
            for mid in train_order:
                freeze = _should_pass_frozen(fold.fold_id, frozen[mid])
                batch = run_fold_forecasts(
                    get_baseline(mid),
                    ctx,
                    cfg=eval_cfg,
                    frozen_hyperparameters=freeze,
                )
                batches[mid].append(batch)
                if fold.fold_id < _FREEZE_START_FOLD:
                    frozen[mid] = dict(batch.fitted.hyperparameters)
                _persist_fold_artifacts(
                    store=store,
                    registry=registry,
                    rid=rid,
                    fold=fold,
                    mid=mid,
                    batch=batch,
                    freeze=freeze,
                    tuning_trace=tuning_trace,
                )

        store.write_json(rid, "tuning_trace.json", tuning_trace)
        (store.run_dir(rid) / ".created").unlink(missing_ok=True)
        for artifact in sorted(store.run_dir(rid).rglob("*")):
            if not artifact.is_file():
                continue
            relative = artifact.relative_to(store.run_dir(rid)).as_posix()
            registry.register_artifact(
                run_id=rid,
                kind=artifact.suffix.lstrip(".") or "file",
                relative_path=relative,
                sha256=store.artifact_digest(rid, relative),
            )
        run_dir = store.finalize_run(rid)
        registry.set_status(rid, "trained")
        registry.log_event(rid, "train_completed", {"model_ids": list(train_order)})
    except Exception as exc:
        store.abort_run(rid)
        registry.set_status(rid, "failed")
        registry.log_event(rid, "train_failed", {"error": str(exc)})
        raise
    finally:
        registry.close()

    return TrainResult(
        run_id=rid,
        model_ids=model_ids,
        run_dir=run_dir,
        manifest=manifest,
        batches=batches,
    )


def _aggregate_summary(
    evaluations: dict[str, list[EvaluationResult]],
) -> tuple[dict[str, Any], int]:
    def _atoms(model_id: str, variant: str, sample: str) -> dict[tuple[Any, ...], Any]:
        records = (
            record
            for result in evaluations.get(model_id, ())
            for record in result.atomic_errors
            if record.split == "test"
            and record.variant == variant
            and record.domain == "w"
            and record.weight_scheme == "vega"
            and record.sample == sample
        )
        return {
            (
                record.fold_id,
                record.target_date,
                record.tenor_index,
                record.moneyness_index,
            ): record
            for record in records
        }

    def _paired_mse(model_atoms, benchmark_atoms) -> tuple[float | None, float | None]:
        shared = model_atoms.keys() & benchmark_atoms.keys()
        if not shared:
            return None, None
        denominator = sum(model_atoms[key].weight for key in shared)
        if denominator <= 0.0:
            return None, None
        model_mse = (
            sum(model_atoms[key].squared_error * model_atoms[key].weight for key in shared)
            / denominator
        )
        benchmark_mse = (
            sum(benchmark_atoms[key].squared_error * model_atoms[key].weight for key in shared)
            / denominator
        )
        skill = None if benchmark_mse <= 0.0 else 1.0 - model_mse / benchmark_mse
        return float(model_mse), None if skill is None else float(skill)

    summary: dict[str, Any] = {"models": {}}
    total_repair_failures = 0
    benchmark = {
        (variant, sample): _atoms("b0", variant, sample)
        for variant, sample in (
            ("raw", "full"),
            ("raw", "repair_paired"),
            ("repaired", "repair_paired"),
        )
    }
    for model_id, fold_results in evaluations.items():
        repair_fail = 0
        for result in fold_results:
            for diag in result.diagnostics:
                if diag.split == "test" and diag.kind == "repair_failure":
                    repair_fail += int(diag.numerator)
        total_repair_failures += repair_fail
        raw_mse, raw_skill = _paired_mse(
            _atoms(model_id, "raw", "full"), benchmark[("raw", "full")]
        )
        raw_paired_mse, raw_paired_skill = _paired_mse(
            _atoms(model_id, "raw", "repair_paired"),
            benchmark[("raw", "repair_paired")],
        )
        repaired_mse, repaired_skill = _paired_mse(
            _atoms(model_id, "repaired", "repair_paired"),
            benchmark[("repaired", "repair_paired")],
        )
        summary["models"][model_id] = {
            "mse_w_vega_raw": raw_mse,
            "skill_mse_w_vega_raw": raw_skill,
            "mse_w_vega_raw_repair_paired": raw_paired_mse,
            "skill_mse_w_vega_raw_repair_paired": raw_paired_skill,
            "mse_w_vega_repaired_repair_paired": repaired_mse,
            "skill_mse_w_vega_repaired_repair_paired": repaired_skill,
            "repair_failure_count": repair_fail,
            "n_folds": len(fold_results),
        }
    summary["repair_failure_total"] = total_repair_failures
    return summary, total_repair_failures


def evaluate_run(  # noqa: PLR0912, PLR0915
    *,
    run_id: str | None = None,
    eval_cfg: EvalConfig | None = None,
    data_cfg: DataConfig | None = None,
    features_dir: Path | None = None,
    apply_repair: bool = True,
    batches: dict[str, list[ForecastBatch]] | None = None,
) -> EvaluateResult:
    """Evaluate a trained run (latest trained/evaluated if ``run_id`` omitted)."""
    eval_cfg = eval_cfg or load_config("eval", EvalConfig)
    data_cfg = data_cfg or load_config("data", DataConfig)
    features_root = Path(features_dir or data_cfg.features_dir)
    registry = ExperimentRegistry(eval_cfg.artifacts.registry_path)
    store = RunStore(eval_cfg.artifacts.runs_dir)

    rid = run_id or registry.latest_successful_run_id()
    if rid is None:
        registry.close()
        raise FileNotFoundError("no trained run found; pass --run-id or train first")
    if batches is None:
        batches = store.load_all_batches(rid)
        if not batches:
            registry.close()
            raise FileNotFoundError(f"no forecast artifacts found for run {rid}")

    panel = load_eval_panel(features_root)
    fingerprint = fingerprint_eval_inputs(panel)
    split_fingerprint = _split_fingerprint(panel)
    run_row = registry.get_run(rid)
    if run_row is None:
        registry.close()
        raise FileNotFoundError(f"run is not registered: {rid}")
    input_manifest = store.read_json(rid, "input_manifest.json")
    if fingerprint != str(run_row["data_fingerprint"]):
        registry.close()
        raise ValueError("current data fingerprint does not match the trained run")
    expected_grid = input_manifest.get("grid_signature")
    if expected_grid is not None and expected_grid != panel.grid_spec.signature:
        registry.close()
        raise ValueError("current grid signature does not match the trained run")
    expected_split = input_manifest.get("split_fingerprint")
    if expected_split is not None and expected_split != split_fingerprint:
        registry.close()
        raise ValueError("current split fingerprint does not match the trained run")

    attempt_id = f"eval-{new_run_id()}"
    try:
        evaluation_dir = store.create_evaluation_dir(rid, attempt_id)
        registry.begin_evaluation(
            attempt_id=attempt_id,
            run_id=rid,
            evaluation_config_hash=config_hash(eval_cfg),
            data_fingerprint=fingerprint,
            grid_signature=panel.grid_spec.signature,
            split_fingerprint=split_fingerprint,
            apply_repair=apply_repair,
        )
    except Exception:
        store.abort_evaluation(rid, attempt_id)
        registry.close()
        raise
    folds = folds_from_manifest(panel)
    b0_folds = {batch.fold_id: batch for batch in batches.get("b0", [])}
    evaluations: dict[str, list[EvaluationResult]] = {}
    all_metrics: list[MetricRecord] = []
    summary: dict[str, Any] = {}
    repair_failures = 0
    evaluation_published = False
    evaluation_registered = False

    try:
        registry.log_event(rid, "evaluate_started", {"run_id": rid, "attempt_id": attempt_id})
        for mid, fold_batches in batches.items():
            evaluations[mid] = []
            for batch in fold_batches:
                fold = next(f for f in folds if f.fold_id == batch.fold_id)
                ctx = build_fold_context(panel, fold, eval_cfg)
                b0_batch = b0_folds.get(batch.fold_id) if mid != "b0" else None
                result = evaluate_fold(
                    batch,
                    ctx,
                    cfg=eval_cfg,
                    b0_batch=b0_batch,
                    apply_repair=apply_repair,
                )
                evaluations[mid].append(result)
                all_metrics.extend(result.metrics)
                registry.log_event(
                    rid,
                    "fold_evaluated",
                    {
                        "model_id": mid,
                        "fold_id": batch.fold_id,
                        "n_metrics": len(result.metrics),
                    },
                )

        all_metrics.extend(_cross_fold_metric_records(evaluations))
        summary, repair_failures = _aggregate_summary(evaluations)
        metric_rows = [asdict(metric) for metric in all_metrics]
        diagnostic_rows = [
            asdict(record)
            for fold_results in evaluations.values()
            for result in fold_results
            for record in result.diagnostics
        ]
        significance_rows = [
            asdict(record)
            for fold_results in evaluations.values()
            for result in fold_results
            for record in getattr(result, "significance", ())
        ]
        significance_rows.extend(
            asdict(record) for record in _cross_fold_significance_records(evaluations, eval_cfg)
        )
        atomic_rows = [
            asdict(record)
            for fold_results in evaluations.values()
            for result in fold_results
            for record in getattr(result, "atomic_errors", ())
        ]
        store.write_evaluation_parquet(
            rid,
            attempt_id,
            "metrics/long.parquet",
            pl.DataFrame(metric_rows, infer_schema_length=None),
        )
        store.write_evaluation_parquet(
            rid,
            attempt_id,
            "diagnostics/long.parquet",
            pl.DataFrame(diagnostic_rows, infer_schema_length=None),
        )
        store.write_evaluation_parquet(
            rid,
            attempt_id,
            "significance/long.parquet",
            pl.DataFrame(significance_rows, infer_schema_length=None),
        )
        store.write_evaluation_parquet(
            rid,
            attempt_id,
            "errors/atomic.parquet",
            pl.DataFrame(atomic_rows, infer_schema_length=None),
        )
        store.write_evaluation_json(rid, attempt_id, "summary.json", summary)
        store.write_evaluation_parquet(
            rid,
            attempt_id,
            "results/summary_by_model.parquet",
            pl.DataFrame([{"model_id": mid, **vals} for mid, vals in summary["models"].items()]),
        )
        store.write_evaluation_json(
            rid,
            attempt_id,
            "attempt.json",
            {
                "attempt_id": attempt_id,
                "run_id": rid,
                "evaluation_config_hash": config_hash(eval_cfg),
                "data_fingerprint": fingerprint,
                "grid_signature": panel.grid_spec.signature,
                "split_fingerprint": split_fingerprint,
                "apply_repair": apply_repair,
            },
        )
        artifact_rows: list[dict[str, str]] = []
        for artifact in sorted(evaluation_dir.rglob("*")):
            if not artifact.is_file():
                continue
            relative = artifact.relative_to(evaluation_dir).as_posix()
            artifact_rows.append(
                {
                    "artifact_kind": artifact.suffix.lstrip(".") or "file",
                    "relative_path": relative,
                    "sha256": store.evaluation_artifact_digest(rid, attempt_id, relative),
                }
            )
        evaluation_dir = store.finalize_evaluation(rid, attempt_id)
        evaluation_published = True
        status = "completed" if repair_failures == 0 else "completed_with_repair_failures"
        registry.finalize_evaluation(
            attempt_id=attempt_id,
            status=status,
            repair_failures=repair_failures,
            metrics=metric_rows,
            diagnostics=diagnostic_rows,
            significance=significance_rows,
            artifacts=artifact_rows,
        )
        evaluation_registered = True
        store.confirm_evaluation(rid, attempt_id)
        try:
            registry.log_event(
                rid,
                "evaluate_completed",
                {
                    "attempt_id": attempt_id,
                    "repair_failures": repair_failures,
                    "n_metrics": len(all_metrics),
                },
            )
        except Exception:
            logger.exception("failed to record completion event for %s", attempt_id)
    except Exception as exc:
        if evaluation_published and not evaluation_registered:
            try:
                store.quarantine_evaluation(rid, attempt_id)
            except Exception:
                logger.exception("failed to quarantine evaluation %s", attempt_id)
        else:
            store.abort_evaluation(rid, attempt_id)
        if not evaluation_registered:
            try:
                registry.fail_evaluation(attempt_id, str(exc))
                registry.log_event(
                    rid, "evaluate_failed", {"attempt_id": attempt_id, "error": str(exc)}
                )
            except Exception:
                logger.exception("failed to record evaluation failure for %s", attempt_id)
        raise
    finally:
        registry.close()

    return EvaluateResult(
        run_id=rid,
        attempt_id=attempt_id,
        evaluation_dir=evaluation_dir,
        evaluations=evaluations,
        metrics=tuple(all_metrics),
        summary=summary,
        repair_failures=repair_failures,
    )


def append_experiment_log(
    *,
    eval_cfg: EvalConfig,
    train: TrainResult,
    evaluate: EvaluateResult,
) -> None:
    """Append a concise headline block to ``docs/experiment-log.md``."""
    path = Path(eval_cfg.artifacts.experiment_log_path)
    marker = f"<!-- volguard-evaluation:{evaluate.attempt_id} -->"
    lines = [
        "",
        marker,
        f"## {train.run_id}",
        "",
        f"- Models: {', '.join(train.model_ids)}",
        f"- Config hash: `{train.manifest.config_hash[:12]}`",
        f"- Data fingerprint: `{train.manifest.data_fingerprint[:12]}`",
        f"- Git: `{train.manifest.git_commit or 'unknown'}`",
        f"- Repair failures: **{evaluate.repair_failures}**",
        "",
        "| Model | MSE_w (vega, raw, pooled test) | Skill vs B0 | Repair fails |",
        "|-------|--------------------------------|-------------|--------------|",
    ]
    for mid, vals in evaluate.summary["models"].items():
        mse = vals["mse_w_vega_raw"]
        skill = vals["skill_mse_w_vega_raw"]
        mse_s = "—" if mse is None else f"{mse:.6g}"
        skill_s = "—" if skill is None else f"{skill:.4f}"
        lines.append(f"| {mid} | {mse_s} | {skill_s} | {vals['repair_failure_count']} |")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    deadline = time.monotonic() + 5.0
    while True:
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(descriptor)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out locking experiment log: {path}") from None
            time.sleep(0.02)
    try:
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
        if marker in existing:
            return
        placeholder = "_(empty - first entries land with M6 baselines)_"
        placeholder_legacy = "_(empty — first entries land with M6 baselines)_"
        if placeholder in existing:
            existing = existing.replace(placeholder, "").rstrip() + "\n"
        elif placeholder_legacy in existing:
            existing = existing.replace(placeholder_legacy, "").rstrip() + "\n"
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(existing.rstrip() + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        lock_path.unlink(missing_ok=True)


def train_and_evaluate(
    *,
    model: str = "baselines",
    eval_cfg: EvalConfig | None = None,
    data_cfg: DataConfig | None = None,
    features_dir: Path | None = None,
    apply_repair: bool = True,
    update_log: bool = True,
) -> tuple[TrainResult, EvaluateResult]:
    """Convenience: train then evaluate, optionally updating the experiment log."""
    eval_cfg = eval_cfg or load_config("eval", EvalConfig)
    data_cfg = data_cfg or load_config("data", DataConfig)
    train = train_baselines(
        model=model,
        eval_cfg=eval_cfg,
        data_cfg=data_cfg,
        features_dir=features_dir,
    )
    evaluate = evaluate_run(
        run_id=train.run_id,
        eval_cfg=eval_cfg,
        data_cfg=data_cfg,
        features_dir=features_dir,
        apply_repair=apply_repair,
        batches=train.batches,
    )
    if update_log:
        append_experiment_log(eval_cfg=eval_cfg, train=train, evaluate=evaluate)
    return train, evaluate
