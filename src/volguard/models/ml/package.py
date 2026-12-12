"""Package ML forecasts as an M6 run (with matched B0) and score them with the harness."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from volguard.config import DataConfig, EvalConfig
from volguard.evaluation.harness import EvaluationResult
from volguard.experiments.pipeline import (
    EvaluateResult,
    _persist_fold_artifacts,
    _split_fingerprint,
    evaluate_run,
)
from volguard.experiments.provenance import (
    config_hash,
    dependency_versions,
    git_commit,
    lockfile_hash,
    platform_info,
)
from volguard.experiments.registry import ExperimentRegistry
from volguard.experiments.store import RunStore
from volguard.models.baselines import get_baseline
from volguard.models.fold_runner import build_fold_context, run_fold_forecasts
from volguard.models.inputs import EvalPanel, fingerprint_eval_inputs
from volguard.models.types import ForecastBatch

logger = logging.getLogger(__name__)


def _free_package_id(base: str, registry: ExperimentRegistry, store: RunStore) -> str:
    candidate, attempt = base, 1
    while registry.get_run(candidate) is not None or store.run_dir(candidate).exists():
        attempt += 1
        candidate = f"{base}-p{attempt}"
    return candidate


def package_and_evaluate(
    *,
    panel: EvalPanel,
    folds: list[Any],
    batches: dict[str, list[ForecastBatch]],
    ml_run_id: str,
    eval_cfg: EvalConfig,
    data_cfg: DataConfig,
    features_dir: Path,
    seed: int,
    ml_meta: dict[str, Any],
) -> tuple[str, EvaluateResult]:
    """Register a harness run containing B0 + the ML batches, then ``evaluate_run`` it."""
    store = RunStore(eval_cfg.artifacts.runs_dir)
    registry = ExperimentRegistry(eval_cfg.artifacts.registry_path)
    rid = _free_package_id(ml_run_id, registry, store)
    fingerprint = fingerprint_eval_inputs(panel)
    split_fp = _split_fingerprint(panel)
    cfg_hash, commit = config_hash(eval_cfg), git_commit()
    all_batches: dict[str, list[ForecastBatch]] = {"b0": []}
    all_batches.update(batches)
    model_ids = tuple(all_batches)
    trace: list[dict[str, Any]] = []
    try:
        store.create_run_dir(rid)
        registry.register_run(
            run_id=rid,
            model_ids=model_ids,
            config_hash=cfg_hash,
            data_fingerprint=fingerprint,
            git_commit=commit,
            lockfile_hash=lockfile_hash(),
            seed=seed,
            platform=platform_info(),
            dependencies=dependency_versions(),
            status="started",
        )
        store.write_yaml(rid, "config.yaml", eval_cfg.model_dump(mode="json"))
        store.write_json(
            rid,
            "input_manifest.json",
            {
                "features_dir": str(features_dir),
                "data_fingerprint": fingerprint,
                "n_dates": len(panel.dates),
                "date_start": panel.dates[0].isoformat(),
                "date_end": panel.dates[-1].isoformat(),
                "grid_signature": panel.grid_spec.signature,
                "split_fingerprint": split_fp,
                "n_folds": len(folds),
            },
        )
        store.write_json(rid, "ml_meta.json", {"ml_run_id": ml_run_id, **ml_meta})
        store.write_json(
            rid,
            "run_manifest.json",
            {
                "run_id": rid,
                "created_at": datetime.now(UTC).isoformat(),
                "model_ids": list(model_ids),
                "requested_model_ids": list(batches),
                "materialized_model_ids": list(model_ids),
                "config_hash": cfg_hash,
                "data_fingerprint": fingerprint,
                "grid_signature": panel.grid_spec.signature,
                "split_fingerprint": split_fp,
                "git_commit": commit,
                "seed": seed,
            },
        )
        fold_ids = sorted({b.fold_id for fold_batches in batches.values() for b in fold_batches})
        for fold in folds:
            if fold.fold_id not in fold_ids:
                continue
            ctx = build_fold_context(panel, fold, eval_cfg)
            all_batches["b0"].append(run_fold_forecasts(get_baseline("b0"), ctx, cfg=eval_cfg))
        for mid, fold_batches in all_batches.items():
            for batch in fold_batches:
                fold = next(f for f in folds if f.fold_id == batch.fold_id)
                _persist_fold_artifacts(
                    store=store,
                    registry=registry,
                    rid=rid,
                    fold=fold,
                    mid=mid,
                    batch=batch,
                    freeze=dict(batch.fitted.hyperparameters),
                    tuning_trace=trace,
                )
        store.write_json(rid, "tuning_trace.json", trace)
        (store.run_dir(rid) / ".created").unlink(missing_ok=True)
        for artifact in sorted(store.run_dir(rid).rglob("*")):
            if artifact.is_file():
                relative = artifact.relative_to(store.run_dir(rid)).as_posix()
                registry.register_artifact(
                    run_id=rid,
                    kind=artifact.suffix.lstrip(".") or "file",
                    relative_path=relative,
                    sha256=store.artifact_digest(rid, relative),
                )
        store.finalize_run(rid)
        registry.set_status(rid, "trained")
    except Exception as exc:
        store.abort_run(rid)
        registry.set_status(rid, "failed")
        registry.log_event(rid, "train_failed", {"error": str(exc)})
        raise
    finally:
        registry.close()
    result = evaluate_run(
        run_id=rid,
        eval_cfg=eval_cfg,
        data_cfg=data_cfg,
        features_dir=features_dir,
        batches=all_batches,
    )
    return rid, result


def split_skill(
    evaluations: dict[str, list[EvaluationResult]], model_id: str, split: str
) -> tuple[float | None, float | None]:
    """Raw pooled vega-MSE (w) and skill vs B0 on matched cells for ``split``."""

    def atoms(mid: str) -> dict[tuple[Any, ...], Any]:
        return {
            (r.fold_id, r.target_date, r.tenor_index, r.moneyness_index): r
            for result in evaluations.get(mid, ())
            for r in result.atomic_errors
            if r.split == split
            and r.variant == "raw"
            and r.domain == "w"
            and r.weight_scheme == "vega"
            and r.sample == "full"
        }

    model, bench = atoms(model_id), atoms("b0")
    shared = model.keys() & bench.keys()
    den = sum(model[k].weight for k in shared)
    if not shared or den <= 0.0:
        return None, None
    mse = sum(model[k].squared_error * model[k].weight for k in shared) / den
    ref = sum(bench[k].squared_error * model[k].weight for k in shared) / den
    return float(mse), (None if ref <= 0.0 else float(1.0 - mse / ref))
