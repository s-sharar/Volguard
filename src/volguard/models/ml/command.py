"""Orchestration behind ``volguard train model-a|model-b|ml-ablations``."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from volguard.config import DataConfig, EvalConfig, load_config
from volguard.experiments.pipeline import EvaluateResult
from volguard.experiments.provenance import new_run_id
from volguard.models.ml.config import MLModelConfig
from volguard.models.ml.context import MLContext
from volguard.models.ml.package import package_and_evaluate, split_skill
from volguard.models.ml.runner import build_variant_batches, search_hyperparameters, train_unit
from volguard.models.ml.train import pick_device
from volguard.models.types import ForecastBatch

logger = logging.getLogger(__name__)

MLCommand = Literal["model-a", "model-b", "ml-ablations"]
SMOKE_FOLDS = (0, 1)
SMOKE_SEEDS = (0,)
SMOKE_MAX_EPOCHS = 3
MODEL_A_ID = "model_a"
MODEL_B_ID = "model_b"


@dataclass(frozen=True, slots=True)
class MLRunResult:
    run_id: str
    harness_run_id: str | None
    units: tuple[dict[str, Any], ...]
    evaluation: EvaluateResult | None
    skills: dict[str, dict[str, Any]] = field(default_factory=dict)


def load_model_configs() -> tuple[MLModelConfig, MLModelConfig]:
    """Load ``configs/models/model_a.yaml`` and ``model_b.yaml``."""
    return (
        load_config("models/model_a", MLModelConfig),
        load_config("models/model_b", MLModelConfig),
    )


def _variants(
    command: MLCommand, ctx: MLContext, cfg_a: MLModelConfig, cfg_b: MLModelConfig
) -> list[tuple[str, MLModelConfig]]:
    if command == "model-b":
        return [(MODEL_B_ID, search_hyperparameters(ctx, MODEL_B_ID, cfg_b))]
    frozen_a = search_hyperparameters(ctx, MODEL_A_ID, cfg_a)
    if command == "model-a":
        return [(MODEL_A_ID, frozen_a)]
    return [(name, frozen_a.with_overrides(**over)) for name, over in cfg_a.ablations.items()]


def _select_variants(
    command: MLCommand,
    selected: list[tuple[str, MLModelConfig]],
    variants: tuple[str, ...] | None,
) -> list[tuple[str, MLModelConfig]]:
    if variants is None:
        return selected
    missing = sorted(set(variants) - {name for name, _ in selected})
    if missing:
        raise ValueError(f"unknown variants for {command}: {missing}")
    return [(name, cfg) for name, cfg in selected if name in variants]


def _ensembles_only(batches: dict[str, list[ForecastBatch]]) -> dict[str, list[ForecastBatch]]:
    ensembles = {mid: b for mid, b in batches.items() if mid.endswith("_ens")}
    if not ensembles:
        raise ValueError("ensemble_only needs >= 2 seeds (no *_ens batches were built)")
    return ensembles


def run_ml_command(
    command: MLCommand,
    *,
    eval_cfg: EvalConfig,
    data_cfg: DataConfig,
    cfg_a: MLModelConfig,
    cfg_b: MLModelConfig,
    folds: list[int] | None = None,
    seeds: list[int] | None = None,
    smoke: bool = False,
    run_id: str | None = None,
    features_dir: Path | None = None,
    ml_root: Path | None = None,
    evaluate: bool = True,
    variants: tuple[str, ...] | None = None,
    ensemble_only: bool = False,
) -> MLRunResult:
    """Train every (variant, fold, seed) unit (resumable), then score via the M6 harness.

    ``variants`` restricts which variants run (e.g. a subset of the ablations), so
    independent variant sets can train in parallel processes on one ML run dir.
    ``ensemble_only`` packages only the seed ensembles (``*_ens``) for evaluation.
    """
    rid = run_id or new_run_id()
    root = ml_root or eval_cfg.artifacts.experiments_dir / "ml"
    features_root = Path(features_dir or data_cfg.features_dir)
    ctx = MLContext.load(
        eval_cfg,
        features_root,
        root / rid,
        pick_device(),
        max_epochs=SMOKE_MAX_EPOCHS if smoke else None,
    )
    if folds is None:
        folds = [f for f in SMOKE_FOLDS if f in ctx.folds] if smoke else sorted(ctx.folds)
    if seeds is None:
        if smoke:
            seeds = list(SMOKE_SEEDS)
        else:
            seeds = list(cfg_a.ablation_seeds) if command == "ml-ablations" else eval_cfg.seeds
    unknown = [f for f in folds if f not in ctx.folds]
    if unknown:
        raise ValueError(f"unknown fold ids: {unknown}")

    selected = _select_variants(command, _variants(command, ctx, cfg_a, cfg_b), variants)

    units: list[dict[str, Any]] = []
    batches: dict[str, list[ForecastBatch]] = {}
    for variant, cfg in selected:
        summaries: dict[tuple[int, int], dict[str, Any]] = {}
        for fold_id in folds:
            for seed in seeds:
                summary = train_unit(ctx, variant, cfg, fold_id, seed)
                summaries[(fold_id, seed)] = summary
                units.append(summary)
                logger.info(
                    "unit %s fold=%d seed=%d epochs=%d val_mse=%.4g val_loss=%.4g wall=%.1fs",
                    variant,
                    fold_id,
                    seed,
                    summary["epochs_run"],
                    summary["best_val_mse"],
                    summary["best_val_loss"],
                    summary["wall_seconds"],
                )
        batches.update(build_variant_batches(ctx, variant, cfg, folds, seeds, summaries))
    if ensemble_only:
        batches = _ensembles_only(batches)

    evaluation: EvaluateResult | None = None
    harness_id: str | None = None
    skills: dict[str, dict[str, Any]] = {}
    if evaluate:
        meta = {"command": command, "folds": folds, "seeds": seeds, "smoke": smoke}
        harness_id, evaluation = package_and_evaluate(
            panel=ctx.panel,
            folds=[ctx.folds[f] for f in folds],
            batches=batches,
            ml_run_id=rid,
            eval_cfg=eval_cfg,
            data_cfg=data_cfg,
            features_dir=features_root,
            seed=int(seeds[0]),
            ml_meta=meta,
        )
        for mid in batches:
            skills[mid] = {
                split: split_skill(evaluation.evaluations, mid, split)
                for split in ("validation", "test")
            }
            skills[mid]["repair_failures"] = evaluation.summary["models"][mid][
                "repair_failure_count"
            ]
    # One summary per command: model-a and ml-ablations share an ML run dir.
    (ctx.ml_dir / f"run_summary_{command}.json").write_text(
        json.dumps({"units": units, "skills": skills, "harness_run_id": harness_id}, default=str),
        encoding="utf-8",
    )
    return MLRunResult(rid, harness_id, tuple(units), evaluation, skills)
