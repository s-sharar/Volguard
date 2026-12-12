"""Unit fits (variant x fold x seed), HP search and forecast assembly with resume."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from numpy.typing import NDArray
from torch import nn

from volguard.models.fold_runner import apply_w_floor
from volguard.models.ml.config import HP_SEARCH_FOLDS, HP_SEARCH_SEED, MLModelConfig
from volguard.models.ml.context import MLContext
from volguard.models.ml.data import (
    FoldData,
    ModelTensors,
    Scalers,
    fit_scalers,
    make_tensors,
)
from volguard.models.ml.model_a import ModelA
from volguard.models.ml.model_b import ModelB
from volguard.models.ml.train import DeviceTensors, FitResult, fit, predict, seed_everything
from volguard.models.types import FittedBaseline, ForecastBatch, ForecastRecord

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class TrainedModel:
    model: nn.Module
    scalers: Scalers
    result: FitResult
    fd: FoldData
    in_dim: int


def model_id_for(variant: str, seed: int) -> str:
    """``model_a`` for seed 0, ``model_a_s1`` for seed 1, ..."""
    return variant if seed == 0 else f"{variant}_s{seed}"


def unit_dir(ctx: MLContext, variant: str, fold_id: int, seed: int) -> Path:
    return ctx.ml_dir / variant / f"fold_{fold_id:02d}" / f"seed_{seed}"


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, path)


def _tensors(
    ctx: MLContext, cfg: MLModelConfig, fd: FoldData, scalers: Scalers, idx: np.ndarray
) -> DeviceTensors:
    anchors = None
    if cfg.kind == "b":
        anchors = ctx.anchors().lookup([window[-1] for window in fd.ds.input_dates])
    data: ModelTensors = make_tensors(
        fd,
        scalers,
        idx,
        use_features=cfg.use_features,
        use_quality=cfg.use_quality,
        anchors=anchors,
    )
    return DeviceTensors.from_numpy(data, ctx.device)


def _build_model(ctx: MLContext, cfg: MLModelConfig, in_dim: int, scalers: Scalers) -> nn.Module:
    d_grid = torch.as_tensor(ctx.d_grid, dtype=torch.float64)
    if cfg.kind == "a":
        tau_cells = torch.as_tensor(np.repeat(ctx.taus, 9), dtype=torch.float64)
        model: nn.Module = ModelA(in_dim, cfg, scalers, tau_cells)
    else:
        model = ModelB(in_dim, cfg, d_grid, scalers.s_cell)
    return model.double().to(ctx.device)


def train_model(ctx: MLContext, cfg: MLModelConfig, fold_id: int, seed: int) -> TrainedModel:
    """Fit one (config, fold, seed) on train, early-stopping on the validation tail."""
    torch.set_num_threads(cfg.torch_threads)
    fd = ctx.fold_data(fold_id, cfg.lookback_days, cfg.n_pca)
    train_idx, val_idx = fd.indices("train"), fd.indices("validation")
    if train_idx.size == 0 or val_idx.size == 0:
        raise ValueError(f"fold {fold_id} has no train or validation windows")
    scalers = fit_scalers(fd, train_idx)
    train_t = _tensors(ctx, cfg, fd, scalers, train_idx)
    val_t = _tensors(ctx, cfg, fd, scalers, val_idx)
    seed_everything(seed)
    model = _build_model(ctx, cfg, int(train_t.x.shape[2]), scalers)
    d_grid = torch.as_tensor(ctx.d_grid, dtype=torch.float64, device=ctx.device)
    result = fit(model, train_t, val_t, cfg, d_grid, seed=seed, max_epochs=ctx.max_epochs)
    return TrainedModel(model, scalers, result, fd, int(train_t.x.shape[2]))


def _forecast_frame(ctx: MLContext, cfg: MLModelConfig, trained: TrainedModel) -> pl.DataFrame:
    fd = trained.fd
    idx = np.concatenate((fd.indices("validation"), fd.indices("test")))
    data = _tensors(ctx, cfg, fd, trained.scalers, idx)
    pred = predict(trained.model, data).cpu().numpy()
    rows = [
        {
            "split": fd.ds.splits[i],
            "target_date": fd.ds.target_dates[i],
            "issue_date": fd.ds.input_dates[i][-1],
            "w": pred[n].tolist(),
        }
        for n, i in enumerate(idx)
    ]
    return pl.DataFrame(rows)


def train_unit(
    ctx: MLContext, variant: str, cfg: MLModelConfig, fold_id: int, seed: int
) -> dict[str, Any]:
    """Run one unit unless ``done.json`` exists (resume); return its summary."""
    udir = unit_dir(ctx, variant, fold_id, seed)
    done = udir / "done.json"
    if done.exists():
        logger.info("skip %s fold %d seed %d (done)", variant, fold_id, seed)
        return json.loads(done.read_text(encoding="utf-8"))
    udir.mkdir(parents=True, exist_ok=True)
    trained = train_model(ctx, cfg, fold_id, seed)
    torch.save(trained.model.state_dict(), udir / "model.pt")
    trained.scalers.to_npz(udir / "scalers.npz")
    _atomic_json(udir / "history.json", trained.result.history)
    frame = _forecast_frame(ctx, cfg, trained)
    frame.write_parquet(udir / "forecasts.parquet")
    result = trained.result
    summary = {
        "variant": variant,
        "fold_id": fold_id,
        "seed": seed,
        "epochs_run": result.epochs_run,
        "best_epoch": result.best_epoch,
        "best_val_mse": result.best_val_mse,
        "best_val_loss": result.best_val_loss,
        "wall_seconds": result.wall_seconds,
        "n_train": int(trained.fd.indices("train").size),
        "n_forecasts": frame.height,
        "config": cfg.model_dump(exclude={"search", "ablations"}),
    }
    _atomic_json(done, summary)
    return summary


def search_hyperparameters(ctx: MLContext, variant: str, base: MLModelConfig) -> MLModelConfig:
    """Grid search on folds 0/1 with seed 0; the winner is cached in ``frozen.json``."""
    frozen_path = ctx.ml_dir / variant / "frozen.json"
    if frozen_path.exists():
        override = json.loads(frozen_path.read_text(encoding="utf-8"))["override"]
        return base.with_overrides(**override)
    folds = [f for f in HP_SEARCH_FOLDS if f in ctx.folds]
    if not folds:
        raise ValueError("HP search needs fold 0 or 1")
    candidates = base.search.candidates()
    scored: list[dict[str, Any]] = []
    for index, override in enumerate(candidates):
        cfg = base.with_overrides(**override)
        values: list[float] = []
        for fold_id in folds:
            cache = ctx.ml_dir / variant / "search" / f"cand_{index:02d}_fold_{fold_id}.json"
            if cache.exists():
                record = json.loads(cache.read_text(encoding="utf-8"))
            else:
                trained = train_model(ctx, cfg, fold_id, HP_SEARCH_SEED)
                record = {
                    "best_val_mse": trained.result.best_val_mse,
                    "epochs_run": trained.result.epochs_run,
                    "wall_seconds": trained.result.wall_seconds,
                }
                _atomic_json(cache, record)
            values.append(float(record["best_val_mse"]))
        scored.append({"override": override, "score": float(np.mean(values)), "folds": values})
        logger.info(
            "search %s cand %d/%d %s -> %.5g",
            variant,
            index + 1,
            len(candidates),
            override,
            scored[-1]["score"],
        )
    best = min(range(len(scored)), key=lambda i: (scored[i]["score"], i))
    _atomic_json(frozen_path, {"override": scored[best]["override"], "scores": scored})
    return base.with_overrides(**scored[best]["override"])


def _records_from_frame(
    frame: pl.DataFrame, model_id: str, fold_id: int, w_floor: float
) -> list[ForecastRecord]:
    records = []
    for row in frame.iter_rows(named=True):
        floored, neg, pre_min = apply_w_floor(np.asarray(row["w"]).reshape(6, 9), w_floor)
        records.append(
            ForecastRecord(
                model_id=model_id,
                fold_id=fold_id,
                split=row["split"],
                issue_date=row["issue_date"],
                target_date=row["target_date"],
                raw_w=floored,
                pre_floor_negative_count=neg,
                pre_floor_min=pre_min,
            )
        )
    return records


def build_variant_batches(
    ctx: MLContext,
    variant: str,
    cfg: MLModelConfig,
    fold_ids: list[int],
    seeds: list[int],
    summaries: dict[tuple[int, int], dict[str, Any]],
) -> dict[str, list[ForecastBatch]]:
    """One ``ForecastBatch`` per (model_id, fold): each seed plus the seed ensemble."""
    out: dict[str, list[ForecastBatch]] = {}
    hyper = cfg.model_dump(exclude={"search", "ablations"})
    for fold_id in fold_ids:
        fold = ctx.folds[fold_id]
        frames: dict[int, pl.DataFrame] = {
            s: pl.read_parquet(unit_dir(ctx, variant, fold_id, s) / "forecasts.parquet")
            for s in seeds
        }
        for seed, frame in frames.items():
            mid = model_id_for(variant, seed)
            state = {k: v for k, v in summaries[(fold_id, seed)].items() if k != "config"}
            out.setdefault(mid, []).append(_batch(ctx, mid, fold, hyper, state, frame))
        if len(seeds) > 1:
            ens = _ensemble(list(frames.values()))
            mid = f"{variant}_ens"
            state = {"seeds": list(seeds)}
            out.setdefault(mid, []).append(_batch(ctx, mid, fold, hyper, state, ens))
    return out


def _batch(
    ctx: MLContext,
    mid: str,
    fold: Any,
    hyper: dict[str, Any],
    state: dict[str, Any],
    frame: pl.DataFrame,
) -> ForecastBatch:
    fitted = FittedBaseline(
        model_id=mid,
        fold_id=fold.fold_id,
        train_start=fold.train_start,
        train_end=fold.train_end,
        hyperparameters=hyper,
        state=state,
    )
    records = _records_from_frame(frame, mid, fold.fold_id, ctx.eval_cfg.w_floor)
    return ForecastBatch(model_id=mid, fold_id=fold.fold_id, records=tuple(records), fitted=fitted)


def _ensemble(frames: list[pl.DataFrame]) -> pl.DataFrame:
    keyed = [{r["target_date"]: r for r in f.iter_rows(named=True)} for f in frames]
    shared: list[date] = sorted(set.intersection(*(set(k) for k in keyed)))
    rows = []
    for target in shared:
        first = keyed[0][target]
        mean = np.mean([np.asarray(k[target]["w"]) for k in keyed], axis=0)
        rows.append(
            {
                "split": first["split"],
                "target_date": target,
                "issue_date": first["issue_date"],
                "w": mean.tolist(),
            }
        )
    return pl.DataFrame(rows)
