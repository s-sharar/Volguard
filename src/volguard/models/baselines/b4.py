"""B4 per-cell HAR-style weighted ridge using RV/DVOL features."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
from numpy.typing import NDArray

from volguard.config import EvalConfig
from volguard.models.baselines.common import ridge_closed_form, train_cell_weights
from volguard.models.fold_runner import FoldContext, HyperParams
from volguard.models.types import FittedBaseline

FloatArray = NDArray[np.float64]
_N_CELLS = 54
_SCALE_EPS = 1e-12
_FEATURE_MATRIX_NDIM = 2
_FEATURE_BATCH_NDIM = 3


def _rolling_mean(history: FloatArray, window: int) -> FloatArray:
    """Mean of the last ``window`` surfaces in ``history``."""
    if history.shape[0] == 0:
        raise ValueError("rolling mean needs non-empty history")
    take = history[-window:] if history.shape[0] >= window else history
    return np.mean(take, axis=0)


def _feature_matrix(
    ctx: FoldContext,
    history_end: int,
    mean_windows: list[int],
) -> FloatArray:
    """Build one own-cell HAR design row per output cell at the issue date."""
    issue = history_end - 1
    own_cell_columns = [ctx.grid_w[issue].reshape(_N_CELLS, 1)]
    own_cell_columns.extend(
        _rolling_mean(ctx.grid_w[:history_end], window).reshape(_N_CELLS, 1)
        for window in mean_windows
    )
    market = np.broadcast_to(ctx.features[issue], (_N_CELLS, ctx.features.shape[1]))
    return np.concatenate([*own_cell_columns, market], axis=1)


def _impute_and_scale_train(
    rows: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Train-only per-head median imputation, missing indicators, and scaling."""
    x = np.asarray(rows, dtype=np.float64)
    if x.ndim != _FEATURE_BATCH_NDIM or x.shape[1] != _N_CELLS:
        raise ValueError("ridge features must have shape (n, 54, p)")
    _, n_cells, n_features = x.shape
    medians = np.zeros((n_cells, n_features), dtype=np.float64)
    scales = np.ones_like(medians)
    missing = ~np.isfinite(x)
    filled = x.copy()
    for cell in range(n_cells):
        for feature in range(n_features):
            column = x[:, cell, feature]
            finite = column[np.isfinite(column)]
            median = float(np.median(finite)) if finite.size else 0.0
            medians[cell, feature] = median
            filled[:, cell, feature] = np.where(np.isfinite(column), column, median)
            std = float(np.std(filled[:, cell, feature]))
            scales[cell, feature] = std if std > _SCALE_EPS else 1.0
    scaled = (filled - medians[None, :, :]) / scales[None, :, :]
    return np.concatenate([scaled, missing.astype(np.float64)], axis=2), medians, scales


def _transform_matrix(rows: FloatArray, medians: FloatArray, scales: FloatArray) -> FloatArray:
    """Apply train-fitted imputation/scaling to one or more feature matrices."""
    values = np.asarray(rows, dtype=np.float64)
    missing = ~np.isfinite(values)
    if values.ndim == _FEATURE_MATRIX_NDIM:
        filled = np.where(np.isfinite(values), values, medians)
        scaled = (filled - medians) / scales
        return np.concatenate([scaled, missing.astype(np.float64)], axis=1)
    if values.ndim == _FEATURE_BATCH_NDIM:
        filled = np.where(np.isfinite(values), values, medians[None, :, :])
        scaled = (filled - medians[None, :, :]) / scales[None, :, :]
        return np.concatenate([scaled, missing.astype(np.float64)], axis=2)
    raise ValueError("ridge features must be a matrix or batch of matrices")


def _build_supervised(
    ctx: FoldContext,
    indices: list[int],
    mean_windows: list[int],
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return own-cell features, flat targets, and cell weights."""
    rows: list[FloatArray] = []
    targets: list[FloatArray] = []
    weights: list[FloatArray] = []
    for index in indices:
        if index == 0:
            continue
        rows.append(_feature_matrix(ctx, index, mean_windows))
        targets.append(ctx.grid_w[index].ravel())
        weights.append(
            train_cell_weights(
                ctx.reliability[index],
                ctx.grid_k[index],
                ctx.grid_w[index],
                ctx.taus,
            ).ravel()
        )
    if not rows:
        raise ValueError("ridge needs at least one supervised pair")
    return np.asarray(rows), np.asarray(targets), np.asarray(weights)


def _ridge_heads(alpha: float, x: FloatArray, y: FloatArray, w: FloatArray) -> FloatArray:
    """Fit one independent ridge head per cell using only that cell's HAR state."""
    betas = np.zeros((_N_CELLS, x.shape[2] + 1), dtype=np.float64)
    for cell in range(_N_CELLS):
        cell_weights = w[:, cell]
        betas[cell] = ridge_closed_form(
            x[:, cell, :],
            y[:, cell],
            alpha,
            sample_weight=cell_weights if np.sum(cell_weights) > 0.0 else None,
        )
    return betas


def _weighted_mse(betas: FloatArray, x: FloatArray, y: FloatArray, w: FloatArray) -> float:
    total = 0.0
    weight_sum = 0.0
    for cell in range(_N_CELLS):
        beta = betas[cell]
        pred = x[:, cell, :] @ beta[:-1] + beta[-1]
        total += float(np.sum(w[:, cell] * (pred - y[:, cell]) ** 2))
        weight_sum += float(np.sum(w[:, cell]))
    return total / weight_sum if weight_sum > 0.0 else float("inf")


class RidgeBaseline:
    """Independent own-cell HAR ridge heads with train-only preprocessing."""

    model_id = "b4"

    def fit(
        self,
        ctx: FoldContext,
        *,
        cfg: EvalConfig,
        tune: bool,
        frozen_hyperparameters: HyperParams | None,
    ) -> FittedBaseline:
        mean_windows = list(cfg.baselines.ridge_mean_windows)
        alphas = list(cfg.baselines.ridge_alphas)
        x_train_raw, y_train, w_train = _build_supervised(
            ctx, list(ctx.train_indices), mean_windows
        )
        x_train, medians, scales = _impute_and_scale_train(x_train_raw)

        if frozen_hyperparameters is not None and "alpha" in frozen_hyperparameters:
            alpha = float(frozen_hyperparameters["alpha"])  # type: ignore[arg-type]
            trace: list[dict[str, Any]] = [{"alpha": alpha, "source": "frozen"}]
        elif tune and ctx.validation_indices:
            x_val_raw, y_val, w_val = _build_supervised(
                ctx, list(ctx.validation_indices), mean_windows
            )
            x_val = _transform_matrix(x_val_raw, medians, scales)
            scored = []
            for candidate in alphas:
                betas = _ridge_heads(candidate, x_train, y_train, w_train)
                scored.append((_weighted_mse(betas, x_val, y_val, w_val), candidate))
            scored.sort(key=lambda item: (item[0], item[1]))
            alpha = float(scored[0][1])
            trace = [{"alpha": a, "validation_vw_mse": loss} for loss, a in scored]
        else:
            scored = []
            for candidate in alphas:
                betas = _ridge_heads(candidate, x_train, y_train, w_train)
                scored.append((_weighted_mse(betas, x_train, y_train, w_train), candidate))
            scored.sort(key=lambda item: (item[0], item[1]))
            alpha = float(scored[0][1])
            trace = [{"alpha": a, "train_vw_mse": loss} for loss, a in scored]

        betas = _ridge_heads(alpha, x_train, y_train, w_train)
        zero_weight_fallback_cells = np.flatnonzero(np.sum(w_train, axis=0) <= 0.0).tolist()
        har_names = ("w_t", *(f"w_mean_{window}" for window in mean_windows))
        return FittedBaseline(
            model_id=self.model_id,
            fold_id=ctx.fold.fold_id,
            train_start=ctx.fold.train_start,
            train_end=ctx.fold.train_end,
            hyperparameters={"alpha": alpha, "mean_windows": mean_windows},
            state={
                "betas": betas,
                "medians": medians,
                "scales": scales,
                "tuning_trace": trace,
                "feature_names": (*har_names, *ctx.feature_names),
                "zero_weight_fallback_cells": zero_weight_fallback_cells,
            },
        )

    def predict_next(
        self,
        fitted: FittedBaseline,
        *,
        ctx: FoldContext,
        history_end: int,
        issue_date: date,
        target_date: date,
        cfg: EvalConfig,
    ) -> FloatArray:
        del target_date, cfg
        if history_end <= 0:
            raise ValueError("ridge requires at least one realized surface")
        if ctx.dates[history_end - 1] != issue_date:
            raise ValueError("history must end at the issue date")
        mean_windows = list(fitted.hyperparameters["mean_windows"])  # type: ignore[arg-type]
        raw = _feature_matrix(ctx, history_end, mean_windows)
        medians = np.asarray(fitted.state["medians"], dtype=np.float64)
        scales = np.asarray(fitted.state["scales"], dtype=np.float64)
        betas = np.asarray(fitted.state["betas"], dtype=np.float64)
        design = _transform_matrix(raw, medians, scales)
        pred = np.sum(betas[:, :-1] * design, axis=1) + betas[:, -1]
        return pred.reshape(6, 9)
