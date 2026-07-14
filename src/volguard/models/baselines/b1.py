"""B1 per-cell recursive EWMA baseline."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
from numpy.typing import NDArray

from volguard.config import EvalConfig
from volguard.models.baselines.common import ewma_forecast, train_cell_weights
from volguard.models.fold_runner import FoldContext, HyperParams
from volguard.models.types import FittedBaseline

FloatArray = NDArray[np.float64]


def _one_step_train_loss(ctx: FoldContext, lam: float, taus: FloatArray) -> FloatArray:
    """Return training-only weighted one-step MSE for every surface cell."""
    weighted_sse = np.zeros(ctx.grid_w.shape[1:], dtype=np.float64)
    weight_sum = np.zeros_like(weighted_sse)
    unweighted_sse = np.zeros_like(weighted_sse)
    count = 0
    for index in ctx.train_indices:
        if index == 0:
            continue
        pred = ewma_forecast(ctx.grid_w[:index], lam)
        target = ctx.grid_w[index]
        weights = train_cell_weights(
            ctx.reliability[index],
            ctx.grid_k[index],
            target,
            taus,
        )
        squared_error = (pred - target) ** 2
        weighted_sse += weights * squared_error
        weight_sum += weights
        unweighted_sse += squared_error
        count += 1
    if count == 0:
        raise ValueError("need at least two training days to tune EWMA")
    return np.divide(
        weighted_sse,
        weight_sum,
        out=unweighted_sse / count,
        where=weight_sum > 0.0,
    )


def _lambda_grid(value: object, shape: tuple[int, int]) -> FloatArray:
    """Normalize persisted scalar or cellwise lambda hyperparameters."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(shape, float(array), dtype=np.float64)
    if array.shape != shape:
        raise ValueError("lambda hyperparameter must be scalar or match the surface shape")
    if not np.all(np.isfinite(array)) or np.any((array <= 0.0) | (array > 1.0)):
        raise ValueError("lambda hyperparameters must be finite and in (0, 1]")
    return array


def _cellwise_ewma_forecast(history: FloatArray, lambda_grid: FloatArray) -> FloatArray:
    """Recursively smooth a history using a separate lambda for every cell."""
    hist = np.asarray(history, dtype=np.float64)
    if hist.shape[0] == 0:
        raise ValueError("EWMA history must be non-empty")
    if hist.shape[1:] != lambda_grid.shape:
        raise ValueError("lambda grid must match history cells")
    state = hist[0].copy()
    for realized in hist[1:]:
        state = lambda_grid * realized + (1.0 - lambda_grid) * state
    return state


class EWMABaseline:
    """Per-cell recursive EWMA tuned on training-only one-step loss."""

    model_id = "b1"

    def fit(
        self,
        ctx: FoldContext,
        *,
        cfg: EvalConfig,
        tune: bool,
        frozen_hyperparameters: HyperParams | None,
    ) -> FittedBaseline:
        lambdas = sorted(float(value) for value in cfg.baselines.ewma_lambdas)
        shape = ctx.grid_w.shape[1:]
        if frozen_hyperparameters is not None and "lambda" in frozen_hyperparameters:
            chosen = _lambda_grid(frozen_hyperparameters["lambda"], shape)
            trace: list[dict[str, Any]] = [{"source": "frozen"}]
        elif tune or frozen_hyperparameters is None:
            losses = np.stack([_one_step_train_loss(ctx, lam, ctx.taus) for lam in lambdas], axis=0)
            chosen_indices = np.argmin(losses, axis=0)
            chosen = np.asarray(lambdas, dtype=np.float64)[chosen_indices]
            trace = [
                {"lambda": lam, "mean_train_vw_mse": float(np.mean(losses[index]))}
                for index, lam in enumerate(lambdas)
            ]
        else:
            chosen = np.full(shape, lambdas[0], dtype=np.float64)
            trace = [{"lambda": lambdas[0], "source": "default"}]
        return FittedBaseline(
            model_id=self.model_id,
            fold_id=ctx.fold.fold_id,
            train_start=ctx.fold.train_start,
            train_end=ctx.fold.train_end,
            hyperparameters={"lambda": chosen.tolist()},
            state={"tuning_trace": trace},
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
            raise ValueError("EWMA requires at least one realized surface")
        if ctx.dates[history_end - 1] != issue_date:
            raise ValueError("history must end at the issue date")
        lambdas = _lambda_grid(fitted.hyperparameters["lambda"], ctx.grid_w.shape[1:])
        return _cellwise_ewma_forecast(ctx.grid_w[:history_end], lambdas)
