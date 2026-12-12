"""Loss, deterministic seeding and the early-stopped training loop."""

from __future__ import annotations

import copy
import logging
import random
import time
from dataclasses import dataclass, field
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from volguard.models.ml.arbitrage_torch import arbitrage_penalties
from volguard.models.ml.config import MLModelConfig
from volguard.models.ml.data import ModelTensors

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch and request deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True, slots=True)
class DeviceTensors:
    """``ModelTensors`` moved to a torch device."""

    x: torch.Tensor
    w_last: torch.Tensor
    y: torch.Tensor
    weight: torch.Tensor
    vega: torch.Tensor
    anchor: torch.Tensor

    @classmethod
    def from_numpy(cls, data: ModelTensors, device: torch.device) -> DeviceTensors:
        return cls(
            *(
                torch.as_tensor(getattr(data, f), dtype=torch.float64, device=device)
                for f in cls.__slots__
            )
        )

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def take(self, idx: torch.Tensor) -> DeviceTensors:
        return DeviceTensors(*(getattr(self, f)[idx] for f in self.__slots__))


def weighted_huber(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    s_cell: torch.Tensor,
    delta: float,
) -> torch.Tensor:
    """Weighted Huber on ``(pred - target) / s_cell`` (weights mean 1 per sample)."""
    scaled = torch.nn.functional.huber_loss(
        pred / s_cell, target / s_cell, reduction="none", delta=delta
    )
    return (weight * scaled).mean()


def training_loss(
    model: nn.Module, batch: DeviceTensors, cfg: MLModelConfig, d_grid: torch.Tensor
) -> torch.Tensor:
    pred = model(batch.x, batch.w_last, batch.anchor)
    s_cell = cast(torch.Tensor, model.s_cell)
    loss = weighted_huber(pred, batch.y, batch.weight, s_cell, cfg.huber_delta)
    if cfg.kind == "a" and (cfg.lambda_butterfly > 0.0 or cfg.lambda_calendar > 0.0):
        p_bfly, p_cal = arbitrage_penalties(pred.reshape(-1, 6, 9), d_grid)
        loss = loss + cfg.lambda_butterfly * p_bfly + cfg.lambda_calendar * p_cal
    return loss


@torch.no_grad()
def predict(model: nn.Module, data: DeviceTensors, batch_size: int = 512) -> torch.Tensor:
    model.eval()
    outs = [
        model(
            data.x[i : i + batch_size],
            data.w_last[i : i + batch_size],
            data.anchor[i : i + batch_size],
        )
        for i in range(0, len(data), batch_size)
    ]
    return torch.cat(outs, dim=0)


@torch.no_grad()
def validation_mse(model: nn.Module, data: DeviceTensors) -> float:
    """Pooled vega-weighted MSE in total variance (the harness primary metric)."""
    pred = predict(model, data)
    num = (data.vega * (pred - data.y) ** 2).sum()
    den = data.vega.sum().clamp_min(1e-300)
    return float((num / den).item())


@torch.no_grad()
def validation_loss(
    model: nn.Module, data: DeviceTensors, cfg: MLModelConfig, d_grid: torch.Tensor
) -> float:
    model.eval()
    return float(training_loss(model, data, cfg, d_grid).item())


@dataclass(slots=True)
class FitResult:
    best_epoch: int
    best_val_mse: float
    best_val_loss: float
    epochs_run: int
    wall_seconds: float
    history: list[dict[str, float]] = field(default_factory=list)


def fit(
    model: nn.Module,
    train: DeviceTensors,
    val: DeviceTensors,
    cfg: MLModelConfig,
    d_grid: torch.Tensor,
    *,
    seed: int,
    max_epochs: int | None = None,
) -> FitResult:
    """Train with AdamW, early stop on validation vega-MSE, restore the best epoch."""
    started = time.perf_counter()
    epochs = cfg.max_epochs if max_epochs is None else max_epochs
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = len(train)
    best_state = copy.deepcopy(model.state_dict())
    result = FitResult(0, float("inf"), float("inf"), 0, 0.0)
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n, generator=gen).to(train.x.device)
        running = 0.0
        for start in range(0, n, cfg.batch_size):
            batch = train.take(order[start : start + cfg.batch_size])
            opt.zero_grad(set_to_none=True)
            loss = training_loss(model, batch, cfg, d_grid)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            running += float(loss.item()) * len(batch)
        val_mse = validation_mse(model, val)
        val_loss = validation_loss(model, val, cfg, d_grid)
        result.history.append(
            {"epoch": epoch, "train_loss": running / n, "val_loss": val_loss, "val_mse": val_mse}
        )
        result.epochs_run = epoch
        if val_mse < result.best_val_mse:
            result.best_epoch, result.best_val_mse, result.best_val_loss = epoch, val_mse, val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    model.load_state_dict(best_state)
    result.wall_seconds = time.perf_counter() - started
    logger.info(
        "fit seed=%d epochs=%d best_epoch=%d val_mse=%.4g wall=%.1fs",
        seed,
        result.epochs_run,
        result.best_epoch,
        result.best_val_mse,
        result.wall_seconds,
    )
    return result
