"""Shared encoder/GRU trunk and the Model A residual grid forecaster."""

from __future__ import annotations

import torch
from torch import nn

from volguard.models.ml.config import MLModelConfig
from volguard.models.ml.data import N_CELLS, Scalers


def zero_init_(layer: nn.Linear) -> nn.Linear:
    """Zero a linear layer so the untrained network emits exactly zero."""
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class SequenceTrunk(nn.Module):
    """Per-day MLP encoder followed by a 1-layer GRU; returns the last hidden state."""

    def __init__(self, in_dim: int, cfg: MLModelConfig) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, cfg.encoder_hidden),
            nn.GELU(),
            nn.Linear(cfg.encoder_hidden, cfg.latent_dim),
        )
        self.gru = nn.GRU(cfg.latent_dim, cfg.gru_hidden, num_layers=1, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(self.encoder(x))
        return out[:, -1]


class ModelA(nn.Module):
    """Grid forecaster: ``w_hat = w_last + s_cell * o`` (residual) or level inverse."""

    s_cell: torch.Tensor
    mean_z: torch.Tensor
    std_z: torch.Tensor
    tau_cells: torch.Tensor

    def __init__(
        self,
        in_dim: int,
        cfg: MLModelConfig,
        scalers: Scalers,
        tau_cells: torch.Tensor,
    ) -> None:
        super().__init__()
        self.target = cfg.target
        self.trunk = SequenceTrunk(in_dim, cfg)
        self.decoder = nn.Sequential(
            nn.Linear(cfg.gru_hidden, cfg.decoder_hidden),
            nn.GELU(),
            zero_init_(nn.Linear(cfg.decoder_hidden, N_CELLS)),
        )
        self.register_buffer("s_cell", torch.as_tensor(scalers.s_cell, dtype=torch.float64))
        self.register_buffer("mean_z", torch.as_tensor(scalers.grid_mean, dtype=torch.float64))
        self.register_buffer("std_z", torch.as_tensor(scalers.grid_std, dtype=torch.float64))
        self.register_buffer("tau_cells", tau_cells.to(torch.float64))

    def forward(self, x: torch.Tensor, w_last: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        del anchor
        out = self.decoder(self.trunk(x))
        if self.target == "residual":
            return w_last + self.s_cell * out
        return torch.exp(self.mean_z + self.std_z * out) * self.tau_cells
