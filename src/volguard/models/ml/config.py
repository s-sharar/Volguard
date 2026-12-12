"""Pydantic configs for the M7 ML forecasters (``configs/models/model_*.yaml``)."""

from __future__ import annotations

import itertools
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

HP_SEARCH_FOLDS = (0, 1)
HP_SEARCH_SEED = 0
_BINARY_LEVELS = 2


class SearchGrid(BaseModel):
    """Fixed hyperparameter grid searched on folds 0/1 with seed 0.

    ``axes`` maps a model-config field to its candidate values. When the full
    factorial exceeds ``max_configs`` a deterministic half fraction (even
    parity of the per-axis level indices) is used instead.
    """

    model_config = ConfigDict(extra="forbid")

    axes: dict[str, list[Any]] = Field(default_factory=dict)
    tied: list[list[str]] = Field(default_factory=list)
    max_configs: int = Field(default=16, ge=1)

    @model_validator(mode="after")
    def _check(self) -> SearchGrid:
        for group in self.tied:
            if not group or group[0] not in self.axes:
                raise ValueError("each tied group must start with a searched axis")
        return self

    def candidates(self) -> list[dict[str, Any]]:
        """Deterministic list of override dicts (at most ``max_configs``)."""
        names = list(self.axes)
        if not names:
            return [{}]
        index_grid = list(itertools.product(*(range(len(self.axes[n])) for n in names)))
        if len(index_grid) > self.max_configs:
            if any(len(self.axes[n]) != _BINARY_LEVELS for n in names):
                raise ValueError("grid exceeds max_configs and is not a 2-level design")
            index_grid = [idx for idx in index_grid if sum(idx) % 2 == 0]
        if len(index_grid) > self.max_configs:
            raise ValueError("grid still exceeds max_configs after half-fraction")
        out: list[dict[str, Any]] = []
        for idx in index_grid:
            override = {n: self.axes[n][i] for n, i in zip(names, idx, strict=True)}
            for group in self.tied:
                for follower in group[1:]:
                    override[follower] = override[group[0]]
            out.append(override)
        return out


class MLModelConfig(BaseModel):
    """Architecture + optimisation settings for one ML forecaster."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["a", "b"] = "a"
    lookback_days: int = Field(default=20, ge=1)
    latent_dim: int = Field(default=16, ge=1)
    gru_hidden: int = Field(default=32, ge=1)
    encoder_hidden: int = Field(default=64, ge=1)
    decoder_hidden: int = Field(default=64, ge=1)
    use_features: bool = True
    use_quality: bool = True
    lambda_butterfly: float = Field(default=0.1, ge=0.0)
    lambda_calendar: float = Field(default=0.1, ge=0.0)
    target: Literal["residual", "level"] = "residual"
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    batch_size: int = Field(default=64, ge=1)
    max_epochs: int = Field(default=200, ge=1)
    patience: int = Field(default=20, ge=1)
    grad_clip: float = Field(default=1.0, gt=0.0)
    huber_delta: float = Field(default=1.0, gt=0.0)
    n_pca: int = Field(default=3, ge=1)
    torch_threads: int = Field(default=4, ge=1)
    search: SearchGrid = Field(default_factory=SearchGrid)
    # Ablation name -> field overrides (Model A config only).
    ablations: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # Seeds used for ablations (documented budget choice); CLI --seeds overrides.
    ablation_seeds: list[int] = Field(default_factory=lambda: [0])

    def with_overrides(self, **updates: Any) -> MLModelConfig:
        """Return a validated copy with ``updates`` applied (no mutation)."""
        data = self.model_dump()
        data.update(updates)
        return MLModelConfig.model_validate(data)
