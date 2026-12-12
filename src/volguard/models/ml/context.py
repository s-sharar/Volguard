"""Shared per-run state for ML training: panel, folds, caches and paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numpy.typing import NDArray

from volguard.config import EvalConfig
from volguard.datasets.types import Fold
from volguard.models.fold_runner import folds_from_manifest
from volguard.models.inputs import EvalPanel, _read_daily_features, load_eval_panel
from volguard.models.ml.anchors import AnchorTable, load_or_calibrate_anchors
from volguard.models.ml.data import FoldData, build_fold_data

FloatArray = NDArray[np.float64]
_DAYS_PER_YEAR = 365.0


@dataclass
class MLContext:
    """Everything a unit fit needs; caches are per-invocation, artifacts per run dir."""

    eval_cfg: EvalConfig
    panel: EvalPanel
    daily: pl.DataFrame
    folds: dict[int, Fold]
    ml_dir: Path
    taus: FloatArray
    d_grid: FloatArray
    device: torch.device
    max_epochs: int | None = None
    _fold_cache: dict[tuple[int, int, int], FoldData] = field(default_factory=dict)
    _anchors: AnchorTable | None = None

    @classmethod
    def load(
        cls,
        eval_cfg: EvalConfig,
        features_dir: Path,
        ml_dir: Path,
        device: torch.device,
        max_epochs: int | None = None,
    ) -> MLContext:
        panel = load_eval_panel(features_dir)
        daily = _read_daily_features(features_dir)
        folds = {f.fold_id: f for f in folds_from_manifest(panel)}
        ml_dir.mkdir(parents=True, exist_ok=True)
        return cls(
            eval_cfg=eval_cfg,
            panel=panel,
            daily=daily,
            folds=folds,
            ml_dir=ml_dir,
            taus=np.asarray(panel.grid_spec.tenors_days, dtype=np.float64) / _DAYS_PER_YEAR,
            d_grid=np.asarray(panel.grid_spec.moneyness, dtype=np.float64),
            device=device,
            max_epochs=max_epochs,
        )

    def fold_data(self, fold_id: int, lookback: int, n_pca: int) -> FoldData:
        key = (fold_id, lookback, n_pca)
        if key not in self._fold_cache:
            self._fold_cache[key] = build_fold_data(
                self.daily,
                self.folds[fold_id],
                lookback_days=lookback,
                taus=self.taus,
                n_pca=n_pca,
            )
        return self._fold_cache[key]

    def anchors(self) -> AnchorTable:
        if self._anchors is None:
            self._anchors = load_or_calibrate_anchors(
                self.daily, self.ml_dir / "anchors", self.taus
            )
        return self._anchors
