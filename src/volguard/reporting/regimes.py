"""Per-day regime labels, computed with the same code path as the harness."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from volguard.config import DataConfig, EvalConfig
from volguard.evaluation.regimes import label_regime
from volguard.models.fold_runner import build_fold_context, folds_from_manifest
from volguard.models.inputs import EvalPanel, load_eval_panel

SCHEMA = {
    "fold_id": pl.Int64,
    "split": pl.Utf8,
    "target_date": pl.Date,
    "regime": pl.Utf8,
    "dvol": pl.Float64,
    "threshold": pl.Float64,
}


def regime_frame(
    eval_cfg: EvalConfig, data_cfg: DataConfig, panel: EvalPanel | None = None
) -> pl.DataFrame:
    """One row per (fold, validation/test target day) with calm/stress/unknown label."""
    panel = panel or load_eval_panel(Path(data_cfg.features_dir))
    rows: list[dict[str, object]] = []
    for fold in folds_from_manifest(panel):
        ctx = build_fold_context(panel, fold, eval_cfg)
        for split in ("validation", "test"):
            for idx in ctx.indices_for(split):
                dvol = float(ctx.dvol[idx])
                rows.append(
                    {
                        "fold_id": fold.fold_id,
                        "split": split,
                        "target_date": ctx.dates[idx],
                        "regime": label_regime(dvol, ctx.dvol_stress_threshold),
                        "dvol": dvol,
                        "threshold": ctx.dvol_stress_threshold,
                    }
                )
    return pl.DataFrame(rows, schema=SCHEMA)
