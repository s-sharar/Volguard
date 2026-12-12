"""Arbitrage / repair diagnostics pooled across folds."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl

from volguard.reporting.atoms import latest_evaluation_dir

KEYS = ["model_id", "fold_id", "split", "variant", "kind", "scope_key"]
GROUP = ["model_id", "split", "variant", "kind", "scope_key"]
_MAX_SCOPE = "max_magnitude"


def load_diagnostics(runs_dir: Path, run_ids: Sequence[str]) -> pl.DataFrame:
    """Diagnostics of all runs; the first run holding a (model, fold) row wins."""
    out: pl.DataFrame | None = None
    for rid in run_ids:
        path = latest_evaluation_dir(runs_dir, rid) / "diagnostics" / "long.parquet"
        frame = pl.read_parquet(path)
        if out is None:
            out = frame
            continue
        have = out.select("model_id", "fold_id").unique()
        out = pl.concat([out, frame.join(have, on=["model_id", "fold_id"], how="anti")])
    if out is None:
        raise ValueError("no run ids given")
    return out


def aggregate_diagnostics(diag: pl.DataFrame, folds: Sequence[int] | None = None) -> pl.DataFrame:
    """Pool across folds: rate = sum(num)/sum(den); max_magnitude = max over folds.

    ``count`` is the summed numerator (e.g. number of repair failures); distances are
    the pooled mean per day (sum numerator / sum denominator).
    """
    frame = diag if folds is None else diag.filter(pl.col("fold_id").is_in(list(folds)))
    is_max = pl.col("scope_key") == _MAX_SCOPE
    den = pl.col("denominator").sum()
    pooled = pl.when(den > 0).then(pl.col("numerator").sum() / den).otherwise(None)
    return (
        frame.group_by(GROUP)
        .agg(
            pl.when(is_max.first()).then(pl.col("value").max()).otherwise(pooled).alias("value"),
            pl.col("numerator").sum().alias("count"),
            den.alias("denominator"),
            pl.col("fold_id").n_unique().alias("n_folds"),
        )
        .sort(GROUP, nulls_last=True)
    )
