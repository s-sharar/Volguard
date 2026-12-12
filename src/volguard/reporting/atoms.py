"""Load and unify atomic-error tables from several evaluated runs.

Model ids may repeat across runs (``b0`` is re-run inside every harness run). Overlapping
copies must agree exactly; the first occurrence (by run order) is kept. Folds covered by
only one of the copies are unioned, so a partial smoke run never truncates a full run.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import polars as pl

from volguard.evaluation.subsets import ATOM_KEYS, atom_sample_expr

logger = logging.getLogger(__name__)

TOL = 1e-12
PAIRED_SAMPLE = "repair_paired"
_VALUE_COLS = ["squared_error", "absolute_error", "weight"]
_OUT_COLS = [
    "run_id",
    "model_id",
    "sample",
    *ATOM_KEYS,
    *_VALUE_COLS,
]
_OUT_COLS = list(dict.fromkeys(_OUT_COLS))


class AtomIntegrityError(ValueError):
    """Duplicated models disagree across runs, or matched atoms carry different weights."""


def latest_evaluation_dir(runs_dir: Path, run_id: str) -> Path:
    """Newest published evaluation attempt (has ``summary.json`` and atomic errors)."""
    root = runs_dir / run_id / "evaluations"
    attempts = (
        sorted(
            p
            for p in root.iterdir()
            if p.is_dir()
            and not p.name.startswith(".")
            and (p / "summary.json").exists()
            and (p / "errors" / "atomic.parquet").exists()
        )
        if root.is_dir()
        else []
    )
    if not attempts:
        raise FileNotFoundError(f"run {run_id!r} has no finished evaluation under {root}")
    return attempts[-1]


def _scan_run(
    runs_dir: Path, run_id: str, where: Callable[[], pl.Expr]
) -> tuple[Path, pl.DataFrame]:
    path = latest_evaluation_dir(runs_dir, run_id) / "errors" / "atomic.parquet"
    frame = pl.scan_parquet(path).filter(where()).collect()
    return path, frame.with_columns(pl.lit(run_id).alias("run_id")).select(_OUT_COLS)


def _reconcile(existing: pl.DataFrame, new: pl.DataFrame, model_id: str, runs: str) -> pl.DataFrame:
    """Union two copies of one model; shared folds must match atom for atom."""
    shared = set(existing["fold_id"].unique().to_list()) & set(new["fold_id"].unique().to_list())
    if not shared:
        return pl.concat([existing, new])
    shared_list = sorted(shared)
    old_s = existing.filter(pl.col("fold_id").is_in(shared_list))
    new_s = new.filter(pl.col("fold_id").is_in(shared_list))
    both = old_s.join(new_s, on=ATOM_KEYS, how="full", suffix="_new", coalesce=True)
    if both["squared_error"].null_count() or both["squared_error_new"].null_count():
        raise AtomIntegrityError(
            f"model {model_id!r} ({runs}) has different atom sets in shared folds {shared_list}"
        )
    bad = both.filter(
        ((pl.col("squared_error") - pl.col("squared_error_new")).abs() > TOL)
        | ((pl.col("weight") - pl.col("weight_new")).abs() > TOL)
    )
    if bad.height:
        raise AtomIntegrityError(
            f"model {model_id!r} ({runs}) disagrees on {bad.height} atoms "
            f"(squared_error or weight differ by more than {TOL})"
        )
    return pl.concat([existing, new.filter(~pl.col("fold_id").is_in(shared_list))])


def merge_runs(frames: Sequence[tuple[str, pl.DataFrame]]) -> pl.DataFrame:
    """Combine per-run atom frames keeping the first copy of each (model, fold)."""
    owned: dict[str, pl.DataFrame] = {}
    for run_id, frame in frames:
        for (model_id,), part in frame.partition_by("model_id", as_dict=True).items():
            key = str(model_id)
            if key in owned:
                prev = ",".join(owned[key]["run_id"].unique().sort().to_list())
                owned[key] = _reconcile(owned[key], part, key, f"runs {prev} vs {run_id}")
            else:
                owned[key] = part
    if not owned:
        raise ValueError("no atoms loaded")
    return pl.concat([owned[k] for k in sorted(owned)])


def check_weight_consistency(atoms: pl.DataFrame) -> None:
    """Matched comparisons need identical weights for the same atom across models."""
    spread = atoms.group_by(ATOM_KEYS).agg(
        (pl.col("weight").max() - pl.col("weight").min()).alias("spread")
    )
    bad = spread.filter(pl.col("spread") > TOL)
    if bad.height:
        raise AtomIntegrityError(
            f"{bad.height} atoms carry different weights across models "
            f"(max spread {bad['spread'].max():.3g}); matched comparisons are invalid"
        )


def load_atoms(
    runs_dir: Path,
    run_ids: Sequence[str],
    *,
    split: str = "test",
    domains: Sequence[str] = ("w", "iv"),
    weight_schemes: Sequence[str] = ("vega",),
) -> pl.DataFrame:
    """Unified atoms (raw: sample full, repaired: repair_paired) across runs."""

    def where() -> pl.Expr:
        return (
            atom_sample_expr()
            & (pl.col("split") == split)
            & pl.col("domain").is_in(list(domains))
            & pl.col("weight_scheme").is_in(list(weight_schemes))
        )

    frames = []
    for rid in run_ids:
        _, frame = _scan_run(runs_dir, rid, where)
        logger.info("loaded %d atoms from %s", frame.height, rid)
        frames.append((rid, frame))
    atoms = merge_runs(frames)
    check_weight_consistency(atoms)
    return atoms


def load_paired_atoms(
    runs_dir: Path,
    run_ids: Sequence[str],
    *,
    split: str = "test",
    domains: Sequence[str] = ("w",),
    weight_schemes: Sequence[str] = ("vega",),
) -> pl.DataFrame:
    """Raw AND repaired atoms on the repair-paired sample (for the cost of repair)."""

    def where() -> pl.Expr:
        return (
            (pl.col("sample") == PAIRED_SAMPLE)
            & (pl.col("split") == split)
            & pl.col("domain").is_in(list(domains))
            & pl.col("weight_scheme").is_in(list(weight_schemes))
        )

    return merge_runs([(rid, _scan_run(runs_dir, rid, where)[1]) for rid in run_ids])
