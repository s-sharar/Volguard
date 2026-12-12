"""Cell-subset metrics (full grid vs liquid core) from persisted atomic errors.

Trade-based surfaces are noisy in the short/long tenors and deep wings, so the
headline is reported on a liquid-core subset alongside the full grid. Subsets are
plain data (``SUBSETS``); add an entry to add a subset.

Sample convention: ``raw`` uses ``sample == "full"`` atoms; ``repaired`` only
exists as ``sample == "repair_paired"`` atoms, so that is what it uses. Skill vs
the benchmark and DM tests use MATCHED atoms only (inner join on every atom key).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from volguard.evaluation.dm import DMResult, diebold_mariano

N_TENORS = 6
N_MONEYNESS = 9
BENCHMARK_ID = "b0"
POOLED = "pooled"

Cell = tuple[int, int]
DmFn = Callable[..., DMResult]

_ALL_CELLS: frozenset[Cell] = frozenset((t, m) for t in range(N_TENORS) for m in range(N_MONEYNESS))
SUBSETS: dict[str, frozenset[Cell]] = {
    "full": _ALL_CELLS,
    "core": frozenset((t, m) for t in (2, 3, 4) for m in range(1, 8)),
}

_GROUP = ["subset", "domain", "weight_scheme", "variant", "split"]
ATOM_KEYS = [
    "fold_id",
    "split",
    "target_date",
    "tenor_index",
    "moneyness_index",
    "domain",
    "weight_scheme",
    "variant",
]
_DAILY_KEYS = [*_GROUP, "fold_id", "target_date"]
_SAMPLE_FOR_VARIANT = {"raw": "full", "repaired": "repair_paired"}
_MIN_DM_DAYS = 2


def atom_sample_expr() -> pl.Expr:
    """Predicate keeping the sample each variant is evaluated on (works on lazy scans)."""
    cond = pl.lit(False)
    for variant, sample in _SAMPLE_FOR_VARIANT.items():
        cond = cond | ((pl.col("variant") == variant) & (pl.col("sample") == sample))
    return cond


def select_atoms(atomic: pl.DataFrame) -> pl.DataFrame:
    """Keep the sample each variant is evaluated on (raw: full, repaired: paired)."""
    return atomic.filter(atom_sample_expr())


def with_subset(atoms: pl.DataFrame, subsets: dict[str, frozenset[Cell]]) -> pl.DataFrame:
    """Stack one copy of the atoms per subset, restricted to the subset's cells."""
    parts = []
    for name, cells in subsets.items():
        cell_df = pl.DataFrame(
            {"tenor_index": [c[0] for c in cells], "moneyness_index": [c[1] for c in cells]},
            schema={"tenor_index": pl.Int64, "moneyness_index": pl.Int64},
        )
        part = atoms.join(cell_df, on=["tenor_index", "moneyness_index"], how="inner")
        parts.append(part.with_columns(pl.lit(name).alias("subset")))
    return pl.concat(parts)


def _daily(atoms: pl.DataFrame) -> pl.DataFrame:
    """Per (group, fold, day) weighted sums: sum w, sum w*se, sum w*ae, atom count."""
    return atoms.group_by([*_DAILY_KEYS, "model_id"]).agg(
        sw=pl.col("weight").sum(),
        swse=(pl.col("weight") * pl.col("squared_error")).sum(),
        swae=(pl.col("weight") * pl.col("absolute_error")).sum(),
        n_atoms=pl.len(),
    )


def _matched_daily(atoms: pl.DataFrame, benchmark_id: str) -> pl.DataFrame:
    """Per model, daily sums over atoms present in both the model and the benchmark."""
    bench = atoms.filter(pl.col("model_id") == benchmark_id).select(
        [
            *ATOM_KEYS,
            "subset",
            pl.col("weight").alias("w_b"),
            pl.col("squared_error").alias("se_b"),
        ]
    )
    models = atoms.filter(pl.col("model_id") != benchmark_id)
    joined = models.join(bench, on=[*ATOM_KEYS, "subset"], how="inner")
    return joined.group_by([*_DAILY_KEYS, "model_id"]).agg(
        sw_m=pl.col("weight").sum(),
        swse_m=(pl.col("weight") * pl.col("squared_error")).sum(),
        sw_b=pl.col("w_b").sum(),
        swse_b=(pl.col("w_b") * pl.col("se_b")).sum(),
        n_matched=pl.len(),
    )


def _fold_and_pooled(daily: pl.DataFrame, sums: list[str]) -> pl.DataFrame:
    """Aggregate daily sums per fold and pooled across folds (adds a ``fold`` column)."""
    keys = [*_GROUP, "model_id"]
    aggs = [pl.col(c).sum() for c in sums]
    per_fold = daily.group_by([*keys, "fold_id"]).agg(
        *aggs, n_days=pl.col("target_date").n_unique()
    )
    per_fold = per_fold.with_columns(pl.col("fold_id").cast(pl.Utf8).alias("fold")).drop("fold_id")
    pooled = daily.group_by(keys).agg(*aggs, n_days=pl.col("target_date").n_unique())
    pooled = pooled.with_columns(pl.lit(POOLED).alias("fold"))
    return pl.concat([per_fold, pooled.select(per_fold.columns)])


def _dm_rows(matched: pl.DataFrame, lag: int, dm_fn: DmFn) -> pl.DataFrame:
    """DM on pooled daily subset losses (matched days only), in date order."""
    rows: list[dict[str, object]] = []
    keys = [*_GROUP, "model_id"]
    pooled = matched.group_by([*keys, "target_date"]).agg(
        pl.col("swse_m").sum(), pl.col("sw_m").sum(), pl.col("swse_b").sum(), pl.col("sw_b").sum()
    )
    for key, grp in pooled.partition_by(keys, as_dict=True).items():
        if grp.height < _MIN_DM_DAYS:
            continue
        ordered = grp.sort("target_date")
        loss_m = (ordered["swse_m"] / ordered["sw_m"]).to_numpy().astype(np.float64)
        loss_b = (ordered["swse_b"] / ordered["sw_b"]).to_numpy().astype(np.float64)
        res = dm_fn(loss_m, loss_b, lag=lag)
        row = dict(zip(keys, key, strict=True))
        row.update(
            fold=POOLED, dm_stat=res.statistic, dm_p=res.p_value, dm_mean_diff=res.mean_loss_diff
        )
        rows.append(row)
    schema = {k: pl.Utf8 for k in [*keys, "fold"]} | {
        "dm_stat": pl.Float64,
        "dm_p": pl.Float64,
        "dm_mean_diff": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema)


def compute_subset_metrics(
    atomic: pl.DataFrame,
    *,
    dm_lag: int,
    subsets: dict[str, frozenset[Cell]] | None = None,
    benchmark_id: str = BENCHMARK_ID,
    dm_fn: DmFn = diebold_mariano,
) -> pl.DataFrame:
    """Long table of subset metrics: MSE/RMSE/MAE, matched skill vs benchmark, DM."""
    atoms = with_subset(select_atoms(atomic), subsets or SUBSETS)
    base = _fold_and_pooled(_daily(atoms), ["sw", "swse", "swae", "n_atoms"])
    base = base.with_columns(
        mse=pl.col("swse") / pl.col("sw"),
        mae=pl.col("swae") / pl.col("sw"),
    ).with_columns(rmse=pl.col("mse").sqrt())

    matched_daily = _matched_daily(atoms, benchmark_id)
    mt = _fold_and_pooled(matched_daily, ["sw_m", "swse_m", "sw_b", "swse_b", "n_matched"])
    mt = mt.with_columns(
        mse_matched=pl.col("swse_m") / pl.col("sw_m"),
        mse_b0_matched=pl.col("swse_b") / pl.col("sw_b"),
        n_days_matched=pl.col("n_days"),
    ).with_columns(skill_vs_b0=1.0 - pl.col("mse_matched") / pl.col("mse_b0_matched"))
    mt = mt.select(
        *_GROUP,
        "model_id",
        "fold",
        "n_matched",
        "n_days_matched",
        "mse_matched",
        "mse_b0_matched",
        "skill_vs_b0",
    )
    dm = _dm_rows(matched_daily, dm_lag, dm_fn)

    join_keys = [*_GROUP, "model_id", "fold"]
    out = base.join(mt, on=join_keys, how="left").join(dm, on=join_keys, how="left")
    cols = [
        *join_keys,
        "n_days",
        "n_atoms",
        "mse",
        "rmse",
        "mae",
        "n_days_matched",
        "n_matched",
        "mse_matched",
        "mse_b0_matched",
        "skill_vs_b0",
        "dm_stat",
        "dm_p",
        "dm_mean_diff",
    ]
    return out.select(cols).sort(join_keys)


def headline_markdown(
    metrics: pl.DataFrame, *, split: str = "test", weight_scheme: str = "vega"
) -> str:
    """Compact markdown table: pooled, one split/scheme, all subsets/domains/variants."""
    sel = metrics.filter(
        (pl.col("fold") == POOLED)
        & (pl.col("split") == split)
        & (pl.col("weight_scheme") == weight_scheme)
    ).sort(["domain", "variant", "subset", "model_id"])
    head = "| domain | variant | subset | model | days | RMSE | MAE | skill vs b0 | DM p |"
    lines = [
        f"Pooled, split={split}, weight={weight_scheme} (skill/DM on matched atoms)",
        "",
        head,
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in sel.iter_rows(named=True):
        lines.append(
            f"| {r['domain']} | {r['variant']} | {r['subset']} | {r['model_id']} | "
            f"{r['n_days']} | {_fmt(r['rmse'], '.5f')} | {_fmt(r['mae'], '.5f')} | "
            f"{_fmt(r['skill_vs_b0'], '+.3f')} | {_fmt(r['dm_p'], '.3f')} |"
        )
    return "\n".join(lines)


def _fmt(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def latest_atomic_path(run_dir: Path) -> Path:
    """Atomic-error parquet of the newest published evaluation attempt of a run."""
    attempts = sorted(
        p
        for p in (run_dir / "evaluations").iterdir()
        if p.is_dir() and not p.name.startswith(".") and (p / "errors" / "atomic.parquet").exists()
    )
    if not attempts:
        raise FileNotFoundError(f"no evaluation with errors/atomic.parquet under {run_dir}")
    return attempts[-1] / "errors" / "atomic.parquet"
