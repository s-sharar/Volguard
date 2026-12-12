"""Orchestrate the M9/M10 report: tables, figures and ``summary.json`` for a set of runs."""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl

from volguard.config import DataConfig, EvalConfig, load_config
from volguard.evaluation.subsets import SUBSETS
from volguard.models.inputs import EvalPanel, load_eval_panel
from volguard.reporting import compare
from volguard.reporting.arbitrage import aggregate_diagnostics, load_diagnostics
from volguard.reporting.atoms import load_atoms, load_paired_atoms
from volguard.reporting.backtests import BacktestData, load_backtests, t1_table, t2_table
from volguard.reporting.figures import FigureInputs, render_figures
from volguard.reporting.regimes import regime_frame
from volguard.reporting.tables import write_table

logger = logging.getLogger(__name__)
DEFAULT_KEY = ("b1", "b4", "model_a_ens", "model_b_ens")
SENSITIVITY_SCHEMES = ("uniform", "vega_reliability")
NOTES = {
    "t2_relative_value": (
        "lag 1 (signal from the previous day's forecast, traded one day later) is the "
        "conservative headline. lag 0 is an upper bound: it trades the fitted surface the "
        "signal is measured on and is inflated by fit-noise reversal."
    ),
    "t1_hedging": "The reference model's own DM statistic is noise and is shown as '-'.",
}
HEADLINE = {"domain": "w", "weight_scheme": "vega", "split": "test"}


def peak_memory_mb() -> float | None:
    """Peak resident set size of this process in MB (None when unavailable)."""
    try:
        if sys.platform == "win32":
            import ctypes  # noqa: PLC0415
            from ctypes import wintypes  # noqa: PLC0415

            class _Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (n, ctypes.c_size_t)
                    for n in (
                        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                        "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                        "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                    )
                ]  # fmt: skip

            counters = _Counters()
            counters.cb = ctypes.sizeof(counters)
            proc = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(  # type: ignore[attr-defined]
                ctypes.c_void_p(proc), ctypes.byref(counters), counters.cb
            )
            return counters.PeakWorkingSetSize / 2**20 if ok else None
        import resource  # noqa: PLC0415

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except (ImportError, OSError, AttributeError):
        return None


def _coverage(atoms: pl.DataFrame) -> pl.DataFrame:
    return (
        atoms.filter((pl.col("variant") == "raw") & (pl.col("domain") == "w"))
        .group_by("model_id")
        .agg(
            pl.col("run_id").first().alias("run_id"),
            pl.col("fold_id").n_unique().alias("n_folds"),
            pl.col("target_date").n_unique().alias("n_days"),
            pl.col("target_date").min().alias("first_date"),
            pl.col("target_date").max().alias("last_date"),
        )
        .sort("model_id")
    )


def _choose_key_models(
    available: Sequence[str], requested: Sequence[str] | None, reference: str
) -> tuple[str, ...]:
    wanted = DEFAULT_KEY if requested is None else tuple(requested)
    return tuple(m for m in wanted if m in set(available) and m != reference)


def _headline(skill: pl.DataFrame, models: Sequence[str]) -> pl.DataFrame:
    return skill.filter(
        (pl.col("domain") == HEADLINE["domain"])
        & (pl.col("weight_scheme") == HEADLINE["weight_scheme"])
        & (pl.col("split") == HEADLINE["split"])
        & pl.col("model_id").is_in(list(models))
    ).select(
        "subset", "variant", "model_id", "n_days", "n_days_matched", "rmse", "mae", "mse",
        "skill", "dm_stat", "dm_p",
    ).sort(["subset", "variant", "model_id"])  # fmt: skip


def _load_all_atoms(runs_dir: Path, run_ids: Sequence[str], split: str) -> pl.DataFrame:
    main = load_atoms(runs_dir, run_ids, split=split, domains=("w", "iv"), weight_schemes=("vega",))
    sens = load_atoms(
        runs_dir, run_ids, split=split, domains=("w",), weight_schemes=SENSITIVITY_SCHEMES
    )
    return pl.concat([main, sens])


def _json_default(value: object) -> object:
    return str(value)


def build_report(
    run_ids: Sequence[str],
    out_dir: Path,
    *,
    reference: str = "b0",
    strong_reference: str | None = "b4",
    key_models: Sequence[str] | None = None,
    eval_cfg: EvalConfig | None = None,
    data_cfg: DataConfig | None = None,
    regimes: pl.DataFrame | None = None,
    panel: EvalPanel | None = None,
    backtests_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute every robustness table and figure; returns the ``summary.json`` payload."""
    started = time.perf_counter()
    eval_cfg = eval_cfg or load_config("eval", EvalConfig)
    runs_dir = Path(eval_cfg.artifacts.runs_dir)
    out_dir = Path(out_dir)
    tables = out_dir / "tables"
    run_list = list(run_ids)
    atoms = _load_all_atoms(runs_dir, run_list, "test")
    models = atoms["model_id"].unique().sort().to_list()
    if reference not in models:
        raise ValueError(f"reference model {reference!r} not found in runs {run_list}")
    keys = _choose_key_models(models, key_models, reference)
    strong = (
        strong_reference if strong_reference in models and strong_reference != reference else None
    )
    if regimes is None:
        data_cfg = data_cfg or load_config("data", DataConfig)
        panel = panel or load_eval_panel(Path(data_cfg.features_dir))
        regimes = regime_frame(eval_cfg, data_cfg, panel)
    lag = eval_cfg.significance.dm_lag

    metrics = compare.skill_metrics(atoms, reference, SUBSETS, lag)
    skill = compare.pooled_skill(metrics)
    by_fold = compare.skill_by_fold(metrics)
    skill_strong = compare.skill_table(atoms, strong, SUBSETS, lag) if strong else None
    vega = atoms.filter(pl.col("weight_scheme") == "vega")
    by_regime = compare.skill_by_regime(vega, regimes, reference, SUBSETS, lag)
    by_cell = compare.skill_by_cell(vega.filter(pl.col("domain") == "w"), reference)
    wsens = compare.weight_sensitivity(skill)
    repair = compare.repair_cost(load_paired_atoms(runs_dir, run_list), SUBSETS)
    diag = load_diagnostics(runs_dir, run_list)
    arb = aggregate_diagnostics(diag)
    fold_starts = atoms.group_by("fold_id").agg(pl.col("target_date").min().alias("test_start"))
    bt = _load_backtest(runs_dir, eval_cfg, run_list, backtests_dir)
    headline = _headline(skill, [reference, *keys])

    result_tables: dict[str, pl.DataFrame] = {
        "skill_summary": headline,
        "skill_all": skill,
        "skill_by_fold": by_fold,
        "skill_by_regime": by_regime,
        "skill_by_cell": by_cell,
        "seed_analysis": compare.seed_analysis(skill),
        "ablation": compare.ablation_table(
            vega.filter(pl.col("domain") == "w"), skill, subsets=SUBSETS, dm_lag=lag
        ),
        "repair_cost": repair,
        "skill_by_year": compare.skill_by_year(
            vega.filter(pl.col("model_id").is_in([reference, *keys])), reference, SUBSETS, lag
        ),
        "lambda_sweep": compare.lambda_sweep(skill, arb),
        "enforcement_tiers": compare.enforcement_tiers(skill, repair, arb),
        "weight_sensitivity": wsens,
        "weight_rank_agreement": compare.rank_agreement(wsens),
        "arbitrage": arb,
        "coverage": _coverage(atoms),
    }
    if skill_strong is not None:
        result_tables["skill_vs_strong_reference"] = skill_strong
    if bt is not None:
        result_tables["t1_hedging"] = t1_table(bt.t1_daily, reference=reference)
        result_tables["t2_relative_value"] = t2_table(bt.t2_daily)
    for name, frame in result_tables.items():
        write_table(frame, tables, name, note=NOTES.get(name))

    figures = render_figures(
        FigureInputs(
            atoms=atoms, reference=reference, strong_reference=strong, key_models=keys,
            skill=skill, skill_strong=skill_strong, by_regime=by_regime, by_fold=by_fold,
            fold_starts=fold_starts, by_cell=by_cell, arbitrage=arb, regimes=regimes,
            panel=panel, runs_dir=runs_dir, backtest=bt,
        ),
        out_dir,
    )  # fmt: skip
    summary = _summary(run_list, reference, strong, keys, atoms, headline, result_tables, figures)
    summary["backtest_runs"] = list(bt.run_ids) if bt else []
    summary["seconds"] = round(time.perf_counter() - started, 1)
    summary["peak_memory_mb"] = peak_memory_mb()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )
    return summary


def _load_backtest(
    runs_dir: Path, eval_cfg: EvalConfig, run_ids: Sequence[str], override: Path | None
) -> BacktestData | None:
    root = override or Path(eval_cfg.artifacts.experiments_dir) / "backtests"
    return load_backtests(root, run_ids)


def _summary(
    run_ids: Sequence[str],
    reference: str,
    strong: str | None,
    keys: Sequence[str],
    atoms: pl.DataFrame,
    headline: pl.DataFrame,
    tables: dict[str, pl.DataFrame],
    figures: dict[str, Path],
) -> dict[str, Any]:
    cov = tables["coverage"]
    return {
        "run_ids": list(run_ids),
        "reference": reference,
        "strong_reference": strong,
        "key_models": list(keys),
        "models": atoms["model_id"].unique().sort().to_list(),
        "headline_filter": HEADLINE,
        "date_range": [str(atoms["target_date"].min()), str(atoms["target_date"].max())],
        "fold_coverage": {r["model_id"]: r["n_folds"] for r in cov.iter_rows(named=True)},
        "n_days_per_model": {r["model_id"]: r["n_days"] for r in cov.iter_rows(named=True)},
        "headline": headline.to_dicts(),
        "tables": sorted(tables),
        "figures": {k: str(v) for k, v in figures.items()},
    }
