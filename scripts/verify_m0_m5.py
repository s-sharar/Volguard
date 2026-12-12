"""Verify the M0-M5 datasets on real data and write docs/data-coverage.md.

Checks: per-stage date coverage and gaps, QC reason codes, timestamp lineage
(every source timestamp <= snap_ts), M5 target == raw M4 fitted grid (no repair),
6x9 cell order, split-manifest integrity, and the surface QC distribution.

Usage: uv run python scripts/verify_m0_m5.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "docs" / "data-coverage.md"
TENORS = (7, 14, 30, 60, 90, 180)
MONEYNESS = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)


def _partition_dates(path: Path) -> list[date]:
    return sorted(
        date.fromisoformat(p.name.split("=", 1)[1]) for p in path.glob("date=*") if p.is_dir()
    )


def _gaps(dates: list[date]) -> list[str]:
    out = []
    for a, b in zip(dates, dates[1:], strict=False):
        if (b - a).days > 1:
            out.append(f"{a + timedelta(days=1)}..{b - timedelta(days=1)}")
    return out


def coverage() -> tuple[list[str], dict[str, object]]:
    lines = ["| Stage | First | Last | Days | Gaps |", "|---|---|---|---|---|"]
    facts: dict[str, object] = {}
    months = sorted(p.name.split("=")[1] for p in (DATA / "raw/trades_options").glob("month=*"))
    trades = pl.scan_parquet(str(DATA / "raw/trades_options/month=*/part.parquet"))
    n_trades = trades.select(pl.len()).collect().item()
    lines.append(f"| raw trades_options | {months[0]} | {months[-1]} | {n_trades:,} trades | - |")
    tardis = _partition_dates(DATA / "raw/tardis_chain")
    lines.append(
        f"| raw tardis_chain (free days) | {tardis[0]} | {tardis[-1]} | {len(tardis)} | - |"
    )
    for stage in ("curated/quotes_norm", "curated/surfaces_daily", "features/daily"):
        ds = _partition_dates(DATA / stage)
        gaps = _gaps(ds)
        facts[stage] = {"first": str(ds[0]), "last": str(ds[-1]), "n": len(ds), "gaps": gaps}
        lines.append(f"| {stage} | {ds[0]} | {ds[-1]} | {len(ds)} | {', '.join(gaps) or 'none'} |")
    snaps = DATA / "raw/ticker_snapshots"
    lines.append(
        f"| raw ticker_snapshots (collector) | - | - | {'present' if snaps.exists() else 'absent'} | - |"
    )
    return lines, facts


def qc_codes() -> list[str]:
    qc = pl.read_parquet(DATA / "features/qc/part.parquet")
    status = Counter(qc["status"].to_list())
    codes: Counter[str] = Counter()
    for detail in qc["detail"].to_list():
        for code in (detail or "").split(","):
            if code.strip():
                codes[code.strip()] += 1
    lines = [
        f"Status counts: {dict(status)} (of {qc.height} dates).",
        "",
        "| Reason code | Dates | Share |",
        "|---|---|---|",
    ]
    lines += [f"| {c} | {n} | {n / qc.height:.1%} |" for c, n in codes.most_common()]
    return lines


def load_daily() -> pl.DataFrame:
    parts = sorted((DATA / "features/daily").glob("date=*/part.parquet"))
    return pl.concat([pl.read_parquet(p) for p in parts], how="vertical_relaxed").sort("snap_date")


def lineage(daily: pl.DataFrame) -> list[str]:
    ts_cols = [c for c in daily.columns if c.endswith("_source_ts")] + ["max_source_ts"]
    lines = [
        "| Source column | Non-null | Violations (> snap_ts) | Max age (h) |",
        "|---|---|---|---|",
    ]
    bad_total = 0
    for col in ts_cols:
        sub = daily.filter(pl.col(col).is_not_null())
        viol = sub.filter(pl.col(col) > pl.col("snap_ts")).height
        bad_total += viol
        age = sub.select(((pl.col("snap_ts") - pl.col(col)).dt.total_seconds() / 3600).max()).item()
        lines.append(f"| {col} | {sub.height} | {viol} | {age if age is None else round(age, 1)} |")
    lines.append("")
    lines.append(
        f"**Lineage verdict:** {'PASS' if bad_total == 0 else f'FAIL ({bad_total} violations)'}"
    )
    return lines


def target_integrity(daily: pl.DataFrame) -> list[str]:
    max_diff = 0.0
    mismatched: list[str] = []
    order_ok = True
    sample = daily["snap_date"].to_list()
    for snap in sample:
        part = DATA / "curated/surfaces_daily" / f"date={snap}" / "part.parquet"
        grid = (
            pl.read_parquet(part)
            .filter(pl.col("record_kind") == "grid")
            .select("tau", "moneyness", "grid_w")
        )
        grid = grid.with_columns((pl.col("tau") * 365).round(0).alias("tenor_days"))
        m4 = np.full((6, 9), np.nan)
        for row in grid.iter_rows(named=True):
            if row["tenor_days"] in TENORS and row["moneyness"] in MONEYNESS:
                m4[TENORS.index(int(row["tenor_days"])), MONEYNESS.index(row["moneyness"])] = row[
                    "grid_w"
                ]
        m5 = np.asarray(
            daily.filter(pl.col("snap_date") == snap)["grid_w"].item(), dtype=float
        ).reshape(6, 9)
        if np.isnan(m4).any():
            order_ok = False
            mismatched.append(f"{snap}(missing M4 cells)")
            continue
        diff = float(np.max(np.abs(m4 - m5)))
        max_diff = max(max_diff, diff)
        if diff > 1e-12:
            mismatched.append(str(snap))
    verdict = "PASS" if not mismatched else f"FAIL ({len(mismatched)} dates, e.g. {mismatched[:5]})"
    return [
        f"Compared {len(sample)} dates: max |w_M5 - w_M4| = {max_diff:.3e}; cell order tenor-major 6x9 = {order_ok}.",
        f"**Target verdict (M5 target is the unrepaired M4 fit):** {verdict}",
    ]


def splits(daily: pl.DataFrame) -> list[str]:
    sp = pl.read_parquet(DATA / "features/splits/part.parquet")
    lines = ["| Fold | Train | Val | Test | Test range | Tune |", "|---|---|---|---|---|---|"]
    problems = []
    for fid in sorted(sp["fold_id"].unique().to_list()):
        f = sp.filter(pl.col("fold_id") == fid)
        r = f.row(0, named=True)
        counts = {s: f.filter(pl.col("split") == s).height for s in ("train", "validation", "test")}
        mx = {s: f.filter(pl.col("split") == s)["target_date"].max() for s in counts}
        mn = {s: f.filter(pl.col("split") == s)["target_date"].min() for s in counts}
        if not (mx["train"] < mn["validation"] and mx["validation"] < mn["test"]):
            problems.append(f"fold {fid} ordering")
        if r["tune_hyperparameters"] != (fid < 2):
            problems.append(f"fold {fid} tune flag")
        lines.append(
            f"| {fid} | {counts['train']} | {counts['validation']} | {counts['test']} | {r['test_start']}..{r['test_end']} | {r['tune_hyperparameters']} |"
        )
    lines.append("")
    lines.append(f"**Split verdict:** {'PASS' if not problems else 'FAIL ' + str(problems)}")
    return lines


def surface_quality(daily: pl.DataFrame) -> list[str]:
    d = daily.with_columns(pl.col("snap_date").dt.year().alias("year"))
    agg = (
        d.group_by("year")
        .agg(
            pl.len().alias("days"),
            pl.col("surface_mean_fit_rmse").median().alias("med_fit_rmse"),
            pl.col("surface_min_slice_n_obs").median().alias("med_min_slice_nobs"),
            pl.col("surface_interp_fraction").mean().alias("interp_frac"),
            pl.col("surface_extrap_fraction").mean().alias("extrap_frac"),
            (pl.col("surface_model_ok").cast(pl.Float64).mean()).alias("model_arb_free_share"),
        )
        .sort("year")
    )
    lines = [
        "| Year | Days | Median fit RMSE | Median min-slice n_obs | Interp frac | Extrap frac | Arb-free share (model domain) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in agg.iter_rows(named=True):
        lines.append(
            f"| {r['year']} | {r['days']} | {r['med_fit_rmse']:.4f} | {r['med_min_slice_nobs']:.0f} | {r['interp_frac']:.2%} | {r['extrap_frac']:.2%} | {r['model_arb_free_share']:.1%} |"
        )
    extrap = (
        np.asarray(daily["grid_extrap_flag"].to_list(), dtype=float).reshape(-1, 6, 9).mean(axis=0)
    )
    lines += [
        "",
        "Extrapolated-cell share by tenor (rows) x d (cols):",
        "",
        "| tenor | " + " | ".join(f"{m:+.1f}" for m in MONEYNESS) + " |",
        "|---|" + "---|" * 9,
    ]
    for i, t in enumerate(TENORS):
        lines.append(f"| {t}d | " + " | ".join(f"{v:.0%}" for v in extrap[i]) + " |")
    return lines


def main() -> int:
    cov_lines, facts = coverage()
    daily = load_daily()
    sections = [
        "# Data coverage and M0-M5 verification",
        "",
        "Generated by `uv run python scripts/verify_m0_m5.py` (do not edit by hand).",
        "",
        "## Coverage by stage",
        *cov_lines,
        "",
        "## Feature-stage QC (soft warnings; structural rejects drop the date)",
        *qc_codes(),
        "",
        "## Timestamp lineage (look-ahead check)",
        *lineage(daily),
        "",
        "## Target integrity",
        *target_integrity(daily),
        "",
        "## Walk-forward folds",
        *splits(daily),
        "",
        "## Surface quality by year",
        *surface_quality(daily),
    ]
    OUT.write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(json.dumps(facts, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
