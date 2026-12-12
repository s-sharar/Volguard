"""Fit-noise study: do real Tardis quotes sit at the trade-fitted surface F or at the smoothers' S?

On every Tardis free day in the feature panel's range, build a quote-based surface Q with the
production code (curate_tardis_chain -> load_snap -> build_one_surface), then compare Q with the
trade-fitted panel surface F and with forecasts S issued the day before. Also decomposes daily IV
change variance into i.i.d. fit noise via lag-1 autocorrelation (all panel days).
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl

from volguard.config import CurateConfig, EvalConfig, SurfaceConfig, load_config
from volguard.curate.validate_tardis import curate_tardis_chain
from volguard.experiments.store import RunStore
from volguard.models.inputs import EvalPanel, load_eval_panel
from volguard.surface.pipeline import build_one_surface, load_snap

logger = logging.getLogger("fit_noise")

TARDIS_DIR = Path("data/raw/tardis_chain")
OUT_DIR = Path("experiments/studies/fit_noise")
DOC_PATH = Path("docs/fit-noise.md")
RUNS: dict[str, dict[str, str]] = {
    "20261212T170716Z-b2574f33": {"b0": "b0", "b1": "b1", "b4": "b4"},
    "mlA_v1": {"model_a_ens": "A_ens"},
    "mlB_v1": {"model_b_ens": "B_ens"},
}
VARIANTS = ("mid", "mark")  # mid = (bid_iv+ask_iv)/2 where two-sided, mark = Deribit mark_iv
NT, NM = 6, 9
CORE_T = (2, 3, 4)
CORE_M = tuple(range(1, 8))
N_BOOT = 500
# inverse BTC options only (the file mixes ETH/SOL/XRP/MATIC and linear USDC contracts)
BTC_SYMBOL = r"^BTC-\d+[A-Z]{3}\d+-\d+-[CP]$"
CHAIN_COLS = r"^(symbol|timestamp|type|strike_price|expiration|mark_iv|bid_iv|ask_iv|underlying_price|mark_price)$"
STAT_KEYS = ("n_days", "n_obs", "rmse_qf", "rmse_qs", "beta", "corr", "beta_lo", "beta_hi")


def _reduce_day(day: date, snap: datetime) -> pl.DataFrame:
    """Last quote per instrument at or before the snap (same rule as canonical_from_tardis)."""
    snap_us = int(snap.timestamp() * 1_000_000)
    part = TARDIS_DIR / f"date={day.isoformat()}" / "part.parquet"
    return (
        pl.scan_parquet(part)
        .select(pl.col(CHAIN_COLS))
        .filter((pl.col("timestamp") <= snap_us) & pl.col("symbol").str.contains(BTC_SYMBOL))
        .sort("timestamp")
        .group_by("symbol", maintain_order=True)
        .last()
        .with_columns(pl.col("expiration") // 1000)  # files hold microseconds; normalize expects ms
        .collect(engine="streaming")
    )


def _variant_chain(chain: pl.DataFrame, variant: str) -> pl.DataFrame:
    if variant == "mark":
        return chain.filter(pl.col("mark_iv").is_not_null() & (pl.col("mark_iv") > 0))
    two_sided = (pl.col("bid_iv") > 0) & (pl.col("ask_iv") > 0)
    return chain.filter(two_sided).with_columns(
        ((pl.col("bid_iv") + pl.col("ask_iv")) / 2.0).alias("mark_iv")
    )


def quote_grid(
    chain: pl.DataFrame, day: date, snap: datetime, ccfg: CurateConfig, scfg: SurfaceConfig
) -> np.ndarray:
    """6x9 total-variance grid fitted to a quote snapshot; raises if the build is skipped."""
    curated = curate_tardis_chain(chain.lazy(), snap, ccfg)
    obs = load_snap(curated.lazy(), day, scfg)
    result = build_one_surface(day, obs, scfg)
    if result is None:
        raise ValueError(f"coverage skip ({len(obs)} fittable expiries)")
    return np.asarray(result.grid.w, dtype=np.float64)


def collect_forecasts(
    runs_dir: Path, wanted: set[date]
) -> dict[str, dict[date, tuple[np.ndarray, date]]]:
    """model -> target_date -> (raw_w, issue_date); test split preferred over validation."""
    store = RunStore(runs_dir)
    out: dict[str, dict[date, tuple[np.ndarray, date]]] = {}
    for run_id, models in RUNS.items():
        try:
            batches = store.load_all_batches(run_id)
        except Exception as exc:
            logger.warning("run %s unreadable: %s", run_id, exc)
            continue
        for src, name in models.items():
            best: dict[date, tuple[int, np.ndarray, date]] = {}
            for batch in batches.get(src, []):
                for rec in batch.records:
                    rank = 1 if rec.split == "test" else 0
                    cur = best.get(rec.target_date)
                    if rec.target_date in wanted and (cur is None or rank > cur[0]):
                        best[rec.target_date] = (rank, np.asarray(rec.raw_w), rec.issue_date)
            out[name] = {d: (w, issue) for d, (_, w, issue) in best.items()}
            logger.info("model %s: %d free-day forecasts", name, len(out[name]))
    return out


def _free_days(panel: EvalPanel) -> list[date]:
    days = sorted(date.fromisoformat(p.name.split("=")[1]) for p in TARDIS_DIR.glob("date=*"))
    return [d for d in days if min(panel.dates) <= d <= max(panel.dates)]


def _day_frame(
    day: date,
    iv: dict[str, np.ndarray | None],
    s_iv: dict[str, np.ndarray | None],
) -> pl.DataFrame:
    tt, mm = np.meshgrid(np.arange(NT), np.arange(NM), indexing="ij")
    nan = np.full((NT, NM), np.nan)
    cols: dict[str, object] = {
        "date": [day] * (NT * NM),
        "tenor_index": tt.ravel(),
        "moneyness_index": mm.ravel(),
        "f_iv": iv["F"].ravel() if iv["F"] is not None else nan.ravel(),
    }
    for v in VARIANTS:
        cols[f"q_{v}_iv"] = (iv[v] if iv[v] is not None else nan).ravel()
    for name, arr in s_iv.items():
        cols[f"s_{name}_iv"] = (arr if arr is not None else nan).ravel()
    return pl.DataFrame(cols)


def build_cells(
    panel: EvalPanel, ccfg: CurateConfig, scfg: SurfaceConfig, ecfg: EvalConfig
) -> tuple[pl.DataFrame, pl.DataFrame]:
    taus = np.asarray(scfg.tenor_grid_days, dtype=float)[:, None] / 365.0

    def to_iv(w: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(w, 0.0) / taus)

    days = _free_days(panel)
    in_panel = [d for d in days if d in set(panel.dates)]
    fc = collect_forecasts(Path(ecfg.artifacts.runs_dir), set(in_panel))
    frames: list[pl.DataFrame] = []
    cover: list[dict[str, object]] = []
    for day in days:
        if day not in set(panel.dates):
            cover.append({"date": day, "status": "skipped", "reason": "not in feature panel"})
            continue
        snap = datetime(
            day.year, day.month, day.day, ccfg.snap_hour_utc, ccfg.snap_minute_utc, tzinfo=UTC
        )
        t0 = time.time()
        chain = _reduce_day(day, snap)
        iv: dict[str, np.ndarray | None] = {"F": to_iv(panel.grid_w[panel.index_of(day)])}
        errs: list[str] = []
        for v in VARIANTS:
            try:
                iv[v] = to_iv(quote_grid(_variant_chain(chain, v), day, snap, ccfg, scfg))
            except Exception as exc:
                iv[v] = None
                errs.append(f"{v}: {type(exc).__name__}: {exc}")
        s_iv = {n: (to_iv(m[day][0]) if day in m else None) for n, m in fc.items()}
        gaps = {f"gap_{n}": (day - m[day][1]).days if day in m else None for n, m in fc.items()}
        ok = any(iv[v] is not None for v in VARIANTS)
        row: dict[str, object] = {"date": day, "status": "used" if ok else "skipped"}
        row |= {"reason": "; ".join(errs), "n_quotes": chain.height} | gaps
        cover.append(row)
        logger.info("%s %s (%.1fs) %s", day, row["status"], time.time() - t0, "; ".join(errs))
        if ok:
            frames.append(_day_frame(day, iv, s_iv))
    return pl.concat(frames, how="vertical_relaxed"), pl.DataFrame(cover, infer_schema_length=None)


def _beta_ci(codes: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """95% day-block bootstrap CI for the OLS slope of y on x."""
    n_days = int(codes.max()) + 1
    sums = np.zeros((n_days, 5))
    for j, v in enumerate((np.ones_like(x), x, y, x * x, x * y)):
        np.add.at(sums[:, j], codes, v)
    counts = np.random.default_rng(0).multinomial(n_days, np.full(n_days, 1 / n_days), N_BOOT)
    n, sx, sy, sxx, sxy = (counts @ sums).T
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = (sxy - sx * sy / n) / (sxx - sx * sx / n)
    lo, hi = np.nanpercentile(beta, [2.5, 97.5])
    return float(lo), float(hi)


def _stats(
    codes: np.ndarray, f: np.ndarray, q: np.ndarray, s: np.ndarray | None, with_ci: bool
) -> dict[str, float | int | None]:
    ok = np.isfinite(f) & np.isfinite(q)
    if s is not None:
        ok &= np.isfinite(s)
    out: dict[str, float | int | None] = dict.fromkeys(STAT_KEYS)
    out["n_days"], out["n_obs"] = len(np.unique(codes[ok])), int(ok.sum())
    if not ok.any():
        return out
    y = q[ok] - f[ok]
    out["rmse_qf"] = 100 * float(np.sqrt(np.mean(y * y)))
    if s is None:
        return out
    x = s[ok] - f[ok]
    out["rmse_qs"] = 100 * float(np.sqrt(np.mean((q[ok] - s[ok]) ** 2)))
    if ok.sum() > 2 and x.std() > 0 and y.std() > 0:
        out["beta"] = float(np.cov(x, y)[0, 1] / x.var(ddof=1))
        out["corr"] = float(np.corrcoef(x, y)[0, 1])
        if with_ci:
            out["beta_lo"], out["beta_hi"] = _beta_ci(codes[ok], x, y)
    return out


def summarize(cells: pl.DataFrame) -> pl.DataFrame:
    codes = cells["date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    codes = np.unique(codes, return_inverse=True)[1]
    t, m = cells["tenor_index"].to_numpy(), cells["moneyness_index"].to_numpy()
    f = cells["f_iv"].to_numpy()
    models = [c[2:-3] for c in cells.columns if c.startswith("s_")]
    scopes: dict[tuple[str, int | None, int | None], np.ndarray] = {
        ("full", None, None): np.ones(len(t), bool),
        ("core", None, None): np.isin(t, CORE_T) & np.isin(m, CORE_M),
    }
    for tj in range(NT):
        for mi in range(NM):
            scopes[("cell", tj, mi)] = (t == tj) & (m == mi)
    rows: list[dict[str, object]] = []
    for v in VARIANTS:
        q = cells[f"q_{v}_iv"].to_numpy()
        for (scope, tj, mi), mask in scopes.items():
            for model in [None, *models]:
                s = None if model is None else cells[f"s_{model}_iv"].to_numpy()[mask]
                st = _stats(codes[mask], f[mask], q[mask], s, with_ci=scope != "cell")
                key = dict(variant=v, scope=scope, tenor_index=tj, moneyness_index=mi)
                rows.append(key | {"model": model or "F_only"} | st)
    return pl.DataFrame(rows, infer_schema_length=None)


def autocorr_noise(panel: EvalPanel, scfg: SurfaceConfig) -> dict[str, np.ndarray]:
    """Per-cell rho1 of daily IV changes (consecutive calendar days), noise share, noise sd."""
    taus = np.asarray(scfg.tenor_grid_days, dtype=float)[:, None] / 365.0
    iv = 100.0 * np.sqrt(np.maximum(panel.grid_w, 0.0) / taus)
    ords = np.asarray([d.toordinal() for d in panel.dates])
    d = iv[1:] - iv[:-1]
    consec = np.diff(ords) == 1
    pair = consec[:-1] & consec[1:]
    a, b = d[:-1][pair], d[1:][pair]
    a, b = a - a.mean(0), b - b.mean(0)
    cov1 = (a * b).mean(0)
    rho1 = cov1 / np.sqrt((a * a).mean(0) * (b * b).mean(0))
    return {
        "rho1": rho1,
        "noise_share": np.clip(-2 * rho1, 0, 1),
        "noise_sd": np.sqrt(np.maximum(-cov1, 0.0)),
        "n_pairs": np.full((NT, NM), float(pair.sum())),
    }


def _grid_md(arr: np.ndarray, scfg: SurfaceConfig, fmt: str) -> str:
    head = "| tenor \\ d | " + " | ".join(f"{d:g}" for d in scfg.moneyness_grid) + " |"
    lines = [head, "|---|" + "---:|" * NM]
    for j, tenor in enumerate(scfg.tenor_grid_days):
        vals = " | ".join("n/a" if not np.isfinite(x) else format(x, fmt) for x in arr[j])
        lines.append(f"| {tenor:g}d | {vals} |")
    return "\n".join(lines)


def _f(x: float | None, fmt: str = ".2f") -> str:
    return "n/a" if x is None or not np.isfinite(x) else format(x, fmt)


def _pooled_md(summary: pl.DataFrame, variant: str, scope: str) -> str:
    sub = summary.filter((pl.col("variant") == variant) & (pl.col("scope") == scope))
    lines = [
        "| model | n_days | n_obs | RMSE(Q-F) vp | RMSE(Q-S) vp | beta [95% day-bootstrap] | corr |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for r in sub.iter_rows(named=True):
        ci = (
            f"{_f(r['beta'])} [{_f(r['beta_lo'])}, {_f(r['beta_hi'])}]"
            if r["beta"] is not None
            else "n/a"
        )
        lines.append(
            f"| {r['model']} | {r['n_days']} | {r['n_obs']} | {_f(r['rmse_qf'])} | "
            f"{_f(r['rmse_qs'])} | {ci} | {_f(r['corr'], '.3f')} |"
        )
    return "\n".join(lines)


def _cell_arr(summary: pl.DataFrame, variant: str, col: str) -> np.ndarray:
    sub = summary.filter(
        (pl.col("variant") == variant) & (pl.col("scope") == "cell") & (pl.col("model") == "F_only")
    )
    out = np.full((NT, NM), np.nan)
    for r in sub.iter_rows(named=True):
        out[r["tenor_index"], r["moneyness_index"]] = np.nan if r[col] is None else r[col]
    return out


def _coverage_md(cover: pl.DataFrame) -> str:
    used = cover.filter(pl.col("status") == "used")
    skipped = cover.filter(pl.col("status") == "skipped")
    lines = [
        f"- Free days in panel range: {cover.height}; used: {used.height}; skipped: {skipped.height}."
    ]
    for r in skipped.iter_rows(named=True):
        lines.append(f"  - skipped {r['date']}: {r['reason']}")
    partial = used.filter(pl.col("reason") != "")
    for r in partial.iter_rows(named=True):
        lines.append(f"  - partial {r['date']}: {r['reason']}")
    for c in [c for c in cover.columns if c.startswith("gap_")]:
        g = cover[c].drop_nulls()
        if len(g):
            lines.append(
                f"- Forecast {c[4:]}: {len(g)} free days with a forecast; issue-to-target gap "
                f"median {g.median():g}d, max {g.max()}d."
            )
    return "\n".join(lines)


def _kept_conclusion() -> str:
    old = DOC_PATH.read_text(encoding="utf-8") if DOC_PATH.exists() else ""
    return (
        old[old.index("## Conclusion") :]
        if "## Conclusion" in old
        else "## Conclusion\n\n(pending)\n"
    )


def write_doc(
    summary: pl.DataFrame, cover: pl.DataFrame, ac: dict[str, np.ndarray], scfg: SurfaceConfig
) -> None:
    parts = [
        "# Fit noise study: trade-fitted surface vs real quotes\n",
        "Generated by `scripts/fit_noise_study.py`. Vol points (vp) = 100 x IV.\n",
        "## Method\n",
        "- F = trade-fitted panel surface (`load_eval_panel`), converted to IV via sqrt(w/tau), tau = tenor/365.",
        "- Q = quote surface on the same 6x9 standardized-moneyness grid: Tardis free-day chain, last quote per "
        "instrument at or before 08:05 UTC, `curate_tardis_chain` -> `load_snap` -> `build_one_surface` "
        "(production SVI fit and grid sampling). Two variants: `mid` = (bid_iv+ask_iv)/2 for two-sided quotes "
        "(primary), `mark` = Deribit mark_iv (the code path `curate_tardis_chain` uses by default).",
        "- S = raw (pre-repair) forecast grid for the target day, issued on the previous panel day, from the "
        "harness runs (test split preferred, else validation). Forecast grids are on the same standardized "
        "moneyness d layout as `panel.grid_w` (native k = d*sqrt(w_ATM), see `forecast_geometry_k`).",
        "- beta/corr: OLS slope (with intercept) and correlation of (Q-F) on (S-F), pooled over days and cells; "
        "beta ~ 1 means F's deviation from the smoother is not seen in quotes; beta ~ 0 means F was right. "
        "CI = 500 day-block bootstrap draws. RMSE(Q-F) in model rows is on that model's common sample.",
        "- Noise decomposition: lag-1 autocorrelation rho1 of daily IV changes on consecutive calendar days "
        f"(all panel days, {int(ac['n_pairs'][0, 0])} consecutive triples); share = clip(-2 rho1, 0, 1); "
        "noise sd = sqrt(max(-cov1, 0)) in vp.\n",
        "## Coverage\n",
        _coverage_md(cover) + "\n",
    ]
    for variant in VARIANTS:
        for scope in ("full", "core"):
            label = "liquid core (30/60/90d, |d|<=1.5)" if scope == "core" else "all 54 cells"
            parts += [
                f"## Pooled: {variant} quotes, {label}\n",
                _pooled_md(summary, variant, scope) + "\n",
            ]
    parts += [
        "## rho1 of daily IV changes (6x9)\n",
        _grid_md(ac["rho1"], scfg, ".2f") + "\n",
        "## Implied noise share of daily-change variance (6x9)\n",
        _grid_md(ac["noise_share"], scfg, ".2f") + "\n",
        "## Implied fit-noise sd, vp (6x9)\n",
        _grid_md(ac["noise_sd"], scfg, ".2f") + "\n",
        "## RMSE(Q-F), vp, mid quotes (6x9)\n",
        _grid_md(_cell_arr(summary, "mid", "rmse_qf"), scfg, ".2f") + "\n",
        _kept_conclusion(),
    ]
    DOC_PATH.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    ccfg, scfg = load_config("curate", CurateConfig), load_config("surface", SurfaceConfig)
    ecfg = load_config("eval", EvalConfig)
    panel = load_eval_panel("data/features")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        cells = pl.read_parquet(OUT_DIR / "free_day_cells.parquet")
        cover = pl.read_parquet(OUT_DIR / "coverage.parquet")
    else:
        cells, cover = build_cells(panel, ccfg, scfg, ecfg)
        cells.write_parquet(OUT_DIR / "free_day_cells.parquet")
        cover.write_parquet(OUT_DIR / "coverage.parquet")
    summary = summarize(cells)
    summary.write_parquet(OUT_DIR / "summary.parquet")
    write_doc(summary, cover, autocorr_noise(panel, scfg), scfg)
    logger.info("wrote %s", DOC_PATH)


if __name__ == "__main__":
    main()
