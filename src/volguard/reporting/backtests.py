"""Load M8 backtest outputs and tabulate T1 (hedging) and T2 (relative value)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from volguard.backtest.hedging import summarise_t1
from volguard.backtest.metrics import summarise_group
from volguard.viz.pnl import LAG_LABELS

logger = logging.getLogger(__name__)
_T1_DAY_KEY = ["model_id", "variant", "split", "issue_date", "target_date"]


@dataclass(frozen=True, slots=True)
class BacktestData:
    """Backtest daily frames for the selected runs (first copy of repeated models wins)."""

    run_ids: tuple[str, ...]
    t1_daily: pl.DataFrame
    t2_daily: pl.DataFrame
    t2_by_structure: pl.DataFrame


def load_backtests(backtests_dir: Path, run_ids: Sequence[str]) -> BacktestData | None:
    """Read ``t1_daily``/``t2_daily``/``t2_by_structure`` of every run that has them."""
    t1: list[pl.DataFrame] = []
    t2: list[pl.DataFrame] = []
    struct: list[pl.DataFrame] = []
    found: list[str] = []
    for rid in run_ids:
        root = backtests_dir / rid
        if not (root / "t2_daily.parquet").exists() or not (root / "t1_daily.parquet").exists():
            logger.info("no backtest outputs for run %s under %s; skipping", rid, backtests_dir)
            continue
        found.append(rid)
        t1.append(pl.read_parquet(root / "t1_daily.parquet"))
        t2.append(pl.read_parquet(root / "t2_daily.parquet"))
        sp = root / "t2_by_structure.parquet"
        struct.append(pl.read_parquet(sp) if sp.exists() else pl.DataFrame())
    if not found:
        return None
    return BacktestData(
        run_ids=tuple(found),
        t1_daily=_dedupe(t1, _T1_DAY_KEY),
        t2_daily=_dedupe_t2(t2),
        t2_by_structure=pl.concat([s for s in struct if s.height], how="diagonal_relaxed")
        if any(s.height for s in struct)
        else pl.DataFrame(),
    )


def _dedupe_t2(frames: Sequence[pl.DataFrame]) -> pl.DataFrame:
    joined = pl.concat(frames, how="diagonal_relaxed")
    return _dedupe([joined], [*t2_keys(joined), "date"])


def _dedupe(frames: Sequence[pl.DataFrame], key: list[str]) -> pl.DataFrame:
    return pl.concat(frames, how="diagonal_relaxed").unique(
        subset=key, keep="first", maintain_order=True
    )


def t1_table(t1_daily: pl.DataFrame, split: str = "test", reference: str = "b0") -> pl.DataFrame:
    """Unexplained-P&L variance reduction vs persistence, pooled/fold/regime scopes.

    The reference model's own DM statistic is floating-point noise, so it is nulled.
    """
    rows = summarise_t1(t1_daily.filter(pl.col("split") == split))
    if not rows:
        return pl.DataFrame()
    frame = pl.DataFrame(rows, infer_schema_length=None)
    noisy = [c for c in ("dm_stat", "dm_p_value") if c in frame.columns]
    is_ref = pl.col("model_id") == reference
    return frame.with_columns(
        [pl.when(is_ref).then(None).otherwise(pl.col(c)).alias(c) for c in noisy]
    )


def t2_keys(frame: pl.DataFrame) -> list[str]:
    """Grouping keys of a T2 daily frame (``lag`` is present once execution lags are swept)."""
    keys = ["model_id", "variant", "scenario"]
    return [*keys, *(["lag"] if "lag" in frame.columns else []), "split"]


def t2_table(t2_daily: pl.DataFrame, split: str = "test") -> pl.DataFrame:
    """Per (model, variant, scenario[, lag]): net/gross P&L, costs, Sharpe, drawdown, regimes."""
    sel = t2_daily.filter(pl.col("split") == split)
    if sel.is_empty():
        return pl.DataFrame()
    keys = t2_keys(sel)
    rows = []
    for key, group in sel.group_by(keys, maintain_order=True):
        item = summarise_group(group)
        regimes = dict(item.pop("pnl_by_regime"))  # type: ignore[call-overload]
        item.pop("stress_windows", None)
        flat: dict[str, object] = dict(zip(keys, key, strict=True))
        flat.update(item)
        flat.update({f"pnl_{name}": val for name, val in regimes.items()})
        rows.append(flat)
    out = pl.DataFrame(rows, infer_schema_length=None)
    if "lag" in out.columns:
        out = out.with_columns(
            pl.col("lag")
            .replace_strict(LAG_LABELS, default=None, return_dtype=pl.Utf8)
            .alias("lag_label")
        )
    order = [k for k in keys if k != "split"]
    return out.sort([*order[:2], *order[3:], order[2]] if "lag" in out.columns else order)
