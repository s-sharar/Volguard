"""``volguard build-costs``: quoted-spread table from Tardis free-day option chains (M8)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl

from volguard.backtest.config import CostsConfig
from volguard.backtest.cost_model import d_bucket_of
from volguard.config import DataConfig

logger = logging.getLogger(__name__)
_US = 1_000_000
_DAY_US = 86_400 * _US
_COLUMNS = (
    "symbol",
    "timestamp",
    "bid_iv",
    "ask_iv",
    "bid_price",
    "ask_price",
    "mark_iv",
    "underlying_price",
    "expiration",
    "strike_price",
)
SPREAD_SCHEMA = {
    "date": pl.Date,
    "tenor_days": pl.Float64,
    "d_bucket": pl.Int32,
    "spread_iv_median": pl.Float64,
    "spread_iv_p75": pl.Float64,
    "spread_btc_median": pl.Float64,
    "n": pl.Int64,
}


@dataclass(frozen=True, slots=True)
class DayReport:
    day: date
    window_rows: int
    symbols: int
    valid_quotes: int
    kept_quotes: int
    buckets: int
    seconds: float


def snap_micros(day: date, cfg: CostsConfig) -> int:
    snap = datetime(
        day.year, day.month, day.day, cfg.snap_hour_utc, cfg.snap_minute_utc, tzinfo=UTC
    )
    return int(snap.timestamp()) * _US


def last_quotes(path: Path, day: date, cfg: CostsConfig) -> pl.DataFrame:
    """Each BTC symbol's last quote in ``[snap - window, snap]`` (projection + filter pushdown)."""
    snap = snap_micros(day, cfg)
    lo = snap - cfg.quote_window_minutes * 60 * _US
    window = (
        pl.scan_parquet(path)
        .select(*_COLUMNS)
        .filter(pl.col("timestamp").is_between(lo, snap) & pl.col("symbol").str.starts_with("BTC-"))
        .collect()
    )
    last = window.sort("timestamp").group_by("symbol", maintain_order=True).last()
    return last.with_columns(pl.lit(window.height).alias("_window_rows"))


def _atm_iv_by_expiry(quotes: pl.DataFrame) -> pl.DataFrame:
    usable = quotes.filter(pl.col("mark_iv") > 0.0).with_columns(
        (pl.col("strike_price") / pl.col("underlying_price")).log().abs().alias("_abs_k")
    )
    return (
        usable.sort("_abs_k")
        .group_by("expiration", maintain_order=True)
        .first()
        .select("expiration", (pl.col("mark_iv") / 100.0).alias("atm_iv"))
    )


def bucket_quotes(quotes: pl.DataFrame, day: date, cfg: CostsConfig) -> pl.DataFrame:
    """Valid two-sided quotes with tenor / ``|d|`` bucket columns and IV spreads."""
    snap = snap_micros(day, cfg)
    valid = quotes.filter(
        (pl.col("bid_iv") > 0.0)
        & (pl.col("ask_iv") > 0.0)
        & (pl.col("ask_iv") >= pl.col("bid_iv"))
        & (pl.col("underlying_price") > 0.0)
        & (pl.col("strike_price") > 0.0)
    ).with_columns(((pl.col("expiration") - snap) / _DAY_US).alias("days"))
    valid = valid.filter(
        (pl.col("days") >= cfg.min_tenor_days) & (pl.col("days") <= cfg.max_tenor_days)
    ).join(_atm_iv_by_expiry(quotes), on="expiration", how="inner")
    if valid.is_empty():
        return valid
    tenors = np.asarray(cfg.grid_tenors_days, dtype=np.float64)
    days = valid["days"].to_numpy()
    tenor = tenors[np.argmin(np.abs(days[:, None] - tenors[None, :]), axis=1)]
    k = np.log(valid["strike_price"].to_numpy() / valid["underlying_price"].to_numpy())
    d = k / (valid["atm_iv"].to_numpy() * np.sqrt(days / 365.0))
    buckets = np.asarray([d_bucket_of(abs(x), cfg.d_bucket_edges) for x in d], dtype=np.int32)
    return valid.with_columns(
        pl.Series("tenor_days", tenor),
        pl.Series("d_bucket", buckets),
        ((pl.col("ask_iv") - pl.col("bid_iv")) / 100.0).alias("spread_iv"),
        (pl.col("ask_price") - pl.col("bid_price")).alias("spread_btc"),
    )


def aggregate_day(bucketed: pl.DataFrame, day: date) -> pl.DataFrame:
    if bucketed.is_empty():
        return pl.DataFrame(schema=SPREAD_SCHEMA)
    return (
        bucketed.group_by("tenor_days", "d_bucket")
        .agg(
            pl.col("spread_iv").median().alias("spread_iv_median"),
            pl.col("spread_iv").quantile(0.75).alias("spread_iv_p75"),
            pl.col("spread_btc").median().alias("spread_btc_median"),
            pl.len().cast(pl.Int64).alias("n"),
        )
        .with_columns(pl.lit(day).alias("date"))
        .select(list(SPREAD_SCHEMA))
        .cast(SPREAD_SCHEMA)  # type: ignore[arg-type]
        .sort("tenor_days", "d_bucket")
    )


def build_costs(
    data_cfg: DataConfig, cfg: CostsConfig, *, out_path: Path | None = None
) -> tuple[pl.DataFrame, list[DayReport]]:
    """Process every free day under ``raw/tardis_chain`` and write the spread table."""
    root = Path(data_cfg.raw_dir) / "tardis_chain"
    parts = sorted(root.glob("date=*/part.parquet"))
    if not parts:
        raise FileNotFoundError(f"no Tardis free-day partitions under {root}")
    frames: list[pl.DataFrame] = []
    reports: list[DayReport] = []
    started = time.perf_counter()
    for part in parts:
        day = date.fromisoformat(part.parent.name.split("=", 1)[1])
        t0 = time.perf_counter()
        try:
            quotes = last_quotes(part, day, cfg)
            bucketed = bucket_quotes(quotes, day, cfg)
        except (pl.exceptions.PolarsError, ValueError) as exc:
            logger.warning("build-costs %s skipped: %s", day, exc)
            continue
        table = aggregate_day(bucketed, day)
        frames.append(table)
        report = DayReport(
            day=day,
            window_rows=int(quotes["_window_rows"][0]) if quotes.height else 0,
            symbols=quotes.height,
            valid_quotes=bucketed.height,
            kept_quotes=int(table["n"].sum()) if table.height else 0,
            buckets=table.height,
            seconds=time.perf_counter() - t0,
        )
        reports.append(report)
        logger.info(
            "build-costs %s rows=%d symbols=%d valid=%d buckets=%d (%.1fs)",
            day,
            report.window_rows,
            report.symbols,
            report.valid_quotes,
            report.buckets,
            report.seconds,
        )
    table = pl.concat(frames) if frames else pl.DataFrame(schema=SPREAD_SCHEMA)
    target = out_path or Path(data_cfg.curated_dir) / "spreads" / "part.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(".part.parquet.tmp")
    table.write_parquet(tmp, compression="zstd")
    tmp.replace(target)
    logger.info(
        "build-costs done: %d days in %.1fs -> %s",
        len(reports),
        time.perf_counter() - started,
        target,
    )
    return table, reports


def read_spread_table(data_cfg: DataConfig) -> pl.DataFrame:
    path = Path(data_cfg.curated_dir) / "spreads" / "part.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing spread table {path}; run `volguard build-costs`")
    return pl.read_parquet(path)


__all__ = ["DayReport", "build_costs", "read_spread_table"]
