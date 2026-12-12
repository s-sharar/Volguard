"""Write report tables as parquet + markdown."""

from __future__ import annotations

import math
from pathlib import Path

import polars as pl

SCI_HIGH = 1e4
SCI_LOW = 1e-3
_P_COLS = ("dm_p", "dm_p_vs_full", "dm_p_value")


def _fmt(name: str, value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if math.isnan(value):
            return "-"
        if name in _P_COLS:
            return f"{value:.3f}"
        if abs(value) >= SCI_HIGH or (value != 0 and abs(value) < SCI_LOW):
            return f"{value:.3e}"
        return f"{value:.4f}"
    return str(value)


def to_markdown(frame: pl.DataFrame, *, title: str | None = None, note: str | None = None) -> str:
    """GitHub-flavoured markdown table of a frame (floats to 4 dp, p-values to 3 dp)."""
    lines: list[str] = []
    if title:
        lines += [f"### {title}", ""]
    if note:
        lines += [note, ""]
    if frame.is_empty():
        return "\n".join([*lines, "_no rows_", ""])
    lines.append("| " + " | ".join(frame.columns) + " |")
    numeric = {c for c, t in frame.schema.items() if t.is_numeric()}
    lines.append("|" + "|".join("---:" if c in numeric else "---" for c in frame.columns) + "|")
    for row in frame.iter_rows(named=True):
        lines.append("| " + " | ".join(_fmt(c, row[c]) for c in frame.columns) + " |")
    return "\n".join([*lines, ""])


def write_table(
    frame: pl.DataFrame,
    out_dir: Path,
    name: str,
    *,
    title: str | None = None,
    note: str | None = None,
) -> Path:
    """Write ``<name>.parquet`` and ``<name>.md`` under ``out_dir``; returns the parquet path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.parquet"
    if frame.width:
        frame.write_parquet(path)
    (out_dir / f"{name}.md").write_text(
        to_markdown(frame, title=title or name, note=note), encoding="utf-8"
    )
    return path
