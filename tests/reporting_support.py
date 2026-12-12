"""Synthetic fixtures shared by the reporting tests."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import polars as pl

DAYS = [date(2025, 1, 1) + timedelta(days=i) for i in range(6)]
CELLS = (((3, 4), 2.0), ((0, 0), 1.0))  # (tenor, moneyness), weight
BASE_SE = {(3, 4): 4.0, (0, 0): 100.0}


def atoms_rows(
    model: str,
    factor: float,
    *,
    folds: tuple[int, ...] = (0,),
    variant: str = "raw",
    sample: str = "full",
    weight_scale: float = 1.0,
    scheme: str = "vega",
    domain: str = "w",
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for fold in folds:
        for i, day in enumerate(DAYS):
            for cell, w in CELLS:
                se = BASE_SE[cell] * factor * (1.0 + 0.3 * i)
                rows.append(
                    {
                        "model_id": model, "fold_id": fold, "split": "test", "variant": variant,
                        "target_date": day + timedelta(days=100 * fold),
                        "tenor_index": cell[0], "moneyness_index": cell[1], "domain": domain,
                        "weight_scheme": scheme, "sample": sample, "squared_error": se,
                        "absolute_error": se**0.5, "weight": w * weight_scale,
                    }
                )  # fmt: skip
    return rows


def write_run(
    runs_dir: Path, run_id: str, rows: list[dict[str, object]], diag: pl.DataFrame | None = None
) -> None:
    ev = runs_dir / run_id / "evaluations" / "eval-20260101T000000Z-aaaa"
    (ev / "errors").mkdir(parents=True)
    (ev / "diagnostics").mkdir()
    pl.DataFrame(rows).write_parquet(ev / "errors" / "atomic.parquet")
    (ev / "summary.json").write_text(json.dumps({"models": []}))
    (diag if diag is not None else diag_rows("b0", 0, 0.0)).write_parquet(
        ev / "diagnostics" / "long.parquet"
    )


def diag_rows(model: str, fold: int, num: float, den: float = 10.0) -> pl.DataFrame:
    rows = [
        {"model_id": model, "fold_id": fold, "split": "test", "variant": "raw",
         "kind": "butterfly", "value": num / den, "numerator": num, "denominator": den,
         "scope_key": "violation_rate"},
        {"model_id": model, "fold_id": fold, "split": "test", "variant": "raw",
         "kind": "butterfly", "value": 0.1 * (fold + 1), "numerator": 0.1 * (fold + 1),
         "denominator": 1.0, "scope_key": "max_magnitude"},
        {"model_id": model, "fold_id": fold, "split": "test", "variant": "repaired",
         "kind": "repair_failure", "value": 0.0, "numerator": 1.0, "denominator": 5.0,
         "scope_key": None},
    ]  # fmt: skip
    return pl.DataFrame(rows)


def two_models() -> pl.DataFrame:
    return pl.DataFrame(atoms_rows("b0", 1.0) + atoms_rows("m", 0.5))


def t2_daily() -> pl.DataFrame:
    rows = []
    for m, pnl in (("b0", 0.0), ("b1", 10.0)):
        for i, day in enumerate(DAYS):
            rows.append(
                {"model_id": m, "variant": "raw", "scenario": "base", "split": "test", "date": day,
                 "regime": "calm" if i < 3 else "stress", "pnl_gross": pnl + 1.0, "pnl_net": pnl,
                 "exec_cost": 0.5, "fee_cost": 0.25, "hedge_cost": 0.25, "changes": 2,
                 "net_vega": 5.0, "dvol": 50.0}
            )  # fmt: skip
    return pl.DataFrame(rows)


def t1_daily() -> pl.DataFrame:
    rows = []
    for m, scale in (("b0", 1.0), ("b1", 0.5)):
        for i in range(12):
            day = DAYS[0] + timedelta(days=i)
            err = (1.0 + 0.2 * i) * scale
            rows.append(
                {"model_id": m, "variant": "raw", "fold_id": 0, "split": "test",
                 "issue_date": day, "target_date": day + timedelta(days=1), "regime": "calm",
                 "error_model": err, "error_b0": 1.0 + 0.2 * i,
                 "hedge_pnl_market_delta": err, "hedge_pnl_model_delta": err}
            )  # fmt: skip
    return pl.DataFrame(rows)
