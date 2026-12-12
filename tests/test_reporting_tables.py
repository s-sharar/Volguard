"""Tests for the reporting layer (M9): matched comparisons, integrity checks, pooling."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from reporting_support import (
    BASE_SE,
    CELLS,
    DAYS,
    atoms_rows,
    diag_rows,
    t1_daily,
    t2_daily,
    write_run,
)
from volguard.config import EvalConfig
from volguard.reporting import compare
from volguard.reporting.backtests import load_backtests, t1_table, t2_table
from volguard.reporting.grids import pick_showcase_dates
from volguard.reporting.run import build_report
from volguard.reporting.tables import to_markdown


def test_showcase_dates_are_deterministic() -> None:
    regimes = pl.DataFrame(
        {
            "fold_id": [0] * 5,
            "split": ["test"] * 5,
            "target_date": DAYS[:5],
            "regime": ["calm", "calm", "calm", "stress", "calm"],
            "dvol": [50.0, 40.0, 60.0, 99.0, 55.0],
            "threshold": [80.0] * 5,
        }
    )
    got = pick_showcase_dates(regimes)
    assert got["stress"] == DAYS[3]
    assert got["calm"] == DAYS[0]  # calm dvols 40,50,55,60 -> lower median = 50


def test_markdown_formats_p_values_and_empty() -> None:
    md = to_markdown(pl.DataFrame({"model_id": ["a"], "dm_p": [0.04567], "skill": [0.12345]}))
    assert "0.046" in md and "0.1235" in md
    assert "no rows" in to_markdown(pl.DataFrame())


def test_backtest_tables_and_missing_outputs(tmp_path: Path) -> None:
    assert load_backtests(tmp_path, ["nope"]) is None
    root = tmp_path / "r1"
    root.mkdir()
    t2 = t2_daily()
    t2.write_parquet(root / "t2_daily.parquet")
    t1_daily().write_parquet(root / "t1_daily.parquet")
    data = load_backtests(tmp_path, ["r1"])
    assert data is not None and data.run_ids == ("r1",)
    table = t2_table(data.t2_daily).filter(pl.col("model_id") == "b1").row(0, named=True)
    assert table["total_pnl"] == pytest.approx(60.0)
    assert table["total_pnl_gross"] == pytest.approx(66.0)
    assert table["pnl_calm"] == pytest.approx(30.0)
    assert table["pnl_stress"] == pytest.approx(30.0)
    t1 = t1_table(data.t1_daily)
    pooled = t1.filter((pl.col("scope") == "pooled") & (pl.col("model_id") == "b1")).row(
        0, named=True
    )
    assert pooled["skill_var"] == pytest.approx(0.75)


def test_build_report_end_to_end_on_synthetic_runs(tmp_path: Path) -> None:
    runs = tmp_path / "experiments" / "runs"
    rows = atoms_rows("b0", 1.0) + atoms_rows("b4", 0.6) + atoms_rows("b1", 0.8)
    rows += atoms_rows("b0", 1.0, domain="iv") + atoms_rows("b4", 0.6, domain="iv")
    rows += atoms_rows("b0", 1.0, domain="iv", variant="repaired", sample="repair_paired")
    rows += atoms_rows("b4", 0.6, domain="iv", variant="repaired", sample="repair_paired")
    for scheme in ("uniform", "vega_reliability"):
        rows += atoms_rows("b0", 1.0, scheme=scheme) + atoms_rows("b4", 0.6, scheme=scheme)
    rows += atoms_rows("b0", 1.0, variant="repaired", sample="repair_paired")
    rows += atoms_rows("b4", 0.6, variant="repaired", sample="repair_paired")
    rows += atoms_rows("b0", 1.0, sample="repair_paired") + atoms_rows(
        "b4", 0.6, sample="repair_paired"
    )
    diag = pl.concat([diag_rows(m, 0, 1.0) for m in ("b0", "b1", "b4")])
    write_run(runs, "r1", rows, diag)
    cfg = EvalConfig.model_validate(
        {"artifacts": {"experiments_dir": str(tmp_path / "experiments")}}
    )
    regimes = pl.DataFrame(
        {
            "fold_id": [0] * 6, "split": ["test"] * 6, "target_date": DAYS,
            "regime": ["calm"] * 3 + ["stress"] * 3, "dvol": [1.0] * 6, "threshold": [2.0] * 6,
        }
    )  # fmt: skip
    summary = build_report(["r1"], tmp_path / "out", eval_cfg=cfg, regimes=regimes)
    out = tmp_path / "out"
    assert (out / "summary.json").exists()
    assert (out / "tables" / "skill_summary.md").exists()
    assert (out / "figures" / "skill_vs_reference.png").stat().st_size > 0
    assert summary["key_models"] == ["b1", "b4"]
    assert summary["backtest_runs"] == []
    assert "pnl_t2" not in summary["figures"]
    head = {(r["subset"], r["variant"], r["model_id"]): r for r in summary["headline"]}
    assert head[("full", "raw", "b4")]["skill"] == pytest.approx(0.4)


def test_skill_by_year_splits_calendar_years() -> None:
    rows = []
    for model, factor in (("b0", 1.0), ("m", 0.5)):
        for year, scale in ((2025, 1.0), (2026, 2.0)):
            for i in range(4):
                for cell, w in CELLS:
                    se = BASE_SE[cell] * factor * scale * (1 + 0.1 * i)
                    rows.append(
                        {
                            "model_id": model, "fold_id": 0, "split": "test", "variant": "raw",
                            "target_date": date(year, 3, 1 + i), "tenor_index": cell[0],
                            "moneyness_index": cell[1], "domain": "w", "weight_scheme": "vega",
                            "sample": "full", "squared_error": se, "absolute_error": se**0.5,
                            "weight": w,
                        }
                    )  # fmt: skip
    out = compare.skill_by_year(pl.DataFrame(rows), "b0", dm_lag=0)
    got = out.filter((pl.col("model_id") == "m") & (pl.col("subset") == "full"))
    assert got["year"].to_list() == [2025, 2026]
    assert got["skill"].to_list() == pytest.approx([0.5, 0.5])
    assert got["n_days_matched"].to_list() == [4, 4]


def _skill_rows(model: str, full: float, core: float, variant: str = "raw") -> list[dict]:
    return [
        {"subset": s, "domain": "w", "weight_scheme": "vega", "variant": variant, "split": "test",
         "model_id": model, "skill": v}
        for s, v in (("full", full), ("core", core))
    ]  # fmt: skip


def _arb_rows(model: str, rate: float) -> list[dict]:
    return [
        {"model_id": model, "split": "test", "variant": "raw", "kind": k,
         "scope_key": "violation_rate", "value": rate}
        for k in ("butterfly", "calendar", "vertical")
    ]  # fmt: skip


def test_lambda_sweep_and_enforcement_tiers() -> None:
    models = {"abl_nopen_ens": (0.1, 0.05, 0.3), "model_a_ens": (0.2, 0.1, 0.01),
              "abl_lam1_ens": (0.15, 0.08, 0.001), "abl_lam10_ens": (0.05, 0.0, 0.0),
              "model_b_ens": (0.18, 0.09, 0.0)}  # fmt: skip
    skill = pl.DataFrame(
        [r for m, (f, c, _) in models.items() for r in _skill_rows(m, f, c)]
        + [r for m, (f, c, _) in models.items() for r in _skill_rows(m, f - 0.01, c, "repaired")]
    )
    arb = pl.DataFrame([r for m, (_, _, v) in models.items() for r in _arb_rows(m, v)])
    sweep = compare.lambda_sweep(skill, arb)
    assert sweep["lambda"].to_list() == [0.0, 0.1, 1.0, 10.0]
    assert sweep["skill_full_raw"].to_list() == pytest.approx([0.1, 0.2, 0.15, 0.05])
    assert sweep["viol_butterfly"].to_list() == pytest.approx([0.3, 0.01, 0.001, 0.0])
    paired = pl.DataFrame(
        atoms_rows("abl_nopen_ens", 1.0, sample="repair_paired")
        + atoms_rows("abl_nopen_ens", 1.1, variant="repaired", sample="repair_paired")
        + atoms_rows("model_b_ens", 1.0, sample="repair_paired")
        + atoms_rows("model_b_ens", 1.0, variant="repaired", sample="repair_paired")
    )
    tiers = compare.enforcement_tiers(skill, compare.repair_cost(paired), arb)
    assert tiers["tier"].to_list() == ["unconstrained", "soft_penalty", "hard_constrained"]
    hard = tiers.filter(pl.col("tier") == "hard_constrained").row(0, named=True)
    assert hard["cost_rel_full"] == pytest.approx(0.0)
    assert hard["viol_calendar"] == 0.0
    assert tiers.filter(pl.col("tier") == "unconstrained")["cost_rel_full"][0] == pytest.approx(0.1)


def test_t1_reference_dm_blank_and_t2_split_by_lag() -> None:
    t1 = t1_table(t1_daily())
    ref = t1.filter(pl.col("model_id") == "b0")
    assert ref["dm_stat"].null_count() == ref.height
    assert (
        t1.filter(pl.col("model_id") == "b1")["dm_stat"].null_count()
        < t1.filter(pl.col("model_id") == "b1").height
    )
    base = t2_daily()
    both = pl.concat(
        [base.with_columns(pl.lit(0).alias("lag")), base.with_columns(pl.lit(1).alias("lag"))]
    )
    table = t2_table(both)
    assert sorted(table["lag"].unique().to_list()) == [0, 1]
    assert "upper bound" in table.filter(pl.col("lag") == 0)["lag_label"][0]
    assert "conservative" in table.filter(pl.col("lag") == 1)["lag_label"][0]
