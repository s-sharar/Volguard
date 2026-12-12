"""Tests for the reporting layer (M9): matched comparisons, integrity checks, pooling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import stats

from reporting_support import (
    DAYS,
    atoms_rows,
    diag_rows,
    two_models,
    write_run,
)
from volguard.reporting import compare
from volguard.reporting.arbitrage import aggregate_diagnostics, load_diagnostics
from volguard.reporting.atoms import AtomIntegrityError, load_atoms, load_paired_atoms


def test_skill_and_dm_match_hand_computation() -> None:
    atoms = two_models()
    table = compare.skill_table(atoms, "b0", dm_lag=0)
    row = table.filter(
        (pl.col("subset") == "full") & (pl.col("model_id") == "m") & (pl.col("variant") == "raw")
    ).row(0, named=True)
    scale = np.array([1.0 + 0.3 * i for i in range(6)])
    loss_b = (2 * 4.0 * scale + 100.0 * scale) / 3.0
    loss_m = 0.5 * loss_b
    assert row["skill"] == pytest.approx(1.0 - loss_m.sum() / loss_b.sum())
    assert row["skill"] == pytest.approx(0.5)
    diff = loss_m - loss_b
    n = diff.size
    stat = diff.mean() / np.sqrt(diff.var(ddof=1) / n) * np.sqrt((n - 1) / n)
    assert row["dm_stat"] == pytest.approx(stat)
    assert row["dm_p"] == pytest.approx(2 * stats.t.sf(abs(stat), n - 1))
    assert row["n_days_matched"] == 6
    ref = table.filter((pl.col("model_id") == "b0") & (pl.col("subset") == "full"))
    assert ref["skill"].to_list() == [0.0]


def test_matching_restricts_to_shared_atoms() -> None:
    partial = pl.DataFrame(atoms_rows("m", 0.5, folds=(0,)))
    full = pl.DataFrame(atoms_rows("b0", 1.0, folds=(0, 1)))
    table = compare.skill_table(pl.concat([full, partial]), "b0", dm_lag=0)
    row = table.filter((pl.col("model_id") == "m") & (pl.col("subset") == "full")).row(
        0, named=True
    )
    assert row["n_days_matched"] == 6
    assert row["skill"] == pytest.approx(0.5)


def test_skill_by_fold_and_by_cell() -> None:
    atoms = pl.DataFrame(atoms_rows("b0", 1.0, folds=(0, 1)) + atoms_rows("m", 0.5, folds=(0, 1)))
    metrics = compare.skill_metrics(atoms, "b0", dm_lag=0)
    by_fold = compare.skill_by_fold(metrics).filter(
        (pl.col("model_id") == "m") & (pl.col("subset") == "full")
    )
    assert by_fold["fold_id"].to_list() == [0, 1]
    assert by_fold["skill"].to_list() == pytest.approx([0.5, 0.5])
    cells = compare.skill_by_cell(atoms, "b0")
    assert cells.height == 2
    assert cells["skill"].to_list() == pytest.approx([0.5, 0.5])


def test_skill_by_regime_splits_days() -> None:
    b0 = atoms_rows("b0", 1.0)
    m = atoms_rows("m", 0.5)
    # model is perfect on calm days, equal to b0 on stress days
    stress_days = set(DAYS[3:])
    for r in m:
        if r["target_date"] in stress_days:
            r["squared_error"] = float(r["squared_error"]) * 2.0  # type: ignore[arg-type]
    atoms = pl.DataFrame(b0 + m)
    regimes = pl.DataFrame(
        {
            "fold_id": [0] * 6,
            "target_date": DAYS,
            "regime": ["calm"] * 3 + ["stress"] * 3,
        }
    )
    out = compare.skill_by_regime(atoms, regimes, "b0", dm_lag=0)
    got = {
        r["regime"]: r["skill"]
        for r in out.filter(
            (pl.col("model_id") == "m")
            & (pl.col("subset") == "full")
            & (pl.col("variant") == "raw")
        ).iter_rows(named=True)
    }
    assert got["calm"] == pytest.approx(0.5)
    assert got["stress"] == pytest.approx(0.0)


def test_duplicate_b0_agreeing_is_deduplicated_and_unions_folds(tmp_path: Path) -> None:
    write_run(tmp_path, "r1", atoms_rows("b0", 1.0, folds=(0,)) + atoms_rows("a", 0.7))
    write_run(tmp_path, "r2", atoms_rows("b0", 1.0, folds=(0, 1)) + atoms_rows("m", 0.5))
    atoms = load_atoms(tmp_path, ["r1", "r2"], domains=("w",))
    b0 = atoms.filter(pl.col("model_id") == "b0")
    assert b0["fold_id"].n_unique() == 2
    assert b0.height == 2 * len(DAYS) * 2
    assert set(atoms["run_id"].to_list()) == {"r1", "r2"}


def test_duplicate_b0_disagreement_raises(tmp_path: Path) -> None:
    write_run(tmp_path, "r1", atoms_rows("b0", 1.0))
    write_run(tmp_path, "r2", atoms_rows("b0", 1.0001))
    with pytest.raises(AtomIntegrityError, match="disagrees"):
        load_atoms(tmp_path, ["r1", "r2"], domains=("w",))


def test_duplicate_b0_missing_atoms_in_shared_fold_raises(tmp_path: Path) -> None:
    write_run(tmp_path, "r1", atoms_rows("b0", 1.0))
    write_run(tmp_path, "r2", atoms_rows("b0", 1.0)[:-1])
    with pytest.raises(AtomIntegrityError, match="different atom sets"):
        load_atoms(tmp_path, ["r1", "r2"], domains=("w",))


def test_weight_mismatch_across_models_raises(tmp_path: Path) -> None:
    write_run(tmp_path, "r1", atoms_rows("b0", 1.0) + atoms_rows("m", 0.5, weight_scale=1.5))
    with pytest.raises(AtomIntegrityError, match="different weights"):
        load_atoms(tmp_path, ["r1"], domains=("w",))


def test_load_requires_finished_evaluation(tmp_path: Path) -> None:
    (tmp_path / "r1" / "evaluations" / "eval-x").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        load_atoms(tmp_path, ["r1"])


def test_arbitrage_pooling_is_sum_over_sum() -> None:
    diag = pl.concat([diag_rows("m", 0, 1.0, 10.0), diag_rows("m", 1, 3.0, 30.0)])
    agg = aggregate_diagnostics(diag)
    rate = agg.filter(pl.col("scope_key") == "violation_rate").row(0, named=True)
    assert rate["value"] == pytest.approx(4.0 / 40.0)  # not the mean of 0.1 and 0.1 shares
    assert rate["n_folds"] == 2
    mx = agg.filter(pl.col("scope_key") == "max_magnitude").row(0, named=True)
    assert mx["value"] == pytest.approx(0.2)
    fail = agg.filter(pl.col("kind") == "repair_failure").row(0, named=True)
    assert fail["count"] == 2.0
    assert fail["value"] == pytest.approx(2.0 / 10.0)
    only0 = aggregate_diagnostics(diag, folds=[0])
    assert only0.filter(pl.col("scope_key") == "violation_rate")["value"][0] == pytest.approx(0.1)


def test_pooling_differs_from_mean_of_rates() -> None:
    diag = pl.concat([diag_rows("m", 0, 1.0, 10.0), diag_rows("m", 1, 9.0, 10.0)])
    value = aggregate_diagnostics(diag).filter(pl.col("scope_key") == "violation_rate")["value"][0]
    assert value == pytest.approx(0.5)


def test_load_diagnostics_first_run_wins(tmp_path: Path) -> None:
    write_run(tmp_path, "r1", atoms_rows("b0", 1.0), diag_rows("b0", 0, 1.0))
    write_run(
        tmp_path,
        "r2",
        atoms_rows("b0", 1.0),
        pl.concat([diag_rows("b0", 0, 9.0), diag_rows("b0", 1, 2.0)]),
    )
    diag = load_diagnostics(tmp_path, ["r1", "r2"])
    rate = diag.filter(pl.col("scope_key") == "violation_rate").sort("fold_id")
    assert rate["numerator"].to_list() == [1.0, 2.0]


def test_repair_cost_sign() -> None:
    raw = atoms_rows("m", 1.0, sample="repair_paired")
    rep = atoms_rows("m", 1.2, variant="repaired", sample="repair_paired")
    cost = compare.repair_cost(pl.DataFrame(raw + rep))
    row = cost.filter(pl.col("subset") == "full").row(0, named=True)
    assert row["cost_rel"] == pytest.approx(0.2)  # repaired worse -> positive cost
    assert row["cost_abs"] > 0
    better = compare.repair_cost(
        pl.DataFrame(raw + atoms_rows("m", 0.8, variant="repaired", sample="repair_paired"))
    )
    assert better.filter(pl.col("subset") == "full")["cost_rel"][0] == pytest.approx(-0.2)


def test_load_paired_atoms_keeps_both_variants(tmp_path: Path) -> None:
    rows = (
        atoms_rows("m", 1.0, sample="repair_paired")
        + atoms_rows("m", 1.1, variant="repaired", sample="repair_paired")
        + atoms_rows("m", 1.0)
    )
    write_run(tmp_path, "r1", rows)
    paired = load_paired_atoms(tmp_path, ["r1"])
    assert set(paired["variant"].to_list()) == {"raw", "repaired"}
    assert set(paired["sample"].to_list()) == {"repair_paired"}


def test_seed_ablation_and_weight_tables() -> None:
    models = {
        "b0": 1.0,
        "model_a": 0.8,
        "model_a_s1": 0.6,
        "model_a_ens": 0.5,
        "abl_nopen_ens": 0.7,
    }
    rows = [r for m, f in models.items() for r in atoms_rows(m, f)]
    rows += [r for m, f in models.items() for r in atoms_rows(m, f, scheme="uniform")]
    atoms = pl.DataFrame(rows)
    skill = compare.skill_table(atoms, "b0", dm_lag=0)
    seeds = compare.seed_analysis(skill).filter(
        (pl.col("family") == "model_a")
        & (pl.col("subset") == "full")
        & (pl.col("variant") == "raw")
        & (pl.col("weight_scheme") == "vega")
    )
    row = seeds.row(0, named=True)
    assert row["n_seeds"] == 2
    assert row["seed_mean"] == pytest.approx(0.3)
    assert row["skill_ens"] == pytest.approx(0.5)
    assert row["ens_gain"] == pytest.approx(0.2)
    abl = compare.ablation_table(atoms, skill, dm_lag=0).filter(
        (pl.col("subset") == "full")
        & (pl.col("variant") == "raw")
        & (pl.col("weight_scheme") == "vega")
    )
    arow = abl.row(0, named=True)
    assert arow["ablation"] == "abl_nopen_ens"
    assert arow["skill_vs_full"] == pytest.approx(1.0 - 0.7 / 0.5)
    assert arow["delta_vs_full_skill"] == pytest.approx(0.3 - 0.5)
    sens = compare.weight_sensitivity(skill)
    assert {"skill_vega", "skill_uniform"} <= set(sens.columns)
    agree = compare.rank_agreement(sens).filter(pl.col("subset") == "full")
    assert agree["scheme"].to_list() == ["uniform"] * agree.height
    assert agree["spearman"].to_list() == pytest.approx([1.0] * agree.height)
