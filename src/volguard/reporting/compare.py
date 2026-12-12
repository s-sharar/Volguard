"""Matched model comparisons on unified atoms (skill, DM, regimes, cells, seeds, ablations)."""

from __future__ import annotations

import re

import polars as pl

from volguard.evaluation.subsets import (
    ATOM_KEYS,
    POOLED,
    SUBSETS,
    Cell,
    compute_subset_metrics,
    with_subset,
)

GROUP = ["subset", "domain", "weight_scheme", "variant", "split"]
_SEED_PATTERN = r"^(.*?)(?:_s\d+|_ens)?$"
_ABL_RE = re.compile(r"^abl_.*_ens$")
MIN_RANK_MODELS = 3
_RENAMES = {"skill_vs_b0": "skill", "mse_b0_matched": "mse_ref_matched"}


def skill_metrics(
    atoms: pl.DataFrame,
    reference: str,
    subsets: dict[str, frozenset[Cell]] | None = None,
    dm_lag: int = 5,
) -> pl.DataFrame:
    """Per-fold and pooled metrics vs ``reference`` (matched atoms, HLN-DM, HAC lag)."""
    out = compute_subset_metrics(
        atoms, dm_lag=dm_lag, subsets=subsets or SUBSETS, benchmark_id=reference
    )
    out = out.rename(_RENAMES).with_columns(pl.lit(reference).alias("reference"))
    is_ref = pl.col("model_id") == reference
    return out.with_columns(pl.when(is_ref).then(0.0).otherwise(pl.col("skill")).alias("skill"))


def pooled_skill(metrics: pl.DataFrame) -> pl.DataFrame:
    """Pooled-across-folds rows of :func:`skill_metrics`."""
    return metrics.filter(pl.col("fold") == POOLED).drop("fold")


def skill_by_fold(metrics: pl.DataFrame) -> pl.DataFrame:
    """Per-fold rows of :func:`skill_metrics` (``fold_id`` is an integer column)."""
    return (
        metrics.filter(pl.col("fold") != POOLED)
        .with_columns(pl.col("fold").cast(pl.Int64).alias("fold_id"))
        .drop("fold")
        .sort("fold_id")
    )


def skill_table(
    atoms: pl.DataFrame,
    reference: str,
    subsets: dict[str, frozenset[Cell]] | None = None,
    dm_lag: int = 5,
) -> pl.DataFrame:
    """Pooled skill table: n_days, rmse, mae, mse, matched skill vs ``reference``, DM."""
    return pooled_skill(skill_metrics(atoms, reference, subsets, dm_lag))


def _skill_by_label(
    labelled: pl.DataFrame,
    label: str,
    reference: str,
    subsets: dict[str, frozenset[Cell]] | None,
    dm_lag: int,
) -> pl.DataFrame:
    parts = []
    for (value,), part in labelled.partition_by(label, as_dict=True).items():
        table = skill_table(part.drop(label), reference, subsets, dm_lag)
        parts.append(table.with_columns(pl.lit(str(value)).alias(label)))
    return pl.concat(parts) if parts else pl.DataFrame()


def skill_by_regime(
    atoms: pl.DataFrame,
    regimes: pl.DataFrame,
    reference: str,
    subsets: dict[str, frozenset[Cell]] | None = None,
    dm_lag: int = 5,
) -> pl.DataFrame:
    """Pooled skill within each regime (frame keyed by ``fold_id``, ``target_date``)."""
    keys = ["fold_id", "target_date"]
    lookup = regimes.select([*keys, "regime"])
    if lookup.select(keys).is_duplicated().any():
        raise ValueError("regime frame must have unique (fold_id, target_date) rows")
    labelled = atoms.join(lookup, on=keys, how="left").with_columns(
        pl.col("regime").fill_null("unknown")
    )
    return _skill_by_label(labelled, "regime", reference, subsets, dm_lag)


def skill_by_year(
    atoms: pl.DataFrame,
    reference: str,
    subsets: dict[str, frozenset[Cell]] | None = None,
    dm_lag: int = 5,
) -> pl.DataFrame:
    """Pooled skill by calendar year of the target date (matched atoms, DM per year)."""
    labelled = atoms.with_columns(pl.col("target_date").dt.year().cast(pl.Utf8).alias("year"))
    out = _skill_by_label(labelled, "year", reference, subsets, dm_lag)
    if out.is_empty():
        return out
    out = out.with_columns(pl.col("year").cast(pl.Int64))
    return out.select("year", pl.exclude("year")).sort("year", "subset", "domain")


def skill_by_cell(atoms: pl.DataFrame, reference: str) -> pl.DataFrame:
    """Matched weighted-MSE skill per (tenor, moneyness) cell: 6x9 grid per model."""
    ref = atoms.filter(pl.col("model_id") == reference).select(
        *ATOM_KEYS,
        pl.col("weight").alias("w_ref"),
        pl.col("squared_error").alias("se_ref"),
    )
    models = atoms.filter(pl.col("model_id") != reference)
    joined = models.join(ref, on=ATOM_KEYS, how="inner")
    keys = ["model_id", "domain", "weight_scheme", "variant", "split"]
    return (
        joined.group_by([*keys, "tenor_index", "moneyness_index"])
        .agg(
            (pl.col("weight") * pl.col("squared_error")).sum().alias("swse"),
            (pl.col("w_ref") * pl.col("se_ref")).sum().alias("swse_ref"),
            pl.len().alias("n_atoms"),
        )
        .with_columns((1.0 - pl.col("swse") / pl.col("swse_ref")).alias("skill"))
        .select([*keys, "tenor_index", "moneyness_index", "n_atoms", "skill"])
        .sort([*keys, "tenor_index", "moneyness_index"])
    )


def cell_rmse(
    atoms: pl.DataFrame, model_id: str, *, domain: str, variant: str = "raw"
) -> pl.DataFrame:
    """Unweighted RMSE per cell for one model (error map)."""
    sel = atoms.filter(
        (pl.col("model_id") == model_id)
        & (pl.col("domain") == domain)
        & (pl.col("variant") == variant)
    )
    return (
        sel.group_by(["tenor_index", "moneyness_index"])
        .agg(pl.col("squared_error").mean().sqrt().alias("rmse"), pl.len().alias("n_atoms"))
        .sort(["tenor_index", "moneyness_index"])
    )


def seed_analysis(skill: pl.DataFrame) -> pl.DataFrame:
    """Per-seed skill spread vs the seed ensemble (families ``X``, ``X_s1``, ``X_ens``)."""
    tagged = skill.filter(pl.col("skill").is_not_null()).with_columns(
        pl.col("model_id").str.extract(_SEED_PATTERN, 1).alias("family"),
        pl.col("model_id").str.ends_with("_ens").alias("is_ens"),
    )
    keys = ["family", *GROUP]
    seeds = (
        tagged.filter(~pl.col("is_ens"))
        .group_by(keys)
        .agg(
            pl.len().alias("n_seeds"),
            pl.col("skill").mean().alias("seed_mean"),
            pl.col("skill").std().alias("seed_std"),
            pl.col("skill").min().alias("seed_min"),
            pl.col("skill").max().alias("seed_max"),
        )
    )
    ens = tagged.filter(pl.col("is_ens")).select(*keys, pl.col("skill").alias("skill_ens"))
    return (
        seeds.join(ens, on=keys, how="inner")
        .with_columns((pl.col("skill_ens") - pl.col("seed_mean")).alias("ens_gain"))
        .sort(keys)
    )


def ablation_table(
    atoms: pl.DataFrame,
    skill_vs_ref: pl.DataFrame,
    *,
    full_model: str = "model_a_ens",
    subsets: dict[str, frozenset[Cell]] | None = None,
    dm_lag: int = 5,
) -> pl.DataFrame:
    """Each ``abl_*_ens`` vs the full model and vs the main reference."""
    abl = [m for m in atoms["model_id"].unique().sort().to_list() if _is_ablation(m)]
    if full_model not in set(atoms["model_id"].to_list()) or not abl:
        return pl.DataFrame()
    sub = atoms.filter(pl.col("model_id").is_in([*abl, full_model]))
    vs_full = pooled_skill(skill_metrics(sub, full_model, subsets, dm_lag)).filter(
        pl.col("model_id") != full_model
    )
    vs_full = vs_full.select(
        *GROUP,
        pl.col("model_id").alias("ablation"),
        pl.col("skill").alias("skill_vs_full"),
        pl.col("dm_p").alias("dm_p_vs_full"),
    )
    base = skill_vs_ref.select(
        *GROUP,
        "model_id",
        pl.col("skill").alias("skill_vs_ref"),
        pl.col("dm_p").alias("dm_p_vs_ref"),
    )
    abl_ref = base.filter(pl.col("model_id").is_in(abl)).rename({"model_id": "ablation"})
    full_ref = base.filter(pl.col("model_id") == full_model).select(
        *GROUP, pl.col("skill_vs_ref").alias("full_skill_vs_ref")
    )
    out = vs_full.join(abl_ref, on=[*GROUP, "ablation"]).join(full_ref, on=GROUP)
    return out.with_columns(
        (pl.col("skill_vs_ref") - pl.col("full_skill_vs_ref")).alias("delta_vs_full_skill")
    ).sort([*GROUP, "ablation"])


def _is_ablation(model_id: str) -> bool:
    return _ABL_RE.match(model_id) is not None


def repair_cost(
    paired: pl.DataFrame, subsets: dict[str, frozenset[Cell]] | None = None
) -> pl.DataFrame:
    """Accuracy paid for arbitrage-freedom: raw vs repaired MSE on the paired sample.

    ``cost_rel`` > 0 means the repaired surface is less accurate than the raw forecast.
    """
    atoms = with_subset(paired, subsets or SUBSETS)
    keys = ["subset", "domain", "weight_scheme", "split", "model_id"]
    agg = atoms.group_by([*keys, "variant"]).agg(
        (pl.col("weight") * pl.col("squared_error")).sum().alias("swse"),
        pl.col("weight").sum().alias("sw"),
        pl.col("target_date").n_unique().alias("n_days"),
        pl.len().alias("n_atoms"),
    )
    agg = agg.with_columns((pl.col("swse") / pl.col("sw")).alias("mse"))
    raw = agg.filter(pl.col("variant") == "raw").select(
        *keys, pl.col("mse").alias("mse_raw"), "n_days", "n_atoms"
    )
    rep = agg.filter(pl.col("variant") == "repaired").select(
        *keys, pl.col("mse").alias("mse_repaired")
    )
    return (
        raw.join(rep, on=keys, how="inner")
        .with_columns(
            (pl.col("mse_repaired") - pl.col("mse_raw")).alias("cost_abs"),
            (pl.col("mse_repaired") / pl.col("mse_raw") - 1.0).alias("cost_rel"),
            pl.col("mse_raw").sqrt().alias("rmse_raw"),
            pl.col("mse_repaired").sqrt().alias("rmse_repaired"),
        )
        .sort(keys)
    )


def weight_sensitivity(skill: pl.DataFrame, *, domain: str = "w") -> pl.DataFrame:
    """Skill per weight scheme side by side (filter-sensitivity of the ranking)."""
    sel = skill.filter((pl.col("domain") == domain) & pl.col("skill").is_not_null())
    wide = sel.pivot(
        on="weight_scheme",
        index=["subset", "domain", "variant", "split", "model_id"],
        values="skill",
    )
    cols = [c for c in wide.columns if c in {"vega", "uniform", "vega_reliability"}]
    return wide.rename({c: f"skill_{c}" for c in cols}).sort(["subset", "variant", "model_id"])


def rank_agreement(sensitivity: pl.DataFrame) -> pl.DataFrame:
    """Spearman correlation of model skill between the vega scheme and the others."""
    rows: list[dict[str, object]] = []
    base = "skill_vega"
    others = [c for c in sensitivity.columns if c.startswith("skill_") and c != base]
    for (subset, variant), grp in sensitivity.partition_by(
        ["subset", "variant"], as_dict=True
    ).items():
        for other in others:
            both = grp.select(base, other).drop_nulls()
            rho = (
                both.select(pl.corr(pl.col(base).rank(), pl.col(other).rank())).item()
                if both.height >= MIN_RANK_MODELS
                else float("nan")
            )
            rows.append(
                {"subset": subset, "variant": variant, "scheme": other[6:], "spearman": rho,
                 "n_models": both.height}
            )  # fmt: skip
    return pl.DataFrame(
        rows,
        schema={"subset": pl.Utf8, "variant": pl.Utf8, "scheme": pl.Utf8,
                "spearman": pl.Float64, "n_models": pl.Int64},
    )  # fmt: skip


LAMBDA_MODELS = {
    0.0: "abl_nopen_ens",
    0.1: "model_a_ens",
    1.0: "abl_lam1_ens",
    10.0: "abl_lam10_ens",
}
TIERS = {
    "unconstrained": "abl_nopen_ens",
    "soft_penalty": "model_a_ens",
    "hard_constrained": "model_b_ens",
}
_KINDS = ("butterfly", "calendar", "vertical")


def _raw_violation_rates(arb: pl.DataFrame, split: str = "test") -> pl.DataFrame:
    """One row per model: raw-forecast violation rate per arbitrage kind (pooled)."""
    sel = arb.filter(
        (pl.col("split") == split)
        & (pl.col("variant") == "raw")
        & (pl.col("scope_key") == "violation_rate")
        & pl.col("kind").is_in(_KINDS)
    )
    wide = sel.pivot(on="kind", index="model_id", values="value")
    return wide.rename({k: f"viol_{k}" for k in _KINDS if k in wide.columns})


def _skill_cols(skill: pl.DataFrame, variant: str) -> pl.DataFrame:
    sel = skill.filter(
        (pl.col("domain") == "w")
        & (pl.col("weight_scheme") == "vega")
        & (pl.col("split") == "test")
        & (pl.col("variant") == variant)
    )
    wide = sel.pivot(on="subset", index="model_id", values="skill")
    return wide.rename({c: f"skill_{c}_{variant}" for c in wide.columns if c != "model_id"})


def lambda_sweep(skill: pl.DataFrame, arb: pl.DataFrame) -> pl.DataFrame:
    """Penalty-weight sweep: skill vs reference (raw) and raw-forecast violation rates."""
    lam = pl.DataFrame(
        {"lambda": list(LAMBDA_MODELS), "model_id": list(LAMBDA_MODELS.values())},
        schema={"lambda": pl.Float64, "model_id": pl.Utf8},
    )
    out = lam.join(_skill_cols(skill, "raw"), on="model_id", how="inner")
    return out.join(_raw_violation_rates(arb), on="model_id", how="left").sort("lambda")


def enforcement_tiers(skill: pl.DataFrame, repair: pl.DataFrame, arb: pl.DataFrame) -> pl.DataFrame:
    """Unconstrained vs soft-penalty vs hard-constrained: raw/repaired accuracy + violations."""
    tiers = pl.DataFrame(
        {"tier": list(TIERS), "model_id": list(TIERS.values())},
        schema={"tier": pl.Utf8, "model_id": pl.Utf8},
    )
    rep = repair.filter((pl.col("domain") == "w") & (pl.col("weight_scheme") == "vega"))
    rep = rep.filter(pl.col("split") == "test")
    rep_wide = rep.select("model_id", "subset", "mse_raw", "mse_repaired", "cost_rel").pivot(
        on="subset", index="model_id", values=["mse_raw", "mse_repaired", "cost_rel"]
    )
    out = tiers.join(_skill_cols(skill, "raw"), on="model_id", how="inner")
    out = out.join(_skill_cols(skill, "repaired"), on="model_id", how="left")
    out = out.join(rep_wide, on="model_id", how="left")
    return out.join(_raw_violation_rates(arb), on="model_id", how="left")
