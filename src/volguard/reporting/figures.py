"""Render the M10 figure pack from already-computed report frames."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from volguard.models.inputs import EvalPanel
from volguard.reporting.backtests import BacktestData, t1_table
from volguard.reporting.compare import cell_rmse
from volguard.reporting.grids import forecast_iv, pick_showcase_dates, realized_iv
from volguard.viz.arbitrage import plot_arb_violations
from volguard.viz.forecasts import plot_forecast_vs_realized
from volguard.viz.heatmaps import plot_error_heatmap, plot_skill_heatmaps, plot_surface_evolution
from volguard.viz.pnl import plot_pnl_t2, plot_t1_hedging
from volguard.viz.skill import plot_skill_by_fold, plot_skill_by_regime, plot_skill_vs_reference

logger = logging.getLogger(__name__)
FORECAST_MODELS = ("b0", "b4", "model_a_ens", "model_b_ens")


@dataclass(frozen=True, slots=True)
class FigureInputs:
    """Frames and options the figure pack is drawn from."""

    atoms: pl.DataFrame
    reference: str
    strong_reference: str | None
    key_models: tuple[str, ...]
    skill: pl.DataFrame
    skill_strong: pl.DataFrame | None
    by_regime: pl.DataFrame
    by_fold: pl.DataFrame
    fold_starts: pl.DataFrame
    by_cell: pl.DataFrame
    arbitrage: pl.DataFrame
    regimes: pl.DataFrame | None
    panel: EvalPanel | None
    runs_dir: Path
    backtest: BacktestData | None


def _core_figures(fi: FigureInputs, out: Path) -> dict[str, Path]:
    ref, models = fi.reference, list(fi.key_models)
    figs = {
        "skill_vs_reference": plot_skill_vs_reference(
            fi.skill, out / "skill_vs_reference.png", reference=ref, models=models
        ),
        "skill_by_fold": plot_skill_by_fold(
            fi.by_fold, fi.fold_starts, out / "skill_by_fold.png", reference=ref, models=models
        ),
        "skill_heatmaps": plot_skill_heatmaps(
            fi.by_cell, out / "skill_heatmaps.png", reference=ref, models=models
        ),
        "arb_violations": plot_arb_violations(
            fi.arbitrage, out / "arb_violations.png", models=[ref, *models]
        ),
    }
    if fi.skill_strong is not None and fi.strong_reference:
        strong_models = [ref, *(m for m in models if m != fi.strong_reference)]
        figs["skill_vs_strong_reference"] = plot_skill_vs_reference(
            fi.skill_strong,
            out / "skill_vs_strong_reference.png",
            reference=fi.strong_reference,
            models=strong_models,
        )
    if not fi.by_regime.is_empty():
        figs["skill_by_regime"] = plot_skill_by_regime(
            fi.by_regime, out / "skill_by_regime.png", reference=ref, models=models
        )
    errors = cell_rmse(fi.atoms, ref, domain="iv")
    if errors.height:
        figs["error_heatmap_b0"] = plot_error_heatmap(
            errors, out / f"error_heatmap_{ref}.png", model_id=ref
        )
    return figs


def _panel_figures(fi: FigureInputs, out: Path) -> dict[str, Path]:
    if fi.panel is None or fi.regimes is None:
        logger.info("no eval panel/regimes: skipping forecast_vs_realized and surface_evolution")
        return {}
    keys = fi.atoms.filter(pl.col("model_id") == fi.reference).select("fold_id", "target_date")
    avail = fi.regimes.join(keys.unique(), on=["fold_id", "target_date"], how="inner")
    days = pick_showcase_dates(avail)
    dates = sorted(avail.filter(pl.col("split") == "test")["target_date"].unique().to_list())
    figs: dict[str, Path] = {}
    if dates:
        figs["surface_evolution"] = plot_surface_evolution(
            realized_iv(fi.panel, dates), out / "surface_evolution.gif"
        )
    if days:
        models = [m for m in FORECAST_MODELS if m in set(fi.atoms["model_id"].to_list())]
        owners = fi.atoms.select("model_id", "fold_id", "run_id").unique()
        grids = pl.concat(
            [
                realized_iv(fi.panel, list(days.values())),
                forecast_iv(fi.runs_dir, owners, models, avail, fi.panel, list(days.values())),
            ]
        )
        figs["forecast_vs_realized"] = plot_forecast_vs_realized(
            grids,
            out / "forecast_vs_realized.png",
            days=days,
            tenors_days=fi.panel.grid_spec.tenors_days,
            moneyness=fi.panel.grid_spec.moneyness,
            models=models,
        )
    return figs


def _backtest_figures(fi: FigureInputs, out: Path) -> dict[str, Path]:
    if fi.backtest is None:
        logger.info("no backtest outputs: skipping pnl_t2 and t1_hedging")
        return {}
    models = [fi.reference, *fi.key_models]
    return {
        "pnl_t2": plot_pnl_t2(fi.backtest.t2_daily, out / "pnl_t2.png", models=models),
        "t1_hedging": plot_t1_hedging(
            t1_table(fi.backtest.t1_daily, reference=fi.reference),
            out / "t1_hedging.png",
            models=models,
        ),
    }


def render_figures(fi: FigureInputs, out_dir: Path) -> dict[str, Path]:
    """Draw every figure that the available inputs support; returns name -> path."""
    out = out_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    return {**_core_figures(fi, out), **_panel_figures(fi, out), **_backtest_figures(fi, out)}
