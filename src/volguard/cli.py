"""VolGuard command-line interface.

One typer command per pipeline stage (plan section 15). Commands are stubs at
M0 — they parse config and print intent so the wiring and ``--help`` tree are
testable before the stages are implemented in later milestones.
"""

from __future__ import annotations

import asyncio
import logging

import typer
from rich.console import Console

from volguard import __version__
from volguard.collector.poller import run_forever
from volguard.config import (
    CollectorConfig,
    CurateConfig,
    DataConfig,
    EvalConfig,
    FeatureConfig,
    SurfaceConfig,
    load_config,
)

_ML_COMMANDS = ("model-a", "model-b", "ml-ablations")
_INGEST_SOURCES = ("deribit-history", "tardis", "underlying", "all")

app = typer.Typer(
    name="volguard",
    help="Arbitrage-aware IV surface forecasting on Deribit BTC options.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _todo(stage: str) -> None:
    console.print(f"[yellow]{stage}[/yellow]: not implemented yet (M0 scaffold).")


@app.command()
def version() -> None:
    """Print the VolGuard version."""
    console.print(f"volguard {__version__}")


@app.command()
def ingest(
    source: str = typer.Argument(..., help="Source: deribit-history | tardis | underlying | all"),
    start: str | None = typer.Option(None, help="Override start date (YYYY-MM-DD)."),
    end: str | None = typer.Option(None, help="Override end date (YYYY-MM-DD)."),
    kinds: str = typer.Option(
        "option,future",
        help="deribit-history trade kinds to pull: option, future, or both (comma-sep).",
    ),
) -> None:
    """Layer 0 — pull raw data into ``data/raw/`` (M2).

    ``deribit-history`` backfills trades (``--kinds`` selects option/future);
    ``tardis`` downloads free-day option chains; ``underlying`` pulls
    OHLC/DVOL/funding/deliveries. ``all`` runs every source in sequence.
    """
    if source not in _INGEST_SOURCES:
        raise typer.BadParameter(f"source must be one of {', '.join(_INGEST_SOURCES)}")
    trade_kinds = tuple(k.strip() for k in kinds.split(",") if k.strip())
    if any(k not in ("option", "future") for k in trade_kinds):
        raise typer.BadParameter("kinds must be a comma-separated subset of: option, future")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # Imported lazily so the CLI (and its --help tree / tests) load without the
    # ingestion stack being importable-heavy.
    from volguard.ingest import deribit_history, tardis_free, underlying  # noqa: PLC0415

    cfg = load_config("data", DataConfig)

    if source in ("deribit-history", "all"):
        console.print(f"[green]ingest[/green]: Deribit trades backfill ({', '.join(trade_kinds)})")
        asyncio.run(deribit_history.run_backfill(cfg, kinds=trade_kinds, start=start, end=end))
    if source in ("tardis", "all"):
        console.print("[green]ingest[/green]: Tardis free-day chains")
        tardis_free.run_tardis(cfg, start=start, end=end)
    if source in ("underlying", "all"):
        console.print("[green]ingest[/green]: underlying OHLC/DVOL/funding")
        asyncio.run(underlying.run_underlying(cfg, start=start, end=end))


@app.command()
def curate(
    start: str | None = typer.Option(None, help="Override start date (YYYY-MM-DD)."),
    end: str | None = typer.Option(None, help="Override end date (YYYY-MM-DD)."),
) -> None:
    """Layer 1 — normalize → forwards → IV cross-check → filters → curated/quotes_norm (M3)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # Imported lazily so the CLI (and its --help tree / tests) load without the
    # curation stack being importable-heavy (matches the ``ingest`` pattern).
    from volguard.curate import pipeline  # noqa: PLC0415

    data_cfg = load_config("data", DataConfig)
    curate_cfg = load_config("curate", CurateConfig)
    console.print("[green]curate[/green]: building curated/quotes_norm")
    pipeline.run_curate(curate_cfg, data_cfg, start=start, end=end)


@app.command(name="build-surfaces")
def build_surfaces(
    start: str | None = typer.Option(None, help="Override start date (YYYY-MM-DD)."),
    end: str | None = typer.Option(None, help="Override end date (YYYY-MM-DD)."),
) -> None:
    """Layer 2 — fit SVI surfaces + grids + QC → curated/surfaces_daily (M4)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # Imported lazily so the CLI (and its --help tree / tests) load without the
    # surface stack being importable-heavy (matches the ``curate`` pattern).
    from volguard.surface import pipeline  # noqa: PLC0415

    data_cfg = load_config("data", DataConfig)
    surface_cfg = load_config("surface", SurfaceConfig)
    console.print("[green]build-surfaces[/green]: building curated/surfaces_daily")
    pipeline.run_build_surfaces(surface_cfg, data_cfg, start=start, end=end)


@app.command()
def features(
    start: str | None = typer.Option(None, help="Override start date (YYYY-MM-DD)."),
    end: str | None = typer.Option(None, help="Override end date (YYYY-MM-DD)."),
) -> None:
    """Layer 3 — build the feature table for modeling (M5)."""
    from datetime import date  # noqa: PLC0415

    from volguard.features import pipeline  # noqa: PLC0415

    data_cfg = load_config("data", DataConfig)
    surface_cfg = load_config("surface", SurfaceConfig)
    feature_cfg = load_config("features", FeatureConfig)
    eval_cfg = load_config("eval", EvalConfig)
    summary = pipeline.run_features(
        feature_cfg,
        data_cfg,
        surface_cfg,
        eval_cfg,
        start=None if start is None else date.fromisoformat(start),
        end=None if end is None else date.fromisoformat(end),
    )
    console.print(
        f"[green]features[/green]: wrote {summary.accepted_count} dates; "
        f"rejected {summary.rejected_count}"
    )


def _int_list(raw: str | None, name: str) -> list[int] | None:
    if raw is None:
        return None
    try:
        return [int(part) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise typer.BadParameter(f"{name} must be comma-separated integers") from exc


def _train_ml(
    key: str,
    folds: str | None,
    seeds: str | None,
    smoke: bool,
    run_id: str | None,
    evaluate: bool,
    variants: str | None = None,
    ensemble_only: bool = False,
) -> None:
    """Dispatch the M7 ML forecasters (torch is imported lazily)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    from volguard.models.ml.command import load_model_configs, run_ml_command  # noqa: PLC0415

    cfg_a, cfg_b = load_model_configs()
    result = run_ml_command(
        key,  # type: ignore[arg-type]
        eval_cfg=load_config("eval", EvalConfig),
        data_cfg=load_config("data", DataConfig),
        cfg_a=cfg_a,
        cfg_b=cfg_b,
        folds=_int_list(folds, "folds"),
        seeds=_int_list(seeds, "seeds"),
        smoke=smoke,
        run_id=run_id,
        evaluate=evaluate,
        variants=None if variants is None else tuple(v.strip() for v in variants.split(",")),
        ensemble_only=ensemble_only,
    )
    console.print(
        f"[green]train[/green]: {result.run_id} units={len(result.units)} "
        f"harness_run={result.harness_run_id}"
    )
    for mid, skill in result.skills.items():
        console.print(f"  {mid}: {skill}")


@app.command()
def train(
    model: str = typer.Argument(
        ...,
        help="Model id: b0..b4 | baselines (all) | model-a | model-b | ml-ablations (M7)",
    ),
    folds: str | None = typer.Option(None, help="ML only: comma-separated fold ids."),
    seeds: str | None = typer.Option(None, help="ML only: comma-separated seeds."),
    smoke: bool = typer.Option(False, "--smoke", help="ML only: folds 0-1, seed 0, 3 epochs."),
    run_id: str | None = typer.Option(
        None, "--run-id", help="ML only: resume (or name) an ML run directory."
    ),
    evaluate_after: bool = typer.Option(
        True,
        "--evaluate/--no-evaluate",
        help="Run evaluation after training (baselines).",
    ),
    update_log: bool = typer.Option(
        True,
        "--update-log/--no-update-log",
        help="Append headline results to docs/experiment-log.md.",
    ),
    variants: str | None = typer.Option(
        None, help="ML only: comma-separated variants to run (e.g. ablation names)."
    ),
    ensemble_only: bool = typer.Option(
        False, "--ensemble-only", help="ML only: evaluate only the seed ensembles (*_ens)."
    ),
) -> None:
    """Layer 4 — train a baseline or ML forecaster (M6/M7)."""
    key = model.strip().lower()
    if key in _ML_COMMANDS:
        _train_ml(key, folds, seeds, smoke, run_id, evaluate_after, variants, ensemble_only)
        return

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    from volguard.experiments.pipeline import train_and_evaluate, train_baselines  # noqa: PLC0415

    eval_cfg = load_config("eval", EvalConfig)
    data_cfg = load_config("data", DataConfig)
    if evaluate_after:
        train_result, eval_result = train_and_evaluate(
            model=key,
            eval_cfg=eval_cfg,
            data_cfg=data_cfg,
            update_log=update_log,
        )
        console.print(
            f"[green]train[/green]: {train_result.run_id} "
            f"models={','.join(train_result.model_ids)} "
            f"repair_failures={eval_result.repair_failures}"
        )
    else:
        train_result = train_baselines(model=key, eval_cfg=eval_cfg, data_cfg=data_cfg)
        console.print(
            f"[green]train[/green]: {train_result.run_id} "
            f"models={','.join(train_result.model_ids)} (evaluate skipped)"
        )


@app.command()
def evaluate(
    run_id: str | None = typer.Option(
        None,
        "--run-id",
        help="Run id to evaluate; defaults to the latest trained/evaluated run.",
    ),
    update_log: bool = typer.Option(
        False,
        "--update-log/--no-update-log",
        help="Append headline results to docs/experiment-log.md.",
    ),
) -> None:
    """Layer 5 — run the forecast + arbitrage metric suite (M6)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    from datetime import datetime  # noqa: PLC0415

    from volguard.experiments.pipeline import (  # noqa: PLC0415
        TrainResult,
        append_experiment_log,
        evaluate_run,
    )
    from volguard.experiments.store import RunStore  # noqa: PLC0415
    from volguard.models.types import RunManifest  # noqa: PLC0415

    eval_cfg = load_config("eval", EvalConfig)
    data_cfg = load_config("data", DataConfig)
    result = evaluate_run(run_id=run_id, eval_cfg=eval_cfg, data_cfg=data_cfg)
    if update_log:
        store = RunStore(eval_cfg.artifacts.runs_dir)
        manifest_payload = store.read_json(result.run_id, "run_manifest.json")
        train_stub = TrainResult(
            run_id=result.run_id,
            model_ids=tuple(manifest_payload["model_ids"]),
            run_dir=store.run_dir(result.run_id),
            manifest=RunManifest(
                run_id=manifest_payload["run_id"],
                created_at=datetime.fromisoformat(manifest_payload["created_at"]),
                model_ids=tuple(manifest_payload["model_ids"]),
                config_hash=manifest_payload["config_hash"],
                data_fingerprint=manifest_payload["data_fingerprint"],
                git_commit=manifest_payload.get("git_commit"),
                seed=int(manifest_payload["seed"]),
            ),
            batches={},
        )
        append_experiment_log(eval_cfg=eval_cfg, train=train_stub, evaluate=result)
    console.print(
        f"[green]evaluate[/green]: {result.run_id} "
        f"repair_failures={result.repair_failures} metrics={len(result.metrics)}"
    )


@app.command(name="core-metrics")
def core_metrics(
    run_id: str = typer.Option(..., "--run-id", help="Evaluated run id."),
    out: str | None = typer.Option(
        None, "--out", help="Output dir; defaults to experiments/runs/<run>/core_metrics."
    ),
) -> None:
    """Full-grid vs liquid-core subset metrics, matched skill and DM (from atomic errors)."""
    from pathlib import Path  # noqa: PLC0415

    import polars as pl  # noqa: PLC0415

    from volguard.evaluation.subsets import (  # noqa: PLC0415
        compute_subset_metrics,
        headline_markdown,
        latest_atomic_path,
    )
    from volguard.experiments.store import RunStore  # noqa: PLC0415

    eval_cfg = load_config("eval", EvalConfig)
    run_dir = RunStore(eval_cfg.artifacts.runs_dir).run_dir(run_id)
    atomic = pl.read_parquet(latest_atomic_path(run_dir))
    metrics = compute_subset_metrics(atomic, dm_lag=eval_cfg.significance.dm_lag)
    out_dir = Path(out) if out else run_dir / "core_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.write_parquet(out_dir / "core_metrics.parquet")
    table = headline_markdown(metrics)
    (out_dir / "core_metrics.md").write_text(table + "\n", encoding="utf-8")
    console.print(table, markup=False, highlight=False)
    console.print(f"[green]core-metrics[/green]: wrote {out_dir}")


@app.command(name="build-costs")
def build_costs() -> None:
    """Layer 5a - quoted-spread table from Tardis free days (M8)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    from volguard.backtest.config import CostsConfig  # noqa: PLC0415
    from volguard.backtest.costs import build_costs as run_build_costs  # noqa: PLC0415

    data_cfg = load_config("data", DataConfig)
    costs_cfg = load_config("costs", CostsConfig)
    table, reports = run_build_costs(data_cfg, costs_cfg)
    console.print(f"[green]build-costs[/green]: {len(reports)} days, {table.height} bucket rows")


@app.command()
def backtest(
    run_id: str | None = typer.Option(
        None, "--run-id", help="Run id to backtest; defaults to the latest trained run."
    ),
    models: str | None = typer.Option(None, "--models", help="Comma-separated model ids."),
) -> None:
    """Layer 5 - hedging (T1) + relative-value (T2) economic evaluation (M8)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    from volguard.backtest.runner import run_backtest  # noqa: PLC0415

    eval_cfg = load_config("eval", EvalConfig)
    data_cfg = load_config("data", DataConfig)
    model_ids = None if models is None else tuple(m.strip() for m in models.split(",") if m.strip())
    result = run_backtest(run_id=run_id, models=model_ids, eval_cfg=eval_cfg, data_cfg=data_cfg)
    console.print(f"[green]backtest[/green]: {result.run_id} -> {result.out_dir}")


@app.command()
def report(
    runs: str = typer.Option(..., "--runs", help="Comma-separated evaluated run ids."),
    out: str = typer.Option("reports", "--out", help="Output directory."),
    reference: str = typer.Option("b0", "--reference", help="Benchmark model id."),
    strong_reference: str = typer.Option("b4", "--strong-reference", help="Strong baseline id."),
) -> None:
    """Layer 6 - robustness tables and figure pack for evaluated runs (M9/M10)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    from pathlib import Path  # noqa: PLC0415

    from volguard.reporting.run import build_report  # noqa: PLC0415

    run_ids = [r.strip() for r in runs.split(",") if r.strip()]
    summary = build_report(
        run_ids, Path(out), reference=reference, strong_reference=strong_reference
    )
    n_fig, n_tab = len(summary["figures"]), len(summary["tables"])
    console.print(
        f"[green]report[/green]: {n_tab} tables, {n_fig} figures, "
        f"{summary['seconds']}s -> {Path(out).resolve()}"
    )


@app.command()
def collect() -> None:
    """Run the live Deribit poller (M0 collector; deploy on the VPS)."""
    cfg = load_config("collector", CollectorConfig)
    console.print(f"[green]Starting collector[/green]: every {cfg.poll_seconds}s -> {cfg.out_dir}")
    try:
        asyncio.run(run_forever(cfg))
    except KeyboardInterrupt:
        console.print("[yellow]collector stopped[/yellow]")


if __name__ == "__main__":
    app()
