from __future__ import annotations

from pathlib import Path

import duckdb
import polars as pl
import pytest
from typer.testing import CliRunner

from m8_support import (
    START,
    make_cfgs,
    spread_frame,
    synthetic_forwards,
    write_index_ohlc,
    write_panel,
)
from volguard.backtest.config import CostsConfig
from volguard.backtest.runner import run_backtest
from volguard.cli import app
from volguard.config import DataConfig, EvalConfig
from volguard.experiments.pipeline import train_baselines

runner = CliRunner()


def _train(tmp_path: Path, model: str = "b3") -> tuple[EvalConfig, DataConfig, str]:
    features = write_panel(tmp_path)
    eval_cfg, data_cfg = make_cfgs(tmp_path)
    train = train_baselines(
        model=model, eval_cfg=eval_cfg, data_cfg=data_cfg, features_dir=features, run_id="syn-run"
    )
    return eval_cfg, data_cfg, train.run_id


def test_run_backtest_end_to_end(tmp_path: Path) -> None:
    eval_cfg, data_cfg, run_id = _train(tmp_path)
    result = run_backtest(
        run_id=run_id,
        eval_cfg=eval_cfg,
        data_cfg=data_cfg,
        forwards=synthetic_forwards(),
        spreads=spread_frame((START,), 0.0),
        costs_cfg=CostsConfig(option_fee_btc=0.0, hedge_fee_frac=0.0),
    )
    out = result.out_dir
    for name in ("t1_daily", "t2_daily", "t2_gates", "t2_by_structure", "t2_exposure"):
        assert (out / f"{name}.parquet").exists()
    assert (out / "summary.json").exists()
    t2 = pl.read_parquet(out / "t2_daily.parquet")
    assert set(t2["variant"].unique()) == {"raw", "repaired"}
    assert set(t2["scenario"].unique()) == {"optimistic", "base", "stressed"}
    assert set(t2["lag"].unique()) == {0, 1}
    assert {s["lag"] for s in result.summary["t2"]} == {0, 1}
    assert result.summary["t1"] and result.summary["t2"]
    assert set(result.summary["gate_counts"]) >= {"stale_surface", "turnover_cap", "kill_switch"}
    assert t2.filter(pl.col("model_id") == "b3")["changes"].sum() > 0  # forecasts produce trades
    assert t2.filter(pl.col("model_id") == "b0")["changes"].sum() == 0  # B0 never trades
    con = duckdb.connect(str(eval_cfg.artifacts.registry_path), read_only=True)
    try:
        kinds = con.execute(
            "SELECT DISTINCT artifact_kind FROM artifacts WHERE relative_path LIKE 'backtests/%'"
        ).fetchall()
    finally:
        con.close()
    assert kinds == [("backtest",)]
    with pytest.raises(FileExistsError):
        run_backtest(
            run_id=run_id,
            eval_cfg=eval_cfg,
            data_cfg=data_cfg,
            forwards=synthetic_forwards(),
            spreads=spread_frame((START,), 0.0),
            costs_cfg=CostsConfig(option_fee_btc=0.0, hedge_fee_frac=0.0),
        )


def test_backtest_cli_with_run_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eval_cfg, data_cfg, run_id = _train(tmp_path, "b0")
    write_index_ohlc(Path(data_cfg.raw_dir), synthetic_forwards())
    spreads = Path(data_cfg.curated_dir) / "spreads" / "part.parquet"
    spreads.parent.mkdir(parents=True)
    spread_frame((START,)).write_parquet(spreads)
    from volguard import cli  # noqa: PLC0415

    real = cli.load_config

    def fake_load(name: str, model: type) -> object:
        if name == "eval":
            return eval_cfg
        if name == "data":
            return data_cfg
        return real(name, model)

    monkeypatch.setattr(cli, "load_config", fake_load)
    result = runner.invoke(app, ["backtest", "--run-id", run_id, "--models", "b0"])
    assert result.exit_code == 0, result.output
    assert (
        Path(eval_cfg.artifacts.experiments_dir) / "backtests" / run_id / "summary.json"
    ).exists()
