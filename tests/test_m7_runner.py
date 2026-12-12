"""M7 runner: resume, harness packaging and the smoke CLI on a synthetic panel."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from typer.testing import CliRunner

from volguard.cli import app
from volguard.config import ArtifactPathsConfig, DataConfig, EvalConfig
from volguard.models.ml import command, runner
from volguard.models.ml.command import run_ml_command
from volguard.models.ml.config import MLModelConfig, SearchGrid
from volguard.models.ml.context import MLContext

_TINY = {
    "lookback_days": 3,
    "latent_dim": 4,
    "gru_hidden": 4,
    "encoder_hidden": 8,
    "decoder_hidden": 8,
    "max_epochs": 2,
    "patience": 2,
    "n_pca": 2,
    "torch_threads": 1,
    "search": SearchGrid(axes={"learning_rate": [1e-3, 3e-3]}),
    "ablations": {"abl_nopen": {"lambda_butterfly": 0.0, "lambda_calendar": 0.0}},
}


def _cfgs() -> tuple[MLModelConfig, MLModelConfig]:
    return (
        MLModelConfig.model_validate({**_TINY, "kind": "a"}),
        MLModelConfig.model_validate({**_TINY, "kind": "b", "ablations": {}}),
    )


def _eval_cfg(tmp_path: Path) -> EvalConfig:
    return EvalConfig(
        artifacts=ArtifactPathsConfig(
            experiments_dir=tmp_path / "experiments",
            experiment_log_path=tmp_path / "log.md",
        )
    )


def _context(features: Path, tmp_path: Path) -> MLContext:
    return MLContext.load(
        _eval_cfg(tmp_path), features, tmp_path / "ml" / "r1", torch.device("cpu")
    )


def test_completed_units_are_skipped_on_resume(
    synthetic_features: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _context(synthetic_features, tmp_path)
    cfg = _cfgs()[0]
    first = runner.train_unit(ctx, "model_a", cfg, 0, 0)
    udir = runner.unit_dir(ctx, "model_a", 0, 0)
    assert {p.name for p in udir.iterdir()} == {
        "model.pt",
        "scalers.npz",
        "history.json",
        "forecasts.parquet",
        "done.json",
    }
    assert len(json.loads((udir / "history.json").read_text())) == first["epochs_run"]

    def _boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("a completed unit must not be retrained")

    monkeypatch.setattr(runner, "train_model", _boom)
    assert runner.train_unit(ctx, "model_a", cfg, 0, 0) == first


def test_unit_forecasts_are_one_day_ahead_and_deterministic(
    synthetic_features: Path, tmp_path: Path
) -> None:
    import polars as pl  # noqa: PLC0415

    cfg = _cfgs()[0]
    frames = []
    for name in ("x", "y"):
        ctx = _context(synthetic_features, tmp_path / name)
        runner.train_unit(ctx, "model_a", cfg, 0, 7)
        frames.append(pl.read_parquet(runner.unit_dir(ctx, "model_a", 0, 7) / "forecasts.parquet"))
    assert frames[0].equals(frames[1])
    for row in frames[0].iter_rows(named=True):
        assert (row["target_date"] - row["issue_date"]).days == 1
        assert row["split"] in {"validation", "test"}
        assert len(row["w"]) == 54


@pytest.mark.slow
@pytest.mark.parametrize("command", ["model-a", "model-b"])
def test_end_to_end_smoke_scores_through_the_harness(
    command: str, synthetic_features: Path, tmp_path: Path
) -> None:
    eval_cfg = _eval_cfg(tmp_path)
    cfg_a, cfg_b = _cfgs()
    result = run_ml_command(
        command,  # type: ignore[arg-type]
        eval_cfg=eval_cfg,
        data_cfg=DataConfig(features_dir=synthetic_features),
        cfg_a=cfg_a,
        cfg_b=cfg_b,
        smoke=True,
        run_id="smoke",
        features_dir=synthetic_features,
        ml_root=tmp_path / "ml",
    )
    model_id = command.replace("-", "_")
    assert len(result.units) == 2
    assert result.evaluation is not None
    assert model_id in result.evaluation.summary["models"]
    assert "b0" in result.evaluation.summary["models"]
    assert (tmp_path / "ml" / "smoke" / model_id / "frozen.json").exists()
    if command == "model-b":
        assert (tmp_path / "ml" / "smoke" / "anchors" / "calibration.json").exists()


def test_cli_smoke_on_synthetic_features(
    synthetic_features: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eval_cfg = _eval_cfg(tmp_path)
    data_cfg = DataConfig(features_dir=synthetic_features)

    def _load(name: str, model: type) -> object:
        return eval_cfg if name == "eval" else data_cfg

    monkeypatch.setattr("volguard.cli.load_config", _load)
    monkeypatch.setattr("volguard.models.ml.command.load_model_configs", _cfgs)
    result = CliRunner().invoke(
        app,
        [
            "train",
            "model-a",
            "--smoke",
            "--no-evaluate",
            "--run-id",
            "cli",
            "--folds",
            "0",
            "--seeds",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "units=1" in result.output
    assert (tmp_path / "experiments" / "ml" / "cli" / "model_a" / "frozen.json").exists()


def test_cli_rejects_non_integer_folds() -> None:
    result = CliRunner().invoke(app, ["train", "model-a", "--folds", "a,b"])
    assert result.exit_code != 0


def test_seed_batches_and_ensemble_are_one_day_ahead(
    synthetic_features: Path, tmp_path: Path
) -> None:
    ctx = _context(synthetic_features, tmp_path)
    cfg = _cfgs()[0]
    summaries = {(0, s): runner.train_unit(ctx, "model_a", cfg, 0, s) for s in (0, 1)}
    batches = runner.build_variant_batches(ctx, "model_a", cfg, [0], [0, 1], summaries)
    assert set(batches) == {"model_a", "model_a_s1", "model_a_ens"}
    one, two, ens = (batches[m][0] for m in ("model_a", "model_a_s1", "model_a_ens"))
    assert len(one.records) == len(ens.records) > 0
    for a, b, e in zip(one.records, two.records, ens.records, strict=True):
        assert a.target_date == b.target_date == e.target_date
        assert (e.target_date - e.issue_date).days == 1
        assert float(abs(e.raw_w - 0.5 * (a.raw_w + b.raw_w)).max()) < 1e-12


def _stub_ml_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[list[str], dict[str, object]]:
    """Replace training/packaging with recorders so command-level plumbing runs in ms."""
    trained: list[str] = []
    packaged: dict[str, object] = {}
    fake_ctx = SimpleNamespace(folds={0: SimpleNamespace(fold_id=0)}, panel=None, ml_dir=tmp_path)
    monkeypatch.setattr(command.MLContext, "load", lambda *a, **k: fake_ctx)
    monkeypatch.setattr(command, "search_hyperparameters", lambda ctx, variant, cfg: cfg)

    def _train(ctx: object, variant: str, cfg: object, fold_id: int, seed: int) -> dict:
        trained.append(variant)
        return {"epochs_run": 1, "best_val_mse": 0.0, "best_val_loss": 0.0, "wall_seconds": 0.0}

    def _batches(ctx: object, variant: str, *args: object) -> dict[str, list[str]]:
        return {m: ["batch"] for m in (variant, f"{variant}_s1", f"{variant}_ens")}

    def _package(**kwargs: object) -> tuple[str, object]:
        batches = kwargs["batches"]
        assert isinstance(batches, dict)
        packaged.update(batches)
        models = {m: {"repair_failure_count": 0} for m in batches}
        return "hid", SimpleNamespace(evaluations={}, summary={"models": models})

    monkeypatch.setattr(command, "train_unit", _train)
    monkeypatch.setattr(command, "build_variant_batches", _batches)
    monkeypatch.setattr(command, "package_and_evaluate", _package)
    return trained, packaged


def test_variant_filter_and_ensemble_only_packaging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    trained, packaged = _stub_ml_command(monkeypatch, tmp_path)
    cfg_a, cfg_b = _cfgs()
    cfg_a = cfg_a.model_copy(
        update={"ablations": {"abl_x": {"latent_dim": 2}, "abl_y": {"latent_dim": 3}}}
    )
    kwargs = {
        "eval_cfg": _eval_cfg(tmp_path),
        "data_cfg": DataConfig(features_dir=tmp_path),
        "cfg_a": cfg_a,
        "cfg_b": cfg_b,
        "seeds": [0, 1],
        "run_id": "r",
        "features_dir": tmp_path,
    }
    result = run_ml_command("ml-ablations", variants=("abl_y",), ensemble_only=True, **kwargs)
    assert set(trained) == {"abl_y"}
    assert set(packaged) == {"abl_y_ens"}
    assert set(result.skills) == {"abl_y_ens"}
    assert (tmp_path / "run_summary_ml-ablations.json").exists()
    with pytest.raises(ValueError, match="unknown variants"):
        run_ml_command("ml-ablations", variants=("nope",), **kwargs)
