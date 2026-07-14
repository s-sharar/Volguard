from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from volguard.cli import app
from volguard.config import ArtifactPathsConfig, DataConfig, EvalConfig, SignificanceConfig
from volguard.datasets.splits import build_split_manifest
from volguard.datasets.types import Fold
from volguard.evaluation.harness import EvaluationResult
from volguard.evaluation.records import AtomicErrorRecord
from volguard.experiments.pipeline import (
    _aggregate_summary,
    _cross_fold_metric_records,
    _cross_fold_significance_records,
    append_experiment_log,
    evaluate_run,
    train_and_evaluate,
    train_baselines,
)
from volguard.experiments.provenance import new_run_id
from volguard.experiments.registry import ExperimentRegistry
from volguard.experiments.store import RunStore

_SIGNATURE = "tenors=7,14,30,60,90,180|moneyness=-2,-1.5,-1,-0.5,0,0.5,1,1.5,2"
runner = CliRunner()


def _atom(
    model_id: str,
    variant: str,
    sample: str,
    squared_error: float,
    *,
    fold_id: int = 0,
    target_date: date = date(2024, 1, 20),
    split: str = "test",
    tenor_index: int = 0,
    moneyness_index: int = 0,
    domain: str = "w",
    weight_scheme: str = "vega",
    weight: float = 2.0,
) -> AtomicErrorRecord:
    return AtomicErrorRecord(
        model_id=model_id,
        fold_id=fold_id,
        split=split,  # type: ignore[arg-type]
        variant=variant,  # type: ignore[arg-type]
        target_date=target_date,
        tenor_index=tenor_index,
        moneyness_index=moneyness_index,
        domain=domain,  # type: ignore[arg-type]
        weight_scheme=weight_scheme,
        sample=sample,  # type: ignore[arg-type]
        squared_error=squared_error,
        absolute_error=float(np.sqrt(squared_error)),
        weight=weight,
    )


def _write_panel(tmp_path: Path, n: int = 24) -> Path:
    features = tmp_path / "features"
    daily_dir = features / "daily"
    start = date(2024, 1, 1)
    for i in range(n):
        snap = start + timedelta(days=i)
        ts = datetime(snap.year, snap.month, snap.day, 8, 5, tzinfo=UTC)
        level = 0.04 + 0.0005 * i
        row = {
            "snap_date": snap,
            "snap_ts": ts,
            "grid_signature": _SIGNATURE,
            "grid_w": [level + 0.001 * ((j % 9) - 4) * 0.01 for j in range(54)],
            "grid_k": [float((j % 9) - 4) * 0.1 for j in range(54)],
            "grid_quality_weight": [0.85] * 54,
            "dvol": 0.45 + 0.01 * (i % 5),
            "dvol_change_5d": 0.0 if i < 5 else 0.01,
            "rv_parkinson_1d": 0.2,
            "rv_parkinson_5d": 0.21,
            "rv_parkinson_22d": 0.22,
            "max_source_ts": ts,
        }
        part = daily_dir / f"date={snap.isoformat()}" / "part.parquet"
        part.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame([row]).write_parquet(part)

    folds = (
        Fold(
            fold_id=0,
            train_start=date(2024, 1, 1),
            train_end=date(2024, 1, 10),
            validation_start=date(2024, 1, 10),
            validation_end=date(2024, 1, 14),
            test_start=date(2024, 1, 14),
            test_end=date(2024, 1, 18),
            tune_hyperparameters=True,
        ),
        Fold(
            fold_id=1,
            train_start=date(2024, 1, 1),
            train_end=date(2024, 1, 14),
            validation_start=date(2024, 1, 14),
            validation_end=date(2024, 1, 18),
            test_start=date(2024, 1, 18),
            test_end=date(2024, 1, 22),
            tune_hyperparameters=True,
        ),
        Fold(
            fold_id=2,
            train_start=date(2024, 1, 1),
            train_end=date(2024, 1, 18),
            validation_start=date(2024, 1, 18),
            validation_end=date(2024, 1, 21),
            test_start=date(2024, 1, 21),
            test_end=date(2024, 1, 25),
            tune_hyperparameters=False,
        ),
    )
    dates = [start + timedelta(days=i) for i in range(n)]
    manifest = build_split_manifest(dates, folds)
    splits = features / "splits" / "part.parquet"
    splits.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_parquet(splits)
    return features


def _cfg(tmp_path: Path) -> tuple[EvalConfig, DataConfig]:
    experiments = tmp_path / "experiments"
    log_path = tmp_path / "experiment-log.md"
    log_path.write_text(
        "# Experiment Log\n\n_(empty - first entries land with M6 baselines)_\n",
        encoding="utf-8",
    )
    eval_cfg = EvalConfig(
        artifacts=ArtifactPathsConfig(
            experiments_dir=experiments,
            experiment_log_path=log_path,
        )
    )
    data_cfg = DataConfig(features_dir=tmp_path / "features")
    return eval_cfg, data_cfg


def test_registry_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "registry.duckdb"
    with ExperimentRegistry(path) as registry:
        registry.register_run(
            run_id="r1",
            model_ids=("b0",),
            config_hash="abc",
            data_fingerprint="def",
            git_commit=None,
            lockfile_hash=None,
            seed=0,
            platform={"python": "3.12"},
            dependencies={"numpy": "2"},
        )
        registry.set_status("r1", "trained")
        assert registry.latest_successful_run_id() == "r1"
        run = registry.get_run("r1")
        assert run is not None
        assert run["status"] == "trained"


def test_latest_run_includes_repair_failure_status(tmp_path: Path) -> None:
    path = tmp_path / "registry.duckdb"
    with ExperimentRegistry(path) as registry:
        registry.register_run(
            run_id="r-fail",
            model_ids=("b0",),
            config_hash="abc",
            data_fingerprint="def",
            git_commit=None,
            lockfile_hash=None,
            seed=0,
            platform={"python": "3.12"},
            dependencies={"numpy": "2"},
        )
        registry.set_status("r-fail", "evaluated_with_repair_failures")
        assert registry.latest_successful_run_id() == "r-fail"


def test_latest_run_includes_legacy_evaluate_failed_status(tmp_path: Path) -> None:
    path = tmp_path / "registry.duckdb"
    with ExperimentRegistry(path) as registry:
        registry.register_run(
            run_id="r-legacy-eval-fail",
            model_ids=("b0",),
            config_hash="abc",
            data_fingerprint="def",
            git_commit=None,
            lockfile_hash=None,
            seed=0,
            platform={"python": "3.12"},
            dependencies={"numpy": "2"},
        )
        registry.set_status("r-legacy-eval-fail", "evaluate_failed")
        assert registry.latest_successful_run_id() == "r-legacy-eval-fail"


def test_new_run_id_unique_within_same_second() -> None:
    when = datetime(2026, 7, 13, 21, 0, 0, tzinfo=UTC)
    ids = {new_run_id(when=when) for _ in range(20)}
    assert len(ids) == 20
    assert all(rid.startswith("20260713T210000Z-") for rid in ids)


@pytest.mark.parametrize("run_id", ["../escape", "a/b", ".", "..", "C:\\escape", "CON", "unsafe."])
def test_run_store_rejects_unsafe_ids(tmp_path: Path, run_id: str) -> None:
    store = RunStore(tmp_path / "runs")
    with pytest.raises(ValueError, match="safe basename"):
        store.run_dir(run_id)


def test_run_store_stages_complete_run_atomically(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    staging = store.create_run_dir("safe-run")
    assert staging.name.startswith(".safe-run.tmp-")
    assert not (tmp_path / "runs" / "safe-run").exists()
    store.write_json("safe-run", "manifest.json", {"ok": True})
    final = store.finalize_run("safe-run")
    assert final == tmp_path / "runs" / "safe-run"
    assert (final / "manifest.json").exists()


def test_registry_evaluation_attempt_finalizes_transactionally(tmp_path: Path) -> None:
    with ExperimentRegistry(tmp_path / "registry.duckdb") as registry:
        registry.register_run(
            run_id="r1",
            model_ids=("b0",),
            config_hash="abc",
            data_fingerprint="def",
            git_commit=None,
            lockfile_hash=None,
            seed=0,
            platform={},
            dependencies={},
            status="trained",
        )
        registry.begin_evaluation(
            attempt_id="eval-1",
            run_id="r1",
            evaluation_config_hash="cfg",
            data_fingerprint="def",
            grid_signature="grid",
            split_fingerprint="split",
            apply_repair=False,
        )
        registry.finalize_evaluation(
            attempt_id="eval-1",
            status="completed",
            repair_failures=0,
            metrics=[
                {
                    "model_id": "b0",
                    "fold_id": 0,
                    "split": "test",
                    "variant": "raw",
                    "scope": "overall",
                    "scope_key": None,
                    "metric": "mse_w",
                    "value": 1.0,
                    "n": 1,
                    "weight_scheme": "vega",
                }
            ],
            diagnostics=[],
            significance=[],
            artifacts=[
                {
                    "artifact_kind": "metrics",
                    "relative_path": "metrics.parquet",
                    "sha256": "abc",
                }
            ],
        )
        attempt = registry.get_evaluation("eval-1")
        assert attempt is not None
        assert attempt["status"] == "completed"
        assert registry.get_run("r1")["status"] == "trained"  # type: ignore[index]
        with pytest.raises(ValueError, match="already finalized"):
            registry.finalize_evaluation(
                attempt_id="eval-1",
                status="completed",
                repair_failures=0,
                metrics=[
                    {
                        "model_id": "b0",
                        "fold_id": 0,
                        "split": "test",
                        "variant": "raw",
                        "scope": "overall",
                        "scope_key": None,
                        "metric": "mse_w",
                        "value": 1.0,
                        "n": 1,
                        "weight_scheme": "vega",
                    }
                ],
                diagnostics=[],
                significance=[],
                artifacts=[],
            )


def test_summary_pools_raw_and_repair_paired_atomic_errors() -> None:
    evaluations = {
        model_id: [
            EvaluationResult(
                model_id=model_id,
                fold_id=0,
                days=(),
                metrics=(),
                diagnostics=(),
                atomic_errors=(
                    _atom(model_id, "raw", "full", raw),
                    _atom(model_id, "raw", "repair_paired", raw_paired),
                    _atom(model_id, "repaired", "repair_paired", repaired),
                ),
            )
        ]
        for model_id, raw, raw_paired, repaired in (
            ("b0", 4.0, 2.0, 1.0),
            ("b1", 2.0, 1.0, 0.5),
        )
    }
    summary, failures = _aggregate_summary(evaluations)
    assert failures == 0
    assert summary["models"]["b1"]["mse_w_vega_raw"] == 2.0
    assert summary["models"]["b1"]["skill_mse_w_vega_raw"] == 0.5
    assert summary["models"]["b1"]["mse_w_vega_raw_repair_paired"] == 1.0
    assert summary["models"]["b1"]["skill_mse_w_vega_raw_repair_paired"] == 0.5
    assert summary["models"]["b1"]["mse_w_vega_repaired_repair_paired"] == 0.5
    assert summary["models"]["b1"]["skill_mse_w_vega_repaired_repair_paired"] == 0.5


def test_cross_fold_metrics_pool_test_atomics_instead_of_averaging_folds() -> None:
    first_day = date(2024, 1, 20)
    second_day = date(2024, 2, 20)
    evaluations = {
        "b1": [
            EvaluationResult(
                model_id="b1",
                fold_id=0,
                days=(),
                metrics=(),
                diagnostics=(),
                atomic_errors=(
                    _atom(
                        "b1",
                        "raw",
                        "full",
                        1.0,
                        fold_id=0,
                        target_date=first_day,
                        weight=1.0,
                    ),
                    _atom(
                        "b1",
                        "raw",
                        "full",
                        100.0,
                        fold_id=0,
                        target_date=first_day,
                        split="validation",
                        weight=100.0,
                    ),
                ),
            ),
            EvaluationResult(
                model_id="b1",
                fold_id=1,
                days=(),
                metrics=(),
                diagnostics=(),
                atomic_errors=(
                    _atom(
                        "b1",
                        "raw",
                        "full",
                        9.0,
                        fold_id=1,
                        target_date=second_day,
                        weight=3.0,
                    ),
                    _atom(
                        "b1",
                        "raw",
                        "repair_paired",
                        4.0,
                        fold_id=1,
                        target_date=second_day,
                        weight=3.0,
                    ),
                    _atom(
                        "b1",
                        "repaired",
                        "repair_paired",
                        1.0,
                        fold_id=1,
                        target_date=second_day,
                        weight=3.0,
                    ),
                ),
            ),
        ]
    }

    rows = _cross_fold_metric_records(evaluations)
    raw = {
        row.metric: row
        for row in rows
        if row.model_id == "b1"
        and row.variant == "raw"
        and row.weight_scheme == "vega"
        and not row.metric.endswith("_repair_paired")
    }
    assert raw["mse_w"].value == pytest.approx(7.0)
    assert raw["rmse_w"].value == pytest.approx(np.sqrt(7.0))
    assert raw["mae_w"].value == pytest.approx(2.5)
    assert raw["mse_w"].fold_id is None
    assert raw["mse_w"].split == "test"
    assert raw["mse_w"].n == 2
    assert any(row.metric == "mse_w_repair_paired" for row in rows)
    assert {row.variant for row in rows if row.metric == "mse_w_repair_paired"} == {
        "raw",
        "repaired",
    }


def test_cross_fold_significance_matches_b0_and_adjusts_cells() -> None:
    evaluations: dict[str, list[EvaluationResult]] = {}
    for model_id, losses in (("b0", (4.0, 5.0, 6.0)), ("b1", (1.0, 3.0, 5.5))):
        fold_results: list[EvaluationResult] = []
        for fold_id, loss in enumerate(losses):
            target = date(2024, 1, 20) + timedelta(days=fold_id)
            atoms = tuple(
                _atom(
                    model_id,
                    variant,
                    sample,
                    loss * multiplier,
                    fold_id=fold_id,
                    target_date=target,
                    tenor_index=tenor_index,
                    moneyness_index=moneyness_index,
                    weight=1.0,
                )
                for variant, sample, multiplier in (
                    ("raw", "full", 1.0),
                    ("raw", "repair_paired", 0.8),
                    ("repaired", "repair_paired", 0.5),
                )
                for tenor_index, moneyness_index in ((0, 0), (0, 1))
            )
            fold_results.append(
                EvaluationResult(
                    model_id=model_id,
                    fold_id=fold_id,
                    days=(),
                    metrics=(),
                    diagnostics=(),
                    atomic_errors=atoms,
                )
            )
        evaluations[model_id] = fold_results
    rows = _cross_fold_significance_records(
        evaluations, EvalConfig(significance=SignificanceConfig(dm_lag=0))
    )
    assert rows
    assert {row.model_id for row in rows} == {"b1"}
    assert {row.fold_id for row in rows} == {None}
    assert {row.split for row in rows} == {"test"}
    assert {(row.variant, row.sample) for row in rows if row.scope == "overall"} == {
        ("raw", "full"),
        ("raw", "repair_paired"),
        ("repaired", "repair_paired"),
    }
    raw_full_cells = [
        row for row in rows if row.scope == "cell" and row.variant == "raw" and row.sample == "full"
    ]
    assert {row.scope_key for row in raw_full_cells} == {"0:0", "0:1"}
    assert all(row.p_value_bh is not None for row in raw_full_cells)


def test_train_b0_persist_and_evaluate_reload(tmp_path: Path) -> None:
    features = _write_panel(tmp_path)
    eval_cfg, data_cfg = _cfg(tmp_path)
    data_cfg = DataConfig(features_dir=features)
    train = train_baselines(
        model="b0",
        eval_cfg=eval_cfg,
        data_cfg=data_cfg,
        features_dir=features,
        run_id="test-b0-run",
    )
    assert train.run_dir.exists()
    assert (train.run_dir / "config.yaml").exists()
    assert (train.run_dir / "forecasts" / "b0" / "fold_0.npz").exists()

    store = RunStore(eval_cfg.artifacts.runs_dir)
    reloaded = store.load_all_batches(train.run_id)
    assert "b0" in reloaded
    assert len(reloaded["b0"]) == 3
    np.testing.assert_allclose(
        reloaded["b0"][0].records[0].raw_w,
        train.batches["b0"][0].records[0].raw_w,
    )

    result = evaluate_run(
        run_id=train.run_id,
        eval_cfg=eval_cfg,
        data_cfg=data_cfg,
        features_dir=features,
        apply_repair=False,
    )
    assert result.repair_failures == 0
    assert result.attempt_id.startswith("eval-")
    assert any(m.metric == "mse_w" for m in result.metrics)
    atoms = [
        atom
        for fold in result.evaluations["b0"]
        for atom in fold.atomic_errors
        if atom.split == "test"
        and atom.variant == "raw"
        and atom.domain == "w"
        and atom.weight_scheme == "vega"
        and atom.sample == "full"
    ]
    expected_mse = sum(atom.squared_error * atom.weight for atom in atoms) / sum(
        atom.weight for atom in atoms
    )
    assert result.summary["models"]["b0"]["mse_w_vega_raw"] == pytest.approx(expected_mse)
    assert (result.evaluation_dir / "summary.json").exists()
    assert (result.evaluation_dir / "metrics" / "long.parquet").exists()
    assert not (train.run_dir / "summary.json").exists()

    second = evaluate_run(
        run_id=train.run_id,
        eval_cfg=eval_cfg,
        data_cfg=data_cfg,
        features_dir=features,
        apply_repair=False,
    )
    assert second.attempt_id != result.attempt_id
    assert second.evaluation_dir != result.evaluation_dir


def test_train_and_evaluate_updates_log(tmp_path: Path) -> None:
    features = _write_panel(tmp_path)
    eval_cfg, _ = _cfg(tmp_path)
    data_cfg = DataConfig(features_dir=features)
    train, evaluate = train_and_evaluate(
        model="b0",
        eval_cfg=eval_cfg,
        data_cfg=data_cfg,
        features_dir=features,
        apply_repair=False,
        update_log=True,
    )
    text = eval_cfg.artifacts.experiment_log_path.read_text(encoding="utf-8")
    assert train.run_id in text
    assert "b0" in text
    assert evaluate.repair_failures == 0
    append_experiment_log(eval_cfg=eval_cfg, train=train, evaluate=evaluate)
    assert (
        eval_cfg.artifacts.experiment_log_path.read_text(encoding="utf-8").count(
            f"volguard-evaluation:{evaluate.attempt_id}"
        )
        == 1
    )


def test_evaluate_rejects_changed_input_fingerprint_without_mutating_run_status(
    tmp_path: Path,
) -> None:
    features = _write_panel(tmp_path)
    eval_cfg, data_cfg = _cfg(tmp_path)
    train = train_baselines(
        model="b0",
        eval_cfg=eval_cfg,
        data_cfg=data_cfg,
        features_dir=features,
        run_id="provenance-run",
    )
    part = next((features / "daily").glob("date=*/part.parquet"))
    frame = pl.read_parquet(part)
    changed = list(frame["grid_w"][0])
    changed[0] = float(changed[0]) + 0.1
    frame.with_columns(pl.Series("grid_w", [changed])).write_parquet(part)
    with pytest.raises(ValueError, match="data fingerprint"):
        evaluate_run(
            run_id=train.run_id,
            eval_cfg=eval_cfg,
            data_cfg=data_cfg,
            features_dir=features,
            apply_repair=False,
        )
    with ExperimentRegistry(eval_cfg.artifacts.registry_path) as registry:
        run = registry.get_run(train.run_id)
        assert run is not None
        assert run["status"] == "trained"


def test_run_store_rejects_writes_after_run_and_evaluation_finalization(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path / "runs")
    store.create_run_dir("immutable-run")
    store.write_json("immutable-run", "manifest.json", {"ok": True})
    store.finalize_run("immutable-run")

    with pytest.raises(ValueError, match="not staged for writing"):
        store.write_json("immutable-run", "late.json", {"late": True})
    with pytest.raises(ValueError, match="not staged for writing"):
        store.write_yaml("immutable-run", "late.yaml", {"late": True})
    with pytest.raises(ValueError, match="not staged for writing"):
        store.write_parquet("immutable-run", "late.parquet", pl.DataFrame({"x": [1]}))
    with pytest.raises(ValueError, match="not staged for writing"):
        store.write_npz("immutable-run", "late.npz", {"x": np.ones(1)})

    store.create_evaluation_dir("immutable-run", "eval-1")
    store.write_evaluation_json("immutable-run", "eval-1", "summary.json", {"ok": True})
    store.finalize_evaluation("immutable-run", "eval-1")
    with pytest.raises(ValueError, match="not staged for writing"):
        store.write_evaluation_json("immutable-run", "eval-1", "late.json", {"late": True})
    with pytest.raises(ValueError, match="not staged for writing"):
        store.write_evaluation_parquet(
            "immutable-run", "eval-1", "late.parquet", pl.DataFrame({"x": [1]})
        )


def test_failed_evaluation_publish_remains_abortable(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    store.create_run_dir("safe-run")
    store.finalize_run("safe-run")
    staging = store.create_evaluation_dir("safe-run", "eval-race")
    final = tmp_path / "runs" / "safe-run" / "evaluations" / "eval-race"
    final.mkdir()

    with pytest.raises(FileExistsError, match="already exists"):
        store.finalize_evaluation("safe-run", "eval-race")
    store.abort_evaluation("safe-run", "eval-race")

    assert not staging.exists()


def test_forecast_loader_rejects_unsafe_model_identifier(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    store.create_run_dir("safe-run")
    store.finalize_run("safe-run")

    with pytest.raises(ValueError, match="safe basename"):
        store.load_forecast_batch("safe-run", "../outside", 0)


def test_forecast_loader_rejects_symlink_escape(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    staging = store.create_run_dir("safe-run")
    outside = tmp_path / "outside-model"
    outside.mkdir()
    forecasts = staging / "forecasts"
    forecasts.mkdir()
    try:
        (forecasts / "b0").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")
    store.finalize_run("safe-run")

    with pytest.raises(ValueError, match="escapes artifact root"):
        store.load_all_batches("safe-run")


def test_registry_finalize_failure_quarantines_published_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    features = _write_panel(tmp_path)
    eval_cfg, data_cfg = _cfg(tmp_path)
    train = train_baselines(
        model="b0",
        eval_cfg=eval_cfg,
        data_cfg=data_cfg,
        features_dir=features,
        run_id="registry-finalize-failure",
    )
    captured: dict[str, str] = {}

    def fail_finalize(self: ExperimentRegistry, **kwargs: object) -> None:
        del self
        captured["attempt_id"] = str(kwargs["attempt_id"])
        raise RuntimeError("injected registry finalize failure")

    monkeypatch.setattr(ExperimentRegistry, "finalize_evaluation", fail_finalize)
    with pytest.raises(RuntimeError, match="injected registry finalize failure"):
        evaluate_run(
            run_id=train.run_id,
            eval_cfg=eval_cfg,
            data_cfg=data_cfg,
            features_dir=features,
            apply_repair=False,
        )

    attempt_id = captured["attempt_id"]
    evaluations_dir = train.run_dir / "evaluations"
    assert not (evaluations_dir / attempt_id).exists()
    assert not list(evaluations_dir.glob(f".{attempt_id}.tmp-*"))
    with ExperimentRegistry(eval_cfg.artifacts.registry_path) as registry:
        attempt = registry.get_evaluation(attempt_id)
        assert attempt is not None
        assert attempt["status"] == "failed"


def test_post_success_event_failure_preserves_completed_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    features = _write_panel(tmp_path)
    eval_cfg, data_cfg = _cfg(tmp_path)
    train = train_baselines(
        model="b0",
        eval_cfg=eval_cfg,
        data_cfg=data_cfg,
        features_dir=features,
        run_id="post-success-event-failure",
    )
    original = ExperimentRegistry.log_event

    def fail_completed_event(
        self: ExperimentRegistry, run_id: str, event_type: str, payload: dict[str, object]
    ) -> None:
        if event_type == "evaluate_completed":
            raise RuntimeError("injected completion log failure")
        original(self, run_id, event_type, payload)

    monkeypatch.setattr(ExperimentRegistry, "log_event", fail_completed_event)
    result = evaluate_run(
        run_id=train.run_id,
        eval_cfg=eval_cfg,
        data_cfg=data_cfg,
        features_dir=features,
        apply_repair=False,
    )

    assert result.evaluation_dir.exists()
    with ExperimentRegistry(eval_cfg.artifacts.registry_path) as registry:
        attempt = registry.get_evaluation(result.attempt_id)
        assert attempt is not None
        assert attempt["status"] == "completed"


def test_evaluation_begin_failure_cleans_staging_and_closes_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    features = _write_panel(tmp_path)
    eval_cfg, data_cfg = _cfg(tmp_path)
    train = train_baselines(
        model="b0",
        eval_cfg=eval_cfg,
        data_cfg=data_cfg,
        features_dir=features,
        run_id="evaluation-begin-failure",
    )

    def fail_begin(self: ExperimentRegistry, **kwargs: object) -> None:
        del self, kwargs
        raise RuntimeError("injected begin failure")

    monkeypatch.setattr(ExperimentRegistry, "begin_evaluation", fail_begin)
    with pytest.raises(RuntimeError, match="injected begin failure"):
        evaluate_run(
            run_id=train.run_id,
            eval_cfg=eval_cfg,
            data_cfg=data_cfg,
            features_dir=features,
            apply_repair=False,
        )

    evaluations_dir = train.run_dir / "evaluations"
    assert not list(evaluations_dir.glob(".eval-*.tmp-*"))
    with ExperimentRegistry(eval_cfg.artifacts.registry_path) as registry:
        run = registry.get_run(train.run_id)
        assert run is not None
        assert run["status"] == "trained"


def test_cli_train_help_mentions_baselines() -> None:
    result = runner.invoke(app, ["train", "--help"])
    assert result.exit_code == 0
    assert "baselines" in result.stdout
    result = runner.invoke(app, ["evaluate", "--help"])
    assert result.exit_code == 0
    assert "--run-id" in result.stdout
