"""Filesystem store for append-only experiment run directories."""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from numpy.typing import NDArray

from volguard.experiments.provenance import sha256_file
from volguard.models.types import FittedBaseline, ForecastBatch, ForecastRecord, MetricRecord

FloatArray = NDArray[np.float64]
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {
    f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10)
}


def _json_default(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if hasattr(value, "isoformat"):
        return value.isoformat()  # type: ignore[no-any-return]
    raise TypeError(f"Object of type {type(value)!r} is not JSON serializable")


class RunStore:
    """Atomically materialize ``experiments/runs/<run_id>/`` trees."""

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._staging_runs: dict[str, Path] = {}
        self._staging_evaluations: dict[tuple[str, str], Path] = {}
        self._published_evaluations: dict[tuple[str, str], Path] = {}

    @staticmethod
    def _validate_id(value: str) -> str:
        device_name = value.split(".", maxsplit=1)[0].upper()
        if (
            not _SAFE_ID.fullmatch(value)
            or value in {".", ".."}
            or value.endswith(".")
            or device_name in _WINDOWS_RESERVED
        ):
            raise ValueError(f"identifier must be a safe basename: {value!r}")
        return value

    @staticmethod
    def _contained(root: Path, candidate: Path) -> Path:
        resolved_root = root.resolve()
        resolved = candidate.resolve()
        if not resolved.is_relative_to(resolved_root):
            raise ValueError(f"path escapes artifact root: {candidate}")
        return candidate

    @classmethod
    def _relative_path(cls, root: Path, relative: str) -> Path:
        raw_parts = re.split(r"[\\/]", relative)
        rel = Path(relative)
        if (
            rel.is_absolute()
            or rel.drive
            or not raw_parts
            or any(part in {"", ".", ".."} for part in raw_parts)
        ):
            raise ValueError(f"artifact path must be a safe relative path: {relative!r}")
        return cls._contained(root, root / rel)

    def run_dir(self, run_id: str) -> Path:
        rid = self._validate_id(run_id)
        return self._contained(self.runs_dir, self._staging_runs.get(rid, self.runs_dir / rid))

    def _run_write_root(self, run_id: str) -> Path:
        rid = self._validate_id(run_id)
        staging = self._staging_runs.get(rid)
        if staging is None:
            raise ValueError(f"run is not staged for writing: {rid}")
        return self._contained(self.runs_dir, staging)

    def create_run_dir(self, run_id: str) -> Path:
        """Create a private staging tree; call :meth:`finalize_run` to publish it."""
        rid = self._validate_id(run_id)
        final = self._contained(self.runs_dir, self.runs_dir / rid)
        if final.exists():
            raise FileExistsError(f"run directory already exists: {final}")
        if rid in self._staging_runs:
            raise FileExistsError(f"run staging directory already exists for {rid}")
        staging = self.runs_dir / f".{rid}.tmp-{uuid.uuid4().hex}"
        staging.mkdir(parents=True)
        (staging / ".created").write_text("", encoding="utf-8")
        self._staging_runs[rid] = staging
        return staging

    def finalize_run(self, run_id: str) -> Path:
        rid = self._validate_id(run_id)
        staging = self._staging_runs.get(rid)
        if staging is None:
            raise FileNotFoundError(f"no staged run for {rid}")
        final = self._contained(self.runs_dir, self.runs_dir / rid)
        if final.exists():
            raise FileExistsError(f"run directory already exists: {final}")
        os.replace(staging, final)
        self._staging_runs.pop(rid, None)
        return final

    def abort_run(self, run_id: str) -> None:
        staging = self._staging_runs.pop(self._validate_id(run_id), None)
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)

    def create_evaluation_dir(self, run_id: str, attempt_id: str) -> Path:
        rid = self._validate_id(run_id)
        run_root = self.run_dir(rid)
        if rid in self._staging_runs:
            raise ValueError("cannot evaluate an unfinalized run")
        aid = self._validate_id(attempt_id)
        evaluations = self._contained(run_root, run_root / "evaluations")
        evaluations.mkdir(parents=True, exist_ok=True)
        final = self._contained(evaluations, evaluations / aid)
        if final.exists():
            raise FileExistsError(f"evaluation directory already exists: {final}")
        staging = evaluations / f".{aid}.tmp-{uuid.uuid4().hex}"
        staging.mkdir(parents=True)
        self._staging_evaluations[(rid, aid)] = staging
        return staging

    def evaluation_dir(self, run_id: str, attempt_id: str) -> Path:
        aid = self._validate_id(attempt_id)
        key = (self._validate_id(run_id), aid)
        root = self.run_dir(run_id) / "evaluations"
        return self._contained(root, self._staging_evaluations.get(key, root / aid))

    def finalize_evaluation(self, run_id: str, attempt_id: str) -> Path:
        key = (self._validate_id(run_id), self._validate_id(attempt_id))
        staging = self._staging_evaluations.get(key)
        if staging is None:
            raise FileNotFoundError(f"no staged evaluation for {attempt_id}")
        final = self._contained(
            self.run_dir(key[0]) / "evaluations",
            self.run_dir(key[0]) / "evaluations" / key[1],
        )
        if final.exists():
            raise FileExistsError(f"evaluation directory already exists: {final}")
        os.replace(staging, final)
        self._staging_evaluations.pop(key, None)
        self._published_evaluations[key] = final
        return final

    def confirm_evaluation(self, run_id: str, attempt_id: str) -> None:
        """Forget compensation state after the registry transaction commits."""
        key = (self._validate_id(run_id), self._validate_id(attempt_id))
        self._published_evaluations.pop(key, None)

    def quarantine_evaluation(self, run_id: str, attempt_id: str) -> Path | None:
        """Hide a just-published tree whose registry transaction failed."""
        key = (self._validate_id(run_id), self._validate_id(attempt_id))
        published = self._published_evaluations.pop(key, None)
        if published is None or not published.exists():
            return None
        evaluations = self._contained(self.run_dir(key[0]), self.run_dir(key[0]) / "evaluations")
        quarantine = evaluations / f".{key[1]}.orphan-{uuid.uuid4().hex}"
        os.replace(published, quarantine)
        return quarantine

    def abort_evaluation(self, run_id: str, attempt_id: str) -> None:
        key = (self._validate_id(run_id), self._validate_id(attempt_id))
        staging = self._staging_evaluations.pop(key, None)
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)

    def _evaluation_path(self, run_id: str, attempt_id: str, relative: str) -> Path:
        return self._relative_path(self.evaluation_dir(run_id, attempt_id), relative)

    def _evaluation_write_path(self, run_id: str, attempt_id: str, relative: str) -> Path:
        key = (self._validate_id(run_id), self._validate_id(attempt_id))
        staging = self._staging_evaluations.get(key)
        if staging is None:
            raise ValueError(f"evaluation is not staged for writing: {key[1]}")
        return self._relative_path(staging, relative)

    def write_json(self, run_id: str, relative: str, payload: Any) -> Path:
        path = self._relative_path(self._run_write_root(run_id), relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
        return path

    def read_json(self, run_id: str, relative: str) -> Any:
        path = self._relative_path(self.run_dir(run_id), relative)
        return json.loads(path.read_text(encoding="utf-8"))

    def write_yaml(self, run_id: str, relative: str, payload: Any) -> Path:
        path = self._relative_path(self._run_write_root(run_id), relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(
            yaml.safe_dump(payload, sort_keys=True, default_flow_style=False),
            encoding="utf-8",
        )
        os.replace(temporary, path)
        return path

    def write_parquet(self, run_id: str, relative: str, frame: pl.DataFrame) -> Path:
        path = self._relative_path(self._run_write_root(run_id), relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        frame.write_parquet(temporary, compression="zstd")
        os.replace(temporary, path)
        return path

    def write_npz(self, run_id: str, relative: str, arrays: dict[str, FloatArray]) -> Path:
        path = self._relative_path(self._run_write_root(run_id), relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.stem}.tmp.npz")
        np.savez_compressed(str(temporary), **arrays)  # type: ignore[arg-type]
        os.replace(temporary, path)
        return path

    def artifact_digest(self, run_id: str, relative: str) -> str:
        return sha256_file(self._relative_path(self.run_dir(run_id), relative))

    def write_evaluation_json(
        self, run_id: str, attempt_id: str, relative: str, payload: Any
    ) -> Path:
        path = self._evaluation_write_path(run_id, attempt_id, relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
        return path

    def write_evaluation_parquet(
        self, run_id: str, attempt_id: str, relative: str, frame: pl.DataFrame
    ) -> Path:
        path = self._evaluation_write_path(run_id, attempt_id, relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        frame.write_parquet(temporary, compression="zstd")
        os.replace(temporary, path)
        return path

    def evaluation_artifact_digest(self, run_id: str, attempt_id: str, relative: str) -> str:
        return sha256_file(self._evaluation_path(run_id, attempt_id, relative))

    def save_forecast_batch(self, run_id: str, batch: ForecastBatch) -> Path:
        self._validate_id(batch.model_id)
        rows = []
        arrays: dict[str, FloatArray] = {}
        for index, record in enumerate(batch.records):
            key = f"raw_{index}"
            arrays[key] = np.asarray(record.raw_w, dtype=np.float64)
            rows.append(
                {
                    "model_id": record.model_id,
                    "fold_id": record.fold_id,
                    "split": record.split,
                    "issue_date": record.issue_date.isoformat(),
                    "target_date": record.target_date.isoformat(),
                    "array_key": key,
                    "pre_floor_negative_count": record.pre_floor_negative_count,
                    "pre_floor_min": record.pre_floor_min,
                }
            )
        relative = f"forecasts/{batch.model_id}/fold_{batch.fold_id}.npz"
        path = self.write_npz(run_id, relative, arrays)
        meta_rel = f"forecasts/{batch.model_id}/fold_{batch.fold_id}_index.parquet"
        self.write_parquet(run_id, meta_rel, pl.DataFrame(rows))
        self.write_json(
            run_id,
            f"forecasts/{batch.model_id}/fold_{batch.fold_id}_batch.json",
            {
                "model_id": batch.model_id,
                "fold_id": batch.fold_id,
                "fitted_path": f"models/{batch.model_id}/fold_{batch.fold_id}.json",
                "n_records": len(batch.records),
            },
        )
        return path

    def load_forecast_batch(self, run_id: str, model_id: str, fold_id: int) -> ForecastBatch:
        mid = self._validate_id(model_id)
        if isinstance(fold_id, bool) or not isinstance(fold_id, int) or fold_id < 0:
            raise ValueError(f"fold_id must be a nonnegative integer: {fold_id!r}")
        run_root = self.run_dir(run_id)
        meta_path = self._relative_path(run_root, f"forecasts/{mid}/fold_{fold_id}_index.parquet")
        arrays_path = self._relative_path(run_root, f"forecasts/{mid}/fold_{fold_id}.npz")
        fitted_path = self._relative_path(run_root, f"models/{mid}/fold_{fold_id}.json")
        meta = pl.read_parquet(meta_path)
        fitted_payload = json.loads(fitted_path.read_text(encoding="utf-8"))
        fitted = FittedBaseline(
            model_id=fitted_payload["model_id"],
            fold_id=int(fitted_payload["fold_id"]),
            train_start=date.fromisoformat(fitted_payload["train_start"]),
            train_end=date.fromisoformat(fitted_payload["train_end"]),
            hyperparameters=fitted_payload["hyperparameters"],
            state=fitted_payload["state"],
        )
        records: list[ForecastRecord] = []
        with np.load(arrays_path, allow_pickle=False) as arrays:
            for row in meta.iter_rows(named=True):
                records.append(
                    ForecastRecord(
                        model_id=row["model_id"],
                        fold_id=int(row["fold_id"]),
                        split=row["split"],  # type: ignore[arg-type]
                        issue_date=date.fromisoformat(row["issue_date"]),
                        target_date=date.fromisoformat(row["target_date"]),
                        raw_w=np.asarray(arrays[row["array_key"]], dtype=np.float64),
                        pre_floor_negative_count=int(row["pre_floor_negative_count"]),
                        pre_floor_min=float(row["pre_floor_min"]),
                    )
                )
        return ForecastBatch(
            model_id=model_id,
            fold_id=fold_id,
            records=tuple(records),
            fitted=fitted,
        )

    def load_all_batches(self, run_id: str) -> dict[str, list[ForecastBatch]]:
        root = self._relative_path(self.run_dir(run_id), "forecasts")
        if not root.exists():
            return {}
        out: dict[str, list[ForecastBatch]] = {}
        for model_dir in sorted(root.iterdir()):
            self._contained(root, model_dir)
            if not model_dir.is_dir():
                continue
            mid = self._validate_id(model_dir.name)
            fold_ids: set[int] = set()
            for path in model_dir.glob("fold_*_index.parquet"):
                self._contained(model_dir, path)
                match = re.fullmatch(r"fold_(\d+)_index\.parquet", path.name)
                if match is None:
                    raise ValueError(f"invalid forecast index artifact name: {path.name!r}")
                fold_ids.add(int(match.group(1)))
            out[mid] = [self.load_forecast_batch(run_id, mid, fid) for fid in sorted(fold_ids)]
        return out

    def save_metrics(self, run_id: str, metrics: list[MetricRecord]) -> Path:
        frame = pl.DataFrame(
            [
                {
                    "model_id": m.model_id,
                    "fold_id": m.fold_id,
                    "split": m.split,
                    "variant": m.variant,
                    "scope": m.scope,
                    "scope_key": m.scope_key,
                    "metric": m.metric,
                    "value": m.value,
                    "n": m.n,
                    "weight_scheme": m.weight_scheme,
                }
                for m in metrics
            ]
        )
        return self.write_parquet(run_id, "metrics/long.parquet", frame)

    def list_run_ids(self) -> list[str]:
        if not self.runs_dir.exists():
            return []
        return sorted(
            path.name
            for path in self.runs_dir.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )
