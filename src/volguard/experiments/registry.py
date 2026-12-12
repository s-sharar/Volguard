"""DuckDB experiment registry: runs, events, folds, fits, artifacts, metrics."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa

logger = logging.getLogger(__name__)

DEFAULT_LOCK_TIMEOUT_S = 600.0
_INITIAL_BACKOFF_S = 0.1
_MAX_BACKOFF_S = 5.0
_LOCK_MARKERS = ("already open", "being used by another process")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id VARCHAR PRIMARY KEY,
    created_at TIMESTAMP NOT NULL,
    status VARCHAR NOT NULL,
    model_ids VARCHAR NOT NULL,
    config_hash VARCHAR NOT NULL,
    data_fingerprint VARCHAR NOT NULL,
    git_commit VARCHAR,
    lockfile_hash VARCHAR,
    seed INTEGER NOT NULL,
    platform_json VARCHAR NOT NULL,
    dependencies_json VARCHAR NOT NULL,
    notes VARCHAR
);

CREATE TABLE IF NOT EXISTS events (
    run_id VARCHAR NOT NULL,
    event_ts TIMESTAMP NOT NULL,
    event_type VARCHAR NOT NULL,
    payload_json VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS folds (
    run_id VARCHAR NOT NULL,
    fold_id INTEGER NOT NULL,
    model_id VARCHAR NOT NULL,
    train_start DATE,
    train_end DATE,
    validation_start DATE,
    validation_end DATE,
    test_start DATE,
    test_end DATE,
    tune_hyperparameters BOOLEAN,
    PRIMARY KEY (run_id, fold_id, model_id)
);

CREATE TABLE IF NOT EXISTS fits (
    run_id VARCHAR NOT NULL,
    fold_id INTEGER NOT NULL,
    model_id VARCHAR NOT NULL,
    hyperparameters_json VARCHAR NOT NULL,
    artifact_path VARCHAR,
    PRIMARY KEY (run_id, fold_id, model_id)
);

CREATE TABLE IF NOT EXISTS artifacts (
    run_id VARCHAR NOT NULL,
    artifact_kind VARCHAR NOT NULL,
    relative_path VARCHAR NOT NULL,
    sha256 VARCHAR,
    PRIMARY KEY (run_id, relative_path)
);

CREATE TABLE IF NOT EXISTS metrics (
    run_id VARCHAR NOT NULL,
    model_id VARCHAR NOT NULL,
    fold_id INTEGER,
    split VARCHAR NOT NULL,
    variant VARCHAR NOT NULL,
    scope VARCHAR NOT NULL,
    scope_key VARCHAR,
    metric VARCHAR NOT NULL,
    value DOUBLE NOT NULL,
    n INTEGER NOT NULL,
    weight_scheme VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluation_attempts (
    attempt_id VARCHAR PRIMARY KEY,
    run_id VARCHAR NOT NULL,
    started_at TIMESTAMP NOT NULL,
    completed_at TIMESTAMP,
    status VARCHAR NOT NULL,
    evaluation_config_hash VARCHAR NOT NULL,
    data_fingerprint VARCHAR NOT NULL,
    grid_signature VARCHAR NOT NULL,
    split_fingerprint VARCHAR NOT NULL,
    apply_repair BOOLEAN NOT NULL,
    repair_failures INTEGER,
    error VARCHAR
);

CREATE TABLE IF NOT EXISTS evaluation_metrics (
    attempt_id VARCHAR NOT NULL,
    row_key VARCHAR NOT NULL,
    model_id VARCHAR NOT NULL,
    fold_id INTEGER,
    split VARCHAR NOT NULL,
    variant VARCHAR NOT NULL,
    scope VARCHAR NOT NULL,
    scope_key VARCHAR,
    metric VARCHAR NOT NULL,
    value DOUBLE NOT NULL,
    n INTEGER NOT NULL,
    weight_scheme VARCHAR NOT NULL,
    PRIMARY KEY (attempt_id, row_key)
);

CREATE TABLE IF NOT EXISTS evaluation_diagnostics (
    attempt_id VARCHAR NOT NULL,
    row_key VARCHAR NOT NULL,
    payload_json VARCHAR NOT NULL,
    PRIMARY KEY (attempt_id, row_key)
);

CREATE TABLE IF NOT EXISTS evaluation_significance (
    attempt_id VARCHAR NOT NULL,
    row_key VARCHAR NOT NULL,
    payload_json VARCHAR NOT NULL,
    PRIMARY KEY (attempt_id, row_key)
);

CREATE TABLE IF NOT EXISTS evaluation_artifacts (
    attempt_id VARCHAR NOT NULL,
    relative_path VARCHAR NOT NULL,
    artifact_kind VARCHAR NOT NULL,
    sha256 VARCHAR NOT NULL,
    PRIMARY KEY (attempt_id, relative_path)
);
"""


def _row_key(row: dict[str, Any]) -> str:
    payload = json.dumps(row, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


_EVAL_METRIC_FIELDS = (
    "model_id",
    "fold_id",
    "split",
    "variant",
    "scope",
    "scope_key",
    "metric",
    "value",
    "n",
    "weight_scheme",
)
_NULLABLE_FIELDS = frozenset({"scope_key"})


def _bulk_insert(
    conn: duckdb.DuckDBPyConnection, table: str, columns: dict[str, list[Any]]
) -> None:
    """Insert column-oriented rows through Arrow in one statement.

    ``executemany`` binds row by row: on evaluation-sized payloads (~10^5 rows) it
    holds DuckDB's single-writer lock for minutes and starves other processes.
    Table and column names are module constants, never user input.
    """
    view = f"_bulk_{table}"
    names = ", ".join(columns)
    conn.register(view, pa.table(columns))
    try:
        conn.execute(f"INSERT INTO {table} ({names}) SELECT {names} FROM {view}")
    finally:
        conn.unregister(view)


def _field_columns(rows: list[dict[str, Any]], fields: tuple[str, ...]) -> dict[str, list[Any]]:
    return {f: [row.get(f) if f in _NULLABLE_FIELDS else row[f] for row in rows] for f in fields}


def _payload_columns(attempt_id: str, rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
    return {
        "attempt_id": [attempt_id] * len(rows),
        "row_key": [_row_key(row) for row in rows],
        "payload_json": [json.dumps(row, sort_keys=True, default=str) for row in rows],
    }


class RegistryLockTimeoutError(RuntimeError):
    """Raised when the registry file stays locked by another process past the timeout."""


def _is_lock_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in _LOCK_MARKERS)


class ExperimentRegistry:
    """Transactional registry backed by a single DuckDB file.

    DuckDB permits a single writer process, so every public method opens a
    short-lived connection and closes it again. Lock conflicts with other
    processes are retried with backoff until ``lock_timeout_s`` elapses.
    """

    def __init__(self, path: Path, *, lock_timeout_s: float = DEFAULT_LOCK_TIMEOUT_S) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_timeout_s = lock_timeout_s
        self._schema_ready = False

    def close(self) -> None:
        """No-op: connections are short-lived and never held between calls."""

    @contextmanager
    def _connection(self) -> Iterator[duckdb.DuckDBPyConnection]:
        conn = self._connect_with_retry()
        try:
            yield conn
        finally:
            conn.close()

    def _connect_with_retry(self) -> duckdb.DuckDBPyConnection:
        deadline = time.monotonic() + self.lock_timeout_s
        delay = _INITIAL_BACKOFF_S
        while True:
            try:
                conn = duckdb.connect(str(self.path))
            except duckdb.IOException as exc:
                if not _is_lock_error(exc):
                    raise
                if time.monotonic() + delay > deadline:
                    raise RegistryLockTimeoutError(
                        f"registry {self.path} stayed locked by another process for "
                        f"{self.lock_timeout_s:g}s: {exc}"
                    ) from exc
                logger.warning(
                    "registry %s is locked by another process; retrying in %.1fs",
                    self.path,
                    delay,
                )
                time.sleep(delay)
                delay = min(delay * 2, _MAX_BACKOFF_S)
                continue
            if not self._schema_ready:
                try:
                    conn.execute(_SCHEMA)
                except BaseException:
                    conn.close()
                    raise
                self._schema_ready = True
            return conn

    def _execute(self, sql: str, params: list[Any] | None = None) -> None:
        with self._connection() as conn:
            conn.execute(sql, params or [])

    def __enter__(self) -> ExperimentRegistry:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def register_run(
        self,
        *,
        run_id: str,
        model_ids: tuple[str, ...],
        config_hash: str,
        data_fingerprint: str,
        git_commit: str | None,
        lockfile_hash: str | None,
        seed: int,
        platform: dict[str, str],
        dependencies: dict[str, str],
        status: str = "started",
        notes: str | None = None,
    ) -> None:
        self._execute(
            """
            INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                run_id,
                datetime.now(UTC).replace(tzinfo=None),
                status,
                ",".join(model_ids),
                config_hash,
                data_fingerprint,
                git_commit,
                lockfile_hash,
                seed,
                json.dumps(platform, sort_keys=True),
                json.dumps(dependencies, sort_keys=True),
                notes,
            ],
        )

    def set_status(self, run_id: str, status: str) -> None:
        self._execute("UPDATE runs SET status = ? WHERE run_id = ?", [status, run_id])

    def log_event(self, run_id: str, event_type: str, payload: dict[str, Any]) -> None:
        self._execute(
            "INSERT INTO events VALUES (?, ?, ?, ?)",
            [
                run_id,
                datetime.now(UTC).replace(tzinfo=None),
                event_type,
                json.dumps(payload, sort_keys=True, default=str),
            ],
        )

    def upsert_fold(
        self,
        *,
        run_id: str,
        fold_id: int,
        model_id: str,
        train_start,
        train_end,
        validation_start,
        validation_end,
        test_start,
        test_end,
        tune_hyperparameters: bool,
    ) -> None:
        self._execute(
            """
            INSERT OR REPLACE INTO folds VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                run_id,
                fold_id,
                model_id,
                train_start,
                train_end,
                validation_start,
                validation_end,
                test_start,
                test_end,
                tune_hyperparameters,
            ],
        )

    def upsert_fit(
        self,
        *,
        run_id: str,
        fold_id: int,
        model_id: str,
        hyperparameters: dict[str, Any],
        artifact_path: str | None,
    ) -> None:
        self._execute(
            """
            INSERT OR REPLACE INTO fits VALUES (?, ?, ?, ?, ?)
            """,
            [
                run_id,
                fold_id,
                model_id,
                json.dumps(hyperparameters, sort_keys=True, default=str),
                artifact_path,
            ],
        )

    def register_artifact(
        self,
        *,
        run_id: str,
        kind: str,
        relative_path: str,
        sha256: str | None,
    ) -> None:
        self._execute(
            """
            INSERT OR REPLACE INTO artifacts VALUES (?, ?, ?, ?)
            """,
            [run_id, kind, relative_path, sha256],
        )

    def insert_metrics(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        columns = {"run_id": [row["run_id"] for row in rows]}
        columns.update(_field_columns(rows, _EVAL_METRIC_FIELDS[1:]))
        columns = {"model_id": [row["model_id"] for row in rows], **columns}
        with self._connection() as conn:
            _bulk_insert(conn, "metrics", columns)

    def begin_evaluation(
        self,
        *,
        attempt_id: str,
        run_id: str,
        evaluation_config_hash: str,
        data_fingerprint: str,
        grid_signature: str,
        split_fingerprint: str,
        apply_repair: bool,
    ) -> None:
        with self._connection() as conn:
            known = conn.execute("SELECT 1 FROM runs WHERE run_id = ?", [run_id]).fetchone()
            if known is None:
                raise ValueError(f"unknown run_id: {run_id}")
            self._insert_attempt(
                conn,
                attempt_id=attempt_id,
                run_id=run_id,
                evaluation_config_hash=evaluation_config_hash,
                data_fingerprint=data_fingerprint,
                grid_signature=grid_signature,
                split_fingerprint=split_fingerprint,
                apply_repair=apply_repair,
            )

    @staticmethod
    def _insert_attempt(
        conn: duckdb.DuckDBPyConnection,
        *,
        attempt_id: str,
        run_id: str,
        evaluation_config_hash: str,
        data_fingerprint: str,
        grid_signature: str,
        split_fingerprint: str,
        apply_repair: bool,
    ) -> None:
        conn.execute(
            """INSERT INTO evaluation_attempts
            (attempt_id, run_id, started_at, completed_at, status,
             evaluation_config_hash, data_fingerprint, grid_signature,
             split_fingerprint, apply_repair, repair_failures, error)
            VALUES (?, ?, ?, NULL, 'started', ?, ?, ?, ?, ?, NULL, NULL)""",
            [
                attempt_id,
                run_id,
                datetime.now(UTC).replace(tzinfo=None),
                evaluation_config_hash,
                data_fingerprint,
                grid_signature,
                split_fingerprint,
                apply_repair,
            ],
        )

    def finalize_evaluation(
        self,
        *,
        attempt_id: str,
        status: str,
        repair_failures: int,
        metrics: list[dict[str, Any]],
        diagnostics: list[dict[str, Any]],
        significance: list[dict[str, Any]],
        artifacts: list[dict[str, Any]],
    ) -> None:
        if status not in {"completed", "completed_with_repair_failures"}:
            raise ValueError(f"invalid successful evaluation status: {status}")
        with self._connection() as conn:
            conn.execute("BEGIN TRANSACTION")
            try:
                current = conn.execute(
                    "SELECT status FROM evaluation_attempts WHERE attempt_id = ?", [attempt_id]
                ).fetchone()
                if current is None:
                    raise ValueError(f"unknown evaluation attempt: {attempt_id}")
                if current[0] != "started":
                    raise ValueError(f"evaluation attempt is already finalized: {attempt_id}")
                if metrics:
                    columns = {
                        "attempt_id": [attempt_id] * len(metrics),
                        "row_key": [_row_key(row) for row in metrics],
                        **_field_columns(metrics, _EVAL_METRIC_FIELDS),
                    }
                    _bulk_insert(conn, "evaluation_metrics", columns)
                if diagnostics:
                    _bulk_insert(
                        conn, "evaluation_diagnostics", _payload_columns(attempt_id, diagnostics)
                    )
                if significance:
                    _bulk_insert(
                        conn, "evaluation_significance", _payload_columns(attempt_id, significance)
                    )
                if artifacts:
                    columns = {
                        "attempt_id": [attempt_id] * len(artifacts),
                        **_field_columns(artifacts, ("relative_path", "artifact_kind", "sha256")),
                    }
                    _bulk_insert(conn, "evaluation_artifacts", columns)
                conn.execute(
                    """UPDATE evaluation_attempts
                    SET completed_at = ?, status = ?, repair_failures = ?
                    WHERE attempt_id = ?""",
                    [datetime.now(UTC).replace(tzinfo=None), status, repair_failures, attempt_id],
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def fail_evaluation(self, attempt_id: str, error: str) -> None:
        self._execute(
            """UPDATE evaluation_attempts
            SET completed_at = ?, status = 'failed', error = ?
            WHERE attempt_id = ? AND status = 'started'""",
            [datetime.now(UTC).replace(tzinfo=None), error, attempt_id],
        )

    def get_evaluation(self, attempt_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            cur = conn.execute(
                "SELECT * FROM evaluation_attempts WHERE attempt_id = ?", [attempt_id]
            )
            columns = [desc[0] for desc in cur.description]
            row = cur.fetchone()
        return None if row is None else dict(zip(columns, row, strict=True))

    def latest_successful_run_id(self) -> str | None:
        with self._connection() as conn:
            frame = conn.execute(
                """
            SELECT run_id FROM runs
            WHERE status IN (
                'trained',
                'evaluated',
                'evaluated_with_repair_failures',
                'evaluate_failed'
            )
            ORDER BY created_at DESC
            LIMIT 1
            """
            ).fetchone()
        return None if frame is None else str(frame[0])

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            cur = conn.execute("SELECT * FROM runs WHERE run_id = ?", [run_id])
            columns = [desc[0] for desc in cur.description]
            row = cur.fetchone()
        if row is None:
            return None
        return dict(zip(columns, row, strict=True))
