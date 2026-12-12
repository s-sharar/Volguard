"""ExperimentRegistry uses short-lived connections and waits out foreign locks."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from volguard.experiments.registry import ExperimentRegistry, RegistryLockTimeoutError

_HOLDER = """
import sys, time, duckdb
conn = duckdb.connect(sys.argv[1])
print("ready", flush=True)
time.sleep(float(sys.argv[2]))
conn.close()
"""


def _register(registry: ExperimentRegistry, run_id: str) -> None:
    registry.register_run(
        run_id=run_id,
        model_ids=("m",),
        config_hash="c",
        data_fingerprint="d",
        git_commit=None,
        lockfile_hash=None,
        seed=1,
        platform={},
        dependencies={},
        status="trained",
    )


def _hold_lock(db: Path, seconds: float) -> subprocess.Popen[str]:
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(db), str(seconds)],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "ready"
    return proc


def test_two_instances_interleave_writes(tmp_path: Path) -> None:
    db = tmp_path / "reg.duckdb"
    first = ExperimentRegistry(db)
    second = ExperimentRegistry(db)
    _register(first, "run-a")
    _register(second, "run-b")
    first.set_status("run-b", "evaluated")
    assert second.get_run("run-a") is not None
    run_b = first.get_run("run-b")
    assert run_b is not None
    assert run_b["status"] == "evaluated"
    first.close()
    second.close()


def test_waits_for_lock_held_by_other_process(tmp_path: Path) -> None:
    db = tmp_path / "reg.duckdb"
    ExperimentRegistry(db).close()
    proc = _hold_lock(db, 2.0)
    try:
        start = time.monotonic()
        registry = ExperimentRegistry(db, lock_timeout_s=30)
        _register(registry, "run-a")
        assert time.monotonic() - start >= 1.0
        assert registry.latest_successful_run_id() == "run-a"
    finally:
        proc.wait(timeout=30)


def test_lock_timeout_raises_clear_error(tmp_path: Path) -> None:
    db = tmp_path / "reg.duckdb"
    ExperimentRegistry(db).close()
    proc = _hold_lock(db, 3.0)
    try:
        registry = ExperimentRegistry(db, lock_timeout_s=0.5)
        with pytest.raises(RegistryLockTimeoutError, match="stayed locked"):
            registry.get_run("nope")
    finally:
        proc.wait(timeout=30)
