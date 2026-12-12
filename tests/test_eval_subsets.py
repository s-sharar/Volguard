"""Tests for liquid-core subset metrics on a synthetic atomic-error frame."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from volguard.evaluation.dm import DMResult
from volguard.evaluation.subsets import (
    SUBSETS,
    _dm_rows,
    compute_subset_metrics,
    headline_markdown,
)

_DAYS = [date(2025, 1, 1) + timedelta(days=i) for i in range(4)]


def _frame() -> pl.DataFrame:
    """b0 and m on 2 cells (one core, one wing) x 4 days, single fold, w domain."""
    rows = []
    for model, se_core, se_wing in (("b0", 4.0, 100.0), ("m", 1.0, 400.0)):
        for i, d in enumerate(_DAYS):
            for (t, mo), se, w in (((3, 4), se_core, 2.0), ((0, 0), se_wing, 1.0)):
                # model m is missing the core cell on the last day (unmatched)
                if model == "m" and i == 3 and (t, mo) == (3, 4):
                    continue
                rows.append(
                    {
                        "model_id": model, "fold_id": 0, "split": "test", "variant": "raw",
                        "target_date": d, "tenor_index": t, "moneyness_index": mo,
                        "domain": "w", "weight_scheme": "vega", "sample": "full",
                        "squared_error": se, "absolute_error": se**0.5, "weight": w,
                    }
                )  # fmt: skip
    return pl.DataFrame(rows)


def _row(df: pl.DataFrame, subset: str, model: str, fold: str = "pooled") -> dict:
    out = df.filter(
        (pl.col("subset") == subset) & (pl.col("model_id") == model) & (pl.col("fold") == fold)
    )
    assert out.height == 1
    return out.row(0, named=True)


def test_core_mask_has_21_cells_and_full_has_54() -> None:
    assert len(SUBSETS["core"]) == 21
    assert len(SUBSETS["full"]) == 54
    assert SUBSETS["core"] <= SUBSETS["full"]


def test_skill_matches_hand_computation_and_excludes_unmatched() -> None:
    res = compute_subset_metrics(_frame(), dm_lag=1)
    # core: only cell (3,4); matched days = first 3 (day 4 missing for m).
    core_m = _row(res, "core", "m")
    assert core_m["mse_matched"] == pytest.approx(1.0)
    assert core_m["mse_b0_matched"] == pytest.approx(4.0)
    assert core_m["skill_vs_b0"] == pytest.approx(1 - 1.0 / 4.0)
    assert core_m["n_days_matched"] == 3
    assert core_m["n_days"] == 3
    # unmatched b0 day still counts in b0's own MSE (4 days) but not in skill.
    assert _row(res, "core", "b0")["n_days"] == 4
    # full: days 0..2 have both cells, day 3 only the wing cell (core cell unmatched).
    # m = (3*(2*1+400) + 400)/(3*3+1), b0 = (3*(2*4+100) + 100)/(3*3+1).
    full_m = _row(res, "full", "m")
    assert full_m["mse_matched"] == pytest.approx((3 * 402.0 + 400.0) / 10.0)
    assert full_m["mse_b0_matched"] == pytest.approx((3 * 108.0 + 100.0) / 10.0)
    assert full_m["n_matched"] == 7
    assert _row(res, "core", "b0")["skill_vs_b0"] is None


def test_dm_receives_aligned_daily_series() -> None:
    calls: list[tuple[np.ndarray, np.ndarray, int]] = []

    def fake_dm(a: np.ndarray, b: np.ndarray, *, lag: int) -> DMResult:
        calls.append((a, b, lag))
        return DMResult(1.5, 0.2, 0.1, int(a.size), lag, True)

    res = compute_subset_metrics(_frame(), dm_lag=7, dm_fn=fake_dm)
    assert len(calls) == 2  # core + full for model m
    assert sorted(a.size for a, _, _ in calls) == [3, 4]  # core 3 days, full 4 days
    for a, b, lag in calls:
        assert a.shape == b.shape
        assert lag == 7
    core_calls = [c for c in calls if np.allclose(c[0], 1.0)]
    assert len(core_calls) == 1
    assert np.allclose(core_calls[0][1], 4.0)
    assert _row(res, "core", "m")["dm_p"] == pytest.approx(0.2)


def test_headline_markdown_lists_models() -> None:
    res = compute_subset_metrics(_frame(), dm_lag=1)
    md = headline_markdown(res)
    assert "| w | raw | core | m |" in md
    assert "skill vs b0" in md


def test_dm_daily_losses_pair_numerator_and_weight_by_date() -> None:
    days = [date(2024, 1, 1) + timedelta(days=i) for i in range(4)]
    weights = [1.0, 2.0, 4.0, 8.0]
    rows = [
        {"subset": "core", "domain": "w", "weight_scheme": "vega", "variant": "raw",
         "split": "test", "model_id": "m", "target_date": d,
         "swse_m": 0.5 * w * (i + 1), "sw_m": w, "swse_b": w * (i + 1), "sw_b": w}
        for i, (d, w) in enumerate(zip(days, weights, strict=True))
    ][::-1]  # fmt: skip  # reverse date order: group-by output order is not guaranteed
    seen: dict[str, np.ndarray] = {}

    def capture(loss_m: np.ndarray, loss_b: np.ndarray, *, lag: int) -> DMResult:
        seen["m"], seen["b"] = loss_m, loss_b
        return DMResult(
            statistic=0.0,
            p_value=1.0,
            mean_loss_diff=0.0,
            n=len(loss_m),
            lag=lag,
            hln_correction=True,
        )

    _dm_rows(pl.DataFrame(rows), lag=0, dm_fn=capture)
    np.testing.assert_allclose(seen["m"], [0.5, 1.0, 1.5, 2.0])
    np.testing.assert_allclose(seen["b"], [1.0, 2.0, 3.0, 4.0])
