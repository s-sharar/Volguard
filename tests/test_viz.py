"""Each figure function writes a non-empty image from small synthetic frames."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from volguard.viz.arbitrage import plot_arb_violations
from volguard.viz.forecasts import plot_forecast_vs_realized
from volguard.viz.heatmaps import plot_error_heatmap, plot_skill_heatmaps, plot_surface_evolution
from volguard.viz.pnl import plot_pnl_t2, plot_t1_hedging
from volguard.viz.skill import plot_skill_by_fold, plot_skill_by_regime, plot_skill_vs_reference
from volguard.viz.style import model_color

MODELS = ["b1", "b4"]
START = date(2025, 1, 1)
GRP = {"domain": "w", "weight_scheme": "vega", "split": "test"}


def _assert_image(path: Path, magic: bytes) -> None:
    assert path.exists() and path.stat().st_size > 500
    assert path.read_bytes()[: len(magic)] == magic


def _skill_frame(extra: dict[str, object] | None = None) -> pl.DataFrame:
    rows = []
    for subset in ("full", "core"):
        for variant in ("raw", "repaired"):
            for i, m in enumerate(MODELS):
                rows.append(
                    {**GRP, "subset": subset, "variant": variant, "model_id": m,
                     "skill": 0.1 * (i + 1) - 0.05, "dm_p": 0.01 * (i * 10 + 1), **(extra or {})}
                )  # fmt: skip
    return pl.DataFrame(rows)


def test_skill_vs_reference_png(tmp_path: Path) -> None:
    path = plot_skill_vs_reference(
        _skill_frame(), tmp_path / "s.png", reference="b0", models=[*MODELS, "missing"]
    )
    _assert_image(path, b"\x89PNG")


def test_skill_vs_reference_handles_no_data(tmp_path: Path) -> None:
    empty = _skill_frame().clear()
    _assert_image(
        plot_skill_vs_reference(empty, tmp_path / "e.png", reference="b0", models=MODELS),
        b"\x89PNG",
    )


def test_skill_by_regime_png(tmp_path: Path) -> None:
    frames = [_skill_frame({"regime": r}) for r in ("calm", "stress")]
    path = plot_skill_by_regime(
        pl.concat(frames), tmp_path / "r.png", reference="b0", models=MODELS
    )
    _assert_image(path, b"\x89PNG")


def test_skill_by_fold_png(tmp_path: Path) -> None:
    folds = pl.concat([_skill_frame().with_columns(pl.lit(i).alias("fold_id")) for i in range(3)])
    starts = pl.DataFrame(
        {"fold_id": [0, 1, 2], "test_start": [START + timedelta(days=60 * i) for i in range(3)]}
    )
    _assert_image(
        plot_skill_by_fold(folds, starts, tmp_path / "f.png", reference="b0", models=MODELS),
        b"\x89PNG",
    )


def _cells(value: float) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "tenor_index": np.repeat(np.arange(6), 9).tolist(),
            "moneyness_index": np.tile(np.arange(9), 6).tolist(),
            "skill": [value * (i / 53.0 - 0.5) for i in range(54)],
            "rmse": [0.02 + 0.001 * i for i in range(54)],
        }
    )


def test_heatmaps_png(tmp_path: Path) -> None:
    by_cell = pl.concat(
        [
            _cells(1.5).with_columns(
                pl.lit(m).alias("model_id"),
                pl.lit("raw").alias("variant"),
                pl.lit("w").alias("domain"),
                pl.lit("vega").alias("weight_scheme"),
                pl.lit("test").alias("split"),
            )
            for m in MODELS
        ]
    )
    _assert_image(
        plot_skill_heatmaps(by_cell, tmp_path / "h.png", reference="b0", models=MODELS),
        b"\x89PNG",
    )
    _assert_image(plot_error_heatmap(_cells(1.0), tmp_path / "e.png", model_id="b0"), b"\x89PNG")


def test_surface_evolution_gif_is_small(tmp_path: Path) -> None:
    rows = []
    for d in range(30):
        for t in range(6):
            for m in range(9):
                rows.append(
                    {"date": START + timedelta(days=d), "model_id": "realized", "tenor_index": t,
                     "moneyness_index": m, "iv": 0.5 + 0.01 * d + 0.02 * abs(m - 4) + 0.01 * t}
                )  # fmt: skip
    path = plot_surface_evolution(pl.DataFrame(rows), tmp_path / "g.gif", step=5)
    _assert_image(path, b"GIF8")
    assert path.stat().st_size < 5_000_000


def test_arb_violations_png(tmp_path: Path) -> None:
    rows = []
    for m in MODELS:
        for variant in ("raw", "repaired"):
            for kind in ("butterfly", "calendar", "vertical"):
                for scope in ("violation_rate", "surface_incidence"):
                    rows.append(
                        {"model_id": m, "split": "test", "variant": variant, "kind": kind,
                         "scope_key": scope, "value": 0.01 if variant == "raw" else 0.0,
                         "n_folds": 3}
                    )  # fmt: skip
    _assert_image(
        plot_arb_violations(pl.DataFrame(rows), tmp_path / "a.png", models=MODELS), b"\x89PNG"
    )


def test_forecast_vs_realized_png(tmp_path: Path) -> None:
    tenors = (7.0, 14.0, 30.0, 60.0, 90.0, 180.0)
    d = tuple(-2.0 + 0.5 * i for i in range(9))
    days = {"calm": START, "stress": START + timedelta(days=1)}
    rows = []
    for day in days.values():
        for model in ("realized", "b0", "b4"):
            for t in range(6):
                for m in range(9):
                    rows.append(
                        {"date": day, "model_id": model, "tenor_index": t, "moneyness_index": m,
                         "iv": 0.5 + 0.02 * abs(m - 4) + 0.01 * t + (0.02 if model == "b0" else 0)}
                    )  # fmt: skip
    path = plot_forecast_vs_realized(
        pl.DataFrame(rows), tmp_path / "fv.png", days=days, tenors_days=tenors, moneyness=d,
        models=["b0", "b4"],
    )  # fmt: skip
    _assert_image(path, b"\x89PNG")


def test_pnl_and_t1_png(tmp_path: Path) -> None:
    rows = []
    for m in MODELS:
        for scenario in ("optimistic", "base", "stressed"):
            for i in range(20):
                rows.append(
                    {"model_id": m, "variant": "raw", "scenario": scenario, "split": "test",
                     "date": START + timedelta(days=i), "pnl_net": 1.0 + i % 3}
                )  # fmt: skip
    _assert_image(plot_pnl_t2(pl.DataFrame(rows), tmp_path / "p.png", models=MODELS), b"\x89PNG")
    t1 = pl.DataFrame(
        [
            {"scope": "pooled", "split": "test", "variant": v, "model_id": m,
             "skill_var": 0.1, "dm_p_value": 0.01}
            for v in ("raw", "repaired")
            for m in MODELS
        ]
    )  # fmt: skip
    _assert_image(plot_t1_hedging(t1, tmp_path / "t.png", models=MODELS), b"\x89PNG")


def test_model_colors_fixed_and_family_shared() -> None:
    assert model_color("model_a_ens") == model_color("model_a_s1") == model_color("model_a")
    assert len({model_color(m) for m in ("b0", "b1", "b2", "b3", "b4", "model_a", "model_b")}) == 7


def test_pnl_t2_splits_by_lag(tmp_path: Path) -> None:
    rows = [
        {"model_id": m, "variant": "raw", "scenario": sc, "split": "test", "lag": lag,
         "date": START + timedelta(days=i), "pnl_net": 1.0 + lag}
        for m in MODELS
        for sc in ("optimistic", "base", "stressed")
        for lag in (0, 1)
        for i in range(10)
    ]  # fmt: skip
    _assert_image(plot_pnl_t2(pl.DataFrame(rows), tmp_path / "lag.png", models=MODELS), b"\x89PNG")
