# VolGuard — Arbitrage-Aware IV Surface Forecasting on Deribit BTC Options

VolGuard builds daily implied-volatility surfaces for Deribit BTC options from free data,
forecasts the next day's surface with baselines and neural models under no-arbitrage
penalties or constraints, and evaluates the forecasts statistically (walk-forward, matched
skill, Diebold–Mariano) and economically (hedging and relative-value trading with costs).

![Realized surface over time](reports/figures/surface_evolution.gif)

Full write-up: [`docs/memo.md`](docs/memo.md). Decisions: [`docs/decisions.md`](docs/decisions.md).
Plan: [`volguard_iv_surface_forecasting_eca4a5d2.plan.md`](./volguard_iv_surface_forecasting_eca4a5d2.plan.md).

## Headline results (26 walk-forward folds, 1,584 test days, 2022-07 → 2026-12)

Skill = 1 − MSE/MSE(persistence), vega-weighted total variance, matched cells.

| model | full grid | liquid core (30/60/90d, \|d\| ≤ 1.5) | arbitrage-free forecasts |
|---|---|---|---|
| B1 per-cell EWMA | +0.30 | +0.24 | no |
| **B4 per-cell HAR ridge** | **+0.32** | **+0.30** | no |
| Model A — residual GRU forecaster (3-seed ensemble) | +0.14 | +0.02 (n.s.) | no (repair needed) |
| Model A, level-target ablation | +0.21 | +0.13 | yes, on every test day |
| Model B — eSSVI decoder, arbitrage-free by construction | +0.17 | +0.20 (n.s.) | yes, by construction |

Stated plainly:
- **The neural models do not beat simple per-cell baselines.** Most forecastable signal in
  trade-fitted daily surfaces is fit noise (rare, large misfits that revert), which per-cell
  smoothers already remove. See `docs/fit-noise.md`.
- **Arbitrage repair is free.** Certified repair lowers error for every model that needs it
  (core MSE −0.5% to −11%). Soft penalties buy little; a constrained decoder is arbitrage-free
  by construction and the most accurate neural model on the core.
- **No economic edge survives realistic execution.** Relative-value trading looks profitable
  (Sharpe up to 3.7) only when trades are filled at the same noisy fitted surface the signal is
  measured on; with a one-day execution lag gross P&L is ≈ 0 and net P&L is negative for
  every model. Only the EWMA improves straddle hedging P&L explain (+4.7%).

| | |
|---|---|
| ![skill](reports/figures/skill_vs_reference.png) | ![arbitrage](reports/figures/arb_violations.png) |
| ![per-cell skill](reports/figures/skill_heatmaps.png) | ![T2 P&L](reports/figures/pnl_t2.png) |

All tables: [`reports/tables/`](reports/tables). Figures: [`reports/figures/`](reports/figures).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync --extra ml --extra viz   # deps + torch (CPU) + matplotlib
uv run volguard version
uv run pytest -m "not slow"      # ~2 min
```

## Full reproduction

Stages communicate through Parquet under `data/` and `experiments/` (both gitignored).
Every training/evaluation run is registered in `experiments/registry.duckdb`.

```bash
uv run volguard ingest deribit-history      # raw trades, index, DVOL, funding (API-bound: hours)
uv run volguard curate                      # normalize → forwards → IV → filters
uv run volguard build-surfaces              # per-expiry SVI → 6×9 grid + QC
uv run volguard features                    # features, reliability, walk-forward splits
uv run volguard train baselines             # B0–B4 on all folds (~2 h, B2 dominates)
uv run volguard train model-a --run-id mlA_v1
uv run volguard train model-b --run-id mlB_v1
uv run volguard train ml-ablations --run-id mlA_v1 --seeds 0,1,2 --ensemble-only
uv run volguard core-metrics --run-id mlA_v1     # full grid vs liquid core
uv run volguard build-costs                 # quoted spreads from Tardis free days
uv run volguard backtest --run-id mlA_v1    # T1 hedging + T2 relative value (lags 0 and 1)
uv run python scripts/fit_noise_study.py    # quote-vs-fit study on free days
uv run volguard report --runs <baseline-run>,mlA_v1,mlB_v1,mlA_v1-p2 --out reports
```

Run ids, date ranges, fold coverage and runtimes are in the memo's reproducibility appendix
and `docs/experiment-log.md`.

## Repo map

```
configs/            data, surface, eval, costs, backtest, models/*.yaml (frozen stage contracts)
src/volguard/
  ingest/           Deribit history API, Tardis free days, underlying
  collector/        live Deribit poller (not deployed; see below)
  curate/           normalize, forwards, Black-76 IV, filters, Tardis validation
  surface/          SVI/SSVI fits, arbitrage checker, grid, certified repair QP
  features/         realized vol, surface factors, market state, QC
  datasets/         walk-forward windows/splits, leakage checks
  models/           baselines B0–B4, fold runner, ml/ (Model A, Model B, training, packaging)
  evaluation/       metrics, Diebold–Mariano (HAC), regimes, subsets, harness
  experiments/      run store, registry (DuckDB), pipeline
  backtest/         spread cost model, T1 hedging, T2 relative value, risk gates
  reporting/        cross-run matched comparisons, robustness tables
  viz/              figure pack
scripts/            verify_m0_m5.py, fit_noise_study.py
docs/               memo, decisions, experiment log, data coverage, fit-noise study, specs
reports/            generated tables and figures (committed)
tests/              unit / property / integration tests
```

## Data sources

- Deribit public API (trades, index, DVOL, funding, futures): no key required.
- Tardis.dev free first-of-month option-chain snapshots: validation and spread costs only.

Check each provider's terms before redistributing raw data; this repo commits none.

## Limitations

Trade-based surfaces with sparse support; one-day horizon; single venue, BTC only, ~6 years;
the pre-registered stress regime is degenerate in this sample (an ex-post split is reported);
CPU-only training. Details: memo §11.

## Collector

`uv run volguard collect` polls Deribit's public API and appends snapshots under
`data/raw/ticker_snapshots`. It was not deployed for this study (that needs a paid VPS);
running it continuously would build the quote archive that removes the trade-sparsity noise
floor.

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run pyright
uv run pytest --cov
```
