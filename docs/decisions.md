# Decisions (ADRs)

Short architecture/methodology decision records. Each states the decision, why, and
what it costs. Numbers quoted here come from the run artifacts named in
`docs/experiment-log.md`.

## ADR-001 — Free data path: trade-based daily surfaces, Tardis free days for validation
- **Decision.** Daily surfaces are fitted at a fixed 08:05 UTC snap from Deribit option
  *trades* (public history API). Tardis free first-of-month chain snapshots (82 days,
  2019-04 → 2026-01) are used only for validation and for the quoted-spread cost model.
- **Why.** Full quote history is paid data; the plan's free path (plan §5).
- **Cost.** Trade-based fits are noisy (ADR-008). The live collector that would give a
  quote archive going forward was not deployed (ADR-016).

## ADR-002 — Forecast target and coordinates
- **Decision.** Target = the raw fitted 6×9 grid of total variance `w` at tenors
  7/14/30/60/90/180d × standardized moneyness `d ∈ {−2,…,2}`, native `k = d·√w_ATM`.
  The M5 target is the M4 raw grid unchanged (verified: max diff 0).
- **Why.** Standardized moneyness keeps cells comparable across vol regimes;
  forecasting `w` keeps calendar arbitrage a monotonicity condition.

## ADR-003 — One arbitrage checker everywhere
- **Decision.** Butterfly = call-price convexity in strike (divided differences on native
  `k` rows); vertical slope in [−1, 0]; calendar = pairwise shared-`k` overlap (9 linspace
  points, linear interpolation, never extrapolating); eps 1e-10. The same checker is used
  for data QC, training penalties (torch mirror), evaluation and repair certification.
- **Why.** "Arbitrage-free" must mean one thing across the pipeline.

## ADR-004 — Certified repair, raw and repaired both reported
- **Decision.** Repair is a sequential linearized QP (cvxpy/OSQP). It returns only
  iterates that pass the checker and raises otherwise; failures are counted, never
  hidden. Every model is scored raw (all atoms) and repaired (on the repair-paired
  sample), so the accuracy cost of arbitrage consistency is measured on matched cells.

## ADR-005 — Walk-forward protocol with structural no-peek
- **Decision.** Expanding window from 2021-01-01, 2-month validation tail, 2-month test
  window, 2-month step → 26 folds (tests 2022-07 … 2026-12). Hyperparameters are tuned
  on folds 0–1 only and frozen. Models receive `history_view`/`fit_view` contexts that are
  physically truncated before the target row; an oracle model that reads the target
  row raises `IndexError` in tests.
- **Why.** Leakage bugs are the most common way forecasting results are wrong.

## ADR-006 — Diebold–Mariano with HAC variance
- **Decision.** DM with the HLN small-sample correction and a Newey–West (Bartlett)
  long-run variance, lag 5 (clamped to n−1 for short slices); Benjamini–Hochberg across
  cells.
- **Why.** Daily loss differentials of persistent surfaces are autocorrelated; the iid
  variance overstated significance.

## ADR-007 — Liquid-core headline subset (plan §24 fallback)
- **Decision.** Report the full grid and a liquid core (30/60/90d × |d| ≤ 1.5, 21 cells).
- **Why.** 7d, 180d and the |d| ≥ 1.5 wings are dominated by fit noise and extrapolation
  (7d cells extrapolated on 20% of days, 180d on 9%); vega-weighted MSE on the full grid
  is driven by them.

## ADR-008 — Fit noise is first-order; results are framed around it
- **Finding.** Lag-1 autocorrelation of daily IV changes is −0.20 … −0.49 in every cell.
  Under "true surface + iid fit noise", noise is 40–98% of daily-change variance (≈58% at
  30–60d ATM, >85% at 180d); implied noise ≈ 2–2.5 vol pts/day at 30–90d ATM and
  4–11 vol pts in the wings/180d. The quote-vs-fit study (`docs/fit-noise.md`) shows
  the noise is heavy-tailed: on a typical day the trade fit is within 0.7 vp (median)
  of real quote mids in the liquid core, but rare, very large fit misses dominate every
  variance-based statistic.
- **Consequences.** (1) Persistence (B0) carries today's noise forward, so any smoother
  beats it; the ceiling for skill from denoising alone is ≈ |ρ₁| ≈ 0.3–0.45.
  (2) Skill vs the strongest baseline (B4), not only vs B0, is reported. (3) T2 trades
  entered at the same fitted surface the signal is measured against harvest noise
  reversal, so T2 is reported with a one-day execution lag as the conservative case
  (`t2.execution_lags: [0, 1]`). (4) Results are read with medians as well as MSE.

## ADR-009 — Model B: eSSVI decoder with calendar-free parameterization
- **Decision.** θ increasing via cumulative softplus; ψ increasing with φ = ψ/θ
  non-increasing (ψ_{i+1} ∈ [ψ_i, min(ψ_i θ_{i+1}/θ_i, 0.999·2, 0.999·√(2θ_{i+1}))]);
  p = ρψ with |Δp| ≤ Δψ and |p| < 0.999ψ; Gatheral–Jacquier butterfly caps.
- **Why.** Verified numerically: 0 of 200k random parameter pairs cross in calendar;
  the naive condition without φ decreasing fails 33–46% of pairs.
- **Anchors.** Per-date eSSVI calibration keyed by issue date (persistence in
  parameter space); calibration RMSE (w, vega-weighted) median 0.0025, p95 0.023.

## ADR-010 — Model A: residual target, zero-init, soft penalties
- **Decision.** MLP encoder → GRU → MLP decoder predicting Δw (scaled per cell) with a
  zero-initialised output layer, so an untrained model is persistence. Loss =
  vega×reliability-weighted Huber + λ·(butterfly + calendar) penalties on detached
  fixed-k geometry. λ_bfly is tied to λ_cal in the search.

## ADR-011 — Seeds and ensembles
- **Decision.** Every (variant, fold) is trained with seeds 0, 1, 2; the seed ensemble
  (mean of the seed forecasts in `w`) is reported as `*_ens` next to each seed.

## ADR-012 — CPU training
- **Decision.** Train on CPU (torch CPU build, 4 threads per process; independent variants
  run as parallel processes). The machine's RTX 4070 is not used.
- **Why.** Models are < 1M parameters with small batches; units take 5–100 s on CPU, and
  swapping to a CUDA build mid-run would have interrupted training.

## ADR-013 — Registry concurrency
- **Decision.** DuckDB is single-writer: every registry call opens a short-lived
  connection and retries lock conflicts with backoff (timeout 600 s). Evaluation
  payloads are inserted through Arrow in one statement.
- **Why.** Row-by-row `executemany` held the write lock ~24 min for one evaluation and
  made a concurrent evaluation and backtest time out.

## ADR-014 — B2 slice-fit memoization
- **Decision.** Cache per-(k, w, τ) SVI slice fits across folds (exact-bytes key).
  Verified bit-identical by test; cut B2 from > 7 min/fold to ~3–5 min/fold.

## ADR-015 — Cost model and scenarios
- **Decision.** Quoted spreads (IV points) by tenor × |d| bucket from the most recent ≤ 6
  Tardis free days on or before the trade date. Execution cost per leg =
  multiplier × half-spread × vega; multipliers optimistic 0.5, base 1.0, stressed 2.0
  (stressed applies 2× only on days with DVOL > the fold's train-only p80, base
  otherwise). Option fee 0.0003 BTC/contract capped at 12.5% of premium; hedge fee
  0.05% of perpetual notional.

## ADR-016 — Live collector not deployed
- **Decision.** The collector code exists (`volguard collect`), but no VPS was provisioned:
  that is paid infrastructure and needs the owner's approval. The study uses historical
  data only; the collector deployment remains a documented follow-up.

## ADR-017 — CI installs CPU torch
- **Decision.** On Linux, uv resolves torch from the PyTorch CPU index (pinned to the
  local version, 2.12.1); CI runs `uv sync --extra ml --extra viz`.
- **Why.** M7 imports torch at module level; the default PyPI Linux wheel pulls
  multi-GB CUDA libraries the tests do not need.
