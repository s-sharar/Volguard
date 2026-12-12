# VolGuard — forecasting arbitrage-free BTC implied-volatility surfaces

Research memo. All numbers come from run artifacts listed in the reproducibility
appendix (§13); `docs/experiment-log.md` and `experiments/registry.duckdb` hold the
full record.

## 1. Abstract

We forecast tomorrow's Deribit BTC implied-volatility surface (6 tenors × 9 standardized
moneyness points, total variance w) from 2,171 daily trade-fitted surfaces (2021-01 → 2026-12),
on 26 expanding walk-forward folds (1,584 test days, 2022-07 → 2026-12). Against persistence (B0),
a per-cell HAR ridge (B4) has skill +0.32 on the full grid and +0.30 on the liquid core
(30/60/90d, |d| ≤ 1.5); a per-cell EWMA (B1) +0.30 / +0.24. Neither neural model beats them:
the residual GRU forecaster (Model A, 3-seed ensemble) reaches +0.14 / +0.02 and the arbitrage-free
eSSVI decoder (Model B) +0.17 / +0.20 (core not significant). The best Model A ablation (level
target instead of a residual) reaches +0.21 / +0.13. Model B and the level-target Model A are
arbitrage-free on every test day; certified repair of other forecasts never costs accuracy
(it lowers core MSE by 0.5–11%). Most of the forecastable signal is fit noise in trade-based
surfaces: rare, large fit misses that revert. That noise also produces apparent relative-value
profits (Sharpe 2.4–3.7 for B1/B4) that vanish with a one-day execution lag (gross ≈ 0,
net Sharpe −2 to −3 after costs). Only B1 improves the hedging P&L explain of a 30d ATM
straddle (+4.7%, p = 0.03). Economic value is therefore not established; the accuracy gains
are real but come from denoising, which simple per-cell baselines already capture.

## 2. Data

- **Source.** Deribit BTC option trades from the public history API: 23.4M trades,
  2021-01-01 → 2026-12-11, plus BTC index, DVOL, perpetual funding and futures. Tardis
  free first-of-month chain snapshots (82 days, 2019-04 → 2026-01) provide real
  bid/ask quotes for validation and for the spread cost model. All sources are free.
- **Snap.** One surface per day at 08:05 UTC: 2,171 consecutive days, no gaps. Every
  feature row carries its maximum source timestamp; none exceeds the snap
  (lineage check: 0 violations).
- **Sparsity.** The median number of trades supporting the thinnest fitted expiry is 5.
  This is the root cause of the fit noise in §3.
- **Trade-based vs quote-based surfaces.** On the 61 Tardis free days inside the sample, a
  quote-mid surface was fitted with the same code. On a typical day the trade fit agrees with
  real quotes to 0.68 vol pts (median, liquid core), closer than any forecast made the day
  before (1.4–2.0 vol pts). But the errors are heavy-tailed: RMSE(quote − fit) is 7.7 vol pts in
  the core, driven by rare, very large fit misses (up to ~17 vol pts in 60–90d wing cells), on
  which yesterday's surface is far closer to the quotes (details:
  `docs/fit-noise.md`).

## 3. Surface construction and QC

- Per-expiry SVI fits on curated trades (forwards from futures/put-call parity, IV
  cross-checked, filtered), interpolated in total variance to a fixed grid: tenors
  7/14/30/60/90/180d × standardized moneyness d ∈ {−2, −1.5, …, 2} with native
  k = d·√w_ATM. The forecasting target is this raw grid, before any repair.
- QC is soft: structural failures would drop a date (none did); quality issues are
  recorded as warnings. Fit RMSE (median) falls from 0.011 (2021) to 0.005–0.007
  (2024–2026). 7d cells are extrapolated on 20% of days and 180d cells on 9%. The
  market surface itself is arbitrage-free in the model domain on 80–89% of days.
- **Fit noise.** Lag-1 autocorrelation of daily IV changes is −0.20 … −0.49 in every
  cell. If the fitted surface is the true surface plus iid noise, 40–98% of the variance
  of daily changes is noise: about 58% at 30–60d ATM (≈ 2–2.5 vol pts per day) and
  more than 85% at 180d and in the wings (4–11 vol pts). Two consequences frame every
  result below: persistence is a weak benchmark (it carries today's noise into
  tomorrow), and the skill any forecaster can earn from denoising alone is bounded by
  roughly |ρ₁| ≈ 0.3–0.45.

## 4. Forecasting problem and protocol

- **Task.** Forecast tomorrow's 6×9 grid of total variance w from information
  available at today's snap (1-day horizon).
- **Walk-forward.** Expanding window from 2021-01-01; each fold has a 2-month
  validation tail (early stopping) and a 2-month test window; step 2 months; 26 folds
  with test windows from 2022-07-01 to 2026-11-01 (1,584 test days).
- **No look-ahead.** Hyperparameters are tuned on folds 0–1 and frozen. Scalers and
  PCA are fit on training rows only. Models receive context views physically truncated
  before the target row (an oracle that reads the target raises an error in tests).
- **Metrics.** Vega-weighted MSE/RMSE/MAE in w and in IV; skill = 1 − MSE/MSE_ref on
  matched atoms (same fold, date and cell, identical weights); Diebold–Mariano tests
  (HLN correction, Newey–West variance, lag 5) on daily pooled loss differentials;
  regimes = calm vs stress (DVOL above the fold's training 80th percentile).
- **Subsets.** Full grid (54 cells) and liquid core (30/60/90d × |d| ≤ 1.5, 21 cells),
  because the short tenor, long tenor and deep wings are dominated by noise and
  extrapolation (plan §24 fallback).

## 5. Models

| Id | Model | Notes |
|---|---|---|
| B0 | Persistence ŵ(t+1) = w(t) | the benchmark |
| B1 | Per-cell recursive EWMA | λ tuned on train |
| B2 | Per-tenor AR(1) on SVI parameters | clipped to valid region, B0 fallback |
| B3 | PCA (train-only) + VAR(1) on scores | |
| B4 | Per-cell HAR-style ridge with RV/DVOL features | |
| Model A | MLP encoder → GRU → MLP decoder of Δw (residual over persistence) | zero-init output; vega×reliability-weighted Huber + λ·(butterfly + calendar) penalties |
| Model B | Same encoder/GRU, eSSVI decoder constrained to be arbitrage-free by construction | anchored on the issue date's eSSVI calibration |

- **Training.** Lookback 20 days; batch 64; AdamW with gradient clipping 1.0; up to 200
  epochs with early stopping (patience 20) on validation vega-MSE. 3 seeds per fold;
  the seed ensemble (`*_ens`) averages the seed forecasts.
- **Hyperparameters.** Model A: 16-config half-fraction over learning rate, latent dim,
  GRU size, weight decay and tied λ; frozen at lr 1e-3, latent 16, GRU 32, weight
  decay 1e-4, λ = 0.1. Model B: full 16-config factorial; frozen at lr 3e-3, latent 16,
  GRU 32, weight decay 0. Search scores spread only ~6% across configurations.
- **Model B parameterization.** θ increasing via cumulative softplus; ψ increasing with
  ψ/θ non-increasing; p = ρψ with |Δp| ≤ Δψ and |p| < ψ; Gatheral–Jacquier butterfly
  caps. Verified numerically: 0 of 200k random parameter pairs cross in calendar, while
  the naive constraint without ψ/θ decreasing fails 33–46% of pairs.

## 6. No-arbitrage enforcement

- One checker everywhere: butterfly = call-price convexity in strike, vertical slope in
  [−1, 0], calendar on the shared-k overlap of adjacent tenors (never extrapolating).
- Three tiers, compared head-to-head: (1) unconstrained (Model A with λ = 0),
  (2) soft training penalties (Model A, λ ∈ {0.1, 1, 10}), (3) hard-constrained decoder
  (Model B). Each is scored raw and after the certified repair QP (sequential
  linearized QP via cvxpy/OSQP that returns only checker-passing surfaces; failures
  are counted).

## 7. Results I — accuracy

Test split, vega-weighted MSE in w, skill vs B0 on matched atoms, DM p-value (HAC, lag 5).
Full tables: `reports/tables/skill_summary.md`, `skill_vs_strong_reference.md`.

| model | full raw | core raw | full repaired | core repaired |
|---|---|---|---|---|
| B1 EWMA | +0.297 (p<0.001) | +0.242 (p=0.020) | +0.288 | +0.177 (p=0.001) |
| B2 SVI-AR(1) | +0.119 | +0.112 (p=0.45) | +0.109 | +0.014 |
| B3 PCA-VAR | +0.166 | +0.037 (p=0.74) | +0.153 | −0.076 |
| **B4 HAR ridge** | **+0.324** (p<0.001) | **+0.297** (p=0.028) | **+0.314** | **+0.217** (p=0.003) |
| Model A ens | +0.139 (p<0.001) | +0.022 (p=0.17) | +0.137 | +0.004 |
| Model B ens | +0.168 (p<0.001) | +0.196 (p=0.11) | +0.156 | +0.102 (p=0.08) |
| Model A, level target (ablation) | +0.206 | +0.129 | +0.195 | +0.027 |

- **Where the skill is.** Per-cell skill (`figures/skill_heatmaps.png`) is largest at 90–180d and
  in the wings, the noisiest cells. Model A is near zero across the 14–60d core; Model B is
  negative at 30–60d near the money (−0.14 to −0.27), where its parametric eSSVI shape cannot
  match the market level (calibration error ≈ 1 vol pt at 30d).
- **Over time.** The ranking is stable across years and folds (`figures/skill_by_fold.png`):
  B4/B1 beat both neural models in nearly every 2-month test window. Model B improves over time
  (core +0.17 in 2022 → +0.30 in 2025, matching B4 that year).
- **Regimes.** The plan's stress definition (DVOL above the fold's training p80) labels only
  6 of 1,584 test days, because the 2021–22 high-vol era sets the threshold; the split is
  degenerate. On an ex-post split (top 20% of test days by DVOL, DVOL > 0.60, 317 days) B4
  remains best (core +0.36 high-vol vs +0.27 otherwise); the level-target Model A gains most in
  high vol (+0.24 vs +0.09).
- **IV domain and the 30d ATM point.** In IV terms at 30d ATM, B4 beats persistence only in
  2022 (+0.19) and is worse in 2023–2026 (−0.06 to −0.45); B1 is better in every year. Gains
  over persistence shrink as markets thicken (B0 RMSE at 30d ATM: 5.4 vol pts in 2022 →
  1.8 in 2025).
- **Seeds.** Seed-to-seed spread of Model A skill is ±0.01–0.02; the 3-seed ensemble adds
  +0.02–0.04 over the seed mean (`reports/tables/seed_analysis.md`).

## 8. Results II — arbitrage

Share of test-day forecast surfaces with at least one violation (checker of §6), raw forecasts:

| model | butterfly | calendar | vertical |
|---|---|---|---|
| B0 persistence | 1.9% | 11.5% | 5.6% |
| B1 | 8.9% | 5.4% | 3.0% |
| B4 | 1.3% | 2.7% | 0.5% |
| Model A ens (λ=0.1) | 1.8% | 10.9% | 6.3% |
| Model A, λ=0 | 1.6% | 11.0% | 6.7% |
| Model A, λ=10 | 2.4% | 9.2% | 4.5% |
| Model A, level target | 0 | 0 | 0 |
| Model B ens | 0 | 0 | 0 |

- B1 creates butterfly violations (8.9%): averaging past grids cell by cell mixes smiles
  defined on different native-k geometries.
- Persistence inherits the market's own violations: the fitted market surface is arbitrage-free
  in the model domain on only 80–89% of days. A residual model (Model A) inherits them too; a
  level model and the constrained decoder do not.
- Soft penalties barely help: λ from 0 to 10 lowers per-point calendar/vertical violation rates
  by 25–45% while costing most of the accuracy (full skill +0.135 → +0.028). λ=0.1 (chosen on
  folds 0–1) is indistinguishable from λ=0.
- Every repaired forecast passes the checker. Repair failed on 0.1–0.3% of surfaces
  (failures are excluded pairwise and counted). Repair never costs accuracy: core MSE falls
  10.6% for B0, 8.8% for Model A, 3.1% for B1, 0.5% for B4 (0 for Model B, already
  arbitrage-free). The "accuracy paid for arbitrage consistency" is negative here because the
  violations are mostly fit noise.
- Three tiers head-to-head (`reports/tables/enforcement_tiers.md`): unconstrained (λ=0) core
  skill +0.02, soft penalty +0.02, hard-constrained (Model B) +0.20 with zero violations; the
  hard tier is the most accurate on the core but still below B4.

## 9. Results III — economic value

Costs from quoted spreads on Tardis free days; scenarios optimistic/base/stressed (0.5×/1×/2×
half-spread). Test split, raw forecasts. Tables: `reports/tables/t1_hedging.md`,
`t2_relative_value.md`; figures `t1_hedging.png`, `pnl_t2.png`.

**T1 hedging** (next-day P&L explain of a delta-hedged short 30d ATM straddle; skill = reduction
in unexplained-P&L MSE vs persistence): B1 +0.047 (p=0.03); B4 −0.129; Model A ens −0.116;
Model B ens −0.398 (all p<0.01). Only the EWMA helps; the result tracks each model's IV
accuracy at 30d ATM, not its grid-wide skill.

**T2 relative value** (vega-neutral calendars and risk reversals, top-3 signals per day above
1.5× round-trip cost, risk gates on). Base-cost net P&L, USD, 1,584 test days:

| model | lag 0 net (Sharpe) | lag 0 gross | lag 1 net (Sharpe) | lag 1 gross |
|---|---|---|---|---|
| B1 | +745k (2.44) | +1.09M | −360k (−2.02) | −11k |
| B4 | +1.30M (3.00) | +2.06M | −608k (−3.01) | +85k |
| Model A ens | +580k (2.65) | +838k | −207k (−1.42) | +48k |
| Model B ens | +230k (0.59) | +1.04M | −791k (−4.49) | −15k |

Lag 0 trades at the same fitted surface the signal is measured against, so it books the
reversal of fit noise as profit. With a one-day implementation lag the gross P&L of every model
is ≈ 0 and costs make it clearly negative. The engine was verified on a synthetic oracle: a
perfect denoiser "earns" at lag 0 and earns nothing at lag 1. **Conclusion: no relative-value
edge survives realistic execution; the lag-0 numbers are an artifact and are not a result.**

## 10. Ablations and robustness

Model A variants (3-seed ensembles, all folds), skill vs B0, raw, w, vega
(`reports/tables/ablation.md`, `lambda_sweep.md`):

| variant | full | core |
|---|---|---|
| Model A (residual, λ=0.1, L=20, latent 16) | +0.139 | +0.022 |
| level target | **+0.206** | **+0.129** |
| no features (grids only) | +0.163 | +0.056 |
| latent 64 | +0.148 | +0.042 |
| latent 4 | +0.125 | +0.024 |
| lookback 5 | +0.136 | +0.031 |
| lookback 40 | +0.128 | +0.036 |
| λ = 0 (no penalties) | +0.135 | +0.024 |
| λ = 1 | +0.113 | +0.041 |
| λ = 10 | +0.028 | −0.003 |

- The residual-over-persistence design, chosen to "compete where persistence is weak", is the
  main handicap: it starts from today's noisy surface and learns only small corrections. A level
  target, which is free to output a smooth surface, gains +0.07 (full) / +0.11 (core).
- Features (RV, DVOL, funding, calendar) do not help: removing them improves skill slightly.
- Capacity and lookback barely matter; strong penalties hurt.
- **Weight-scheme sensitivity (filter sensitivity).** Rankings are unchanged under uniform,
  vega and vega×reliability weights (`reports/tables/weight_sensitivity.md`,
  `weight_rank_agreement.md`).

## 11. Failures and limitations

- **Trade-sparsity noise floor.** Surfaces come from trades (median 5 trades on the thinnest
  expiry). Rare large fit misses dominate MSE statistics; a quote-based history would change the
  problem. Only 61 quote days were available to measure this.
- **One-day horizon only.** At one day, fit noise rivals true surface moves; longer horizons
  were out of scope.
- **Regime split.** The pre-registered stress definition is degenerate in this sample (6 days);
  an ex-post DVOL split is reported instead.
- **Wing and short-tenor extrapolation.** 7d cells are extrapolated on 20% of days and 180d on
  9%; their errors are partly extrapolation artifacts.
- **Single venue, BTC only, ~6 years.**
- **Execution realism.** T2 uses quoted-spread costs from monthly free days and mid-to-touch
  execution; even so, nothing survives a one-day lag.
- **Hyperparameters were tuned on folds 0–1 (2022)**, the noisiest period; the frozen choices
  may be suboptimal later.
- **Compute.** CPU-only training; no GPU was used.
- **Collector not deployed** (no VPS), so there is no forward quote archive.

## 12. Future work

- Quote-based daily surfaces (paid Tardis history or the live collector) to remove
  the trade-sparsity noise floor, then re-run the same harness.
- Multi-day horizons, where true surface dynamics dominate the day-to-day fit noise.
- ETH and cross-venue transfer; intraday forecasting from collector data; deep
  hedging with forecast surfaces as state.

## 13. Reproducibility appendix

Code: branch `ssharar/m8-stacked` → M6 (`fix(m6)`), M7, M8 and M9/M10 commits. Environment:
`uv sync --extra ml --extra viz` (Python 3.12, torch 2.12.1 CPU). Data window 2021-01-01 →
2026-12-11 (2,171 snaps); 26 folds, test 2022-07-01 → 2026-11-01 (1,584 test days); seeds 0, 1, 2.

| step | command | output / run id | wall time (this machine) |
|---|---|---|---|
| data, surfaces, features | `volguard ingest` → `curate` → `build-surfaces` → `features` | `data/` (see `docs/data-coverage.md`) | hours (API-bound) |
| baselines B0–B4 | `volguard train baselines` | `20261212T170716Z-b2574f33` | ~2 h (B2 dominates) |
| Model A | `volguard train model-a --run-id mlA_v1` | ML dir `experiments/ml/mlA_v1`, harness run `mlA_v1` | 18 min training (78 units) + HP search + ~15 min evaluation |
| Model B | `volguard train model-b --run-id mlB_v1` | `mlB_v1` | 20 min training (78 units) + HP search + ~10 min evaluation |
| ablations (9 variants × 26 folds × 3 seeds) | `volguard train ml-ablations --run-id mlA_v1 --seeds 0,1,2 --ensemble-only` | harness run `mlA_v1-p2` | 3.7 h summed training (702 units, run 2–3 in parallel) + ~20 min evaluation |
| core vs full metrics | `volguard core-metrics --run-id <run>` | `experiments/runs/<run>/core_metrics/` | ~1 min |
| spread costs | `volguard build-costs` | `data/curated/spreads/` | seconds |
| backtests | `volguard backtest --run-id <run>` | `experiments/backtests/<run>/` | ~5 min per run |
| quote-vs-fit study | `python scripts/fit_noise_study.py` | `docs/fit-noise.md`, `experiments/studies/fit_noise/` | ~9 min |
| report | `volguard report --runs 20261212T170716Z-b2574f33,mlA_v1,mlB_v1,mlA_v1-p2` | `reports/` (18 tables, 11 figures) | ~1 min |

Every run is registered in `experiments/registry.duckdb` (config hash, data fingerprint, git
commit, lockfile hash, seed, platform, dependency versions). The baseline run records git
commit `d9c16d5`, an earlier revision of the M7 commit; the code paths that produce its
forecasts and metrics are unchanged in the final branch (the diff touches only the CLI,
`evaluation/subsets.py` and the registry connection handling).
