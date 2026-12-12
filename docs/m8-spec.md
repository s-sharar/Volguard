# M8 implementation spec — costs, T1 hedging, T2 relative value, risk gates

Status: design frozen by the lead. Plan refs: sections 13, 14, 20 (backtest sanity).
Package: `src/volguard/backtest/` (`costs.py`, `pricing.py`, `hedging.py`, `relative_value.py`,
`risk.py`, `runner.py`). CLI: `volguard build-costs`, `volguard backtest --run-id ID [--models ...]`.

## 1. Inputs

- Forecasts: the M6/M7 run artifacts (`experiments/runs/<run_id>/forecasts/<model_id>/...`, read
  via `volguard.experiments.store.RunStore` loaders) — raw and, where available, repaired
  forecasts per (model, fold, target_date). Use **test-split targets only** for headline results
  (validation reported separately).
- Market state: `data/features/daily` (grid_w, grid_k per date; `dvol`; underlying price). The
  realised surface on day t+1 is the M5 grid (= raw M4 fit). Underlying forward proxy F_t: the
  BTC index/perp close at the snap (find the column used by features; if absent, read
  `data/raw/index_ohlc` as-of the snap, last bar with `bar_ts + resolution <= snap_ts`).

## 2. Pricing (pricing.py)

- Normalised-forward Black-76 in USD: price = F·c(k, w), k = ln(K/F), using the repo's
  `curate/blackiv.py` functions; delta/vega/gamma from the same module.
- Surface lookup `w(k, τ)` from a 6×9 native grid: per tenor row, linear interpolation of w in k
  (flat extrapolation of **implied vol** beyond the row's k range); across tenors, linear
  interpolation of total variance in τ at fixed k (flat-vol beyond 7d/180d). One function, unit
  tested (reproduces grid nodes exactly; monotone in τ when the grid is calendar-clean).
- Instruments are synthetic European options defined at entry by (K, expiry date); they are
  re-priced on later surfaces with k = ln(K/F_{t+1}) and τ − Δt.

## 3. Cost model (costs.py)

- `build-costs`: for each Tardis free day in `data/raw/tardis_chain`, take each symbol's last
  quote with timestamp in [snap−15min, snap] (snap 08:05 UTC; use `scan_parquet` with
  projection + timestamp filter, never load a whole day), require bid_iv>0, ask_iv>0,
  ask≥bid. Compute spread in IV points (ask_iv − bid_iv, as fraction) and in BTC price.
  Map to buckets: tenor = nearest grid tenor {7,14,30,60,90,180}d (drop τ<2d or >270d),
  |d| buckets {[0,0.5),[0.5,1),[1,1.5),[1.5,∞)} with d = ln(K/F)/(σ_ATM √τ) using that
  expiry's mark_iv ATM. Write `data/curated/spreads/part.parquet` (date, tenor, d_bucket,
  median/p75 spread IV, n). Log per-day counts.
- As-of usage: cost for trade date t uses the per-bucket median over the most recent ≤6 free
  days **on or before t** (no look-ahead); buckets with n<5 fall back to the nearest tenor.
- Execution cost per leg (IV points × vega, converted to USD) = `mult × spread_iv / 2`:
  optimistic mult 0.5, base 1.0, stressed 2.0 (stressed applied on days with DVOL above the
  fold's train-only p80; base otherwise, for the "stressed" scenario).
- Fees: Deribit options taker fee 0.0003 BTC per contract (1 BTC notional), capped at 12.5% of
  the option premium, per leg; hedge in the perpetual with taker 0.05% of notional. Put these
  in `configs/costs.yaml` with a comment that they must be checked against Deribit's fee page.

## 4. T1 — hedging / P&L-explain study (hedging.py) — must-have

Book: short 1 synthetic 30d ATM straddle (K = F_t, expiry t+30d), opened each day t and
delta-hedged in the forward at t. Realised next-day P&L
`R_t = −[V(S_{t+1}) − V(S_t)] + Δ_t (F_{t+1} − F_t)` with V priced on the realised surfaces.
Predicted P&L for surface source X ∈ {model forecast ŵ_{t+1}, B0 = w_t}: same formula with
V(S_{t+1}) priced on X at the realised F_{t+1}. Attribution error `e_t^X = R_t − P_t^X`.
Metric: `1 − Var(e^model)/Var(e^B0)` (and MSE version) per fold, pooled, by regime; with a
paired DM test on `e²`. Also report hedge P&L with model-forecast delta vs market delta.

## 5. T2 — relative value (relative_value.py) — should-have

Candidate structures each day (all synthetic, vega-neutral, delta-hedged in the forward):
- calendars: long ATM straddle at tenor j+1 vs short at tenor j sized to zero net vega,
  j ∈ {30→60, 60→90, 90→180} (also 7→14, 14→30);
- risk reversals: long put d=−1 / short call d=+1 at 14d, 30d, 60d (delta-hedged).
Signal = forecast change of the structure's IV spread (forecast surface minus today's surface),
in IV points. Trade the top-N=3 structures by |signal| / round-trip cost if |signal| > 1.5×
round-trip cost; target size = vega budget (e.g. $1,000 vega per structure) × sign(signal).
Positions are re-evaluated daily; costs are paid on position **changes** only; P&L is marked on
the next day's realised surface. Hold until the signal flips/drops below threshold or 5 days.

## 6. Risk gates (risk.py) — all logged with counts per gate

Net |vega| cap, per-tenor |vega| cap, |gamma| cap; no-trade if the issue-day surface quality
is poor (surface_mean_fit_rmse above train p95 or surface_min_slice_n_obs below train p5), if
the forecast's repair distance (L2) exceeds its train/validation p95, or if the issue surface
is stale; turnover cap (max structures changed per day); size halved when DVOL > train p90;
kill-switch: cumulative drawdown beyond 20% of the strategy's vega-budget capital halts the
strategy for the rest of the fold. All thresholds fitted on train/validation only.

## 7. Outputs & sanity tests

Per (model, variant raw/repaired, cost scenario): daily P&L, Sharpe (annualised √365), turnover,
max drawdown, P&L by regime and by structure, exposure series, gate counts, stress windows
(2022-11 FTX, 2024-01 ETF launch, and any test-period window with DVOL > p95). Write to
`experiments/backtests/<run_id>/...` (parquet + summary json) and register in the registry.
Tests (synthetic, fast): B0 forecasts + zero costs ⇒ no trades ⇒ 0 P&L; costs strictly reduce
P&L; deterministic toy scenario with known P&L; T1 with a perfect-foresight forecast ⇒ zero
attribution error; pricing interpolation reproduces nodes; as-of cost lookup never uses a
later free day.
