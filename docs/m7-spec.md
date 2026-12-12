# M7 implementation spec — ML forecasters (Model A, Model B), training, ablations

Status: design frozen by the lead before implementation. Plan refs: sections 10, 11, 12.

## 1. Data interface (per fold, leakage-safe)

- Source: `data/features/daily` + split manifest (M5). Build windows with
  `volguard.datasets.windows.make_supervised_windows(daily, fold, pca, lookback_days=L, horizon_days=1)`.
  PCA: `volguard.datasets.pca.fit_surface_pca` on the fold's **train target grids only**
  (`fit_dates` = those train dates), 3 components.
- Windows give `x_grid (N,L,6,9)`, `x_grid_quality (N,L,6,9,5)`, `x_features (N,L,F)` + mask,
  `y_grid`, `y_grid_weight` (M5 reliability), `splits`, `target_dates`, `input_dates`.
- Hard assertions for every sample: `input_dates[-1] == target_date - 1 day`, window rows all
  `< target_date`, `max_source_ts <= snap_ts(issue date)`.
- Scalers fitted on **train samples only**:
  - grid input transform: `z = log(w / tau)` (implied variance, floor 1e-8), standardised per cell.
  - scalar features: per-feature median / IQR (IQR=0 -> 1); NaN -> 0 with the mask as an extra
    input channel. Drop features that are all-NaN in train.
  - residual scale `s_cell` = per-cell std of train `Δw = y - x_grid[:, -1]` (floor 1e-6).
- Rows of val/test are transformed with the frozen train scalers.

## 2. Model A — residual grid forecaster

- Per-day encoder: concat(standardised grid 54, optional quality channels 54x5, optional
  features F + mask F) -> MLP(hidden 64, GELU) -> latent `latent_dim` (default 16).
- Temporal core: 1-layer GRU(hidden `gru_hidden`, default 32) over the L days.
- Decoder: MLP(hidden 64) -> 54 outputs `o`.
- `target=residual`: `ŵ = w_last + s_cell * o`; decoder last layer **zero-initialised** so the
  untrained model is exactly persistence. `target=level`: `ŵ = exp(mean_z + std_z * o) * tau`
  (inverse of the input transform), last layer zero-init (=> train-mean surface).
- Output floor: `ŵ = softplus`-free; apply `max(ŵ, 1e-8)` only at export (harness also floors).

### Loss
`L = huber_δ(ŵ - y) weighted by W + λ_bfly * P_bfly(ŵ) + λ_cal * P_cal(ŵ)`
- `W = vega(target k, target w) * y_grid_weight` normalised to mean 1 per sample
  (vega from `volguard.models.baselines.common.black76_vega_grid` semantics; precompute in numpy).
  Huber on `(ŵ - y)/s_cell` with δ = 1.0 (in residual-scale units).
- Penalties in **fixed-k coordinates mirroring `features.surface_quality.check_model_grid`**
  (implement in `models/ml/arbitrage_torch.py`):
  - geometry `k_ij = d_j * sqrt(ŵ_i,ATM)` (ATM = column 4), **detached**.
  - per tenor: normalised Black-76 call `c(k,w) = Φ(d1) - e^k Φ(d2)`, `d1 = -k/√w + √w/2`,
    strikes `K = e^k`, slopes `s_j = Δc/ΔK`. Butterfly: `Σ relu(s_j - s_{j+1})`;
    vertical: `Σ relu(s_j) + relu(-1 - s_j)`.
  - calendar: each adjacent pair, 9 `linspace` points on the shared k overlap
    `[max(k_i0,k_{i+1,0}), min(k_i8,k_{i+1,8})]`, linear interpolation of both rows (no
    extrapolation), `Σ relu(w_i - w_{i+1})`. Skip a pair if overlap width <= 0.
  - Penalties are averaged over the batch. Property test (hypothesis): on random surfaces,
    `P == 0` (≤1e-12) whenever `check_model_grid(...).ok` and `P > 0` whenever it reports a
    butterfly/vertical/calendar violation larger than 1e-9.

## 3. Model B — constrained eSSVI decoder (arb-free by construction)

Same encoder + GRU; decoder emits 18 unconstrained numbers per sample `(a_i, b_i, c_i)`,
i = 1..6 tenors, mapped to eSSVI slices
`w_i(k) = ½(θ_i + p_i k + sqrt((ψ_i k + ρ_i θ_i)² + θ_i²(1-ρ_i²)))`, `p_i = ρ_i ψ_i`:
- `θ_1 = softplus(a_1)`, `θ_{i+1} = θ_i + softplus(a_{i+1})` (+1e-8): ATM total variance ↑.
- `ψ_1 = σ(b_1) * U_1`, `U_1 = 0.999 * min(2, sqrt(2 θ_1))`;
  `ψ_{i+1} = ψ_i + σ(b_{i+1}) * (U_{i+1} - ψ_i)`, `U_{i+1} = min(ψ_i θ_{i+1}/θ_i, 0.999*2, 0.999*sqrt(2 θ_{i+1}))`
  (interval is non-empty; enforces ψ ↑, φ=ψ/θ ↓ and the Gatheral–Jacquier butterfly caps
  `ψ(1+|ρ|) < 4`, `ψ²(1+|ρ|) ≤ 4θ` for any |ρ|<1).
- `p_1 = 0.999 ψ_1 tanh(c_1)`; `p_{i+1} ∈ [max(p_i - Δψ, -0.999ψ_{i+1}), min(p_i + Δψ, 0.999ψ_{i+1})]`
  via `lo + σ(c_{i+1}) (hi - lo)`; `ρ_i = p_i/ψ_i`.
- Lead verified numerically (200k random pairs, dense k ∈ ±100): θ↑, ψ↑, φ↓ and |Δp| ≤ Δψ
  produced **zero** calendar crossings; GJ caps produced 1/20000 discrete-butterfly flags at
  1e-12 tolerance (numerical). Add a hypothesis property test that the decoded 6x9 grid passes
  `check_model_grid` (eps 1e-10) for random decoder outputs; report any failure rate honestly.
- Grid: evaluate at `k_ij = d_j sqrt(θ_i)` (eSSVI ATM w = θ exactly, so this equals the harness
  forecast geometry).
- Anchoring ("persistence in parameter space"): calibrate eSSVI (same constrained map, scipy
  least squares on the unconstrained 18 numbers, vega-weighted) to **each date's observed grid
  once**, cache per date under the run dir. Decoder output = anchor(issue date) + net output
  (last layer zero-init) in unconstrained space. Record calibration RMSE per date — it bounds
  Model B's achievable accuracy and is a memo result.
- Loss: same weighted Huber on `ŵ - y`; no arbitrage penalties (constraints are structural).

## 4. Training protocol

- Optimiser AdamW(lr, weight_decay), batch 64, max_epochs 200, early stopping on the
  chronological validation tail (patience 20) using **validation vega-weighted MSE in w**
  (the harness primary metric); restore best epoch. Gradient clip 1.0. Device: CUDA if available.
- Seeds: `torch.manual_seed`, numpy, python `random`; `torch.use_deterministic_algorithms(True,
  warn_only=True)`. Seeds from `configs/eval.yaml` (`[0,1,2]`).
- HP search **only on folds 0 and 1**, seed 0: a fixed grid from `configs/models/*.yaml`
  (search section). Score = mean of fold-0 and fold-1 best validation loss. Freeze the winner
  for every fold ≥ 0 final fits (folds 0/1 are refit with the frozen config too).
- Each (variant, fold, seed): fit on train, early-stop on validation, then batch-predict all
  validation + test targets of that fold; emit `ForecastRecord`s (issue = target - 1 day).
- Checkpoints: `experiments/ml/<run_id>/<variant>/fold_XX/seed_Y/{model.pt,scalers.npz,
  history.json,forecasts.parquet,done.json}`. A unit is skipped when `done.json` exists ⇒
  interrupted runs resume. Log per-epoch train/val loss to `history.json`.
- Seed ensemble: also emit `<variant>_ens` = mean of the seeds' forecasts per target.

## 5. Harness integration

- Package forecasts as `ForecastBatch` per (model_id, fold) where model_id is e.g.
  `model_a`, `model_a_s1`, `model_a_ens`, `model_b`, `abl_nopen`, … and register a run using the
  same `RunStore`/`ExperimentRegistry` path as `experiments.pipeline.train_baselines`, always
  including B0 batches for the matched benchmark; then call `evaluate_run(run_id)` so raw and
  repaired forecasts are scored with the identical harness (matched cells vs B0, DM, regimes).
- CLI: `volguard train model-a|model-b|ml-ablations [--folds 0,1] [--seeds 0] [--smoke]
  [--run-id ID to resume]`. `--smoke` = folds 0-1, seed 0, max_epochs 3.

## 6. Ablations (Model A, frozen HPs, all folds; seeds per budget)

`abl_nopen` (λ=0), `abl_level` (level target), `abl_nofeat` (grid only, no scalars/quality),
`abl_L5`, `abl_L40` (lookback), `abl_lat4`, `abl_lat64` (latent dim). Model B and Model A main
always 3 seeds; ablations 3 seeds if the measured cost allows, otherwise seed 0 (documented).

## 7. Tests (must pass in CI, no real data)

Synthetic-panel tests: windows/assertions; scalers fitted on train only (mutating val/test
values does not change them); zero-init ⇒ Model A residual forecast == persistence exactly;
Model B decoded grids pass `check_model_grid`; penalty/checker agreement property test;
resume skips completed units; smoke CLI on a tiny synthetic features dir.
