# Experiment Log

Chronological log of runs, findings, and decisions. Each modeling run also lands
in `experiments/registry.duckdb`; this file is the human-readable narrative.

<!-- volguard-evaluation:eval-20261212T185702Z-c5882b35 -->
## 20261212T170716Z-b2574f33

- Models: b0, b1, b2, b3, b4
- Config hash: `a5777972e0ed`
- Data fingerprint: `e16ff0f40d1a`
- Git: `d9c16d5eb6b4d9a782ac1b85873da1ac86079a57`
- Repair failures: **4**

| Model | MSE_w (vega, raw, pooled test) | Skill vs B0 | Repair fails |
|-------|--------------------------------|-------------|--------------|
| b0 | 0.00121225 | 0.0000 | 2 |
| b1 | 0.000852526 | 0.2967 | 0 |
| b2 | 0.00106759 | 0.1193 | 1 |
| b3 | 0.00101049 | 0.1664 | 1 |
| b4 | 0.000819786 | 0.3238 | 0 |


> Note on the baseline run above: git `d9c16d5` is an earlier revision of the M7 commit. The
> final branch differs from it only in the CLI, `evaluation/subsets.py` and registry connection
> handling; forecasting and metric code paths are unchanged.

## mlA_v1 — Model A (harness run `mlA_v1`, eval `eval-20261212T202841Z-eecdc1a9`)

- Units: 26 folds × seeds 0,1,2 (78); frozen HPs lr 1e-3, latent 16, GRU 32, wd 1e-4, λ 0.1/0.1
  (search on folds 0–1, `experiments/ml/mlA_v1/model_a/frozen.json`).
- First evaluation attempt failed on a registry lock timeout (row-by-row inserts in a concurrent
  evaluation); re-run after switching to Arrow bulk inserts. Repair failures: 8 (incl. b0's 2).
- Test skill vs B0 (w, vega): model_a_ens full +0.139 / core +0.022; seeds +0.11–0.13 / −0.01–+0.02.

## mlB_v1 — Model B (harness run `mlB_v1`, eval `eval-20261212T192351Z-0c4575c9`)

- 78 units; frozen HPs lr 3e-3, latent 16, GRU 32, wd 0. Anchors: per-date eSSVI calibration.
- Test skill vs B0: model_b_ens full +0.168 / core +0.196 (DM p=0.11); zero arbitrage violations.

## mlA_v1-p2 — Model A ablations (seed ensembles only, eval `eval-20261212T204254Z-bff5b45f`)

- 9 variants × 26 folds × 3 seeds = 702 units (abl_nopen, abl_level, abl_nofeat, abl_L5, abl_L40,
  abl_lat4, abl_lat64, abl_lam1, abl_lam10). abl_lat64 was interrupted by a power-off at fold 17
  and resumed from per-unit checkpoints (all 1,010 finished units verified intact).
- Best: abl_level_ens full +0.206 / core +0.129; λ=10 full +0.028.

## Backtests (`experiments/backtests/<run>`)

- Baseline run, mlA_v1, mlB_v1; T2 with execution lags 0 and 1 (lag-0 results identical to the
  pre-lag engine, 0/60 summary mismatches). Lag 1: gross ≈ 0 and net negative for every model.

## Studies

- `docs/fit-noise.md`: quote-vs-fit on 61 Tardis free days (2021-01 → 2026-01). Median |quote −
  fit| 0.68 vol pts in the liquid core; RMSE 7.7 vol pts (heavy-tailed fit misses).

## Report

- `volguard report --runs 20261212T170716Z-b2574f33,mlA_v1,mlB_v1,mlA_v1-p2 --out reports`
  → 18 tables, 11 figures (51 s).

## Fixes after review (Codex on PRs 12/13)

- DM daily losses divided by unsorted weights (p-values only; skill unchanged). Corrected p-values now in the memo and reports.
- T2 exit costs now use the remaining tenor and current moneyness bucket. Backtests re-run (old outputs kept as `experiments/backtests/_pre_exitfix_*`); base net P&L moved by at most ~$3k, lag-1 gross unchanged.
