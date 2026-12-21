# `flybench` Meta-RSI Leaderboard

## v2 Arena — 10 CPU Tasks × 5 Seeds (`budget=60.0`)

All scores come verbatim from the frozen meta-evaluator (`python3 -m flybench.meta_eval --strict --compare`) across **6 Meta-Dev + 4 unseen Meta-Holdout tasks × 5 seeds** (`(11, 22, 33, 44, 55)`).

| Rank | Search Strategy | Meta-Dev Gain (6) | Meta-Holdout Gain (4 unseen) | Overall Gain [95% CI] | Mean Overfit Gap ↓ | Diversity | Win vs Greedy | Wall Time |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`r2_exp03_3phase_polish` (Round-2)** | **`+0.7305`** | **`+0.6662`** | **`+0.7048 [+0.625, +0.783]`** | **`+0.0478`** | `11.64` | **`63.0%`** | `12.05s` |
| 2 | `r2_exp02_fold_race_opt` | `+0.7204` | `+0.6451` | `+0.6903 [+0.600, +0.763]` | `+0.0647` | `11.76` | — | `11.98s` |
| 3 | `v2_base_r1_champ` (Round-1 `e6`) | `+0.6612` | `+0.6104` | `+0.6409 [+0.539, +0.732]` | `+0.0822` | `11.72` | `56.0%` | `10.95s` |
| ref | `random_search` | `+0.6149` | `+0.6415` | `+0.6255 [+0.517, +0.727]` | `+0.1084` | `11.92` | `51.0%` | `12.84s` |
| ref | `island_ga` (3-island GA + migration) | `+0.5952` | `+0.6511` | `+0.6176 [+0.488, +0.724]` | `+0.1043` | `10.90` | `52.0%` | `9.01s` |
| ref | `map_elites_raw` | `+0.6012` | `+0.6409` | `+0.6171 [+0.505, +0.716]` | `+0.1057` | `11.68` | `49.0%` | `9.92s` |
| ref | `greedy_karpathy` | `+0.5635` | `+0.6510` | `+0.5985 [+0.472, +0.707]` | `+0.1147` | `9.80` | `50.0%` | `6.09s` |
| ref | `simulated_annealing` | `+0.5774` | `+0.6291` | `+0.5981 [+0.471, +0.708]` | `+0.1102` | `10.28` | `43.0%` | `8.38s` |

### Round-2 Honest Discards (Key Findings)
- **`r2_exp01_anova_res`** (`dev=+0.6459`, `hold=+0.6138`, `all=+0.6330`, `gap=+0.0939`): Replacing raw `f_std` with ANOVA fold-centered residual std lifted `symbolic_law` (`0.295 → 0.305`) and `vec_quant` (`0.743 → 0.753`), but dropped `prompt_guard` (`0.930 → 0.846`). Showed we need a *different* signal than fold variance — in-sample optimism!
- **`r2_exp04_op_ema_bandit`** (`dev=+0.6667`, `hold=+0.6275`, `all=+0.6510`, `gap=+0.0872`): CV-rewarded operator EMA pushed `prompt_guard` to `0.955` and `code_retrieve` to `1.000`, but over-weighted `add_term` over `drop_term` on `symbolic_law` (`0.744 → 0.316`). Balanced operator sampling remains superior against overfitting traps.
- **`r2_exp05_cvar_parsimony`** (`dev=+0.7305`, `hold=+0.6662`, `all=+0.7048`, `gap=+0.0478`): Identical selections across all 50 task-seeds; discarded in favor of simpler `r2_exp03`.
- **`r2_exp06_tight_race_polish`** (`dev=+0.7271`, `hold=+0.6626`, `all=+0.7013`, `gap=+0.0530`): Tighter fold racing (`0.030`/`0.020`) & `polish_start=20.0` lifted `code_retrieve` (`1.000`) and `html_extract` (`0.977`), but slightly overfit `prompt_guard` (`0.877 → 0.842`).

### Open Hooks for Round 3 (Infinite Scope)
1. **`cache_evict` (DEV `0.343`)**: `r2_exp03` trails `v2_base` (`0.376`) and `greedy` (`0.367`) because scan-shift generalization requires admission/ghost balance without overfitting dev hit rate.
2. **`prompt_guard` (DEV `0.877`)**: `r2_exp04` hit `0.955` and `simulated_annealing` hit `0.937` — closing that gap lifts Meta-Dev past `+0.75`.
3. **Benchmark v3 expansion**: Add harder multi-objective / noisy tasks, tighter budget tiers (`budget=30`, `budget=120`), and stronger Arena baselines (e.g., CMA-ES-like diagonal ES, TPE/Bayesian surrogate, ShinkaEvolve-style bandit).

---

## Round-1 Archive (`v1`: 6 CPU Tasks × 3 Seeds)

| Strategy | Meta-Dev Gain (4) | Meta-Holdout Gain (2) | Overall Gain | Mean Overfit Gap ↓ | Diversity | Wall Time |
|---|---:|---:|---:|---:|---:|---:|
| `e6_smooth_noise_cv_qd` | `+0.6831` | `+0.7806` | `+0.7156` | `+0.1119` | `12.00` | `5.048s` |
| `e3_cv_parsimony_gate` | `+0.6713` | `+0.7758` | `+0.7061` | `+0.1212` | `12.00` | `5.090s` |
| `e2_map_elites_crossover` | `+0.5956` | `+0.8472` | `+0.6795` | `+0.1596` | `12.00` | `5.717s` |
| `random_search` (ref) | `+0.5996` | `+0.8192` | `+0.6728` | `+0.1557` | `12.06` | `6.095s` |
| `v0_greedy_karpathy` | `+0.5696` | `+0.8495` | `+0.6629` | `+0.1701` | `9.39` | `2.879s` |

*(Round-1 discards logged in `results.tsv`: `e1_tabu_ucb1_raw_dev`, `e4_ucb_bias_adaptive_cv`, `e5_pareto_band_noise_cv`.)*

## Submit a Better Meta-Search Loop
1. Fork this repo and edit **only** `flybench/search_strategy.py`.
2. Run `python3 -m unittest discover -s tests -v && python3 -m flybench.meta_eval --strict --compare`.
3. Open a PR with your `results.tsv` row and updated `docs/progress.svg` (`python3 -m flybench.chart`).
