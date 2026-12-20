# `flybench` Meta-RSI Leaderboard

## v3 Open-Ended Frontier Arena — 5 Unsaturatable Tasks × 3 Seeds (`budget=60.0`)

All scores come verbatim from `python3 -m flybench.frontier_eval --strict --compare`. Every task is mathematically bounded below `1.0` (`online_binpack` L1/bins, `byte_codec` entropy, `chaos_forecast` noise σ=0.22, `capset_priority` F₃⁵/F₃⁶/F₃⁷ 3-AP verified, `tsp_large` Prim MST/tour).

| Rank | Search Strategy | Frontier Dev (3) | Holdout (2 unseen) | Overall [95% CI] | Mean Raw Test | Overfit Gap ↓ | Div | Win vs Greedy | Wall Time |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ref | `greedy_karpathy` | **`+0.4391`** | `+0.2624` | **`+0.3684 [+0.293, +0.458]`** | **`0.7596`** | `+0.0326` | `8.07` | `50.0%` | `5.00s` |
| 1 | `v3_base_r2_champ` (`r2_exp03`) | `+0.4183` | **`+0.2727`** | `+0.3600 [+0.281, +0.454]` | `0.7554` | `+0.0253` | `10.00` | `43.3%` | `7.04s` |
| **2** | **`r3_exp03_adapt_race_prune` (unified)** | `+0.4313` | `+0.2366` | `+0.3534 [+0.256, +0.449]` | `0.7536` | `+0.0235` | `9.93` | `40.0%` | `6.88s` |
| ref | `island_ga` | `+0.4221` | `+0.2327` | `+0.3463 [+0.260, +0.450]` | `0.7505` | `+0.0216` | `9.53` | `36.7%` | `5.99s` |
| ref | `random_search` | `+0.4048` | `+0.2227` | `+0.3319 [+0.243, +0.432]` | `0.7439` | **`+0.0210`** | `9.93` | `30.0%` | `7.59s` |
| ref | `simulated_annealing` | `+0.4133` | `+0.2065` | `+0.3306 [+0.233, +0.437]` | `0.7447` | `+0.0297` | `7.87` | `30.0%` | `6.05s` |
| ref | `map_elites_raw` | `+0.4068` | `+0.1802` | `+0.3162 [+0.209, +0.422]` | `0.7381` | `+0.0221` | `9.73` | `26.7%` | `7.07s` |
| ref | `shinka_bandit` | `+0.4063` | `+0.1802` | `+0.3159 [+0.210, +0.432]` | `0.7386` | `+0.0372` | `9.73` | `43.3%` | `7.30s` |

### Round-3 Honest Discards (`frontier_results.tsv`)
- **`r3_exp01_powerlaw_6scout`** (`v3=+0.3250`, `v2=+0.6468`): Cutting scouts to 6 + power-law Phase 2 collapsed diversity prematurely (`symbolic_law 0.744 → 0.287`).
- **`r3_exp02_adaptive_race_elite`** (`v3=+0.3430`, `v2=+0.6895`): Lifted `chaos_forecast` (`0.689`, beating greedy) and v2 Holdout (`+0.6800`: `html_extract 0.983`, `vec_quant 0.852`, `route_pack 0.519`), but 60% top-2 polish overfit `capset_priority` (`0.684`) and `symbolic_law` (`0.570`).
- **`r3_exp04_excess_std`** (`v3=+0.3489`, `v2=+0.7243`): Lifted `capset_priority` (`0.731`) and v2 (`+0.7543 / +0.6795 / +0.7243`, gap `+0.0413`), but `byte_codec` dipped (`0.677 → 0.663`); kept `r3_exp03` under strict v3 keep rule.

---

## v2 Arena — 10 CPU Tasks × 5 Seeds (`budget=60.0`)

| Rank | Search Strategy | Meta-Dev (6) | Meta-Holdout (4 unseen) | Overall [95% CI] | Overfit Gap ↓ | Div | Win vs Greedy | Wall Time |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`r3_exp03_adapt_race_prune` (Round-3)** | **`+0.7540`** | **`+0.6715`** | **`+0.7210 [+0.640, +0.793]`** | **`+0.0429`** | `11.58` | **`65.0%`** | `11.98s` |
| 2 | `r2_exp03_3phase_polish` (Round-2) | `+0.7305` | `+0.6662` | `+0.7048 [+0.625, +0.783]` | `+0.0478` | `11.64` | `63.0%` | `12.05s` |
| 3 | `r2_exp02_fold_race_opt` | `+0.7204` | `+0.6451` | `+0.6903 [+0.600, +0.763]` | `+0.0647` | `11.76` | — | `11.98s` |
| 4 | `v2_base_r1_champ` (Round-1 `e6`) | `+0.6612` | `+0.6104` | `+0.6409 [+0.539, +0.732]` | `+0.0822` | `11.72` | `56.0%` | `10.95s` |
| ref | `random_search` | `+0.6149` | `+0.6415` | `+0.6255 [+0.517, +0.727]` | `+0.1084` | `11.92` | `51.0%` | `13.84s` |
| ref | `island_ga` | `+0.5952` | `+0.6511` | `+0.6176 [+0.488, +0.724]` | `+0.1043` | `10.90` | `52.0%` | `9.05s` |
| ref | `map_elites_raw` | `+0.6012` | `+0.6409` | `+0.6171 [+0.505, +0.716]` | `+0.1057` | `11.68` | `49.0%` | `9.93s` |
| ref | `greedy_karpathy` | `+0.5635` | `+0.6510` | `+0.5985 [+0.472, +0.707]` | `+0.1147` | `9.80` | `50.0%` | `6.07s` |
| ref | `simulated_annealing` | `+0.5774` | `+0.6291` | `+0.5981 [+0.471, +0.708]` | `+0.1102` | `10.28` | `43.0%` | `8.29s` |

*(Round-1 and Round-2 discards are preserved in `results.tsv`.)*

## Open Frontier Challenge for Round 4
At `budget=60` on infinite program-synthesis AST spaces, `greedy_karpathy` (`+0.3684`) still edges `r3_exp03` (`+0.3534`). The open research problem: beat **both** `greedy_karpathy` on v3 (`> +0.3684`) AND keep v2 `overall_gain > +0.7210` simultaneously, while pushing `FRONTIER_RECORDS.md` higher via `python3 -m flybench.swarm --workers 4`.
