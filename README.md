# flybench

The **open-ended CPU program-synthesis frontier, multi-core swarm, and meta-RSI lab** — zero external dependencies, pure Python 3.10+ stdlib, runs natively on a MacBook Air.

Why? Saturated 99% benchmarks teach nothing. `flybench` v3 pairs **10 fast CPU optimization tasks (`v2`)** with **5 mathematically unsaturatable program-synthesis tasks (`v3` Frontier)** where 100% perfection is impossible (L1 bin-packing bound, Kolmogorov entropy, chaotic observation noise, $\mathbb{F}_3^n$ extremal combinatorics, and Prim MST lower bound) — plus a **multi-core `ProcessPoolExecutor` island swarm** that continuously evolves real formulas and lossless codecs into append-only ledgers!

![flybench v3 Open-Ended Frontier Progression](docs/frontier.svg)

![flybench Meta-RSI Progression](docs/progress.svg)

## Quickstart

```bash
git clone https://github.com/hlguo1/flybench.git
cd flybench

# Zero external dependencies!
python3 -m unittest discover -s tests -v
python3 -m flybench.meta_eval --strict --compare       # v2: 10 tasks x 5 seeds (5 baselines)
python3 -m flybench.frontier_eval --strict --compare   # v3: 5 open-ended tasks x 3 seeds (6 baselines)

# Launch multi-core asynchronous island evolution (writes ledger/*.jsonl & FRONTIER_RECORDS.md)
python3 -m flybench.swarm --task all --workers 4 --budget-per-worker 200 --rounds 3

# Run a 10-hour pure-stdlib local continuous climbing loop on MacBook Air
python3 scripts/continuous_climb.py --hours 10 --workers 4 --budget 180 --task all
```

## v3 Open-Ended Frontier Arena (`5 tasks × 3 seeds`, `budget=60.0`)
| Strategy | Frontier Dev (3) | Holdout (2 unseen) | Overall [95% CI] | Mean Raw Test (<1.0) | Overfit Gap ↓ | Div | Win vs Greedy | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`r4_exp01_rotated_race` (`99c2314`)** | `+0.4354` | **`+0.2760`** | **`+0.3716 [+0.296, +0.455]`** | **`0.7601`** | `+0.0213` | `10.07` | `40.0%` | `7.16s` |
| `greedy_karpathy` | **`+0.4391`** | `+0.2624` | `+0.3684 [+0.293, +0.458]` | `0.7596` | `+0.0326` | `8.07` | `50.0%` | `4.45s` |
| `v3_base` (R2 `r2_exp03`) | `+0.4183` | `+0.2727` | `+0.3600 [+0.281, +0.454]` | `0.7554` | `+0.0253` | `10.00` | `43.3%` | `7.04s` |
| `r3_exp03_adapt_race_prune` (`1ce9149`) | `+0.4313` | `+0.2366` | `+0.3534 [+0.256, +0.449]` | `0.7536` | `+0.0235` | `9.93` | `40.0%` | `6.88s` |
| `island_ga` | `+0.4221` | `+0.2327` | `+0.3463 [+0.260, +0.450]` | `0.7505` | `+0.0216` | `9.53` | `36.7%` | `6.01s` |
| `random_search` | `+0.4048` | `+0.2227` | `+0.3319 [+0.243, +0.432]` | `0.7439` | **`+0.0210`** | `9.93` | `30.0%` | `7.55s` |
| `simulated_annealing` | `+0.4133` | `+0.2065` | `+0.3306 [+0.233, +0.437]` | `0.7447` | `+0.0297` | `7.87` | `30.0%` | `5.10s` |
| `map_elites_raw` | `+0.4068` | `+0.1802` | `+0.3162 [+0.209, +0.422]` | `0.7381` | `+0.0221` | `9.73` | `26.7%` | `7.21s` |
| `shinka_bandit` | `+0.4063` | `+0.1802` | `+0.3159 [+0.210, +0.432]` | `0.7386` | `+0.0372` | `9.73` | `43.3%` | `7.22s` |

*(Mean raw test score sits at `0.738–0.760` — nowhere near 1.0! Rotating the initial racing fold (`step_idx % 3`) plus median-excess std polishing lifted `r4_exp01_rotated_race` to **#1 on both v3 (`+0.3716`, beating `greedy_karpathy`) and v2 (`+0.7217`) simultaneously**, pushing `byte_codec` to `0.690` and unseen `capset_priority` to `0.742`.)*

## Multi-Core Swarm World Records (`FRONTIER_RECORDS.md`, deep burst: 4 workers × 3 rounds × 200 evals)
| Task | Split | Best Test | Dev Score | Baseline Test | Strategy | Discovered Formula / Pipeline |
|---|---|---:|---:|---:|---|---|
| `online_binpack` | `meta_dev` | **`0.9604`** | `0.9711` | `0.8859` | `map_elites_raw` | `fill_ratio` (Best-Fit rediscovered; L1/bins < 1.0) |
| `byte_codec` | `meta_dev` | **`0.6917`** | `0.6574` | `0.5469` | `shinka_bandit` | `transpose(2) -> zlib(9)` (byte-exact roundtrip verified!) |
| `chaos_forecast` | `meta_dev` | **`0.6989`** | `0.6960` | `0.5189` | `current_strategy` | `af=0.64, as=0.07 \| max(min((0.635 if cos_t > inv(vol) else (trend if -..., (x_t - ewma_s))` (noise σ=0.22) |
| `capset_priority` | `meta_holdout` | **`0.7452`** | `0.8366` | `0.6531` | `current_strategy` | `min(sym_diff, abs((-1.92 * c0)))` (F₃⁵/F₃⁶/F₃⁷ 3-AP verified) |
| `tsp_large` | `meta_holdout` | **`0.7740`** | `0.8532` | `0.6124` | `island_ga` | `start=0 \| pdiv(d_cent, (min(d_cent, d_cur) * d_cur))` (70-node unseen maps, MST/tour < 1.0) |

## v2 Strategy Arena Results (`10 tasks × 5 seeds`, `budget=60.0`)
| Strategy | Meta-Dev (6) | Meta-Holdout (4 unseen) | Overall [95% CI] | Overfit Gap ↓ | Div | Win vs Greedy | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`r4_exp01_rotated_race` (`99c2314`)** | `+0.7514` | **`+0.6772`** | **`+0.7217 [+0.635, +0.798]`** | `+0.0457` | `11.54` | **`65.0%`** | `12.02s` |
| `r3_exp03_adapt_race_prune` (`1ce9149`) | **`+0.7540`** | `+0.6715` | `+0.7210 [+0.640, +0.793]` | **`+0.0429`** | `11.58` | **`65.0%`** | `11.98s` |
| `r2_exp03_3phase_polish` | `+0.7305` | `+0.6662` | `+0.7048 [+0.625, +0.783]` | `+0.0478` | `11.64` | `63.0%` | `12.05s` |
| `random_search` | `+0.6149` | `+0.6415` | `+0.6255 [+0.517, +0.727]` | `+0.1084` | `11.92` | `51.0%` | `12.97s` |
| `island_ga` | `+0.5952` | `+0.6511` | `+0.6176 [+0.488, +0.724]` | `+0.1043` | `10.90` | `52.0%` | `9.15s` |
| `map_elites_raw` | `+0.6012` | `+0.6409` | `+0.6171 [+0.505, +0.716]` | `+0.1057` | `11.68` | `49.0%` | `9.95s` |
| `greedy_karpathy` | `+0.5635` | `+0.6510` | `+0.5985 [+0.472, +0.707]` | `+0.1147` | `9.80` | `50.0%` | `6.19s` |
| `simulated_annealing` | `+0.5774` | `+0.6291` | `+0.5981 [+0.471, +0.708]` | `+0.1102` | `10.28` | `43.0%` | `8.29s` |

See `LEADERBOARD.md`, `FRONTIER_RECORDS.md`, `frontier_results.tsv`, and `results.tsv` for all experiments including honest discards.

## Repository Layout
- `flybench/search_strategy.py` — **THE ONE MUTABLE META-RSI FILE**
- `flybench/frontier/` — 5 open-ended unsaturatable program-synthesis tasks + safe JSON GP engine (`expr_gp.py`)
- `flybench/frontier_eval.py` — frozen v3 6-baseline Arena (`--compare`, `--strict`, `--budget`, `--json`)
- `flybench/swarm.py` — multi-core `ProcessPoolExecutor` island pool with append-only JSONL ledgers (`ledger/`)
- `scripts/continuous_climb.py` — pure-stdlib 10-hour local continuous climbing loop
- `flybench/tasks/` & `flybench/meta_eval.py` — frozen v2 10-task suite & 5-baseline Arena (AST-guarded)
- `flybench/chart.py` — pure-stdlib SVG generators (`docs/progress.svg`, `docs/frontier.svg`)

## Author

Created by [Haolin Guo](https://hlguo1.github.io/) ([Google Scholar](https://scholar.google.com/citations?user=U6IoAjQAAAAJ&hl=en) · [ORCID](https://orcid.org/0000-0001-5704-3616)).

## License
MIT
