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
python3 -m flybench.swarm --task all --workers 4 --budget-per-worker 120 --rounds 2
```

## v3 Open-Ended Frontier Arena (`5 tasks × 3 seeds`, `budget=60.0`)
| Strategy | Frontier Dev (3) | Holdout (2 unseen) | Overall [95% CI] | Mean Raw Test (<1.0) | Overfit Gap ↓ | Div | Win vs Greedy | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `greedy_karpathy` | **`+0.4391`** | **`+0.2624`** | **`+0.3684 [+0.293, +0.458]`** | **`0.7596`** | `+0.0326` | `8.07` | `50.0%` | `5.00s` |
| `v3_base` (R2 `r2_exp03`) | `+0.4183` | **`+0.2727`** | `+0.3600 [+0.281, +0.454]` | `0.7554` | `+0.0253` | `10.00` | `43.3%` | `7.04s` |
| **`r3_exp03_adapt_race_prune`** | **`+0.4313`** | `+0.2366` | `+0.3534 [+0.256, +0.449]` | `0.7536` | `+0.0235` | `9.93` | `40.0%` | `6.88s` |
| `island_ga` | `+0.4221` | `+0.2327` | `+0.3463 [+0.260, +0.450]` | `0.7505` | `+0.0216` | `9.53` | `36.7%` | `5.99s` |
| `random_search` | `+0.4048` | `+0.2227` | `+0.3319 [+0.243, +0.432]` | `0.7439` | **`+0.0210`** | `9.93` | `30.0%` | `7.59s` |
| `simulated_annealing` | `+0.4133` | `+0.2065` | `+0.3306 [+0.233, +0.437]` | `0.7447` | `+0.0297` | `7.87` | `30.0%` | `6.05s` |
| `map_elites_raw` | `+0.4068` | `+0.1802` | `+0.3162 [+0.209, +0.422]` | `0.7381` | `+0.0221` | `9.73` | `26.7%` | `7.07s` |
| `shinka_bandit` | `+0.4063` | `+0.1802` | `+0.3159 [+0.210, +0.432]` | `0.7386` | `+0.0372` | `9.73` | `43.3%` | `7.30s` |

*(Mean raw test score sits at `0.738–0.760` — nowhere near 1.0! At tiny `budget=60` in infinite AST spaces, `r3_exp03` beats `island_ga`, `map_elites_raw`, `shinka_bandit`, `SA`, and `random_search` on Frontier Dev while holding an all-time record on the 10-task v2 suite below.)*

## Multi-Core Swarm World Records (`FRONTIER_RECORDS.md`, 4 workers × 2 rounds × 120 evals in `10.434s`)
| Task | Split | Best Test | Baseline Test | Discovered Formula / Pipeline |
|---|---|---:|---:|---|
| `online_binpack` | `meta_dev` | **`0.9604`** | `0.8859` | `fill_ratio` (Best-Fit rediscovered; L1/bins < 1.0) |
| `byte_codec` | `meta_dev` | **`0.6917`** | `0.5469` | `transpose(2) -> zlib(9)` (byte-exact roundtrip verified!) |
| `chaos_forecast` | `meta_dev` | **`0.6891`** | `0.5189` | `af=0.78, as=0.02 \| x_t` (noise σ=0.22) |
| `capset_priority` | `meta_holdout` | **`0.7265`** | `0.6531` | `min(min(min(w_nz, c0), max(sym_diff, -1.94)), 1.56)` (F₃⁵/F₃⁶/F₃⁷ 3-AP verified, by `current_strategy`) |
| `tsp_large` | `meta_holdout` | **`0.7733`** | `0.6124` | `start=2 \| ((0.259 * d_start) - d_cur)` (70-node unseen maps, MST/tour < 1.0) |

## v2 Strategy Arena Results (`10 tasks × 5 seeds`, `budget=60.0`)
| Strategy | Meta-Dev (6) | Meta-Holdout (4 unseen) | Overall [95% CI] | Overfit Gap ↓ | Div | Win vs Greedy | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`r3_exp03_adapt_race_prune`** | **`+0.7540`** | **`+0.6715`** | **`+0.7210 [+0.640, +0.793]`** | **`+0.0429`** | `11.58` | **`65.0%`** | `11.98s` |
| `r2_exp03_3phase_polish` | `+0.7305` | `+0.6662` | `+0.7048 [+0.625, +0.783]` | `+0.0478` | `11.64` | `63.0%` | `12.05s` |
| `random_search` | `+0.6149` | `+0.6415` | `+0.6255 [+0.517, +0.727]` | `+0.1084` | `11.92` | `51.0%` | `13.84s` |
| `island_ga` | `+0.5952` | `+0.6511` | `+0.6176 [+0.488, +0.724]` | `+0.1043` | `10.90` | `52.0%` | `9.05s` |
| `map_elites_raw` | `+0.6012` | `+0.6409` | `+0.6171 [+0.505, +0.716]` | `+0.1057` | `11.68` | `49.0%` | `9.93s` |
| `greedy_karpathy` | `+0.5635` | `+0.6510` | `+0.5985 [+0.472, +0.707]` | `+0.1147` | `9.80` | `50.0%` | `6.07s` |
| `simulated_annealing` | `+0.5774` | `+0.6291` | `+0.5981 [+0.471, +0.708]` | `+0.1102` | `10.28` | `43.0%` | `8.29s` |

See `LEADERBOARD.md`, `FRONTIER_RECORDS.md`, `frontier_results.tsv`, and `results.tsv` for all experiments including honest discards.

## Repository Layout
- `flybench/search_strategy.py` — **THE ONE MUTABLE META-RSI FILE**
- `flybench/frontier/` — 5 open-ended unsaturatable program-synthesis tasks + safe JSON GP engine (`expr_gp.py`)
- `flybench/frontier_eval.py` — frozen v3 6-baseline Arena (`--compare`, `--strict`, `--budget`, `--json`)
- `flybench/swarm.py` — multi-core `ProcessPoolExecutor` island pool with append-only JSONL ledgers (`ledger/`)
- `flybench/tasks/` & `flybench/meta_eval.py` — frozen v2 10-task suite & 5-baseline Arena (AST-guarded)
- `flybench/chart.py` — pure-stdlib SVG generators (`docs/progress.svg`, `docs/frontier.svg`)

## License
MIT
