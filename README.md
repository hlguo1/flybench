# flybench

The **fruit-fly CPU benchmark suite & meta-RSI lab** for evolving self-improving search algorithms in ~12 seconds on a MacBook Air — zero external dependencies, pure Python 3.10+ stdlib.

Why? Most AI autoresearch runs take minutes per experiment on a GPU, making it expensive to study the **search loop itself** (quality-diversity archives, fold racing, anti-overfitting gates, optimism calibration, local polish schedules). `flybench` v2 packs **10 real CPU optimization tasks × 5 seeds** (`budget=60.0` eval units per task-seed) into an AST-guarded **5-baseline Strategy Arena**.

![flybench Meta-RSI Progression](docs/progress.svg)

*(Chart generated directly from `results.tsv` via `python3 -m flybench.chart`; `v2_base_r1_champ` marks the switch from the 6-task v1 suite to the harder 10-task × 5-seed v2 suite.)*

## The 10 Fruit-Fly Tasks

**Meta-Dev (6 tasks — optimize `flybench/search_strategy.py` against these):**
1. **`prompt_guard`** — micro prompt-injection/secret classifier weights & toggles (hard benign distractors)
2. **`micro_compress`** — real lossless delta/RLE/dict/zlib pipeline (**asserts byte-exact roundtrip decompression**)
3. **`code_retrieve`** — local codebase BM25 + camel/snake identifier splitting ranker with overlapping distractors
4. **`symbolic_law`** — ridge symbolic regression with noisy in-range dev & out-of-range test extrapolation (severe overfitting trap!)
5. **`cache_evict`** — OS/DB cache eviction policy with scan-heavy shift (**asserts capacity invariant**)
6. **`log_anomaly`** — streaming microservice incident detector with isolated GC-pause distractors

**Meta-Holdout (4 unseen tasks — audit true meta-generalization):**
7. **`html_extract`** — boilerplate-free HTML-to-clean-text extractor (`HTMLParser`, unseen page layouts)
8. **`job_schedule`** — heterogeneous parallel-machine DAG scheduler (**asserts full precedence validity**)
9. **`route_pack`** — 2D capacitated vehicle routing with 2-opt (**asserts capacity & full tour coverage**)
10. **`vec_quant`** — LSH + scalar-quantized ANN Recall@5 search under a CPU op budget

## Quickstart

```bash
git clone https://github.com/hlguo1/flybench.git
cd flybench

# Zero external dependencies!
python3 -m unittest discover -s tests -v
python3 -m flybench.meta_eval --strict --compare

# Log a hill-climbing experiment & regenerate docs/progress.svg
python3 scripts/hillclimb.py --exp my_exp --status keep --note "description"
```

## v2 Strategy Arena Results (`10 tasks × 5 seeds`, `budget=60.0`)

| Strategy | Meta-Dev Gain (6) | Meta-Holdout Gain (4 unseen) | Overall Gain [95% CI] | Mean Overfit Gap ↓ | Diversity | Win vs Greedy | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`r2_exp03_3phase_polish`** | **`+0.7305`** | **`+0.6662`** | **`+0.7048 [+0.625, +0.783]`** | **`+0.0478`** | `11.64` | **`63.0%`** | `12.05s` |
| `v2_base` (R1 `e6_smooth_noise_cv_qd`) | `+0.6612` | `+0.6104` | `+0.6409 [+0.539, +0.732]` | `+0.0822` | `11.72` | `56.0%` | `10.95s` |
| `random_search` | `+0.6149` | `+0.6415` | `+0.6255 [+0.517, +0.727]` | `+0.1084` | `11.92` | `51.0%` | `12.84s` |
| `island_ga` | `+0.5952` | `+0.6511` | `+0.6176 [+0.488, +0.724]` | `+0.1043` | `10.90` | `52.0%` | `9.01s` |
| `map_elites_raw` | `+0.6012` | `+0.6409` | `+0.6171 [+0.505, +0.716]` | `+0.1057` | `11.68` | `49.0%` | `9.92s` |
| `greedy_karpathy` | `+0.5635` | `+0.6510` | `+0.5985 [+0.472, +0.707]` | `+0.1147` | `9.80` | `50.0%` | `6.09s` |
| `simulated_annealing` | `+0.5774` | `+0.6291` | `+0.5981 [+0.471, +0.708]` | `+0.1102` | `10.28` | `43.0%` | `8.38s` |

### Why `r2_exp03_3phase_polish` Won on BOTH Splits
Round 1's `e6` used raw fold std to scale parsimony, which over-penalized unseen holdout tasks whose fold std came from *query/map difficulty variance* (`vec_quant`, `route_pack`). Round 2 introduced:
1. **Fold-raced (successive halving) 3-fold CV** — every survivor gets free out-of-fold `(f_mean, f_std)` while weak candidates exit early after 1/3 or 2/3 eval units.
2. **In-sample optimism-scaled parsimony** — probing `evaluate_dev(cand)` on the final 5–6 contenders measures `opt_i = max(0, dev_sc - f_mean)`. On fitted statistical tasks (`symbolic_law`, `opt ≈ +0.02`), parsimony activates sharply; on fixed-evaluation tasks (`opt ≈ 0`), real dev gains are preserved.
3. **3-phase schedule (Scout → QD MAP-Elites → Top-Elite & Pareto-Frontier Local Polish)** — focuses final budget on refining the strongest CV elites and simplest near-best contenders.

### Per-Task Highlights (`greedy_karpathy` → `r2_exp03_3phase_polish`)
- **`symbolic_law` (DEV):** out-of-range test `0.086` → **`0.744`** (**8.7× higher**, gap `+0.8265` → **`+0.1561`**)
- **`vec_quant` (HOLD):** `0.815` → **`0.840`** (`+0.7997` gain, gap **`+0.0080`**)
- **`route_pack` (HOLD):** `0.503` → **`0.517`** (`+0.2234` gain, best of all strategies)
- **`job_schedule` (HOLD):** `0.896` → **`0.906`** (`+0.7718` gain)
- **`prompt_guard` (DEV):** `0.849` → **`0.877`** (`+0.8597` gain)
- **`micro_compress` (DEV):** `0.880` → **`0.885`** (`+0.8538` gain)

See `LEADERBOARD.md` and `results.tsv` for all Round-1 and Round-2 runs including honest discards (`r2_exp01`, `r2_exp04`, `r2_exp05`, `r2_exp06`).

## Repository Layout
- `flybench/search_strategy.py` — **THE ONE MUTABLE META-RSI FILE**
- `flybench/meta_eval.py` — frozen AST-guarded meta-evaluator & 5-baseline Arena (`--compare`, `--strict`, `--json`)
- `flybench/tasks/` — 10 frozen deterministic CPU tasks (`base.py` enforces exact `budget_evals=60.0`)
- `flybench/chart.py` — pure-stdlib SVG progress chart generator (`docs/progress.svg`)
- `scripts/hillclimb.py` — one-command eval + log + chart runner
- `PROGRAM.md` — autonomous meta-RSI instructions
- `LEADERBOARD.md` / `results.tsv` — tracked progression table & full experiment log

## Keep Meta-Evolving
Point any coding agent at `PROGRAM.md`:
> "Read `PROGRAM.md` and run keep-or-revert experiments editing only `flybench/search_strategy.py` to beat `r2_exp03_3phase_polish` (`meta_dev_gain > +0.7305`, `meta_holdout_gain > +0.6662`, `win_vs_greedy > 63.0%`)."

## License
MIT
