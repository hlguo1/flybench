# `flybench` Meta-RSI Leaderboard

All scores come from the frozen meta-evaluator (`python3 -m flybench.meta_eval --strict --compare`) across **6 CPU tasks × 3 seeds** (`budget=60.0` eval units per task-seed).

| Rank | Search Strategy | Meta-Dev Gain (4 tasks) | Meta-Holdout Gain (2 unseen) | Overall Gain | Mean Overfit Gap ↓ | Diversity | Wall Time |
|---:|---|---:|---:|---:|---:|---:|---:|
| ref | `random_search` | +0.5996 | +0.8192 | +0.6728 | +0.1557 | 12.06 | 6.095 s |
| 1 | `v0_greedy_karpathy` (baseline) | **+0.5696** | **+0.8495** | +0.6629 | +0.1701 | 9.39 | 2.879 s |

## Notice the Classic Overfitting Trap!
On `symbolic_law` (noisy dev points, out-of-range test extrapolation), naive greedy keep-or-revert climbs dev to `0.912` while crashing out-of-range test score from `0.326 → 0.104` (**overfit gap `+0.8079`**)! That is why `flybench` tracks **both** `meta_holdout_gain` and `overfit_gap`.

## Submit a Better Meta-Search Loop
1. Fork this repo and edit **only** `flybench/search_strategy.py`.
2. Run `python3 -m unittest discover -s tests -v && python3 -m flybench.meta_eval --strict --compare`.
3. Open a PR with your `results.tsv` row.
