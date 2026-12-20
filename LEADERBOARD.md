# `flybench` Meta-RSI Leaderboard

All scores come from the frozen meta-evaluator (`python3 -m flybench.meta_eval --strict --compare`) across **6 CPU tasks × 3 seeds** (`budget=60.0` eval units per task-seed).

| Rank | Search Strategy | Meta-Dev Gain (4 tasks) | Meta-Holdout Gain (2 unseen) | Overall Gain | Mean Overfit Gap ↓ | Diversity | Wall Time |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `e6_smooth_noise_cv_qd` (Round-1) | **+0.6831** | +0.7806 | **+0.7156** | **+0.1119** | 12.00 | 5.048 s |
| 2 | `e3_cv_parsimony_gate` | +0.6713 | +0.7758 | +0.7061 | +0.1212 | 12.00 | 5.090 s |
| 3 | `e2_map_elites_crossover` | +0.5956 | +0.8472 | +0.6795 | +0.1596 | 12.00 | 5.717 s |
| ref | `random_search` | +0.5996 | +0.8192 | +0.6728 | +0.1557 | 12.06 | 7.381 s |
| 4 | `v0_greedy_karpathy` (baseline) | +0.5696 | **+0.8495** | +0.6629 | +0.1701 | 9.39 | 2.960 s |

## Honest Discards (Key Findings!)
- **`e1_tabu_ucb1_raw_dev`** (`meta_dev=+0.5303`, `gap=+0.1955`): Faster raw-dev optimization *accelerated overfitting* on `symbolic_law` and `prompt_guard`, proving why `flybench` scores out-of-distribution test generalization instead of dev loss.
- **`e4_ucb_bias_adaptive_cv`** (`meta_dev=+0.6011`, `gap=+0.1555`): Biased UCB parent selection reduced QD archive diversity (`12.0 → 11.33`) and hurt `symbolic_law` (`0.303 → 0.139`). Unbiased MAP-Elites won cleanly.
- **`e5_pareto_band_noise_cv`** (`meta_dev=+0.6511`, `gap=+0.1273`): `cv_reserve=10` cut slightly too much exploration budget compared to `cv_reserve=8`.

## Open Hook for Round 2
Notice the **subtle meta-holdout tradeoff**: `e6_smooth_noise_cv_qd` dominates on `meta_dev_gain` (`+0.6831` vs `+0.5696`), `overall_gain` (`+0.7156` vs `+0.6629`), and `overfit_gap` (`+0.1119` vs `+0.1701`), while `v0_greedy_karpathy` still leads slightly on the 2 unseen Meta-Holdout tasks (`+0.8495` vs `+0.7806`) because parsimony trims a couple of helpful flags (`html_extract`, `code_retrieve`). The Round-2 goal: keep `meta_dev_gain >= +0.68` while lifting `meta_holdout_gain` above `+0.85`!

## Submit a Better Meta-Search Loop
1. Fork this repo and edit **only** `flybench/search_strategy.py`.
2. Run `python3 -m unittest discover -s tests -v && python3 -m flybench.meta_eval --strict --compare`.
3. Open a PR with your `results.tsv` row.
