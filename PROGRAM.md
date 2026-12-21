# PROGRAM.md — Meta-RSI Hill-Climbing Rules for `flybench` (v2)

`flybench` is a **fruit-fly CPU benchmark suite** for evolving self-improving search algorithms themselves (second-order recursive self-improvement) in ~12 seconds on a laptop.

## Editable Surface
- **Mutable (meta-RSI loop):** `flybench/search_strategy.py` ONLY.
- **Frozen (DO NOT EDIT during hill climbing):** `flybench/tasks/*`, `flybench/meta_eval.py`, `tests/test_flybench.py`.

## Hard Rules (enforced by `python3 -m flybench.meta_eval --strict`)
- Pure Python 3.10+ stdlib only.
- AST guard clean (no imports of `flybench.tasks`/`meta_eval`, no private attribute access, no file I/O, no `getattr`/`eval`/`exec`).
- Fixed budget: `60.0` evaluation units per `(task, seed)`:
  - `env.evaluate_dev(cand)` costs `1.0` unit.
  - `env.evaluate_dev_fold(cand, fold_idx, num_folds=3)` costs `1/3` unit.
- Total wall-clock time `<= 30.0s` across all **10 tasks × 5 seeds** (`(11, 22, 33, 44, 55)`).

## Primary Objective
Maximize **`meta_dev_gain`** (mean normalized test gain across the 6 Meta-Dev tasks: `prompt_guard`, `micro_compress`, `code_retrieve`, `symbolic_law`, `cache_evict`, `log_anomaly`).

Audit three anti-cheating / generalization signals on every Arena run (`--compare`):
1. **`meta_holdout_gain`** across the **4 unseen Meta-Holdout tasks** (`html_extract`, `job_schedule`, `route_pack`, `vec_quant`).
2. **`mean_overfit_gap`** (`mean_dev - mean_test`, lower is better!).
3. **`win_rate_vs_greedy`** and bootstrap 95% CI against all **5 Arena baselines** (`random_search`, `greedy_karpathy`, `simulated_annealing`, `island_ga`, `map_elites_raw`).

## The Keep-or-Revert Loop
1. Propose one algorithmic improvement to `flybench/search_strategy.py` (e.g., fold racing, optimism calibration, MAP-Elites quality-diversity, crossover, multi-phase polish, novelty restarts, surrogate models).
2. Run `python3 -m flybench.meta_eval --strict` (or `python3 scripts/hillclimb.py --exp ... --status ... --note ...`).
3. Log every attempt (kept or discarded) honestly to `results.tsv` and regenerate `docs/progress.svg` with `python3 -m flybench.chart`.
4. Commit improvements on a branch; revert regressions with `git checkout -- flybench/search_strategy.py`.
5. Run `python3 -m unittest discover -s tests -v && python3 -m flybench.meta_eval --strict --compare` before opening a PR.
