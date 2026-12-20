# PROGRAM.md — Meta-RSI Hill-Climbing Rules for `flybench`

`flybench` is a **fruit-fly CPU benchmark suite** for evolving self-improving search algorithms themselves (second-order recursive self-improvement) in seconds on a laptop.

## Editable Surface
- **Mutable (meta-RSI loop):** `flybench/search_strategy.py` ONLY.
- **Frozen (DO NOT EDIT):** `flybench/tasks/*`, `flybench/meta_eval.py`, `tests/test_flybench.py`.

## Hard Rules (enforced by `python3 -m flybench.meta_eval --strict`)
- Pure Python 3.10+ stdlib only.
- AST guard clean (no imports of `flybench.tasks`/`meta_eval`, no private attribute access, no file I/O, no `getattr`/`eval`/`exec`).
- Fixed budget: `60.0` evaluation units per `(task, seed)`:
  - `env.evaluate_dev(cand)` costs `1.0` unit.
  - `env.evaluate_dev_fold(cand, fold_idx, num_folds=3)` costs `1/3` unit.
- Total wall-clock time `<= 30.0s` across all 6 tasks × 3 seeds.

## Primary Objective
Maximize **`meta_dev_gain`** (mean normalized test gain across the 4 Meta-Dev tasks: `prompt_guard`, `micro_compress`, `code_retrieve`, `symbolic_law`).

Audit two anti-cheating / generalization signals on every run:
1. **`meta_holdout_gain`** across the **2 unseen Meta-Holdout tasks** (`html_extract`, `job_schedule`).
2. **`mean_overfit_gap`** (`mean_dev - mean_test`, lower is better!).

## The Keep-or-Revert Loop
1. Propose one algorithmic improvement to `flybench/search_strategy.py` (e.g., tabu memory, UCB1 operator bandits, MAP-Elites quality-diversity, crossover, split-dev CV gating, parsimony regularization, adaptive schedules, novelty restarts).
2. Run `python3 -m flybench.meta_eval --strict`.
3. Log every attempt (kept or discarded) to `results.tsv`.
4. Commit improvements on a branch; revert regressions with `git checkout -- flybench/search_strategy.py`.
