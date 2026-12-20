"""THE ONE MUTABLE META-RSI FILE for flybench.

Exp 03: MAP-Elites QD + crossover + task-agnostic split-dev CV gate & parsimony selection.
"""

from __future__ import annotations

import math
import random
from typing import Any


def _mean_std(vals: list[float]) -> tuple[float, float]:
    m = sum(vals) / max(1, len(vals))
    var = sum((v - m) ** 2 for v in vals) / max(1, len(vals))
    return m, math.sqrt(var)


def run_search(env: Any, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    ops = env.operator_names
    archive: dict[tuple[int, int], tuple[float, float, dict[str, Any]]] = {}
    seen: set[str] = set()
    cv_reserve = 8.0

    def _record(cand: dict[str, Any]) -> None:
        res = env.evaluate_dev(cand)
        sc = res["score"]
        comp = res["complexity"]
        beh = res["behavior"]
        seen.add(res["key"])
        prev = archive.get(beh)
        if prev is None or sc > prev[0] + 1e-9 or (abs(sc - prev[0]) <= 1e-9 and comp < prev[1]):
            archive[beh] = (sc, comp, cand)

    # Phase 1: Baseline + diverse random scouting
    _record(env.baseline_candidate())
    for _ in range(10):
        if env.budget_remaining <= cv_reserve + 1.0:
            break
        cand = env.random_candidate(rng)
        for _ in range(3):
            if env.candidate_key(cand) not in seen:
                break
            cand = env.random_candidate(rng)
        _record(cand)

    # Phase 2: MAP-Elites mutation + cross-cell crossover
    while env.budget_remaining >= cv_reserve + 1.0:
        elites = list(archive.values())
        if len(elites) >= 2 and rng.random() < 0.30:
            p1, p2 = rng.sample(elites, 2)
            cand = env.crossover(p1[2], p2[2], rng)
            if rng.random() < 0.65:
                cand = env.mutate(cand, rng.choice(ops), rng)
        else:
            parent = rng.choice(elites)[2]
            cand = env.mutate(parent, rng.choice(ops), rng)
        for _ in range(3):
            if env.candidate_key(cand) not in seen:
                break
            parent = rng.choice(elites)[2]
            cand = env.mutate(parent, rng.choice(ops), rng)
        _record(cand)

    # Phase 3: Task-agnostic 3-fold CV + variance & parsimony selection across top diverse elites
    ranked = sorted(archive.values(), key=lambda item: (item[0], -item[1]), reverse=True)
    # Include both highest-scoring elites and compact contenders near the top
    max_dev = ranked[0][0]
    near_top = [item for item in ranked if item[0] >= max_dev - 0.12]
    compact_sorted = sorted(near_top, key=lambda item: (item[1], -item[0]))
    pool: list[tuple[float, float, dict[str, Any]]] = []
    pool_keys: set[str] = set()
    for item in ranked[:5] + compact_sorted[:4]:
        k = env.candidate_key(item[2])
        if k not in pool_keys:
            pool_keys.add(k)
            pool.append(item)

    max_comp = max((item[1] for item in pool), default=1.0)
    min_comp = min((item[1] for item in pool), default=0.0)
    comp_span = max(1e-6, max_comp - min_comp)

    best_cand = ranked[0][2]
    best_adj = -1e9
    for dev_sc, comp, cand in pool:
        if env.budget_remaining < 1.0 - 1e-9:
            break
        f_scores = [env.evaluate_dev_fold(cand, fi, num_folds=3)["score"] for fi in range(3)]
        f_mean, f_std = _mean_std(f_scores)
        norm_comp = (comp - min_comp) / comp_span
        adj = f_mean - 0.35 * f_std - 0.03 * norm_comp
        if adj > best_adj:
            best_adj = adj
            best_cand = cand

    return best_cand
