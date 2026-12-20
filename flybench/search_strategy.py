"""THE ONE MUTABLE META-RSI FILE for flybench.

Exp 06: Pure MAP-Elites QD + crossover + Pareto-simplest band shelf +
smooth noise-proportional 3-fold CV & parsimony selection gate (cv_reserve=8.0).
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
    band_simplest: dict[int, tuple[float, float, dict[str, Any]]] = {}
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
        band = int(sc * 20.0)
        p_band = band_simplest.get(band)
        if p_band is None or comp < p_band[1] - 1e-9 or (abs(comp - p_band[1]) <= 1e-9 and sc > p_band[0]):
            band_simplest[band] = (sc, comp, cand)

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

    # Phase 2: Pure MAP-Elites mutation + cross-cell crossover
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

    # Phase 3: Smooth noise-proportional 3-fold CV + parsimony gate
    ranked = sorted(archive.values(), key=lambda item: (item[0], -item[1]), reverse=True)
    max_dev = ranked[0][0]
    pareto_near = [item for item in band_simplest.values() if item[0] >= max_dev - 0.14]
    pareto_near.sort(key=lambda item: (item[1], -item[0]))

    pool: list[tuple[float, float, dict[str, Any]]] = []
    pool_keys: set[str] = set()
    for item in ranked[:4] + pareto_near[:4]:
        k = env.candidate_key(item[2])
        if k not in pool_keys:
            pool_keys.add(k)
            pool.append(item)

    evaluated_pool: list[tuple[float, float, float, float, dict[str, Any]]] = []
    for dev_sc, comp, cand in pool:
        if env.budget_remaining < 1.0 - 1e-9:
            break
        f_scores = [env.evaluate_dev_fold(cand, fi, num_folds=3)["score"] for fi in range(3)]
        f_mean, f_std = _mean_std(f_scores)
        evaluated_pool.append((f_mean, f_std, dev_sc, comp, cand))

    if not evaluated_pool:
        return ranked[0][2]

    # Smooth noise-proportional regularization (no hard magic cliff)
    mean_noise = sum(item[1] for item in evaluated_pool) / len(evaluated_pool)
    var_w = 0.25 + 4.0 * mean_noise
    comp_w = 0.005 + 1.4 * mean_noise

    max_comp = max(item[3] for item in evaluated_pool)
    min_comp = min(item[3] for item in evaluated_pool)
    comp_span = max(1e-6, max_comp - min_comp)

    best_cand = evaluated_pool[0][4]
    best_adj = -1e9
    for f_mean, f_std, dev_sc, comp, cand in evaluated_pool:
        norm_comp = (comp - min_comp) / comp_span
        adj = f_mean - var_w * f_std - comp_w * norm_comp
        if adj > best_adj:
            best_adj = adj
            best_cand = cand

    return best_cand
