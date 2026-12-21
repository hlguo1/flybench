"""THE ONE MUTABLE META-RSI FILE for flybench.

Round 4 Exp 01: Rotated-fold racing (eliminates fixed Fold-0 gatekeeping on
cross-domain tasks like byte_codec) + median-excess variance selection +
3-phase scout/QD/bloat-prune polish + optimism-scaled parsimony.
"""

from __future__ import annotations

import math
import random
from typing import Any


def _mean_std(vals: list[float]) -> tuple[float, float]:
    m = sum(vals) / max(1, len(vals))
    var = sum((v - m) ** 2 for v in vals) / max(1, len(vals))
    return m, math.sqrt(var)


def _cell_score(f_mean: float, f_std: float) -> float:
    return f_mean - 0.15 * f_std


def run_search(env: Any, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    ops = env.operator_names
    refine_ops = [op for op in ops if op != "structural_jump"] or ops
    # archive[beh] = (cell_sc, f_mean, f_std, folds, comp, cand)
    archive: dict[tuple[int, int], tuple[float, float, float, tuple[float, float, float], float, dict[str, Any]]] = {}
    # band_simplest[band] = (cell_sc, f_mean, f_std, folds, comp, cand)
    band_simplest: dict[int, tuple[float, float, float, tuple[float, float, float], float, dict[str, Any]]] = {}
    seen: set[str] = set()
    cv_reserve = 5.5
    polish_start = 17.0
    best_fold = [-1e9, -1e9, -1e9]
    step_idx = 0

    def _pick_parent(elites: list[tuple[float, float, float, tuple[float, float, float], float, dict[str, Any]]], uniform_prob: float = 0.60) -> dict[str, Any]:
        if len(elites) >= 2 and rng.random() >= uniform_prob:
            a, b = rng.sample(elites, 2)
            return a[5] if (a[0] > b[0] or (abs(a[0] - b[0]) <= 1e-9 and a[4] < b[4])) else b[5]
        return rng.choice(elites)[5]

    def _eval_raced(cand: dict[str, Any], force_full: bool = False) -> bool:
        nonlocal step_idx
        if env.budget_remaining < (1.0 / 3.0) + 1e-6:
            return False
        f0 = step_idx % 3
        f1 = (step_idx + 1) % 3
        f2 = (step_idx + 2) % 3
        step_idx += 1

        r0 = env.evaluate_dev_fold(cand, f0, num_folds=3)
        s0 = r0["score"]
        comp = r0["complexity"]
        beh = r0["behavior"]
        seen.add(r0["key"])
        prev = archive.get(beh)

        margin_0 = 0.050
        margin_01 = 0.035

        if not force_full and prev is not None:
            if s0 < prev[3][f0] - margin_0 and not (comp < prev[4] and s0 >= best_fold[f0] - 0.12):
                return False
        if env.budget_remaining < (1.0 / 3.0) + 1e-6:
            return False

        r1 = env.evaluate_dev_fold(cand, f1, num_folds=3)
        s1 = r1["score"]
        s01 = 0.5 * (s0 + s1)
        if not force_full and prev is not None:
            prev_01 = 0.5 * (prev[3][f0] + prev[3][f1])
            best_01 = 0.5 * (best_fold[f0] + best_fold[f1])
            if s01 < prev_01 - margin_01 and not (comp < prev[4] and s01 >= best_01 - 0.10):
                return False
        if env.budget_remaining < (1.0 / 3.0) + 1e-6:
            return False

        r2 = env.evaluate_dev_fold(cand, f2, num_folds=3)
        s2 = r2["score"]
        # Store canonical (fold0, fold1, fold2) order for apples-to-apples comparisons
        f_list = [0.0, 0.0, 0.0]
        f_list[f0] = s0
        f_list[f1] = s1
        f_list[f2] = s2
        folds = (f_list[0], f_list[1], f_list[2])
        f_mean, f_std = _mean_std(f_list)
        c_sc = _cell_score(f_mean, f_std)
        for fi in range(3):
            if f_list[fi] > best_fold[fi]:
                best_fold[fi] = f_list[fi]

        rec = (c_sc, f_mean, f_std, folds, comp, cand)
        if prev is None or c_sc > prev[0] + 1e-9 or (abs(c_sc - prev[0]) <= 1e-9 and comp < prev[4]):
            archive[beh] = rec
        band = int(f_mean * 20.0)
        p_band = band_simplest.get(band)
        if p_band is None or comp < p_band[4] - 1e-9 or (abs(comp - p_band[4]) <= 1e-9 and c_sc > p_band[0]):
            band_simplest[band] = rec
        return True

    # Phase 1: Baseline + diverse random scouting (novel cells auto-promote)
    _eval_raced(env.baseline_candidate(), force_full=True)
    for _ in range(10):
        if env.budget_remaining <= cv_reserve + 1.0:
            break
        cand = env.random_candidate(rng)
        for _ in range(3):
            if env.candidate_key(cand) not in seen:
                break
            cand = env.random_candidate(rng)
        _eval_raced(cand, force_full=False)

    # Phase 2: Balanced QD MAP-Elites exploration + crossover
    while env.budget_remaining > polish_start:
        elites = list(archive.values())
        if len(elites) >= 2 and rng.random() < 0.35:
            p1 = _pick_parent(elites, uniform_prob=0.60)
            p2 = _pick_parent(elites, uniform_prob=0.60)
            cand = env.crossover(p1, p2, rng)
            if rng.random() < 0.65:
                cand = env.mutate(cand, rng.choice(ops), rng)
        else:
            parent = _pick_parent(elites, uniform_prob=0.60)
            cand = env.mutate(parent, rng.choice(ops), rng)
        for _ in range(3):
            if env.candidate_key(cand) not in seen:
                break
            parent = _pick_parent(elites, uniform_prob=0.60)
            cand = env.mutate(parent, rng.choice(ops), rng)
        _eval_raced(cand, force_full=False)

    # Phase 3: Focused local polish on top-3 CV elites + top-2 simplest near-best
    prune_ops = [op for op in ops if op in ("hoist_prune", "prune_simplify", "drop_term", "drop_stage")]
    while env.budget_remaining >= cv_reserve + 1.0:
        ranked_now = sorted(archive.values(), key=lambda item: (item[0], -item[4]), reverse=True)
        max_fm = max(item[1] for item in ranked_now)
        near_simple = sorted(
            [item for item in band_simplest.values() if item[1] >= max_fm - 0.10],
            key=lambda item: (item[4], -item[0]),
        )
        focus: list[tuple[float, float, float, tuple[float, float, float], float, dict[str, Any]]] = []
        fkeys: set[str] = set()
        for item in ranked_now[:3] + near_simple[:2]:
            k = env.candidate_key(item[5])
            if k not in fkeys:
                fkeys.add(k)
                focus.append(item)
        if not focus:
            focus = ranked_now[:3]

        chosen_ops = refine_ops if rng.random() < 0.85 else ops
        def _pick_pol_op() -> str:
            if prune_ops and rng.random() < 0.18:
                return rng.choice(prune_ops)
            return rng.choice(chosen_ops)

        if len(focus) >= 2 and rng.random() < 0.30:
            p1, p2 = rng.sample(focus, 2)
            cand = env.crossover(p1[5], p2[5], rng)
            if rng.random() < 0.70:
                cand = env.mutate(cand, _pick_pol_op(), rng)
        else:
            parent = rng.choice(focus)[5]
            cand = env.mutate(parent, _pick_pol_op(), rng)
        for _ in range(3):
            if env.candidate_key(cand) not in seen:
                break
            parent = rng.choice(focus)[5]
            cand = env.mutate(parent, _pick_pol_op(), rng)
        _eval_raced(cand, force_full=False)

    # Phase 4: In-sample optimism-calibrated final selection
    ranked = sorted(archive.values(), key=lambda item: (item[0], -item[4]), reverse=True)
    max_f_mean = max(item[1] for item in ranked)
    pareto_near = [item for item in band_simplest.values() if item[1] >= max_f_mean - 0.12]
    pareto_near.sort(key=lambda item: (item[4], -item[0]))

    pool: list[tuple[float, float, float, tuple[float, float, float], float, dict[str, Any]]] = []
    pool_keys: set[str] = set()
    for item in ranked[:3] + pareto_near[:3]:
        k = env.candidate_key(item[5])
        if k not in pool_keys:
            pool_keys.add(k)
            pool.append(item)

    evaluated_pool: list[tuple[float, float, float, float, dict[str, Any]]] = []
    for _, f_mean, f_std, _, comp, cand in pool:
        if env.budget_remaining < 1.0 + 1e-6:
            break
        dev_sc = env.evaluate_dev(cand)["score"]
        opt_i = max(0.0, dev_sc - f_mean)
        evaluated_pool.append((f_mean, f_std, opt_i, comp, cand))

    if not evaluated_pool:
        return ranked[0][5]

    mean_opt = sum(item[2] for item in evaluated_pool) / len(evaluated_pool)
    var_w = 0.20 + 1.5 * mean_opt
    comp_w = 0.004 + 3.2 * mean_opt
    f_stds = sorted(item[1] for item in evaluated_pool)
    med_std = f_stds[len(f_stds) // 2]

    max_comp = max(item[3] for item in evaluated_pool)
    min_comp = min(item[3] for item in evaluated_pool)
    comp_span = max(1e-6, max_comp - min_comp)

    best_cand = evaluated_pool[0][4]
    best_adj = -1e9
    for f_mean, f_std, opt_i, comp, cand in evaluated_pool:
        norm_comp = (comp - min_comp) / comp_span
        excess_std = max(0.0, f_std - med_std)
        adj = f_mean - var_w * f_std - 0.55 * excess_std - 1.5 * opt_i - comp_w * norm_comp
        if adj > best_adj:
            best_adj = adj
            best_cand = cand

    return best_cand
