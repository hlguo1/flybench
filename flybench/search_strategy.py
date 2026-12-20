"""THE ONE MUTABLE META-RSI FILE for flybench.

Exp 02: Multi-start scouting + MAP-Elites quality-diversity archive + crossover.
"""

from __future__ import annotations

import random
from typing import Any


def run_search(env: Any, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    ops = env.operator_names
    archive: dict[tuple[int, int], tuple[float, float, dict[str, Any]]] = {}
    seen: set[str] = set()

    def _record(cand: dict[str, Any]) -> tuple[float, bool]:
        res = env.evaluate_dev(cand)
        sc = res["score"]
        comp = res["complexity"]
        beh = res["behavior"]
        seen.add(res["key"])
        prev = archive.get(beh)
        if prev is None or sc > prev[0] + 1e-9 or (abs(sc - prev[0]) <= 1e-9 and comp < prev[1]):
            archive[beh] = (sc, comp, cand)
            return sc, True
        return sc, False

    # Phase 1: Baseline + diverse random scouting
    _record(env.baseline_candidate())
    scout_n = 12
    for _ in range(scout_n):
        if env.budget_remaining < 1.0:
            break
        cand = env.random_candidate(rng)
        for _ in range(3):
            if env.candidate_key(cand) not in seen:
                break
            cand = env.random_candidate(rng)
        _record(cand)

    # Phase 2: MAP-Elites mutation + cross-cell crossover
    while env.budget_remaining >= 1.0:
        elites = list(archive.values())
        if len(elites) >= 2 and rng.random() < 0.30:
            p1, p2 = rng.sample(elites, 2)
            cand = env.crossover(p1[2], p2[2], rng)
            if rng.random() < 0.65:
                cand = env.mutate(cand, rng.choice(ops), rng)
        else:
            parent = rng.choice(elites)[2]
            op = rng.choice(ops)
            cand = env.mutate(parent, op, rng)
        for _ in range(3):
            if env.candidate_key(cand) not in seen:
                break
            parent = rng.choice(elites)[2]
            cand = env.mutate(parent, rng.choice(ops), rng)
        _record(cand)

    # Select best raw dev elite (ties broken by lower complexity)
    best = max(archive.values(), key=lambda item: (item[0], -item[1]))
    return best[2]
