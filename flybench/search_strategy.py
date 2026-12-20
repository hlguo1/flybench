"""THE ONE MUTABLE META-RSI FILE for flybench.

Baseline v0: Canonical Karpathy Greedy Keep-or-Revert Hill Climber.
Given a budget-enforced TaskEnv, propose one mutation per step, keep if dev score
strictly improves, otherwise revert.
"""

from __future__ import annotations

import random
from typing import Any


def run_search(env: Any, seed: int) -> dict[str, Any]:
    """Run an autonomous search loop within env.budget_evals and return the best candidate."""
    rng = random.Random(seed)
    ops = env.operator_names

    best_cand = env.baseline_candidate()
    best_score = env.evaluate_dev(best_cand)["score"]

    while env.budget_remaining >= 1.0:
        op = rng.choice(ops)
        cand = env.mutate(best_cand, op, rng)
        res = env.evaluate_dev(cand)
        if res["score"] > best_score:
            best_cand = cand
            best_score = res["score"]

    return best_cand
