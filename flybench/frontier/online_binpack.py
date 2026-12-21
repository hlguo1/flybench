"""Frontier Task 1 (Meta-Dev): online_binpack — FunSearch-style 1D online bin packing.

Heavy-tailed Weibull + bimodal item streams (bin capacity 100).
Score = L1_lower_bound / bins_used (mathematically bounded strictly below 1.0 online).
"""

from __future__ import annotations

import math
import random
from typing import Any

from flybench.frontier.expr_gp import (
    crossover_expr,
    eval_expr,
    expr_depth,
    expr_size,
    expr_to_str,
    mutate_expr,
    random_expr,
)
from flybench.tasks.base import BaseTask

CAP = 100
VARS = ["rem", "item", "after", "cap", "fill_ratio", "seen_mean", "open_frac"]


def _gen_stream(seed: int, n_items: int, bimodal: bool) -> list[int]:
    rng = random.Random(seed)
    items: list[int] = []
    for _ in range(n_items):
        if bimodal and rng.random() < 0.35:
            val = int(round(rng.uniform(46, 78)))
        else:
            # Weibull-like heavy tail in [3, 88]
            u = max(1e-6, min(0.999999, rng.random()))
            raw = 36.0 * ((-math.log(1.0 - u)) ** (1.0 / 2.2))
            val = int(round(raw))
        items.append(max(3, min(CAP - 1, val)))
    return items


_DEV_STREAMS = [_gen_stream(3100 + i, 160, bimodal=(i == 1)) for i in range(3)]
_TEST_STREAMS = [_gen_stream(3200 + i, 220, bimodal=(i % 2 == 1)) for i in range(4)]


def _pack_stream(stream: list[int], tree: Any) -> tuple[int, float]:
    bins_rem: list[int] = []
    seen_sum = 0.0
    n_items = len(stream)
    for idx, item in enumerate(stream):
        seen_sum += item
        seen_mean = seen_sum / (idx + 1)
        open_frac = len(bins_rem) / max(1.0, idx + 1.0)
        best_idx = -1
        best_val = -1e18
        for bi, rem in enumerate(bins_rem):
            if rem >= item:
                after = rem - item
                env = {
                    "rem": float(rem) / CAP,
                    "item": float(item) / CAP,
                    "after": float(after) / CAP,
                    "cap": 1.0,
                    "fill_ratio": float(CAP - rem) / CAP,
                    "seen_mean": seen_mean / CAP,
                    "open_frac": open_frac,
                }
                val = eval_expr(tree, env)
                if val > best_val:
                    best_val = val
                    best_idx = bi
        if best_idx >= 0:
            bins_rem[best_idx] -= item
            assert bins_rem[best_idx] >= 0, "Bin capacity exceeded!"
        else:
            bins_rem.append(CAP - item)
            assert bins_rem[-1] >= 0, "Item exceeds bin capacity!"

    total_used = sum(CAP - r for r in bins_rem)
    assert total_used == sum(stream), "Not every item was packed exactly once!"
    assert len(bins_rem) <= n_items
    l1_lb = math.ceil(sum(stream) / float(CAP))
    return len(bins_rem), min(0.9999, l1_lb / max(1.0, float(len(bins_rem))))


def best_fit_score(split: str = "test") -> float:
    streams = _TEST_STREAMS if split == "test" else _DEV_STREAMS
    bf_tree = ["neg", ["var", "rem"]]
    return sum(_pack_stream(s, bf_tree)[1] for s in streams) / len(streams)


def describe_candidate(cand: dict[str, Any]) -> str:
    return expr_to_str(cand["expr"], max_len=140)


class OnlineBinPackTask(BaseTask):
    name = "online_binpack"
    split = "meta_dev"

    def baseline_candidate(self) -> dict[str, Any]:
        # Intentionally weaker First-Fit-like proxy (prefers emptiest bin -> worse waste)
        return {"expr": ["var", "rem"]}

    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        return {"expr": random_expr(VARS, rng, max_depth=4)}

    def operators(self) -> list[str]:
        return ["subtree_mut", "point_mut", "const_tweak", "hoist_prune", "structural_jump"]

    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        return {"expr": mutate_expr(candidate["expr"], operator, VARS, rng, max_depth=6)}

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        return {"expr": crossover_expr(a["expr"], b["expr"], rng, max_depth=6)}

    def complexity(self, candidate: dict[str, Any]) -> float:
        return expr_size(candidate["expr"]) * 0.35 + expr_depth(candidate["expr"]) * 0.2

    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        sz = expr_size(candidate["expr"])
        dp = expr_depth(candidate["expr"])
        return (min(3, sz // 4), min(3, max(0, dp - 1)))

    def evaluate_dev(self, candidate: dict[str, Any], fold_idx: int | None = None, num_folds: int = 3) -> float:
        streams = _DEV_STREAMS if fold_idx is None else [_DEV_STREAMS[fold_idx % len(_DEV_STREAMS)]]
        return sum(_pack_stream(s, candidate["expr"])[1] for s in streams) / len(streams)

    def evaluate_test(self, candidate: dict[str, Any]) -> float:
        return sum(_pack_stream(s, candidate["expr"])[1] for s in _TEST_STREAMS) / len(_TEST_STREAMS)
