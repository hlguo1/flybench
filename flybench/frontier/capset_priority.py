"""Frontier Task 4 (Meta-Holdout): capset_priority — extremal combinatorics in F_3^n.

FunSearch-inspired priority function evolution for cap sets (maximum subset of
F_3^n with no 3 distinct vectors summing to 0 mod 3).
Uses a packed 2-limb base-81 lookup table so n=7 (2187 vectors) runs in ~1-2 ms!
Strictly verifies zero collinear triples (a + b + c == 0 mod 3) on every run.
"""

from __future__ import annotations

import itertools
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

VARS = ["w_nz", "c0", "c1", "c2", "sym_diff", "prefix_w", "suffix_w", "alt_sum", "pair_eq"]

# Known exact maximum cap-set sizes in F_3^n: n=5 -> 45, n=6 -> 112, n=7 -> 236
_KNOWN_MAX = {5: 45, 6: 112, 7: 236}


def _build_third_lut(k: int) -> tuple[int, list[int]]:
    vecs = list(itertools.product((0, 1, 2), repeat=k))
    size = len(vecs)
    to_idx = {v: i for i, v in enumerate(vecs)}
    lut = [0] * (size * size)
    for i, a in enumerate(vecs):
        base = i * size
        for j, b in enumerate(vecs):
            lut[base + j] = to_idx[tuple((-a[d] - b[d]) % 3 for d in range(k))]
    return size, lut


_SIZE_4, _LUT_4 = _build_third_lut(4)  # 81
_SIZE_3, _LUT_3 = _build_third_lut(3)  # 27
_SIZE_2, _LUT_2 = _build_third_lut(2)  # 9
_SIZE_1, _LUT_1 = _build_third_lut(1)  # 3

_PACK_TABLES = {
    5: (_SIZE_4, _LUT_4, _SIZE_1, _LUT_1),
    6: (_SIZE_4, _LUT_4, _SIZE_2, _LUT_2),
    7: (_SIZE_4, _LUT_4, _SIZE_3, _LUT_3),
}


def _build_view(n: int, seed: int) -> tuple[int, list[int], list[dict[str, float]]]:
    """Generate an affine/permuted coordinate view of F_3^n and precompute vector features."""
    rng = random.Random(seed)
    perm = list(range(n))
    rng.shuffle(perm)
    shift = [rng.randint(0, 2) for _ in range(n)]
    flip = [rng.choice((1, 2)) for _ in range(n)]

    lo_sz, _, _, _ = _PACK_TABLES[n]
    all_vecs = list(itertools.product((0, 1, 2), repeat=n))
    ids: list[int] = []
    feats: list[dict[str, float]] = []
    half = n // 2
    for v in all_vecs:
        # Pack canonical vector into (hi << 7) | lo so lo < 81 fits in 7 bits
        lo_id = 0
        for d in range(4):
            lo_id = lo_id * 3 + v[d]
        hi_id = 0
        for d in range(4, n):
            hi_id = hi_id * 3 + v[d]
        ids.append((hi_id << 7) | lo_id)

        # Permuted/affine view features so priority must generalize across orientations
        tv = [((v[perm[d]] * flip[d] + shift[d]) % 3) for d in range(n)]
        c0 = tv.count(0)
        c1 = tv.count(1)
        c2 = tv.count(2)
        w_nz = n - c0
        sym_diff = abs(c1 - c2)
        prefix_w = sum(1 for x in tv[:half] if x != 0)
        suffix_w = sum(1 for x in tv[half:] if x != 0)
        alt_sum = sum((1 if i % 2 == 0 else -1) * tv[i] for i in range(n))
        pair_eq = sum(1 for i in range(n - 1) if tv[i] == tv[i + 1])
        feats.append(
            {
                "w_nz": w_nz / float(n),
                "c0": c0 / float(n),
                "c1": c1 / float(n),
                "c2": c2 / float(n),
                "sym_diff": sym_diff / float(n),
                "prefix_w": prefix_w / max(1.0, float(half)),
                "suffix_w": suffix_w / max(1.0, float(n - half)),
                "alt_sum": alt_sum / float(n),
                "pair_eq": pair_eq / max(1.0, float(n - 1)),
            }
        )
    return n, ids, feats


_DEV_VIEWS = [
    _build_view(5, 3701),
    _build_view(5, 3702),
    _build_view(6, 3703),
]
_TEST_VIEWS = [
    _build_view(6, 3801),
    _build_view(6, 3802),
    _build_view(7, 3803),
]


def _construct_capset(view: tuple[int, list[int], list[dict[str, float]]], tree: Any, verify: bool = True) -> tuple[int, float]:
    n, ids, feats = view
    lo_sz, lo_lut, hi_sz, hi_lut = _PACK_TABLES[n]
    order = sorted(range(len(ids)), key=lambda i: eval_expr(tree, feats[i]), reverse=True)

    max_packed = (hi_sz << 7)
    blocked = bytearray(max_packed)
    chosen_lo: list[int] = []
    chosen_hi: list[int] = []
    chosen_set: set[int] = set()

    for idx in order:
        pid = ids[idx]
        if blocked[pid]:
            continue
        lo = pid & 127
        hi = pid >> 7
        blocked[pid] = 1
        # Mark every third vector (-pid - prev) mod 3 forbidden in O(1) per chosen item
        for cl, ch in zip(chosen_lo, chosen_hi):
            t_lo = lo_lut[lo * lo_sz + cl]
            t_hi = hi_lut[hi * hi_sz + ch]
            blocked[(t_hi << 7) | t_lo] = 1
        chosen_lo.append(lo)
        chosen_hi.append(hi)
        chosen_set.add(pid)

    if verify:
        # Strict collinearity invariant check: no 3 distinct chosen vectors sum to 0 mod 3
        m = len(chosen_lo)
        for i in range(m):
            lo_i = chosen_lo[i] * lo_sz
            hi_i = chosen_hi[i] * hi_sz
            for j in range(i + 1, m):
                t_pid = (hi_lut[hi_i + chosen_hi[j]] << 7) | lo_lut[lo_i + chosen_lo[j]]
                assert t_pid not in chosen_set, "Cap-set violated: 3 collinear vectors found!"

    size = len(chosen_lo)
    return size, min(1.0, size / float(_KNOWN_MAX[n]))


def describe_candidate(cand: dict[str, Any]) -> str:
    return expr_to_str(cand["expr"], max_len=140)


class CapSetPriorityTask(BaseTask):
    name = "capset_priority"
    split = "meta_holdout"

    def baseline_candidate(self) -> dict[str, Any]:
        # Naive baseline favoring high symmetry difference / low nonzero weight
        return {"expr": ["-", ["var", "sym_diff"], ["var", "c0"]]}

    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        return {"expr": random_expr(VARS, rng, max_depth=4)}

    def operators(self) -> list[str]:
        return ["subtree_mut", "point_mut", "const_tweak", "hoist_prune", "structural_jump"]

    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        return {"expr": mutate_expr(candidate["expr"], operator, VARS, rng, max_depth=6)}

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        return {"expr": crossover_expr(a["expr"], b["expr"], rng, max_depth=6)}

    def complexity(self, candidate: dict[str, Any]) -> float:
        return expr_size(candidate["expr"]) * 0.35 + expr_depth(candidate["expr"]) * 0.20

    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        sz = expr_size(candidate["expr"])
        dp = expr_depth(candidate["expr"])
        return (min(3, sz // 4), min(3, max(0, dp - 1)))

    def evaluate_dev(self, candidate: dict[str, Any], fold_idx: int | None = None, num_folds: int = 3) -> float:
        views = _DEV_VIEWS if fold_idx is None else [_DEV_VIEWS[fold_idx % len(_DEV_VIEWS)]]
        return sum(_construct_capset(v, candidate["expr"], verify=True)[1] for v in views) / len(views)

    def evaluate_test(self, candidate: dict[str, Any]) -> float:
        return sum(_construct_capset(v, candidate["expr"], verify=True)[1] for v in _TEST_VIEWS) / len(_TEST_VIEWS)
