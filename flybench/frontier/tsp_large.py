"""Frontier Task 5 (Meta-Holdout): tsp_large — constructive priority tree for geometric TSP.

Evolves a constructive next-city priority program over 45-node dev and 70-node
unseen test maps (clustered, ring, mixed), followed by at most 1 capped 2-opt pass
so the evolved heuristic dominates quality.
Score = min(0.999, prim_mst_lb / tour_len) — strictly below 1.0 (MST <= OPT).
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

VARS = ["d_cur", "d_start", "d_cent", "min_nbr", "angle_diff", "progress"]


def _prim_mst(dist: list[list[float]]) -> float:
    n = len(dist)
    used = [False] * n
    best = [1e18] * n
    best[0] = 0.0
    total = 0.0
    for _ in range(n):
        u = -1
        bd = 1e18
        for i in range(n):
            if not used[i] and best[i] < bd:
                bd = best[i]
                u = i
        used[u] = True
        total += bd
        row = dist[u]
        for v in range(n):
            if not used[v] and row[v] < best[v]:
                best[v] = row[v]
    return max(1.0, total)


def _make_map(seed: int, n: int, layout: str) -> dict[str, Any]:
    rng = random.Random(seed)
    coords: list[tuple[float, float]] = []
    if layout == "clustered":
        centers = [(20.0, 22.0), (80.0, 24.0), (24.0, 78.0), (76.0, 76.0), (50.0, 50.0)]
        for i in range(n):
            cx, cy = centers[i % len(centers)]
            coords.append((max(0.0, min(100.0, cx + rng.gauss(0.0, 9.0))), max(0.0, min(100.0, cy + rng.gauss(0.0, 9.0)))))
    elif layout == "ring":
        for i in range(n):
            ang = 2.0 * math.pi * i / n + rng.gauss(0.0, 0.05)
            rad = 38.0 if i % 4 else 18.0
            rad += rng.gauss(0.0, 3.0)
            coords.append((50.0 + rad * math.cos(ang), 50.0 + rad * math.sin(ang)))
    else:
        for i in range(n):
            if i < n // 2:
                coords.append((rng.uniform(5.0, 95.0), rng.uniform(5.0, 95.0)))
            else:
                cx, cy = (25.0, 25.0) if i % 2 else (75.0, 75.0)
                coords.append((max(0.0, min(100.0, cx + rng.gauss(0.0, 10.0))), max(0.0, min(100.0, cy + rng.gauss(0.0, 10.0)))))

    cx = sum(x for x, _ in coords) / n
    cy = sum(y for _, y in coords) / n
    dist = [[math.hypot(coords[i][0] - coords[j][0], coords[i][1] - coords[j][1]) for j in range(n)] for i in range(n)]
    d_cent = [math.hypot(x - cx, y - cy) / 70.0 for x, y in coords]
    angles = [math.atan2(y - cy, x - cx) for x, y in coords]
    min_nbr = [min(dist[i][j] for j in range(n) if j != i) / 50.0 for i in range(n)]
    mst_lb = _prim_mst(dist)
    return {
        "n": n,
        "dist": dist,
        "d_cent": d_cent,
        "angles": angles,
        "min_nbr": min_nbr,
        "mst_lb": mst_lb,
    }


_DEV_MAPS = [
    _make_map(3901, 45, "clustered"),
    _make_map(3902, 45, "ring"),
    _make_map(3903, 45, "mixed"),
]
_TEST_MAPS = [
    _make_map(4001, 70, "clustered"),
    _make_map(4002, 70, "ring"),
    _make_map(4003, 70, "mixed"),
    _make_map(4004, 70, "clustered"),
]


def _one_pass_2opt(tour: list[int], dist: list[list[float]]) -> list[int]:
    n = len(tour)
    r = tour[:]
    for i in range(n - 1):
        a = r[i - 1]
        b = r[i]
        for j in range(i + 1, n):
            c = r[j]
            d = r[(j + 1) % n]
            if dist[a][c] + dist[b][d] + 1e-9 < dist[a][b] + dist[c][d]:
                r[i : j + 1] = reversed(r[i : j + 1])
                break
    return r


def _solve_tsp(m: dict[str, Any], cand: dict[str, Any]) -> float:
    n = m["n"]
    dist = m["dist"]
    d_cent = m["d_cent"]
    angles = m["angles"]
    min_nbr = m["min_nbr"]
    tree = cand["expr"]
    mode = int(cand["start_mode"]) % 3

    if mode == 0:
        start = 0
    elif mode == 1:
        start = max(range(n), key=lambda i: d_cent[i])
    else:
        start = min(range(n), key=lambda i: d_cent[i])

    unvisited = set(range(n))
    unvisited.remove(start)
    tour = [start]
    cur = start
    step = 0

    while unvisited:
        step += 1
        prog = step / float(n)
        d_cur_row = dist[cur]
        d_st_row = dist[start]
        ang_cur = angles[cur]
        best_j = -1
        best_sc = -1e18
        for j in unvisited:
            ad = abs(angles[j] - ang_cur)
            if ad > math.pi:
                ad = 2.0 * math.pi - ad
            env = {
                "d_cur": d_cur_row[j] / 50.0,
                "d_start": d_st_row[j] / 50.0,
                "d_cent": d_cent[j],
                "min_nbr": min_nbr[j],
                "angle_diff": ad / math.pi,
                "progress": prog,
            }
            sc = eval_expr(tree, env)
            if sc > best_sc:
                best_sc = sc
                best_j = j
        tour.append(best_j)
        unvisited.remove(best_j)
        cur = best_j

    tour = _one_pass_2opt(tour, dist)
    assert len(tour) == n and set(tour) == set(range(n)), "Invalid Hamiltonian tour!"

    length = sum(dist[tour[i]][tour[(i + 1) % n]] for i in range(n))
    return min(0.999, m["mst_lb"] / max(1e-6, length))


def describe_candidate(cand: dict[str, Any]) -> str:
    return f"start={cand['start_mode']} | {expr_to_str(cand['expr'], 125)}"


class TspLargeTask(BaseTask):
    name = "tsp_large"
    split = "meta_holdout"

    def baseline_candidate(self) -> dict[str, Any]:
        # Intentionally weak baseline (centroid-biased instead of nearest-neighbor)
        return {"expr": ["-", ["var", "d_cent"], ["*", ["const", 0.3], ["var", "d_cur"]]], "start_mode": 0}

    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        return {"expr": random_expr(VARS, rng, max_depth=4), "start_mode": rng.randint(0, 2)}

    def operators(self) -> list[str]:
        return ["subtree_mut", "point_mut", "const_tweak", "hoist_prune", "structural_jump"]

    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        mode = int(candidate["start_mode"])
        if operator in ("point_mut", "structural_jump") and rng.random() < 0.35:
            mode = rng.randint(0, 2)
        return {"expr": mutate_expr(candidate["expr"], operator, VARS, rng, max_depth=6), "start_mode": mode}

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        return {
            "expr": crossover_expr(a["expr"], b["expr"], rng, max_depth=6),
            "start_mode": a["start_mode"] if rng.random() < 0.5 else b["start_mode"],
        }

    def complexity(self, candidate: dict[str, Any]) -> float:
        return expr_size(candidate["expr"]) * 0.35 + expr_depth(candidate["expr"]) * 0.20

    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        sz = expr_size(candidate["expr"])
        return (min(3, sz // 4), int(candidate["start_mode"]) % 3)

    def evaluate_dev(self, candidate: dict[str, Any], fold_idx: int | None = None, num_folds: int = 3) -> float:
        maps = _DEV_MAPS if fold_idx is None else [_DEV_MAPS[fold_idx % len(_DEV_MAPS)]]
        return sum(_solve_tsp(m, candidate) for m in maps) / len(maps)

    def evaluate_test(self, candidate: dict[str, Any]) -> float:
        return sum(_solve_tsp(m, candidate) for m in _TEST_MAPS) / len(_TEST_MAPS)
