"""Meta-Holdout Task 9: route_pack — 2D capacitated vehicle routing with strict tour/capacity invariants."""

from __future__ import annotations

import math
import random
from typing import Any

from flybench.tasks.base import BaseTask


def _make_vrp(seed: int, n_nodes: int, cap: int, clustered: bool) -> dict[str, Any]:
    rng = random.Random(seed)
    depot = (50.0, 50.0)
    coords = [depot]
    demands = [0]
    centers = [(20.0, 20.0), (80.0, 22.0), (22.0, 82.0), (78.0, 78.0)]
    for i in range(n_nodes):
        if clustered:
            cx, cy = centers[i % len(centers)]
            x = max(0.0, min(100.0, cx + rng.gauss(0.0, 10.0)))
            y = max(0.0, min(100.0, cy + rng.gauss(0.0, 10.0)))
        else:
            x = rng.uniform(5.0, 95.0)
            y = rng.uniform(5.0, 95.0)
        coords.append((x, y))
        demands.append(rng.randint(2, 6))
    dist = [
        [math.hypot(coords[i][0] - coords[j][0], coords[i][1] - coords[j][1]) for j in range(n_nodes + 1)]
        for i in range(n_nodes + 1)
    ]
    # Simple radial lower bound for normalized score
    radial_sum = sum(dist[0][i] for i in range(1, n_nodes + 1))
    lb = max(1.0, radial_sum * 0.42)
    return {"n": n_nodes, "cap": cap, "coords": coords, "demands": demands, "dist": dist, "lb": lb}


_DEV_MAPS = [_make_vrp(9500 + i, 16, 18, clustered=False) for i in range(3)]
_TEST_MAPS = [_make_vrp(9600 + i, 20, 18, clustered=True) for i in range(3)]


def _two_opt(route: list[int], dist: list[list[float]], iters: int) -> list[int]:
    if len(route) < 4 or iters <= 0:
        return route
    r = route[:]
    for _ in range(iters):
        improved = False
        for i in range(len(r) - 1):
            a = 0 if i == 0 else r[i - 1]
            b = r[i]
            for j in range(i + 1, len(r)):
                c = r[j]
                d = 0 if j == len(r) - 1 else r[j + 1]
                if dist[a][c] + dist[b][d] + 1e-9 < dist[a][b] + dist[c][d]:
                    r[i : j + 1] = reversed(r[i : j + 1])
                    improved = True
        if not improved:
            break
    return r


def _solve_vrp(vrp: dict[str, Any], cand: dict[str, Any]) -> float:
    n = vrp["n"]
    cap = vrp["cap"]
    dem = vrp["demands"]
    dist = vrp["dist"]
    coords = vrp["coords"]

    w_dist = float(cand["w_dist"])
    w_depot = float(cand["w_depot"])
    w_dem = float(cand["w_dem"])
    w_angle = float(cand["w_angle"])
    opt_iters = int(cand["two_opt_iters"])
    use_sweep = bool(cand["use_sweep"])

    unvisited = set(range(1, n + 1))
    routes: list[list[int]] = []
    angles = {i: math.atan2(coords[i][1] - 50.0, coords[i][0] - 50.0) for i in unvisited}

    while unvisited:
        cur = 0
        load = 0
        route: list[int] = []
        while True:
            feasible = [j for j in unvisited if load + dem[j] <= cap]
            if not feasible:
                break
            nxt = min(
                feasible,
                key=lambda j: (
                    w_dist * dist[cur][j]
                    + w_depot * (dist[j][0] - dist[cur][0])
                    - w_dem * dem[j] * 2.5
                    + (w_angle * abs(angles[j] - angles[cur]) * 12.0 if (use_sweep and cur != 0) else 0.0)
                ),
            )
            route.append(nxt)
            load += dem[nxt]
            unvisited.remove(nxt)
            cur = nxt
        assert load <= cap, "Vehicle capacity violated!"
        routes.append(_two_opt(route, dist, opt_iters))

    visited_all = [node for r in routes for node in r]
    assert len(visited_all) == n and set(visited_all) == set(range(1, n + 1)), "Tour coverage violated!"

    total = 0.0
    for r in routes:
        prev = 0
        for node in r:
            total += dist[prev][node]
            prev = node
        total += dist[prev][0]
    return min(1.0, vrp["lb"] / max(1e-6, total))


class RoutePackTask(BaseTask):
    name = "route_pack"
    split = "meta_holdout"

    def baseline_candidate(self) -> dict[str, Any]:
        return {
            "w_dist": 0.2,
            "w_depot": 1.2,
            "w_dem": -1.5,
            "w_angle": 0.0,
            "two_opt_iters": 0,
            "use_sweep": False,
        }

    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        return {
            "w_dist": round(rng.uniform(0.1, 3.5), 3),
            "w_depot": round(rng.uniform(-1.5, 2.0), 3),
            "w_dem": round(rng.uniform(-2.0, 2.0), 3),
            "w_angle": round(rng.uniform(0.0, 2.5), 3),
            "two_opt_iters": rng.choice([0, 1, 2, 4]),
            "use_sweep": rng.choice([True, False]),
        }

    def operators(self) -> list[str]:
        return ["local_tweak", "feature_toggle", "structural_jump", "prune_simplify"]

    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        c = dict(candidate)
        if operator == "local_tweak":
            for k in rng.sample(["w_dist", "w_depot", "w_dem", "w_angle"], k=2):
                c[k] = round(c[k] + rng.gauss(0.0, 0.5), 3)
            c["w_dist"] = max(0.05, min(4.5, c["w_dist"]))
            c["w_angle"] = max(0.0, min(3.5, c["w_angle"]))
        elif operator == "feature_toggle":
            if rng.random() < 0.5:
                c["use_sweep"] = not c["use_sweep"]
            else:
                c["two_opt_iters"] = rng.choice([0, 1, 2, 4])
        elif operator == "structural_jump":
            c = self.random_candidate(rng)
        elif operator == "prune_simplify":
            c["w_dem"] = 0.0
            c["w_depot"] = 0.0
            c["use_sweep"] = False
            c["two_opt_iters"] = 2
        return c

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in a}

    def complexity(self, candidate: dict[str, Any]) -> float:
        return (
            sum(1.0 for k in ["w_dist", "w_depot", "w_dem", "w_angle"] if abs(candidate[k]) > 0.05)
            + (0.5 if candidate["use_sweep"] else 0.0)
            + 0.3 * candidate["two_opt_iters"]
        )

    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        opt_bin = 0 if candidate["two_opt_iters"] == 0 else (1 if candidate["two_opt_iters"] <= 2 else 2)
        sw_bin = (1 if candidate["use_sweep"] else 0) + (2 if candidate["w_dem"] > 0.2 else 0)
        return (opt_bin, sw_bin)

    def evaluate_dev(self, candidate: dict[str, Any], fold_idx: int | None = None, num_folds: int = 3) -> float:
        maps = _DEV_MAPS if fold_idx is None else [_DEV_MAPS[fold_idx % len(_DEV_MAPS)]]
        return sum(_solve_vrp(m, candidate) for m in maps) / len(maps)

    def evaluate_test(self, candidate: dict[str, Any]) -> float:
        return sum(_solve_vrp(m, candidate) for m in _TEST_MAPS) / len(_TEST_MAPS)
