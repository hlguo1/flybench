"""Frontier Task 3 (Meta-Dev): chaos_forecast — non-stationary chaotic time-series forecasting.

Delayed nonlinear coupled dynamics + seasonal wave + mid-stream regime shift +
irreducible Gaussian observation noise (sigma=0.22).
Score = 1 / (1 + rmse / std_y), strictly bounded below 1.0 by noise & chaos.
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

VARS = ["x_t", "x_t1", "x_t2", "ewma_f", "ewma_s", "trend", "vol", "sin_t", "cos_t"]


def _gen_series(seed: int, n: int, shift_amp: float) -> list[float]:
    rng = random.Random(seed)
    s = [0.2, -0.3, 0.45]
    y_prev = 0.1
    for t in range(3, n + 3):
        x1, x2 = s[-1], s[-2]
        # Coupled Henon-inspired bounded nonlinear map + seasonal wave + regime shift
        regime = shift_amp if t > (n // 2) else 0.0
        x_clean = (
            0.52 * x1
            - 0.34 * x2
            + 0.48 * math.tanh(1.6 * x1 - 0.7 * y_prev)
            + 0.35 * math.sin(0.24 * t + regime)
            + 0.18 * math.cos(0.11 * t)
            + 0.20 * regime
        )
        y_prev = math.sin(1.2 * x1 + 0.5 * y_prev)
        obs = max(-4.0, min(4.0, x_clean + rng.gauss(0.0, 0.22)))
        s.append(obs)
    return s


_DEV_SERIES = [_gen_series(3500 + i, 160, shift_amp=0.35 + 0.1 * i) for i in range(3)]
_TEST_SERIES = [_gen_series(3600 + i, 200, shift_amp=0.55 + 0.12 * i) for i in range(4)]


def _eval_series(series: list[float], cand: dict[str, Any]) -> float:
    tree = cand["expr"]
    af = float(cand["alpha_fast"])
    aslow = float(cand["alpha_slow"])
    ew_f = series[2]
    ew_s = series[2]
    vol = 0.5
    preds: list[float] = []
    targets: list[float] = []
    for t in range(2, len(series) - 1):
        x0, x1, x2 = series[t], series[t - 1], series[t - 2]
        ew_f = (1.0 - af) * ew_f + af * x0
        ew_s = (1.0 - aslow) * ew_s + aslow * x0
        trend = ew_f - ew_s
        vol = 0.85 * vol + 0.15 * abs(x0 - x1)
        env = {
            "x_t": x0,
            "x_t1": x1,
            "x_t2": x2,
            "ewma_f": ew_f,
            "ewma_s": ew_s,
            "trend": trend,
            "vol": vol,
            "sin_t": math.sin(0.24 * t),
            "cos_t": math.cos(0.24 * t),
        }
        pred = max(-5.0, min(5.0, eval_expr(tree, env)))
        preds.append(pred)
        targets.append(series[t + 1])

    mean_y = sum(targets) / len(targets)
    std_y = max(1e-3, math.sqrt(sum((y - mean_y) ** 2 for y in targets) / len(targets)))
    rmse = math.sqrt(sum((p - y) ** 2 for p, y in zip(preds, targets)) / len(targets))
    return 1.0 / (1.0 + rmse / std_y)


def describe_candidate(cand: dict[str, Any]) -> str:
    return f"af={cand['alpha_fast']:.2f}, as={cand['alpha_slow']:.2f} | {expr_to_str(cand['expr'], 120)}"


class ChaosForecastTask(BaseTask):
    name = "chaos_forecast"
    split = "meta_dev"

    def baseline_candidate(self) -> dict[str, Any]:
        # Naive slow mean persistence baseline
        return {"expr": ["var", "ewma_s"], "alpha_fast": 0.45, "alpha_slow": 0.10}

    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        return {
            "expr": random_expr(VARS, rng, max_depth=4),
            "alpha_fast": round(rng.uniform(0.25, 0.85), 3),
            "alpha_slow": round(rng.uniform(0.03, 0.30), 3),
        }

    def operators(self) -> list[str]:
        return ["subtree_mut", "point_mut", "const_tweak", "hoist_prune", "structural_jump"]

    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        c = {
            "expr": mutate_expr(candidate["expr"], operator, VARS, rng, max_depth=6),
            "alpha_fast": float(candidate["alpha_fast"]),
            "alpha_slow": float(candidate["alpha_slow"]),
        }
        if operator in ("const_tweak", "point_mut") and rng.random() < 0.45:
            c["alpha_fast"] = round(max(0.15, min(0.95, c["alpha_fast"] + rng.gauss(0.0, 0.08))), 3)
            c["alpha_slow"] = round(max(0.02, min(0.45, c["alpha_slow"] + rng.gauss(0.0, 0.04))), 3)
        elif operator == "structural_jump":
            c["alpha_fast"] = round(rng.uniform(0.25, 0.85), 3)
            c["alpha_slow"] = round(rng.uniform(0.03, 0.30), 3)
        return c

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        return {
            "expr": crossover_expr(a["expr"], b["expr"], rng, max_depth=6),
            "alpha_fast": a["alpha_fast"] if rng.random() < 0.5 else b["alpha_fast"],
            "alpha_slow": a["alpha_slow"] if rng.random() < 0.5 else b["alpha_slow"],
        }

    def complexity(self, candidate: dict[str, Any]) -> float:
        return expr_size(candidate["expr"]) * 0.35 + expr_depth(candidate["expr"]) * 0.25

    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        sz = expr_size(candidate["expr"])
        af_bin = 0 if candidate["alpha_fast"] < 0.4 else (1 if candidate["alpha_fast"] < 0.65 else 2)
        return (min(3, sz // 4), af_bin)

    def evaluate_dev(self, candidate: dict[str, Any], fold_idx: int | None = None, num_folds: int = 3) -> float:
        seqs = _DEV_SERIES if fold_idx is None else [_DEV_SERIES[fold_idx % len(_DEV_SERIES)]]
        return sum(_eval_series(s, candidate) for s in seqs) / len(seqs)

    def evaluate_test(self, candidate: dict[str, Any]) -> float:
        return sum(_eval_series(s, candidate) for s in _TEST_SERIES) / len(_TEST_SERIES)
