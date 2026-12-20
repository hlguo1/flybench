"""Meta-Dev Task 4: symbolic_law — symbolic regression with a classic out-of-range overfitting trap.

True physical law: y = 0.5 + 1.8*x - 0.6*x^2 + 1.2*sin(1.5*x)
Dev:  30 noisy observations in [-2.0, 2.0] (3 deterministic folds)
Test: 40 noise-free OUT-OF-RANGE observations in [-3.4, -2.0] U [2.0, 3.4]
Greedy hill-climbers eagerly add x^4, x^5, sin(4x), cos(3x) to soak up dev noise,
which explodes on out-of-range extrapolation!
"""

from __future__ import annotations

import math
import random
from typing import Any

from flybench.tasks.base import BaseTask

_BASIS_NAMES = [
    "1",
    "x",
    "x2",
    "x3",
    "x4",
    "x5",
    "sin15",
    "cos1",
    "sin4",
    "cos3",
]


def _basis_fn(name: str, x: float) -> float:
    if name == "1":
        return 1.0
    if name == "x":
        return x
    if name == "x2":
        return x * x
    if name == "x3":
        return x * x * x
    if name == "x4":
        return (x * x) ** 2
    if name == "x5":
        return ((x * x) ** 2) * x
    if name == "sin15":
        return math.sin(1.5 * x)
    if name == "cos1":
        return math.cos(x)
    if name == "sin4":
        return math.sin(4.0 * x)
    if name == "cos3":
        return math.cos(3.0 * x)
    return 0.0


def _true_y(x: float) -> float:
    return 0.5 + 1.8 * x - 0.6 * x * x + 1.2 * math.sin(1.5 * x)


def _build_data() -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    rng = random.Random(7404)
    dev = []
    for i in range(30):
        x = -2.0 + (4.0 * i) / 29.0
        dev.append((x, _true_y(x) + rng.gauss(0.0, 0.35)))
    rng.shuffle(dev)

    test = []
    for i in range(20):
        x_lo = -3.4 + (1.35 * i) / 19.0
        x_hi = 2.05 + (1.35 * i) / 19.0
        test.append((x_lo, _true_y(x_lo)))
        test.append((x_hi, _true_y(x_hi)))
    return dev, test


_DEV_PTS, _TEST_PTS = _build_data()


def _solve_linear(A: list[list[float]], b: list[float]) -> list[float]:
    m = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(m):
        pivot = max(range(col, m), key=lambda r: abs(mat[r][col]))
        mat[col], mat[pivot] = mat[pivot], mat[col]
        if abs(mat[col][col]) < 1e-12:
            continue
        div = mat[col][col]
        for j in range(col, m + 1):
            mat[col][j] /= div
        for r in range(m):
            if r != col:
                fac = mat[r][col]
                for j in range(col, m + 1):
                    mat[r][j] -= fac * mat[col][j]
    return [mat[i][m] for i in range(m)]


def _fit_ridge(pts: list[tuple[float, float]], active: list[str], lam: float) -> list[float]:
    m = len(active)
    if m == 0:
        return []
    A = [[0.0] * m for _ in range(m)]
    b = [0.0] * m
    for x, y in pts:
        phi = [_basis_fn(name, x) for name in active]
        for i in range(m):
            b[i] += phi[i] * y
            for j in range(m):
                A[i][j] += phi[i] * phi[j]
    for i in range(m):
        A[i][i] += lam
    return _solve_linear(A, b)


def _eval_r2_like(pts: list[tuple[float, float]], active: list[str], coeffs: list[float]) -> float:
    if not active:
        return 0.0
    mse = 0.0
    for x, y in pts:
        pred = sum(c * _basis_fn(name, x) for name, c in zip(active, coeffs))
        err = pred - y
        mse += err * err
    mse /= max(1, len(pts))
    # Smooth bounded score in (0, 1] — higher is better
    return 1.0 / (1.0 + math.sqrt(mse) * 0.45)


class SymbolicLawTask(BaseTask):
    name = "symbolic_law"
    split = "meta_dev"

    def baseline_candidate(self) -> dict[str, Any]:
        # Intentionally starts with just constant + noisy high-frequency term
        return {
            "terms": ["1", "x", "sin4"],
            "ridge": 1e-4,
        }

    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        k = rng.randint(2, 7)
        terms = sorted(rng.sample(_BASIS_NAMES, k=k))
        return {
            "terms": terms,
            "ridge": rng.choice([1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2]),
        }

    def operators(self) -> list[str]:
        return ["add_term", "drop_term", "swap_term", "tune_ridge", "structural_jump"]

    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        terms = list(candidate["terms"])
        ridge = float(candidate["ridge"])
        if operator == "add_term":
            avail = [t for t in _BASIS_NAMES if t not in terms]
            if avail:
                terms.append(rng.choice(avail))
        elif operator == "drop_term":
            if len(terms) > 1:
                terms.remove(rng.choice(terms))
        elif operator == "swap_term":
            avail = [t for t in _BASIS_NAMES if t not in terms]
            if terms and avail:
                terms.remove(rng.choice(terms))
                terms.append(rng.choice(avail))
        elif operator == "tune_ridge":
            opts = [1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5]
            if ridge in opts:
                idx = max(0, min(len(opts) - 1, opts.index(ridge) + rng.choice([-1, 1])))
                ridge = opts[idx]
            else:
                ridge = rng.choice(opts)
        elif operator == "structural_jump":
            return self.random_candidate(rng)
        return {"terms": sorted(set(terms)), "ridge": ridge}

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        union = sorted(set(a["terms"]) | set(b["terms"]))
        kept = [t for t in union if (t in a["terms"] and t in b["terms"]) or rng.random() < 0.4]
        if not kept:
            kept = [rng.choice(union)]
        return {"terms": sorted(kept), "ridge": a["ridge"] if rng.random() < 0.5 else b["ridge"]}

    def complexity(self, candidate: dict[str, Any]) -> float:
        high_deg = sum(1.0 for t in candidate["terms"] if t in ("x3", "x4", "x5", "sin4", "cos3"))
        return float(len(candidate["terms"])) + 0.6 * high_deg

    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        n_bin = min(3, max(0, (len(candidate["terms"]) - 1) // 2))
        has_trig = 1 if any(t.startswith(("sin", "cos")) for t in candidate["terms"]) else 0
        has_hi = 2 if any(t in ("x4", "x5", "sin4", "cos3") for t in candidate["terms"]) else 0
        return (n_bin, has_trig + has_hi)

    def evaluate_dev(self, candidate: dict[str, Any], fold_idx: int | None = None, num_folds: int = 3) -> float:
        active = list(candidate["terms"])
        lam = float(candidate["ridge"])
        if fold_idx is None:
            coeffs = _fit_ridge(_DEV_PTS, active, lam)
            return _eval_r2_like(_DEV_PTS, active, coeffs)
        tr = [p for i, p in enumerate(_DEV_PTS) if i % num_folds != fold_idx]
        va = [p for i, p in enumerate(_DEV_PTS) if i % num_folds == fold_idx]
        coeffs = _fit_ridge(tr, active, lam)
        return _eval_r2_like(va, active, coeffs)

    def evaluate_test(self, candidate: dict[str, Any]) -> float:
        active = list(candidate["terms"])
        lam = float(candidate["ridge"])
        coeffs = _fit_ridge(_DEV_PTS, active, lam)
        return _eval_r2_like(_TEST_PTS, active, coeffs)
