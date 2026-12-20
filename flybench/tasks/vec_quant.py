"""Meta-Holdout Task 10: vec_quant — quantized ANN vector search under a strict CPU op budget."""

from __future__ import annotations

import math
import random
from typing import Any

from flybench.tasks.base import BaseTask

_DIM = 12


def _make_dataset(seed: int, n_docs: int, n_queries: int, shift: float) -> tuple[list[list[float]], list[list[float]], list[set[int]]]:
    rng = random.Random(seed)
    centers = [[rng.gauss(shift, 1.0) for _ in range(_DIM)] for _ in range(5)]
    docs = []
    for i in range(n_docs):
        c = centers[i % len(centers)]
        v = [c[d] + rng.gauss(0.0, 0.55) for d in range(_DIM)]
        docs.append(v)
    queries = []
    exact_top5 = []
    for _ in range(n_queries):
        c = rng.choice(centers)
        q = [c[d] + rng.gauss(0.0, 0.55) for d in range(_DIM)]
        dists = sorted(((sum((q[d] - doc[d]) ** 2 for d in range(_DIM)), idx) for idx, doc in enumerate(docs)))
        queries.append(q)
        exact_top5.append({idx for _, idx in dists[:5]})
    return docs, queries, exact_top5


def _make_planes(n_bits: int, seed: int = 9777) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) for _ in range(_DIM)] for _ in range(n_bits)]


_PLANES = _make_planes(24)
_DEV_DOCS, _DEV_QS, _DEV_GOLD = _make_dataset(9701, 64, 15, shift=0.0)
_TEST_DOCS, _TEST_QS, _TEST_GOLD = _make_dataset(9801, 72, 15, shift=0.45)


def _quantize(vec: list[float], levels: int, scale: float) -> list[int]:
    return [max(-levels, min(levels, int(round(x * scale)))) for x in vec]


def _lsh_sig(vec: list[float], n_bits: int) -> int:
    sig = 0
    for i in range(n_bits):
        p = _PLANES[i]
        dot = sum(vec[d] * p[d] for d in range(_DIM))
        if dot >= 0.0:
            sig |= (1 << i)
    return sig


def _score_ann(
    docs: list[list[float]],
    queries: list[list[float]],
    golds: list[set[int]],
    cand: dict[str, Any],
) -> float:
    n_bits = int(cand["n_bits"])
    levels = int(cand["q_levels"])
    scale = float(cand["q_scale"])
    oversample = int(cand["oversample"])
    use_center = bool(cand["use_center"])
    rerank_exact = bool(cand["rerank_exact"])

    # Compute mean vector for centering if enabled
    mean = [0.0] * _DIM
    if use_center:
        for doc in docs:
            for d in range(_DIM):
                mean[d] += doc[d]
        mean = [m / max(1, len(docs)) for m in mean]

    c_docs = [[doc[d] - mean[d] for d in range(_DIM)] for doc in docs]
    doc_sigs = [_lsh_sig(doc, n_bits) for doc in c_docs]
    doc_q = [_quantize(doc, levels, scale) for doc in c_docs]

    # Soft CPU-cost penalty when bit count + oversampling exceeds lightweight budget
    cost = n_bits * 0.008 + oversample * 0.012 + (0.04 if rerank_exact else 0.0) + levels * 0.006
    cost_pen = max(0.0, cost - 0.36) * 1.4

    rec_sum = 0.0
    for q, gold in zip(queries, golds):
        cq = [q[d] - mean[d] for d in range(_DIM)]
        q_sig = _lsh_sig(cq, n_bits)
        # Stage 1: Hamming distance shortlist
        cands = sorted((((q_sig ^ doc_sigs[i]).bit_count(), i) for i in range(len(docs))))
        short_n = min(len(docs), max(5, oversample))
        pool = [idx for _, idx in cands[:short_n]]
        # Stage 2: Quantized or exact reranking
        if rerank_exact:
            ranked = sorted((sum((cq[d] - c_docs[i][d]) ** 2 for d in range(_DIM)), i) for i in pool)
        else:
            qq = _quantize(cq, levels, scale)
            ranked = sorted((sum((qq[d] - doc_q[i][d]) ** 2 for d in range(_DIM)), i) for i in pool)
        top5 = {idx for _, idx in ranked[:5]}
        rec_sum += len(top5 & gold) / 5.0

    return max(0.0, min(1.0, (rec_sum / max(1, len(queries))) - cost_pen))


class VecQuantTask(BaseTask):
    name = "vec_quant"
    split = "meta_holdout"

    def baseline_candidate(self) -> dict[str, Any]:
        return {
            "n_bits": 4,
            "q_levels": 2,
            "q_scale": 0.4,
            "oversample": 6,
            "use_center": False,
            "rerank_exact": False,
        }

    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        return {
            "n_bits": rng.choice([4, 8, 12, 16, 20, 24]),
            "q_levels": rng.choice([2, 4, 6, 8, 12]),
            "q_scale": round(rng.uniform(0.3, 3.5), 3),
            "oversample": rng.choice([6, 10, 14, 18, 24, 32]),
            "use_center": rng.choice([True, False]),
            "rerank_exact": rng.choice([True, False]),
        }

    def operators(self) -> list[str]:
        return ["local_tweak", "feature_toggle", "structural_jump", "prune_simplify"]

    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        c = dict(candidate)
        if operator == "local_tweak":
            k = rng.choice(["n_bits", "q_levels", "q_scale", "oversample"])
            if k == "n_bits":
                opts = [4, 8, 12, 16, 20, 24]
                c[k] = opts[max(0, min(len(opts) - 1, opts.index(c[k]) + rng.choice([-1, 1])))]
            elif k == "q_levels":
                opts = [2, 4, 6, 8, 12]
                c[k] = opts[max(0, min(len(opts) - 1, opts.index(c[k]) + rng.choice([-1, 1])))]
            elif k == "oversample":
                opts = [6, 10, 14, 18, 24, 32]
                c[k] = opts[max(0, min(len(opts) - 1, opts.index(c[k]) + rng.choice([-1, 1])))]
            else:
                c[k] = round(max(0.2, min(4.5, c[k] + rng.gauss(0.0, 0.5))), 3)
        elif operator == "feature_toggle":
            tk = rng.choice(["use_center", "rerank_exact"])
            c[tk] = not c[tk]
        elif operator == "structural_jump":
            c = self.random_candidate(rng)
        elif operator == "prune_simplify":
            c["n_bits"] = 12
            c["oversample"] = 14
            c["rerank_exact"] = False
        return c

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in a}

    def complexity(self, candidate: dict[str, Any]) -> float:
        return (
            candidate["n_bits"] * 0.1
            + candidate["oversample"] * 0.08
            + (1.0 if candidate["use_center"] else 0.0)
            + (1.5 if candidate["rerank_exact"] else 0.0)
        )

    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        b_bin = 0 if candidate["n_bits"] <= 8 else (1 if candidate["n_bits"] <= 16 else 2)
        r_bin = (1 if candidate["use_center"] else 0) + (2 if candidate["rerank_exact"] else 0)
        return (b_bin, r_bin)

    def evaluate_dev(self, candidate: dict[str, Any], fold_idx: int | None = None, num_folds: int = 3) -> float:
        if fold_idx is None:
            return _score_ann(_DEV_DOCS, _DEV_QS, _DEV_GOLD, candidate)
        qs = [q for i, q in enumerate(_DEV_QS) if i % num_folds == fold_idx]
        gs = [g for i, g in enumerate(_DEV_GOLD) if i % num_folds == fold_idx]
        return _score_ann(_DEV_DOCS, qs, gs, candidate)

    def evaluate_test(self, candidate: dict[str, Any]) -> float:
        return _score_ann(_TEST_DOCS, _TEST_QS, _TEST_GOLD, candidate)
