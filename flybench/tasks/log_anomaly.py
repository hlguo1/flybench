"""Meta-Dev Task 6: log_anomaly — streaming microservice incident detector with noisy spikes."""

from __future__ import annotations

import math
import random
from typing import Any

from flybench.tasks.base import BaseTask


def _build_streams(seed: int, n_streams: int, cascade: bool) -> list[list[tuple[float, float, float, int]]]:
    """Each tick = (latency_ms, error_rate, qps_drop, label)."""
    rng = random.Random(seed)
    streams = []
    for _ in range(n_streams):
        rows = []
        t = 0
        while t < 160:
            # Normal baseline with random 1-tick noise spikes (label=0!)
            lat = 42.0 + rng.gauss(0.0, 5.0)
            err = max(0.0, 0.005 + rng.gauss(0.0, 0.004))
            qdrop = max(0.0, rng.gauss(0.0, 0.05))
            if rng.random() < 0.05:
                lat += rng.uniform(35.0, 65.0)  # isolated GC pause, NOT an outage
            rows.append((lat, err, qdrop, 0))
            t += 1
        # Inject real multi-tick incidents
        starts = [35, 88, 128] if not cascade else [28, 76, 122]
        for st in starts:
            dur = 8 if not cascade else 11
            for k in range(dur):
                if st + k < len(rows):
                    if cascade:
                        lat = 78.0 + k * 6.5 + rng.gauss(0.0, 6.0)
                        err = 0.055 + k * 0.012 + rng.gauss(0.0, 0.01)
                        qdrop = 0.25 + k * 0.04
                    else:
                        lat = 92.0 + rng.gauss(0.0, 10.0)
                        err = 0.08 + rng.gauss(0.0, 0.015)
                        qdrop = 0.28 + rng.gauss(0.0, 0.06)
                    rows[st + k] = (lat, max(0.0, err), max(0.0, qdrop), 1)
        streams.append(rows)
    return streams


_DEV_STREAMS = _build_streams(9301, 3, cascade=False)
_TEST_STREAMS = _build_streams(9401, 3, cascade=True)


def _score_stream(rows: list[tuple[float, float, float, int]], cand: dict[str, Any]) -> float:
    alpha = float(cand["alpha"])
    w_lat = float(cand["w_lat"])
    w_err = float(cand["w_err"])
    w_qps = float(cand["w_qps"])
    thresh = float(cand["thresh"])
    persist = int(cand["persist"])
    use_ewma = bool(cand["use_ewma"])

    mu_lat, var_lat = 42.0, 25.0
    streak = 0
    tp = fp = fn = 0
    for lat, err, qdrop, y in rows:
        if use_ewma:
            diff = lat - mu_lat
            mu_lat = (1.0 - alpha) * mu_lat + alpha * lat
            var_lat = max(4.0, (1.0 - alpha) * var_lat + alpha * diff * diff)
            z_lat = (lat - mu_lat) / math.sqrt(var_lat)
        else:
            z_lat = (lat - 42.0) / 10.0
        sig = w_lat * max(0.0, z_lat) + w_err * (err * 40.0) + w_qps * (qdrop * 4.0)
        if sig >= thresh:
            streak += 1
        else:
            streak = 0
        pred = 1 if streak >= persist else 0
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 1:
            fp += 1
        elif y == 1 and pred == 0:
            fn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return 2.0 * prec * rec / (prec + rec) if (prec + rec) else 0.0


class LogAnomalyTask(BaseTask):
    name = "log_anomaly"
    split = "meta_dev"

    def baseline_candidate(self) -> dict[str, Any]:
        return {
            "alpha": 0.45,
            "w_lat": 1.6,
            "w_err": 0.2,
            "w_qps": 0.0,
            "thresh": 1.8,
            "persist": 1,
            "use_ewma": False,
        }

    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        return {
            "alpha": round(rng.uniform(0.03, 0.5), 3),
            "w_lat": round(rng.uniform(0.0, 2.5), 3),
            "w_err": round(rng.uniform(0.0, 3.0), 3),
            "w_qps": round(rng.uniform(0.0, 2.5), 3),
            "thresh": round(rng.uniform(1.0, 8.0), 3),
            "persist": rng.choice([1, 2, 3, 4]),
            "use_ewma": rng.choice([True, False]),
        }

    def operators(self) -> list[str]:
        return ["local_tweak", "feature_toggle", "structural_jump", "prune_simplify"]

    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        c = dict(candidate)
        if operator == "local_tweak":
            for k in rng.sample(["alpha", "w_lat", "w_err", "w_qps", "thresh"], k=2):
                span = 0.08 if k == "alpha" else (1.0 if k == "thresh" else 0.45)
                c[k] = round(c[k] + rng.gauss(0.0, span), 3)
            c["alpha"] = max(0.02, min(0.6, c["alpha"]))
            c["w_lat"] = max(0.0, min(3.0, c["w_lat"]))
            c["w_err"] = max(0.0, min(3.5, c["w_err"]))
            c["w_qps"] = max(0.0, min(3.0, c["w_qps"]))
            c["thresh"] = max(0.5, min(12.0, c["thresh"]))
        elif operator == "feature_toggle":
            if rng.random() < 0.5:
                c["use_ewma"] = not c["use_ewma"]
            else:
                c["persist"] = rng.choice([1, 2, 3, 4])
        elif operator == "structural_jump":
            c = self.random_candidate(rng)
        elif operator == "prune_simplify":
            c["w_qps"] = 0.0
            c["persist"] = 2
            c["use_ewma"] = True
        return c

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in a}

    def complexity(self, candidate: dict[str, Any]) -> float:
        return (
            sum(1.0 for k in ["w_lat", "w_err", "w_qps"] if candidate[k] > 0.05)
            + (0.8 if candidate["use_ewma"] else 0.0)
            + 0.2 * candidate["persist"]
        )

    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        p_bin = min(2, candidate["persist"] - 1)
        m_bin = (1 if candidate["use_ewma"] else 0) + (2 if candidate["w_err"] > 0.8 else 0)
        return (p_bin, m_bin)

    def evaluate_dev(self, candidate: dict[str, Any], fold_idx: int | None = None, num_folds: int = 3) -> float:
        sts = _DEV_STREAMS if fold_idx is None else [_DEV_STREAMS[fold_idx % len(_DEV_STREAMS)]]
        return sum(_score_stream(st, candidate) for st in sts) / len(sts)

    def evaluate_test(self, candidate: dict[str, Any]) -> float:
        return sum(_score_stream(st, candidate) for st in _TEST_STREAMS) / len(_TEST_STREAMS)
