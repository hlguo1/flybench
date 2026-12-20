"""Meta-Holdout Task 6: job_schedule — heterogeneous DAG scheduler with precedence verification."""

from __future__ import annotations

import random
from typing import Any

from flybench.tasks.base import BaseTask


def _make_dag(seed: int, n_jobs: int) -> dict[str, Any]:
    rng = random.Random(seed)
    durations = [rng.randint(2, 14) for _ in range(n_jobs)]
    deps: list[list[int]] = [[] for _ in range(n_jobs)]
    children: list[list[int]] = [[] for _ in range(n_jobs)]
    for j in range(1, n_jobs):
        for i in range(j):
            if rng.random() < 0.25:
                deps[j].append(i)
                children[i].append(j)
    # Critical path lengths (bottom-up)
    crit = [0] * n_jobs
    for i in range(n_jobs - 1, -1, -1):
        crit[i] = durations[i] + (max((crit[ch] for ch in children[i]), default=0))
    machines = [1.0, 1.35, 1.8]  # heterogeneous speed factors (lower is faster)
    total_work = sum(durations)
    lb = max(max(crit), total_work / sum(1.0 / s for s in machines))
    return {
        "n": n_jobs,
        "dur": durations,
        "deps": deps,
        "children": children,
        "crit": crit,
        "machines": machines,
        "lb": lb,
    }


_DEV_DAGS = [_make_dag(8100 + i, 16) for i in range(6)]
_TEST_DAGS = [_make_dag(8200 + i, 20) for i in range(6)]


def _schedule_dag(dag: dict[str, Any], cand: dict[str, Any]) -> float:
    n = dag["n"]
    dur = dag["dur"]
    deps = dag["deps"]
    children = dag["children"]
    crit = dag["crit"]
    speeds = dag["machines"]

    w_dur = float(cand["w_dur"])
    w_crit = float(cand["w_crit"])
    w_fanout = float(cand["w_fanout"])
    w_ready = float(cand["w_ready"])
    w_speed = float(cand["w_speed"])
    use_eft = bool(cand["use_eft"])

    done = [False] * n
    start_t = [0.0] * n
    finish_t = [0.0] * n
    m_free = [0.0] * len(speeds)

    for _ in range(n):
        ready = [j for j in range(n) if not done[j] and all(done[p] for p in deps[j])]
        # Choose highest-priority ready job
        best_j = max(
            ready,
            key=lambda j: (
                w_crit * crit[j]
                + w_dur * dur[j]
                + w_fanout * len(children[j])
                - w_ready * max((finish_t[p] for p in deps[j]), default=0.0),
                -j,
            ),
        )
        dep_ready = max((finish_t[p] for p in deps[best_j]), default=0.0)
        if use_eft:
            best_m = min(
                range(len(speeds)),
                key=lambda m: max(m_free[m], dep_ready) + dur[best_j] * speeds[m] * max(0.2, w_speed),
            )
        else:
            best_m = min(range(len(speeds)), key=lambda m: m_free[m])
        st = max(m_free[best_m], dep_ready)
        ft = st + dur[best_j] * speeds[best_m]
        start_t[best_j] = st
        finish_t[best_j] = ft
        m_free[best_m] = ft
        done[best_j] = True

    # Strict DAG precedence verification
    for j in range(n):
        for p in deps[j]:
            assert start_t[j] + 1e-9 >= finish_t[p], "DAG precedence violated!"

    makespan = max(finish_t)
    return min(1.0, dag["lb"] / max(1e-6, makespan))


class JobScheduleTask(BaseTask):
    name = "job_schedule"
    split = "meta_holdout"

    def baseline_candidate(self) -> dict[str, Any]:
        return {
            "w_dur": 0.2,
            "w_crit": -0.5,
            "w_fanout": 0.0,
            "w_ready": 0.0,
            "w_speed": 1.0,
            "use_eft": False,
        }

    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        return {
            "w_dur": round(rng.uniform(-2.0, 2.5), 3),
            "w_crit": round(rng.uniform(-1.0, 4.0), 3),
            "w_fanout": round(rng.uniform(-1.0, 3.0), 3),
            "w_ready": round(rng.uniform(-1.0, 2.5), 3),
            "w_speed": round(rng.uniform(0.3, 2.0), 3),
            "use_eft": rng.choice([True, False]),
        }

    def operators(self) -> list[str]:
        return ["local_tweak", "feature_toggle", "structural_jump", "prune_simplify"]

    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        c = dict(candidate)
        if operator == "local_tweak":
            for k in rng.sample(["w_dur", "w_crit", "w_fanout", "w_ready", "w_speed"], k=2):
                span = 0.25 if k == "w_speed" else 0.7
                c[k] = round(c[k] + rng.gauss(0.0, span), 3)
            c["w_speed"] = max(0.2, min(2.5, c["w_speed"]))
        elif operator == "feature_toggle":
            c["use_eft"] = not c["use_eft"]
        elif operator == "structural_jump":
            c = self.random_candidate(rng)
        elif operator == "prune_simplify":
            c["w_dur"] = 0.0
            c["w_fanout"] = 0.0
            c["w_crit"] = round(max(1.0, c["w_crit"]), 3)
            c["use_eft"] = True
        return c

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in a}

    def complexity(self, candidate: dict[str, Any]) -> float:
        return (
            sum(1.0 for k in ["w_dur", "w_crit", "w_fanout", "w_ready"] if abs(candidate[k]) > 0.05)
            + (0.5 if candidate["use_eft"] else 0.0)
        )

    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        crit_bin = 0 if candidate["w_crit"] < 0.5 else (1 if candidate["w_crit"] < 2.0 else 2)
        eft_bin = 1 if candidate["use_eft"] else 0
        fan_bin = 2 if candidate["w_fanout"] > 0.5 else 0
        return (crit_bin, eft_bin + fan_bin)

    def evaluate_dev(self, candidate: dict[str, Any], fold_idx: int | None = None, num_folds: int = 3) -> float:
        dags = _DEV_DAGS if fold_idx is None else [d for i, d in enumerate(_DEV_DAGS) if i % num_folds == fold_idx]
        return sum(_schedule_dag(d, candidate) for d in dags) / max(1, len(dags))

    def evaluate_test(self, candidate: dict[str, Any]) -> float:
        return sum(_schedule_dag(d, candidate) for d in _TEST_DAGS) / max(1, len(_TEST_DAGS))
