"""Meta-Dev Task 5: cache_evict — OS/DB cache eviction policy with scan-resistance & capacity invariant."""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

from flybench.tasks.base import BaseTask


def _gen_trace(seed: int, n_ops: int, scan_heavy: bool) -> list[tuple[int, int]]:
    """Return list of (item_id, item_size) accesses."""
    rng = random.Random(seed)
    hot = list(range(1, 16))
    warm = list(range(16, 46))
    sizes = {i: (1 if i <= 30 else rng.choice([1, 2, 4])) for i in range(1, 260)}
    trace: list[tuple[int, int]] = []
    scan_cursor = 80
    for t in range(n_ops):
        if scan_heavy and (t % 30 >= 12 and t % 30 < 22):
            key = scan_cursor
            scan_cursor = 80 + ((scan_cursor - 79) % 140)
        elif (not scan_heavy) and (t % 45 >= 36):
            key = scan_cursor
            scan_cursor = 80 + ((scan_cursor - 79) % 100)
        elif rng.random() < 0.72:
            key = rng.choice(hot)
        else:
            key = rng.choice(warm)
        trace.append((key, sizes.get(key, 2)))
    return trace


_DEV_TRACES = [_gen_trace(9100 + i, 220, scan_heavy=False) for i in range(3)]
_TEST_TRACES = [_gen_trace(9200 + i, 240, scan_heavy=True) for i in range(3)]


def _sim_cache(trace: list[tuple[int, int]], cand: dict[str, Any], cap: int = 24) -> float:
    w_rec = float(cand["w_rec"])
    w_freq = float(cand["w_freq"])
    w_ghost = float(cand["w_ghost"])
    w_size = float(cand["w_size"])
    min_admit = int(cand["min_admit_freq"])
    ghost_cap = int(cand["ghost_cap"])

    cache: dict[int, int] = {}  # key -> size
    last_seen: dict[int, int] = {}
    freq: Counter[int] = Counter()
    ghost: list[int] = []
    ghost_set: set[int] = set()
    used = 0
    hits = 0
    byte_hits = 0
    total_bytes = 0

    for t, (key, sz) in enumerate(trace):
        total_bytes += sz
        freq[key] += 1
        if key in cache:
            hits += 1
            byte_hits += sz
            last_seen[key] = t
            continue

        in_ghost = key in ghost_set
        if min_admit > 1 and freq[key] < min_admit and not in_ghost and used + sz > cap:
            if len(ghost) >= ghost_cap and ghost_cap > 0:
                old = ghost.pop(0)
                ghost_set.discard(old)
            if ghost_cap > 0:
                ghost.append(key)
                ghost_set.add(key)
            continue

        while used + sz > cap and cache:
            victim = min(
                cache.keys(),
                key=lambda k: (
                    w_rec * (last_seen.get(k, 0) - t) / 50.0
                    + w_freq * min(10, freq[k])
                    + w_ghost * (1.0 if k in ghost_set else 0.0)
                    - w_size * cache[k]
                ),
            )
            used -= cache.pop(victim)
            if ghost_cap > 0 and victim not in ghost_set:
                if len(ghost) >= ghost_cap:
                    ghost_set.discard(ghost.pop(0))
                ghost.append(victim)
                ghost_set.add(victim)

        if sz <= cap:
            cache[key] = sz
            used += sz
            last_seen[key] = t
            assert used <= cap, "Cache capacity invariant violated!"

    hit_rate = hits / max(1, len(trace))
    bhr = byte_hits / max(1, total_bytes)
    return 0.65 * hit_rate + 0.35 * bhr


class CacheEvictTask(BaseTask):
    name = "cache_evict"
    split = "meta_dev"

    def baseline_candidate(self) -> dict[str, Any]:
        return {
            "w_rec": 1.0,
            "w_freq": 0.0,
            "w_ghost": 0.0,
            "w_size": 0.0,
            "min_admit_freq": 1,
            "ghost_cap": 0,
        }

    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        return {
            "w_rec": round(rng.uniform(0.0, 3.0), 3),
            "w_freq": round(rng.uniform(0.0, 3.5), 3),
            "w_ghost": round(rng.uniform(0.0, 3.0), 3),
            "w_size": round(rng.uniform(0.0, 2.5), 3),
            "min_admit_freq": rng.choice([1, 2, 3]),
            "ghost_cap": rng.choice([0, 8, 16, 32]),
        }

    def operators(self) -> list[str]:
        return ["local_tweak", "feature_toggle", "structural_jump", "prune_simplify"]

    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        c = dict(candidate)
        if operator == "local_tweak":
            for k in rng.sample(["w_rec", "w_freq", "w_ghost", "w_size"], k=2):
                c[k] = round(max(0.0, min(4.0, c[k] + rng.gauss(0.0, 0.55))), 3)
        elif operator == "feature_toggle":
            if rng.random() < 0.5:
                c["min_admit_freq"] = rng.choice([1, 2, 3])
            else:
                c["ghost_cap"] = rng.choice([0, 8, 16, 32])
        elif operator == "structural_jump":
            c = self.random_candidate(rng)
        elif operator == "prune_simplify":
            c["w_ghost"] = 0.0
            c["ghost_cap"] = 0
            c["min_admit_freq"] = 1
        return c

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in a}

    def complexity(self, candidate: dict[str, Any]) -> float:
        return (
            sum(1.0 for k in ["w_rec", "w_freq", "w_ghost", "w_size"] if candidate[k] > 0.05)
            + (0.8 if candidate["min_admit_freq"] > 1 else 0.0)
            + (0.7 if candidate["ghost_cap"] > 0 else 0.0)
        )

    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        freq_bin = 0 if candidate["w_freq"] < 0.5 else (1 if candidate["w_freq"] < 1.8 else 2)
        admit_bin = (1 if candidate["min_admit_freq"] > 1 else 0) + (2 if candidate["ghost_cap"] > 0 else 0)
        return (freq_bin, admit_bin)

    def evaluate_dev(self, candidate: dict[str, Any], fold_idx: int | None = None, num_folds: int = 3) -> float:
        traces = _DEV_TRACES if fold_idx is None else [_DEV_TRACES[fold_idx % len(_DEV_TRACES)]]
        return sum(_sim_cache(tr, candidate) for tr in traces) / len(traces)

    def evaluate_test(self, candidate: dict[str, Any]) -> float:
        return sum(_sim_cache(tr, candidate) for tr in _TEST_TRACES) / len(_TEST_TRACES)
