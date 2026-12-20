"""FROZEN v3 open-ended Frontier meta-evaluator & 6-baseline Arena for flybench.

Evaluates search_strategy.run_search across 5 unsaturatable program-synthesis
tasks (3 Meta-Dev + 2 unseen Meta-Holdout) where 100% perfection is impossible:
  - online_binpack  (FunSearch 1D online bin packing, L1/bins < 1.0)
  - byte_codec      (Kolmogorov-bounded lossless codec pipeline, savings < 1.0)
  - chaos_forecast  (noisy chaotic non-stationary forecasting, < 1.0)
  - capset_priority (F_3^n extremal combinatorics cap sets, exact 3-AP check)
  - tsp_large       (45->70 node geometric TSP constructive tree, MST/tour < 1.0)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from typing import Any, Callable

from flybench import meta_eval, search_strategy
from flybench.frontier import frontier_tasks
from flybench.tasks.base import BaseTask, TaskEnv

BUDGET_EVALS = 60.0
SEEDS = (11, 22, 33)
MAX_WALL_TIME_S = 35.0


def _shinka_bandit_ref(env: Any, seed: int) -> dict[str, Any]:
    """ShinkaEvolve-inspired power-law elite parent sampling + novelty-protected archive."""
    rng = random.Random(seed)
    ops = env.operator_names
    archive: dict[tuple[int, int], tuple[float, float, dict[str, Any]]] = {}
    all_seen: list[tuple[float, float, dict[str, Any]]] = []
    seen_keys: set[str] = set()

    def _rec(c: dict[str, Any]) -> None:
        r = env.evaluate_dev(c)
        sc = r["score"]
        comp = r["complexity"]
        beh = r["behavior"]
        k = r["key"]
        if k not in seen_keys:
            seen_keys.add(k)
            all_seen.append((sc, comp, c))
        prev = archive.get(beh)
        if prev is None or sc > prev[0] + 1e-9 or (abs(sc - prev[0]) <= 1e-9 and comp < prev[1]):
            archive[beh] = (sc, comp, c)

    def _power_law_parent() -> dict[str, Any]:
        # Sample from sorted archive elites with power-law rank weights 1 / (rank + 1)^0.8
        ranked = sorted(archive.values(), key=lambda x: (x[0], -x[1]), reverse=True)
        weights = [1.0 / ((i + 1.0) ** 0.8) for i in range(len(ranked))]
        tot = sum(weights)
        u = rng.random() * tot
        acc = 0.0
        for item, w in zip(ranked, weights):
            acc += w
            if u <= acc:
                return item[2]
        return ranked[0][2]

    _rec(env.baseline_candidate())
    for _ in range(9):
        if env.budget_remaining < 1.0:
            break
        _rec(env.random_candidate(rng))

    while env.budget_remaining >= 1.0:
        if len(archive) >= 2 and rng.random() < 0.35:
            p1 = _power_law_parent()
            p2 = rng.choice(list(archive.values()))[2]
            cand = env.crossover(p1, p2, rng)
            if rng.random() < 0.70:
                cand = env.mutate(cand, rng.choice(ops), rng)
        else:
            p = _power_law_parent() if rng.random() < 0.75 else rng.choice(list(archive.values()))[2]
            cand = env.mutate(p, rng.choice(ops), rng)
        for _ in range(2):
            if env.candidate_key(cand) not in seen_keys:
                break
            cand = env.mutate(_power_law_parent(), rng.choice(ops), rng)
        _rec(cand)

    return max(all_seen, key=lambda x: (x[0], -x[1]))[2]


def _eval_strategy(
    strategy_fn: Callable[[Any, int], dict[str, Any]],
    tasks: list[BaseTask],
    seeds: tuple[int, ...] = SEEDS,
    budget_evals: float = BUDGET_EVALS,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    per_task: dict[str, dict[str, Any]] = {}
    dev_gains: list[float] = []
    ho_gains: list[float] = []
    raw_tests: list[float] = []
    all_seed_gains: list[float] = []
    paired: dict[str, float] = {}
    gaps: list[float] = []
    divs: list[float] = []

    for task in tasks:
        base_cand = task.baseline_candidate()
        base_dev = float(task.evaluate_dev(base_cand))
        base_test = float(task.evaluate_test(base_cand))
        denom = max(0.05, 1.0 - base_test)

        s_devs: list[float] = []
        s_tests: list[float] = []
        s_gains: list[float] = []
        s_divs: list[int] = []
        for s in seeds:
            env = TaskEnv(task, seed=s, budget_evals=budget_evals)
            chosen = strategy_fn(env, s)
            if not isinstance(chosen, dict):
                raise TypeError(f"run_search must return dict, got {type(chosen)}")
            if env.budget_used > budget_evals + 1e-9:
                raise RuntimeError(f"Budget exceeded on {task.name}: {env.budget_used} > {budget_evals}")
            dv = float(task.evaluate_dev(chosen))
            tv = float(task.evaluate_test(chosen))
            gain = (tv - base_test) / denom
            s_devs.append(dv)
            s_tests.append(tv)
            s_gains.append(gain)
            all_seed_gains.append(gain)
            paired[f"{task.name}:{s}"] = gain
            s_divs.append(len(env.explored_behaviors))

        m_dev = sum(s_devs) / len(seeds)
        m_test = sum(s_tests) / len(seeds)
        m_gain = sum(s_gains) / len(seeds)
        m_gap = m_dev - m_test
        m_div = sum(s_divs) / len(seeds)
        per_task[task.name] = {
            "split": task.split,
            "base_dev": round(base_dev, 4),
            "base_test": round(base_test, 4),
            "mean_dev": round(m_dev, 4),
            "mean_test": round(m_test, 4),
            "norm_gain": round(m_gain, 4),
            "overfit_gap": round(m_gap, 4),
            "diversity": round(m_div, 2),
        }
        raw_tests.append(m_test)
        if task.split == "meta_dev":
            dev_gains.append(m_gain)
        else:
            ho_gains.append(m_gain)
        gaps.append(m_gap)
        divs.append(m_div)

    wall_s = time.perf_counter() - t0
    ci_lo, ci_hi = meta_eval._bootstrap_ci(all_seed_gains)
    return {
        "frontier_dev_gain": round(sum(dev_gains) / max(1, len(dev_gains)), 4),
        "frontier_holdout_gain": round(sum(ho_gains) / max(1, len(ho_gains)), 4),
        "overall_gain": round((sum(dev_gains) + sum(ho_gains)) / max(1, len(dev_gains) + len(ho_gains)), 4),
        "overall_ci95": [ci_lo, ci_hi],
        "mean_raw_test": round(sum(raw_tests) / max(1, len(raw_tests)), 4),
        "mean_overfit_gap": round(sum(gaps) / max(1, len(gaps)), 4),
        "mean_diversity": round(sum(divs) / max(1, len(divs)), 2),
        "wall_time_s": round(wall_s, 3),
        "tasks": per_task,
        "_paired": paired,
    }


def run_frontier_eval(
    strict: bool = False,
    compare: bool = False,
    budget_evals: float = BUDGET_EVALS,
) -> dict[str, Any]:
    violations = meta_eval.check_ast_guard()
    if violations:
        if strict:
            raise SystemExit(f"AST guard failed: {violations}")
        return {"ok": False, "ast_violations": violations}

    tasks = frontier_tasks()
    cur_raw = _eval_strategy(search_strategy.run_search, tasks, budget_evals=budget_evals)
    max_wall = MAX_WALL_TIME_S * max(1.0, budget_evals / BUDGET_EVALS)
    checks = {
        "ast_clean": True,
        "wall_time_ok": cur_raw["wall_time_s"] <= max_wall,
        "unsaturatable_ok": all(t["mean_test"] < 0.995 for t in cur_raw["tasks"].values()),
    }
    report: dict[str, Any] = {
        "ok": all(checks.values()),
        "checks": checks,
        "budget_evals": budget_evals,
        "seeds": list(SEEDS),
        "current": meta_eval._strip_private(cur_raw),
    }
    if compare:
        refs = {
            "random_search": _eval_strategy(meta_eval._random_search_ref, tasks, budget_evals=budget_evals),
            "greedy_karpathy": _eval_strategy(meta_eval._greedy_search_ref, tasks, budget_evals=budget_evals),
            "simulated_annealing": _eval_strategy(meta_eval._simulated_annealing_ref, tasks, budget_evals=budget_evals),
            "island_ga": _eval_strategy(meta_eval._island_ga_ref, tasks, budget_evals=budget_evals),
            "map_elites_raw": _eval_strategy(meta_eval._map_elites_raw_ref, tasks, budget_evals=budget_evals),
            "shinka_bandit": _eval_strategy(_shinka_bandit_ref, tasks, budget_evals=budget_evals),
        }
        g_paired = refs["greedy_karpathy"]["_paired"]
        report["current"]["win_rate_vs_greedy"] = meta_eval._win_rate(cur_raw["_paired"], g_paired)
        report["baselines"] = {}
        for name, raw in refs.items():
            clean = meta_eval._strip_private(raw)
            clean["win_rate_vs_greedy"] = meta_eval._win_rate(raw["_paired"], g_paired)
            report["baselines"][name] = clean
    if strict and not report["ok"]:
        raise SystemExit(f"Strict frontier_eval failed: {checks} | wall_time_s={cur_raw['wall_time_s']}")
    return report


def _fmt(label: str, r: dict[str, Any]) -> str:
    wr = f" win_vs_greedy={r['win_rate_vs_greedy']:.1%}" if "win_rate_vs_greedy" in r else ""
    ci = r.get("overall_ci95", [0, 0])
    lines = [
        f"[{label:20s}] dev={r['frontier_dev_gain']:+.4f} | hold={r['frontier_holdout_gain']:+.4f} | "
        f"all={r['overall_gain']:+.4f} [{ci[0]:+.3f},{ci[1]:+.3f}] | raw={r['mean_raw_test']:.4f} | "
        f"gap={r['mean_overfit_gap']:+.4f} | div={r['mean_diversity']:.2f}{wr} | {r['wall_time_s']:.2f}s"
    ]
    for name, t in r["tasks"].items():
        tag = "DEV " if t["split"] == "meta_dev" else "HOLD"
        lines.append(
            f"  {tag} {name:16s} | base={t['base_test']:.3f} -> test={t['mean_test']:.3f} "
            f"(dev={t['mean_dev']:.3f}, gain={t['norm_gain']:+.4f}, gap={t['overfit_gap']:+.4f}, div={t['diversity']:.1f})"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Frozen v3 Frontier evaluator & 6-baseline Arena.")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--budget", type=float, default=BUDGET_EVALS)
    args = parser.parse_args(argv)
    report = run_frontier_eval(strict=args.strict, compare=args.compare, budget_evals=args.budget)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"flybench v3 frontier_eval | ok={report['ok']} | 5 open-ended tasks x {len(SEEDS)} seeds | budget={args.budget}")
        if args.compare:
            for name in ("random_search", "greedy_karpathy", "simulated_annealing", "island_ga", "map_elites_raw", "shinka_bandit"):
                print(_fmt(name, report["baselines"][name]))
        print(_fmt("current_strategy", report["current"]))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
