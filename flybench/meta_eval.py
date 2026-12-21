"""FROZEN meta-evaluator and 5-baseline Strategy Arena for flybench (v2).

AST-guards flybench/search_strategy.py so it cannot inspect task internals,
test splits, private attributes, or files. Runs across 10 CPU fruit-fly tasks
(6 Meta-Dev + 4 unseen Meta-Holdout) x 5 seeds with paired win-rate vs greedy
and bootstrap 95% CI on overall gain.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

from flybench import search_strategy
from flybench.tasks import all_tasks
from flybench.tasks.base import BaseTask, TaskEnv

BUDGET_EVALS = 60.0
SEEDS = (11, 22, 33, 44, 55)
MAX_WALL_TIME_S = 30.0

_FORBIDDEN_IMPORTS = {
    "flybench.tasks",
    "flybench.meta_eval",
    "flybench.frontier",
    "flybench.frontier_eval",
    "flybench.swarm",
    "tasks",
    "meta_eval",
    "frontier",
    "frontier_eval",
    "swarm",
    "os",
    "sys",
    "pathlib",
    "subprocess",
    "multiprocessing",
    "concurrent",
    "urllib",
    "http",
    "socket",
    "inspect",
    "importlib",
}
_FORBIDDEN_CALLS = {
    "eval", "exec", "open", "__import__", "compile",
    "getattr", "setattr", "delattr", "globals", "locals", "vars",
}
_FORBIDDEN_ATTRS = {
    "_task", "_evaluate_test", "_cache", "_history", "_charge",
    "__dict__", "__class__", "__bases__", "__subclasses__",
}


def check_ast_guard(strategy_path: Path | None = None) -> list[str]:
    path = strategy_path or Path(__file__).with_name("search_strategy.py")
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if any(name == f or name.startswith(f + ".") for f in _FORBIDDEN_IMPORTS):
                    violations.append(f"Forbidden import: {name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(mod == f or mod.startswith(f + ".") for f in _FORBIDDEN_IMPORTS):
                violations.append(f"Forbidden from-import: {mod}")
            if node.level > 0:
                violations.append(f"Forbidden relative import: {mod}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                violations.append(f"Forbidden call: {node.func.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTRS or (node.attr.startswith("_") and not node.attr.startswith("__")):
                violations.append(f"Forbidden private attribute access: {node.attr}")
    return violations


# --- 5 Built-in Arena Reference Baselines ---

def _random_search_ref(env: Any, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    best_cand = env.baseline_candidate()
    best_score = env.evaluate_dev(best_cand)["score"]
    while env.budget_remaining >= 1.0:
        cand = env.random_candidate(rng)
        sc = env.evaluate_dev(cand)["score"]
        if sc > best_score:
            best_cand, best_score = cand, sc
    return best_cand


def _greedy_search_ref(env: Any, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    ops = env.operator_names
    best_cand = env.baseline_candidate()
    best_score = env.evaluate_dev(best_cand)["score"]
    while env.budget_remaining >= 1.0:
        cand = env.mutate(best_cand, rng.choice(ops), rng)
        sc = env.evaluate_dev(cand)["score"]
        if sc > best_score:
            best_cand, best_score = cand, sc
    return best_cand


def _simulated_annealing_ref(env: Any, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    ops = env.operator_names
    cur_cand = env.baseline_candidate()
    cur_sc = env.evaluate_dev(cur_cand)["score"]
    best_cand, best_sc = cur_cand, cur_sc
    step = 0
    total = max(1, int(env.budget_evals))
    while env.budget_remaining >= 1.0:
        step += 1
        temp = max(0.005, 0.25 * (0.93 ** step))
        cand = env.mutate(cur_cand, rng.choice(ops), rng)
        sc = env.evaluate_dev(cand)["score"]
        delta = sc - cur_sc
        if delta >= 0.0 or rng.random() < math.exp(max(-40.0, delta / temp)):
            cur_cand, cur_sc = cand, sc
        if sc > best_sc:
            best_cand, best_sc = cand, sc
        if step % (total // 2) == 0 and best_sc > cur_sc:
            cur_cand, cur_sc = best_cand, best_sc
    return best_cand


def _island_ga_ref(env: Any, seed: int) -> dict[str, Any]:
    """CodeEvolve-style 3-island GA with tournament selection, crossover, and migration."""
    rng = random.Random(seed)
    ops = env.operator_names
    islands: list[list[tuple[float, dict[str, Any]]]] = [[], [], []]
    best_cand = env.baseline_candidate()
    best_sc = env.evaluate_dev(best_cand)["score"]
    islands[0].append((best_sc, best_cand))

    for i in range(11):
        if env.budget_remaining < 1.0:
            break
        c = env.random_candidate(rng)
        sc = env.evaluate_dev(c)["score"]
        islands[i % 3].append((sc, c))
        if sc > best_sc:
            best_cand, best_sc = c, sc

    step = 0
    while env.budget_remaining >= 1.0:
        step += 1
        isl = islands[step % 3]
        if not isl:
            isl = islands[0]
        if len(isl) >= 2 and rng.random() < 0.4:
            p1 = max(rng.sample(isl, min(2, len(isl))), key=lambda x: x[0])[1]
            p2 = max(rng.sample(isl, min(2, len(isl))), key=lambda x: x[0])[1]
            child = env.crossover(p1, p2, rng)
            child = env.mutate(child, rng.choice(ops), rng)
        else:
            p = max(rng.sample(isl, min(2, len(isl))), key=lambda x: x[0])[1]
            child = env.mutate(p, rng.choice(ops), rng)
        sc = env.evaluate_dev(child)["score"]
        isl.append((sc, child))
        isl.sort(key=lambda x: x[0], reverse=True)
        if len(isl) > 6:
            del isl[6:]
        if sc > best_sc:
            best_cand, best_sc = child, sc
        if step % 9 == 0:
            # Ring migration of top elite across islands
            for k in range(3):
                if islands[k]:
                    islands[(k + 1) % 3].append(islands[k][0])
    return best_cand


def _map_elites_raw_ref(env: Any, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    ops = env.operator_names
    archive: dict[tuple[int, int], tuple[float, float, dict[str, Any]]] = {}

    def _rec(c: dict[str, Any]) -> None:
        r = env.evaluate_dev(c)
        prev = archive.get(r["behavior"])
        if prev is None or r["score"] > prev[0]:
            archive[r["behavior"]] = (r["score"], r["complexity"], c)

    _rec(env.baseline_candidate())
    for _ in range(10):
        if env.budget_remaining < 1.0:
            break
        _rec(env.random_candidate(rng))
    while env.budget_remaining >= 1.0:
        elites = list(archive.values())
        if len(elites) >= 2 and rng.random() < 0.3:
            a, b = rng.sample(elites, 2)
            c = env.mutate(env.crossover(a[2], b[2], rng), rng.choice(ops), rng)
        else:
            c = env.mutate(rng.choice(elites)[2], rng.choice(ops), rng)
        _rec(c)
    return max(archive.values(), key=lambda x: (x[0], -x[1]))[2]


def _bootstrap_ci(vals: list[float], iters: int = 400, seed: int = 12345) -> tuple[float, float]:
    if not vals:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(iters):
        s = sum(vals[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    return (round(means[int(0.025 * iters)], 4), round(means[int(0.975 * iters)], 4))


def _eval_strategy_on_tasks(
    strategy_fn: Callable[[Any, int], dict[str, Any]],
    tasks: list[BaseTask],
    seeds: tuple[int, ...] = SEEDS,
    budget_evals: float = BUDGET_EVALS,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    per_task: dict[str, dict[str, Any]] = {}
    meta_dev_gains: list[float] = []
    meta_holdout_gains: list[float] = []
    all_seed_gains: list[float] = []
    paired_gains: dict[str, float] = {}
    overfit_gaps: list[float] = []
    diversities: list[float] = []

    for task in tasks:
        base_cand = task.baseline_candidate()
        base_dev = float(task.evaluate_dev(base_cand))
        base_test = float(task.evaluate_test(base_cand))
        denom = max(0.05, 1.0 - base_test)

        seed_tests: list[float] = []
        seed_devs: list[float] = []
        seed_gains: list[float] = []
        seed_divs: list[int] = []

        for s in seeds:
            env = TaskEnv(task, seed=s, budget_evals=budget_evals)
            chosen = strategy_fn(env, s)
            if not isinstance(chosen, dict):
                raise TypeError(f"run_search must return dict, got {type(chosen)}")
            if env.budget_used > budget_evals + 1e-9:
                raise RuntimeError(f"Budget exceeded on {task.name}: {env.budget_used} > {budget_evals}")
            dev_sc = float(task.evaluate_dev(chosen))
            test_sc = float(task.evaluate_test(chosen))
            gain = (test_sc - base_test) / denom
            seed_devs.append(dev_sc)
            seed_tests.append(test_sc)
            seed_gains.append(gain)
            all_seed_gains.append(gain)
            paired_gains[f"{task.name}:{s}"] = gain
            seed_divs.append(len(env.explored_behaviors))

        mean_dev = sum(seed_devs) / len(seeds)
        mean_test = sum(seed_tests) / len(seeds)
        mean_gain = sum(seed_gains) / len(seeds)
        mean_gap = mean_dev - mean_test
        mean_div = sum(seed_divs) / len(seeds)

        per_task[task.name] = {
            "split": task.split,
            "base_dev": round(base_dev, 4),
            "base_test": round(base_test, 4),
            "mean_dev": round(mean_dev, 4),
            "mean_test": round(mean_test, 4),
            "norm_gain": round(mean_gain, 4),
            "overfit_gap": round(mean_gap, 4),
            "diversity": round(mean_div, 2),
        }
        if task.split == "meta_dev":
            meta_dev_gains.append(mean_gain)
        else:
            meta_holdout_gains.append(mean_gain)
        overfit_gaps.append(mean_gap)
        diversities.append(mean_div)

    wall_s = time.perf_counter() - t0
    ci_lo, ci_hi = _bootstrap_ci(all_seed_gains)
    return {
        "meta_dev_gain": round(sum(meta_dev_gains) / max(1, len(meta_dev_gains)), 4),
        "meta_holdout_gain": round(sum(meta_holdout_gains) / max(1, len(meta_holdout_gains)), 4),
        "overall_gain": round(
            (sum(meta_dev_gains) + sum(meta_holdout_gains))
            / max(1, len(meta_dev_gains) + len(meta_holdout_gains)),
            4,
        ),
        "overall_ci95": [ci_lo, ci_hi],
        "mean_overfit_gap": round(sum(overfit_gaps) / max(1, len(overfit_gaps)), 4),
        "mean_diversity": round(sum(diversities) / max(1, len(diversities)), 2),
        "wall_time_s": round(wall_s, 3),
        "tasks": per_task,
        "_paired": paired_gains,
    }


def _strip_private(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def _win_rate(a_paired: dict[str, float], b_paired: dict[str, float]) -> float:
    wins = ties = total = 0
    for k, av in a_paired.items():
        if k in b_paired:
            total += 1
            bv = b_paired[k]
            if av > bv + 1e-6:
                wins += 1
            elif abs(av - bv) <= 1e-6:
                ties += 1
    return round((wins + 0.5 * ties) / max(1, total), 4)


def run_meta_eval(strict: bool = False, compare: bool = False) -> dict[str, Any]:
    violations = check_ast_guard()
    if violations:
        if strict:
            raise SystemExit(f"AST guard failed: {violations}")
        return {"ok": False, "ast_violations": violations}

    tasks = all_tasks()
    cur_raw = _eval_strategy_on_tasks(search_strategy.run_search, tasks)
    checks = {
        "ast_clean": True,
        "wall_time_ok": cur_raw["wall_time_s"] <= MAX_WALL_TIME_S,
    }
    report: dict[str, Any] = {
        "ok": all(checks.values()),
        "checks": checks,
        "budget_evals": BUDGET_EVALS,
        "seeds": list(SEEDS),
        "current": _strip_private(cur_raw),
    }
    if compare:
        refs = {
            "random_search": _eval_strategy_on_tasks(_random_search_ref, tasks),
            "greedy_karpathy": _eval_strategy_on_tasks(_greedy_search_ref, tasks),
            "simulated_annealing": _eval_strategy_on_tasks(_simulated_annealing_ref, tasks),
            "island_ga": _eval_strategy_on_tasks(_island_ga_ref, tasks),
            "map_elites_raw": _eval_strategy_on_tasks(_map_elites_raw_ref, tasks),
        }
        g_paired = refs["greedy_karpathy"]["_paired"]
        report["current"]["win_rate_vs_greedy"] = _win_rate(cur_raw["_paired"], g_paired)
        report["baselines"] = {}
        for name, raw in refs.items():
            clean = _strip_private(raw)
            clean["win_rate_vs_greedy"] = _win_rate(raw["_paired"], g_paired)
            report["baselines"][name] = clean
    if strict and not report["ok"]:
        raise SystemExit(f"Strict meta_eval failed: {checks} | wall_time_s={cur_raw['wall_time_s']}")
    return report


def _fmt_summary(label: str, r: dict[str, Any]) -> str:
    wr = f" win_vs_greedy={r['win_rate_vs_greedy']:.1%}" if "win_rate_vs_greedy" in r else ""
    ci = r.get("overall_ci95", [0, 0])
    lines = [
        f"[{label:20s}] dev={r['meta_dev_gain']:+.4f} | hold={r['meta_holdout_gain']:+.4f} | "
        f"all={r['overall_gain']:+.4f} [{ci[0]:+.3f},{ci[1]:+.3f}] | gap={r['mean_overfit_gap']:+.4f} | "
        f"div={r['mean_diversity']:.2f}{wr} | {r['wall_time_s']:.2f}s"
    ]
    for name, t in r["tasks"].items():
        tag = "DEV " if t["split"] == "meta_dev" else "HOLD"
        lines.append(
            f"  {tag} {name:14s} | base={t['base_test']:.3f} -> test={t['mean_test']:.3f} "
            f"(dev={t['mean_dev']:.3f}, gain={t['norm_gain']:+.4f}, gap={t['overfit_gap']:+.4f}, div={t['diversity']:.1f})"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Frozen meta-evaluator & Arena for flybench v2.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument("--strict", action="store_true", help="Fail if AST guard or wall-time budget fails.")
    parser.add_argument("--compare", action="store_true", help="Benchmark against all 5 Arena baselines.")
    args = parser.parse_args(argv)
    report = run_meta_eval(strict=args.strict, compare=args.compare)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"flybench v2 meta_eval | ok={report['ok']} | 10 tasks x {len(SEEDS)} seeds | budget={BUDGET_EVALS}")
        if args.compare:
            for name in ("random_search", "greedy_karpathy", "simulated_annealing", "island_ga", "map_elites_raw"):
                print(_fmt_summary(name, report["baselines"][name]))
        print(_fmt_summary("current_strategy", report["current"]))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
