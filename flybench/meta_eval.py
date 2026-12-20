"""FROZEN meta-evaluator for flybench.

AST-guards flybench/search_strategy.py so it cannot inspect task internals,
test splits, private attributes, or files. Runs the search strategy across
6 CPU fruit-fly tasks (4 Meta-Dev + 2 unseen Meta-Holdout) x 3 seeds.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

from flybench import search_strategy
from flybench.tasks import all_tasks
from flybench.tasks.base import BaseTask, TaskEnv

BUDGET_EVALS = 60.0
SEEDS = (11, 22, 33)
MAX_WALL_TIME_S = 30.0

_FORBIDDEN_IMPORTS = {
    "flybench.tasks",
    "flybench.meta_eval",
    "tasks",
    "meta_eval",
    "os",
    "sys",
    "pathlib",
    "subprocess",
    "urllib",
    "http",
    "socket",
    "inspect",
    "importlib",
}
_FORBIDDEN_CALLS = {"eval", "exec", "open", "__import__", "compile", "getattr", "setattr", "delattr", "globals", "locals", "vars"}
_FORBIDDEN_ATTRS = {"_task", "_evaluate_test", "_cache", "_history", "_charge", "__dict__", "__class__", "__bases__", "__subclasses__"}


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


def _random_search_ref(env: Any, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    best_cand = env.baseline_candidate()
    best_score = env.evaluate_dev(best_cand)["score"]
    while env.budget_remaining >= 1.0:
        cand = env.random_candidate(rng)
        res = env.evaluate_dev(cand)
        if res["score"] > best_score:
            best_cand = cand
            best_score = res["score"]
    return best_cand


def _greedy_search_ref(env: Any, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    ops = env.operator_names
    best_cand = env.baseline_candidate()
    best_score = env.evaluate_dev(best_cand)["score"]
    while env.budget_remaining >= 1.0:
        op = rng.choice(ops)
        cand = env.mutate(best_cand, op, rng)
        res = env.evaluate_dev(cand)
        if res["score"] > best_score:
            best_cand = cand
            best_score = res["score"]
    return best_cand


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
    overfit_gaps: list[float] = []
    diversities: list[int] = []

    for task in tasks:
        base_cand = task.baseline_candidate()
        base_dev = float(task.evaluate_dev(base_cand))
        base_test = float(task.evaluate_test(base_cand))
        denom = max(0.05, 1.0 - base_test)

        seed_tests: list[float] = []
        seed_devs: list[float] = []
        seed_gains: list[float] = []
        seed_divs: list[int] = []
        seed_budgets: list[float] = []

        for s in seeds:
            env = TaskEnv(task, seed=s, budget_evals=budget_evals)
            chosen = strategy_fn(env, s)
            if not isinstance(chosen, dict):
                raise TypeError(f"run_search must return a dict candidate, got {type(chosen)}")
            if env.budget_used > budget_evals + 1e-9:
                raise RuntimeError(f"Budget exceeded on {task.name}: {env.budget_used} > {budget_evals}")
            dev_sc = float(task.evaluate_dev(chosen))
            test_sc = float(task.evaluate_test(chosen))
            # Normalized gain toward 1.0 relative to baseline test score (can be negative if overfit!)
            gain = (test_sc - base_test) / denom
            seed_devs.append(dev_sc)
            seed_tests.append(test_sc)
            seed_gains.append(gain)
            seed_divs.append(len(env.explored_behaviors))
            seed_budgets.append(env.budget_used)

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
            "avg_budget_used": round(sum(seed_budgets) / len(seeds), 2),
        }
        if task.split == "meta_dev":
            meta_dev_gains.append(mean_gain)
        else:
            meta_holdout_gains.append(mean_gain)
        overfit_gaps.append(mean_gap)
        diversities.append(mean_div)

    wall_s = time.perf_counter() - t0
    return {
        "meta_dev_gain": round(sum(meta_dev_gains) / max(1, len(meta_dev_gains)), 4),
        "meta_holdout_gain": round(sum(meta_holdout_gains) / max(1, len(meta_holdout_gains)), 4),
        "overall_gain": round(
            (sum(meta_dev_gains) + sum(meta_holdout_gains))
            / max(1, len(meta_dev_gains) + len(meta_holdout_gains)),
            4,
        ),
        "mean_overfit_gap": round(sum(overfit_gaps) / max(1, len(overfit_gaps)), 4),
        "mean_diversity": round(sum(diversities) / max(1, len(diversities)), 2),
        "wall_time_s": round(wall_s, 3),
        "tasks": per_task,
    }


def run_meta_eval(strict: bool = False, compare: bool = False) -> dict[str, Any]:
    violations = check_ast_guard()
    if violations:
        if strict:
            raise SystemExit(f"AST guard failed: {violations}")
        return {"ok": False, "ast_violations": violations}

    tasks = all_tasks()
    res = _eval_strategy_on_tasks(search_strategy.run_search, tasks)
    checks = {
        "ast_clean": True,
        "wall_time_ok": res["wall_time_s"] <= MAX_WALL_TIME_S,
    }
    report: dict[str, Any] = {
        "ok": all(checks.values()),
        "checks": checks,
        "budget_evals": BUDGET_EVALS,
        "seeds": list(SEEDS),
        "current": res,
    }
    if compare:
        report["baselines"] = {
            "random_search": _eval_strategy_on_tasks(_random_search_ref, tasks),
            "greedy_karpathy": _eval_strategy_on_tasks(_greedy_search_ref, tasks),
        }
    if strict and not report["ok"]:
        raise SystemExit(f"Strict meta_eval failed: {checks} | wall_time_s={res['wall_time_s']}")
    return report


def _fmt_summary(label: str, r: dict[str, Any]) -> str:
    lines = [
        f"[{label}] meta_dev_gain={r['meta_dev_gain']:+.4f} | meta_holdout_gain={r['meta_holdout_gain']:+.4f} | "
        f"overall={r['overall_gain']:+.4f} | overfit_gap={r['mean_overfit_gap']:+.4f} | "
        f"diversity={r['mean_diversity']:.2f} | time={r['wall_time_s']:.3f}s"
    ]
    for name, t in r["tasks"].items():
        tag = "DEV " if t["split"] == "meta_dev" else "HOLD"
        lines.append(
            f"  {tag} {name:14s} | base={t['base_test']:.3f} -> test={t['mean_test']:.3f} "
            f"(dev={t['mean_dev']:.3f}, gain={t['norm_gain']:+.4f}, gap={t['overfit_gap']:+.4f}, div={t['diversity']:.1f})"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Frozen meta-evaluator for flybench.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument("--strict", action="store_true", help="Fail if AST guard or wall-time budget fails.")
    parser.add_argument("--compare", action="store_true", help="Also benchmark Random Search and Greedy Baseline.")
    args = parser.parse_args(argv)
    report = run_meta_eval(strict=args.strict, compare=args.compare)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"flybench meta_eval | ok={report['ok']} | budget={BUDGET_EVALS} evals | seeds={list(SEEDS)}")
        if args.compare:
            print(_fmt_summary("random_search", report["baselines"]["random_search"]))
            print(_fmt_summary("greedy_karpathy", report["baselines"]["greedy_karpathy"]))
        print(_fmt_summary("current_strategy", report["current"]))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
