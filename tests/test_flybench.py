"""Unit tests for flybench v2 (10 tasks, invariants, AST guard, budget, Arena, SVG chart)."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from flybench.chart import generate_chart
from flybench.meta_eval import check_ast_guard, run_meta_eval
from flybench.tasks import all_tasks
from flybench.tasks.base import TaskEnv


class TestFlybench(unittest.TestCase):
    def test_ast_guard_clean(self) -> None:
        self.assertEqual(check_ast_guard(), [])

    def test_all_ten_tasks_contract_and_invariants(self) -> None:
        tasks = all_tasks()
        self.assertEqual(len(tasks), 10)
        self.assertEqual(sum(1 for t in tasks if t.split == "meta_dev"), 6)
        self.assertEqual(sum(1 for t in tasks if t.split == "meta_holdout"), 4)

        for task in tasks:
            rng = random.Random(123)
            base = task.baseline_candidate()
            rc = task.random_candidate(rng)
            ops = task.operators()
            self.assertGreaterEqual(len(ops), 3)
            mut = task.mutate(base, ops[0], rng)
            child = task.crossover(base, rc, rng)

            for cand in (base, rc, mut, child):
                s_dev = task.evaluate_dev(cand)
                s_f0 = task.evaluate_dev(cand, fold_idx=0, num_folds=3)
                s_test = task.evaluate_test(cand)
                self.assertTrue(0.0 <= s_dev <= 1.0, f"{task.name} dev out of range: {s_dev}")
                self.assertTrue(0.0 <= s_f0 <= 1.0, f"{task.name} fold out of range: {s_f0}")
                self.assertTrue(0.0 <= s_test <= 1.0, f"{task.name} test out of range: {s_test}")
                self.assertGreaterEqual(task.complexity(cand), 0.0)
                self.assertEqual(len(task.behavior_descriptor(cand)), 2)

    def test_budget_enforcement(self) -> None:
        task = all_tasks()[0]
        env = TaskEnv(task, seed=1, budget_evals=2.0)
        cand = env.baseline_candidate()
        env.evaluate_dev(cand)
        env.evaluate_dev_fold(cand, 0, 3)
        env.evaluate_dev_fold(cand, 1, 3)
        env.evaluate_dev_fold(cand, 2, 3)
        self.assertAlmostEqual(env.budget_used, 2.0, places=5)
        with self.assertRaises(RuntimeError):
            env.evaluate_dev(cand)

    def test_meta_eval_strict_and_deterministic(self) -> None:
        r1 = run_meta_eval(strict=True)
        r2 = run_meta_eval(strict=True)
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["current"]["meta_dev_gain"], r2["current"]["meta_dev_gain"])
        self.assertEqual(r1["current"]["meta_holdout_gain"], r2["current"]["meta_holdout_gain"])

    def test_chart_generation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = generate_chart(out_path=Path(td) / "progress.svg")
            txt = p.read_text(encoding="utf-8")
            self.assertIn("<svg", txt)
            self.assertIn("Meta-Dev", txt)


if __name__ == "__main__":
    unittest.main()
