"""Unit tests for flybench v3 open-ended Frontier tasks, AST guard, Arena, and swarm."""

from __future__ import annotations

import random
import tempfile
import time
import unittest
from pathlib import Path

from flybench.frontier import frontier_tasks
from flybench.frontier_eval import run_frontier_eval
from flybench.meta_eval import check_ast_guard
from flybench.swarm import run_swarm


class TestFlybenchFrontier(unittest.TestCase):
    def test_ast_guard_blocks_v3_modules(self) -> None:
        self.assertEqual(check_ast_guard(), [])
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad_strat.py"
            bad.write_text("import flybench.frontier\ndef run_search(env, seed): return {}\n", encoding="utf-8")
            self.assertTrue(check_ast_guard(bad))
            bad2 = Path(td) / "bad_mp.py"
            bad2.write_text("import multiprocessing\ndef run_search(env, seed): return {}\n", encoding="utf-8")
            self.assertTrue(check_ast_guard(bad2))

    def test_all_five_frontier_tasks_unsaturatable_and_fast(self) -> None:
        tasks = frontier_tasks()
        self.assertEqual(len(tasks), 5)
        self.assertEqual(sum(1 for t in tasks if t.split == "meta_dev"), 3)
        self.assertEqual(sum(1 for t in tasks if t.split == "meta_holdout"), 2)

        for task in tasks:
            rng = random.Random(77)
            base = task.baseline_candidate()
            rc = task.random_candidate(rng)
            ops = task.operators()
            self.assertGreaterEqual(len(ops), 4)
            mut = task.mutate(base, ops[0], rng)
            child = task.crossover(base, rc, rng)

            for cand in (base, rc, mut, child):
                t0 = time.perf_counter()
                s_dev = task.evaluate_dev(cand)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                s_f0 = task.evaluate_dev(cand, fold_idx=0, num_folds=3)
                s_test = task.evaluate_test(cand)
                self.assertTrue(0.0 <= s_dev < 1.0, f"{task.name} dev out of [0,1): {s_dev}")
                self.assertTrue(0.0 <= s_f0 < 1.0, f"{task.name} fold out of [0,1): {s_f0}")
                self.assertTrue(0.0 <= s_test < 1.0, f"{task.name} test out of [0,1): {s_test}")
                self.assertLess(dt_ms, 250.0, f"{task.name} dev eval too slow: {dt_ms:.1f}ms")
                self.assertGreaterEqual(task.complexity(cand), 0.0)
                self.assertEqual(len(task.behavior_descriptor(cand)), 2)

    def test_frontier_eval_strict_and_deterministic(self) -> None:
        r1 = run_frontier_eval(strict=True)
        r2 = run_frontier_eval(strict=True)
        self.assertTrue(r1["ok"])
        self.assertTrue(r1["checks"]["unsaturatable_ok"])
        self.assertEqual(r1["current"]["frontier_dev_gain"], r2["current"]["frontier_dev_gain"])
        self.assertEqual(r1["current"]["frontier_holdout_gain"], r2["current"]["frontier_holdout_gain"])

    def test_swarm_two_workers_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            rep = run_swarm(
                task_arg="online_binpack",
                workers=2,
                budget_per_worker=18.0,
                rounds=2,
                base_seed=99,
                ledger_dir=td_path / "ledger",
                records_md=td_path / "FRONTIER_RECORDS.md",
            )
            self.assertIn("online_binpack", rep["tasks"])
            self.assertGreaterEqual(rep["tasks"]["online_binpack"]["ledger_size"], 1)
            self.assertTrue((td_path / "FRONTIER_RECORDS.md").exists())


if __name__ == "__main__":
    unittest.main()
