#!/usr/bin/env python3
"""10-hour pure-stdlib local continuous climbing runner for flybench on MacBook Air.

Runs repeated multi-core island evolution bursts (flybench.swarm), updates
FRONTIER_RECORDS.md and docs/frontier.svg whenever new world records land, and
stops cleanly on Ctrl+C or after --hours / --max-iters.

Usage:
  python3 scripts/continuous_climb.py --hours 10 --workers 4 --budget 180 --task all
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flybench.chart import generate_frontier_chart
from flybench.swarm import run_swarm


def main() -> int:
    parser = argparse.ArgumentParser(description="Continuous local climbing loop for flybench v3.")
    parser.add_argument("--hours", type=float, default=10.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=float, default=180.0)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--task", default="all")
    parser.add_argument("--sleep-s", type=float, default=5.0)
    parser.add_argument("--max-iters", type=int, default=0, help="0 = run until --hours elapses.")
    parser.add_argument("--seed", type=int, default=10000)
    args = parser.parse_args()

    deadline = time.time() + max(0.0, args.hours) * 3600.0
    it = 0
    print(
        f"[flybench] Starting continuous climb | task={args.task} workers={args.workers} "
        f"budget={args.budget} rounds={args.rounds} hours={args.hours}",
        flush=True,
    )
    try:
        while time.time() < deadline and (args.max_iters <= 0 or it < args.max_iters):
            it += 1
            seed = args.seed + it * 7919
            rep = run_swarm(
                task_arg=args.task,
                workers=args.workers,
                budget_per_worker=args.budget,
                rounds=args.rounds,
                base_seed=seed,
            )
            ts = time.strftime("%H:%M:%S")
            improved = []
            for tn, info in rep["tasks"].items():
                before = info["before_best_test"]
                after = info["best_test"]
                if before is None or after > before + 1e-6:
                    improved.append(f"{tn}: {before}->{after:.4f}")
            status = ", ".join(improved) if improved else "no new record"
            print(f"[{ts}] iter={it} wall={rep['wall_time_s']:.2f}s | {status}", flush=True)
            if (ROOT / "frontier_results.tsv").exists():
                generate_frontier_chart()
            if args.max_iters > 0 and it >= args.max_iters:
                break
            if time.time() < deadline:
                time.sleep(max(0.0, args.sleep_s))
    except KeyboardInterrupt:
        print("\n[flybench] Stopped cleanly by user.", flush=True)
    print(f"[flybench] Finished after {it} iteration(s). See FRONTIER_RECORDS.md and ledger/.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
