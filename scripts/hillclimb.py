#!/usr/bin/env python3
"""Helper CLI for MacBook Air hill-climbing runs on flybench.

Usage:
  python3 scripts/hillclimb.py --exp r2_exp01 --status keep --note "..."
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flybench.chart import generate_chart
from flybench.meta_eval import run_meta_eval


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate, log, and chart a flybench experiment.")
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--exp", required=True)
    parser.add_argument("--status", choices=("keep", "discard", "ref"), required=True)
    parser.add_argument("--note", default="")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    rep = run_meta_eval(strict=True, compare=args.compare)
    cur = rep["current"]
    row = (
        f"{args.commit}\t{args.exp}\t{cur['meta_dev_gain']:.4f}\t{cur['meta_holdout_gain']:.4f}\t"
        f"{cur['overall_gain']:.4f}\t{cur['mean_overfit_gap']:.4f}\t{cur['mean_diversity']:.2f}\t"
        f"{cur['wall_time_s']:.3f}\t{args.status}\t{args.note}\n"
    )
    with (ROOT / "results.tsv").open("a", encoding="utf-8") as fh:
        fh.write(row)
    chart = generate_chart()
    print(f"Logged {args.exp} ({args.status}) and updated {chart}")
    print(row.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
