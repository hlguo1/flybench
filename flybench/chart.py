"""Pure-stdlib SVG progress chart generator for flybench (reads results.tsv)."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "results.tsv"
CHART_PATH = ROOT / "docs" / "progress.svg"


def generate_chart(results_path: Path = RESULTS_PATH, out_path: Path = CHART_PATH) -> Path:
    rows = []
    with results_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for r in reader:
            try:
                dev = float(r["meta_dev_gain"])
                ho = float(r["meta_holdout_gain"])
                ov = float(r["overall_gain"])
            except (KeyError, ValueError):
                continue
            rows.append((r.get("exp", "?"), dev, ho, ov, r.get("status", "keep")))

    width, height = 840, 350
    ml, mr, mt, mb = 64, 30, 52, 78
    pw = width - ml - mr
    ph = height - mt - mb

    def _x(i: int) -> float:
        return ml + (pw / 2.0 if len(rows) <= 1 else (i / (len(rows) - 1)) * pw)

    vals = [v for r in rows for v in (r[1], r[2], r[3])]
    min_y = (min(vals) - 0.06) if vals else 0.0
    max_y = (max(vals) + 0.06) if vals else 1.0
    span_y = max(0.1, max_y - min_y)

    def _y(v: float) -> float:
        return mt + ph - ((v - min_y) / span_y) * ph

    dev_pts = " ".join(f"{_x(i):.1f},{_y(r[1]):.1f}" for i, r in enumerate(rows))
    ho_pts = " ".join(f"{_x(i):.1f},{_y(r[2]):.1f}" for i, r in enumerate(rows))
    ov_pts = " ".join(f"{_x(i):.1f},{_y(r[3]):.1f}" for i, r in enumerate(rows))

    grid = []
    for k in range(5):
        val = min_y + span_y * (k / 4.0)
        yy = _y(val)
        grid.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{width-mr}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        grid.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{val:+.2f}</text>')

    labels, dots = [], []
    for i, (name, dev, ho, ov, status) in enumerate(rows):
        xx = _x(i)
        short = name.replace("_", " ")[:14]
        labels.append(
            f'<text x="{xx:.1f}" y="{height-mb+18}" text-anchor="end" transform="rotate(-28 {xx:.1f} {height-mb+18})" font-size="10" fill="#475569">{short}</text>'
        )
        c_dev = "#0f766e" if status != "discard" else "#94a3b8"
        c_ho = "#7c3aed" if status != "discard" else "#cbd5e1"
        c_ov = "#2563eb" if status != "discard" else "#cbd5e1"
        dots.append(f'<circle cx="{xx:.1f}" cy="{_y(dev):.1f}" r="4" fill="{c_dev}"/>')
        dots.append(f'<circle cx="{xx:.1f}" cy="{_y(ho):.1f}" r="3.5" fill="{c_ho}"/>')
        dots.append(f'<circle cx="{xx:.1f}" cy="{_y(ov):.1f}" r="3.5" fill="{c_ov}"/>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">
  <rect width="{width}" height="{height}" fill="#ffffff" rx="10"/>
  <text x="{ml}" y="26" font-size="16" font-weight="700" fill="#0f172a">flybench — Meta-RSI Search Strategy Progression</text>
  <rect x="{width-315}" y="14" width="12" height="4" fill="#0f766e" rx="2"/>
  <text x="{width-298}" y="20" font-size="11" fill="#334155">Meta-Dev</text>
  <rect x="{width-225}" y="14" width="12" height="4" fill="#7c3aed" rx="2"/>
  <text x="{width-208}" y="20" font-size="11" fill="#334155">Meta-Holdout</text>
  <rect x="{width-110}" y="14" width="12" height="4" fill="#2563eb" rx="2"/>
  <text x="{width-93}" y="20" font-size="11" fill="#334155">Overall</text>
  {"".join(grid)}
  <polyline fill="none" stroke="#0f766e" stroke-width="2.4" points="{dev_pts}"/>
  <polyline fill="none" stroke="#7c3aed" stroke-width="2.0" stroke-dasharray="5,3" points="{ho_pts}"/>
  <polyline fill="none" stroke="#2563eb" stroke-width="2.0" points="{ov_pts}"/>
  {"".join(dots)}
  {"".join(labels)}
  <text x="{width/2:.1f}" y="{height-8}" text-anchor="middle" font-size="10" fill="#64748b">Colored = kept/ref · gray = discarded (generated directly from results.tsv)</text>
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    return out_path


def generate_frontier_chart(
    results_path: Path = ROOT / "frontier_results.tsv",
    out_path: Path = ROOT / "docs" / "frontier.svg",
) -> Path:
    rows = []
    with results_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for r in reader:
            try:
                dev = float(r["frontier_dev_gain"])
                ho = float(r["frontier_holdout_gain"])
                ov = float(r["overall_gain"])
            except (KeyError, ValueError):
                continue
            rows.append((r.get("exp", "?"), dev, ho, ov, r.get("status", "keep")))

    width, height = 840, 350
    ml, mr, mt, mb = 64, 30, 52, 78
    pw = width - ml - mr
    ph = height - mt - mb

    def _x(i: int) -> float:
        return ml + (pw / 2.0 if len(rows) <= 1 else (i / (len(rows) - 1)) * pw)

    vals = [v for r in rows for v in (r[1], r[2], r[3])]
    min_y = (min(vals) - 0.05) if vals else 0.0
    max_y = (max(vals) + 0.05) if vals else 1.0
    span_y = max(0.1, max_y - min_y)

    def _y(v: float) -> float:
        return mt + ph - ((v - min_y) / span_y) * ph

    dev_pts = " ".join(f"{_x(i):.1f},{_y(r[1]):.1f}" for i, r in enumerate(rows))
    ho_pts = " ".join(f"{_x(i):.1f},{_y(r[2]):.1f}" for i, r in enumerate(rows))
    ov_pts = " ".join(f"{_x(i):.1f},{_y(r[3]):.1f}" for i, r in enumerate(rows))

    grid = []
    for k in range(5):
        val = min_y + span_y * (k / 4.0)
        yy = _y(val)
        grid.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{width-mr}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        grid.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{val:+.2f}</text>')

    labels, dots = [], []
    for i, (name, dev, ho, ov, status) in enumerate(rows):
        xx = _x(i)
        short = name.replace("_", " ")[:15]
        labels.append(
            f'<text x="{xx:.1f}" y="{height-mb+18}" text-anchor="end" transform="rotate(-28 {xx:.1f} {height-mb+18})" font-size="10" fill="#475569">{short}</text>'
        )
        c_dev = "#0f766e" if status != "discard" else "#94a3b8"
        c_ho = "#7c3aed" if status != "discard" else "#cbd5e1"
        c_ov = "#2563eb" if status != "discard" else "#cbd5e1"
        dots.append(f'<circle cx="{xx:.1f}" cy="{_y(dev):.1f}" r="4.5" fill="{c_dev}"/>')
        dots.append(f'<circle cx="{xx:.1f}" cy="{_y(ho):.1f}" r="3.5" fill="{c_ho}"/>')
        dots.append(f'<circle cx="{xx:.1f}" cy="{_y(ov):.1f}" r="3.5" fill="{c_ov}"/>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">
  <rect width="{width}" height="{height}" fill="#ffffff" rx="10"/>
  <text x="{ml}" y="26" font-size="16" font-weight="700" fill="#0f172a">flybench v3 — Open-Ended Frontier Progression</text>
  <rect x="{width-325}" y="14" width="12" height="4" fill="#0f766e" rx="2"/>
  <text x="{width-308}" y="20" font-size="11" fill="#334155">Frontier Dev</text>
  <rect x="{width-220}" y="14" width="12" height="4" fill="#7c3aed" rx="2"/>
  <text x="{width-203}" y="20" font-size="11" fill="#334155">Holdout</text>
  <rect x="{width-110}" y="14" width="12" height="4" fill="#2563eb" rx="2"/>
  <text x="{width-93}" y="20" font-size="11" fill="#334155">Overall</text>
  {"".join(grid)}
  <polyline fill="none" stroke="#0f766e" stroke-width="2.4" points="{dev_pts}"/>
  <polyline fill="none" stroke="#7c3aed" stroke-width="2.0" stroke-dasharray="5,3" points="{ho_pts}"/>
  <polyline fill="none" stroke="#2563eb" stroke-width="2.0" points="{ov_pts}"/>
  {"".join(dots)}
  {"".join(labels)}
  <text x="{width/2:.1f}" y="{height-8}" text-anchor="middle" font-size="10" fill="#64748b">Unsaturatable 5-task program synthesis (colored = kept · gray = discarded)</text>
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    return out_path


def main() -> int:
    print(f"Wrote {generate_chart()}")
    fp = ROOT / "frontier_results.tsv"
    if fp.exists():
        print(f"Wrote {generate_frontier_chart(fp)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
