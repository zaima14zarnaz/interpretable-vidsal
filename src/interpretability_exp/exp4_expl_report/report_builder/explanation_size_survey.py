#!/usr/bin/env python3
"""Explanation size across many reports: how many gate terms explain a salient patch.

For every salient patch of every report.json found under the given directories, read
the explanation's size (explanation_flow_chart.explanation_size): the number of gate
terms (concept slots plus position), largest first, needed to cover EXPLANATION_COVERAGE
(90%) of the patch's stage-4 gate. Prints the mean, median and distribution, and the
same for patches whose stage-4 gate ranks them within the salient set (coverage line).

Example:
  python report_builder/explanation_size_survey.py report_builder/pattern_report_outputs --csv sizes.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def collect(roots):
    rows = []
    for root in roots:
        for path in sorted(Path(root).rglob("report.json")):
            report = json.loads(path.read_text(encoding="utf-8"))
            frame = report.get("frame") or {}
            for entry in report.get("anchors") or []:
                ex = entry.get("explanation") or {}
                size = ex.get("size") if ex.get("template") == "gate_scoring_sheet_v1" else None
                if not size:
                    continue
                coverage = ex.get("coverage") or {}
                rows.append({"report": str(path.parent), "video": frame.get("video"), "frame": frame.get("target_name"),
                             "anchor": entry["anchor"]["id"], "terms": size["terms"], "of": size["of"],
                             "covered": size["covered"], "in_gate_top": coverage.get("in_gate_top"),
                             "significant": "+".join(ex.get("significant") or [])})
    return rows


def describe(label, values):
    if not values:
        print(f"{label}: no patches")
        return
    v = np.asarray(values)
    counts = Counter(values)
    dist = ", ".join(f"{k}: {100 * counts[k] / len(v):.0f}%" for k in sorted(counts))
    print(f"{label}: {len(v)} patches, mean {v.mean():.2f}, median {np.median(v):.0f}, "
          f"≤ 4 terms {100 * (v <= 4).mean():.0f}%  ({dist})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+", help="directories searched for report.json")
    parser.add_argument("--csv", help="also write one row per patch")
    args = parser.parse_args()
    rows = collect(args.roots)
    describe("All salient patches", [r["terms"] for r in rows])
    describe("Ranked within the salient set by stage 4", [r["terms"] for r in rows if r["in_gate_top"]])
    sources = Counter(r["significant"] for r in rows)
    print("Significant sources (w > 1/3): " + ", ".join(f"{k or 'none'} {100 * n / max(len(rows), 1):.0f}%"
                                                         for k, n in sources.most_common()))
    if args.csv and rows:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
