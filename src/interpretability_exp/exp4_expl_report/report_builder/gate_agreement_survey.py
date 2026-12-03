#!/usr/bin/env python3
"""Gate vs final-saliency agreement over many frames (writes a CSV and prints a summary).

For each sampled frame of the prototype graph, runs the saliency model once and
compares every decoder stage's gate (and the stage-4 gate rebuilt from its
visual / temporal / position terms) with the final per-cell saliency:

  * Spearman rank correlation over the stage-4 cells,
  * top-10% overlap (share of the most salient cells that are also the gate's top cells),
  * peak rank (where the final saliency peak sits in the gate's ranking, 1 = gate peak),

at offset (0, 0) and at every one-cell offset (saliency at (r, c) vs gate at
(r + dr, c + dc)). A consistent best offset other than (0, 0) across frames points to
a spatial misalignment between the gate and the saliency map.

Usage (from file-root/report_builder/):
  python gate_agreement_survey.py --frames 200 --output gate_agreement.csv
  python gate_agreement_survey.py --frame-list frames.txt     # lines: dataset,video,target_index
"""
import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    class tqdm:  # noqa: N801
        def __init__(self, iterable=None, **kwargs):
            self.iterable = range(kwargs["total"]) if iterable is None and "total" in kwargs else iterable

        def __iter__(self):
            return iter(self.iterable)

        def set_postfix(self, **kwargs):
            return None

        @staticmethod
        def write(*args, **kwargs):
            print(*args, **kwargs)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import explanation_report as R  # noqa: E402
from find_concept_matches import PrototypeGroupRetriever  # noqa: E402

STAGE_KEYS = ["stage4_gate"] + [s for s in R.GATE_STAGES if s != "stage4"] + ["stage4"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=int, default=200, help="Number of graph frames to sample (default 200)")
    p.add_argument("--frame-list", type=Path, help="Text/CSV file of dataset,video,target_index lines instead of sampling")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=SCRIPT_DIR / "gate_agreement.csv")
    p.add_argument("--prototype-script", type=Path, default=R.PROT_GRAPH_DIR / "generate_prot_graph.py")
    p.add_argument("--prototype-graph-dir", type=Path)
    p.add_argument("--checkpoint")
    p.add_argument("--evaluation")
    p.add_argument("--dataset-dir", type=Path)
    p.add_argument("--device", default="cuda:1")
    return p.parse_args()


def pick_frames(con, args):
    rows = [dict(r) for r in tqdm(
        con.execute("SELECT * FROM frames ORDER BY id").fetchall(),
        desc="Load graph frames", unit="frame",
    )]
    if args.frame_list:
        wanted = []
        for line in tqdm(args.frame_list.read_text().splitlines(), desc="Parse frame list", unit="line"):
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3 and parts[2].lstrip("-").isdigit():
                wanted.append((parts[0], parts[1], int(parts[2])))
        index = {(str(r["dataset"]), str(r["video"]), int(r["target_index"])): r for r in rows}
        missing = [w for w in wanted if w not in index]
        if missing:
            print(f"{len(missing)} listed frames are not in the graph; skipped (first: {missing[0]}).", flush=True)
        return [index[w] for w in tqdm(wanted, desc="Resolve listed frames", unit="frame") if w in index]
    random.Random(args.seed).shuffle(rows)
    return rows[:args.frames]


def frame_rows(frame, agreement):
    out = []
    stages = (agreement.get("stages") or {})
    for key in tqdm(STAGE_KEYS, desc=f"Gates {frame['video']}/{frame['target_index']}",
                    unit="stage", leave=False):
        item = stages.get(key)
        if not item:
            continue
        row = {"dataset": frame["dataset"], "video": frame["video"], "target_index": frame["target_index"],
               "target_name": frame.get("target_name"), "gate": key, "flat": item["flat"],
               "gate_std": round(item["gate_std"], 4), "spearman": item.get("spearman"),
               "top_overlap": item.get("top_overlap"), "peak_rank": item.get("peak_rank"),
               "best_offset": None if not item.get("best_offset") else "{},{}".format(*item["best_offset"]),
               "best_spearman": item.get("best_spearman"), "best_top_overlap": item.get("best_top_overlap"),
               "best_peak_rank": item.get("best_peak_rank")}
        for offset, values in tqdm(list(item["offsets"].items()), desc="Offsets",
                                   unit="offset", leave=False):
            row[f"spearman[{offset}]"] = values["spearman"]
            row[f"top_overlap[{offset}]"] = values["top_overlap"]
        out.append(row)
    return out


def summarize(rows):
    by_gate = defaultdict(list)
    for row in tqdm(rows, desc="Group rows by gate", unit="row"):
        by_gate[row["gate"]].append(row)
    print("\nSummary (mean over frames; offsets: saliency at (r, c) vs gate at (r+dr, c+dc))")
    for key in tqdm(STAGE_KEYS, desc="Summarize gates", unit="gate"):
        items = by_gate.get(key) or []
        live = [r for r in items if not r["flat"] and r["spearman"] is not None]
        if not items:
            continue
        if not live:
            print(f"  {key:12s} flat in all {len(items)} frames (no spatial gating)")
            continue
        mean = lambda name: float(np.mean([r[name] for r in live if r.get(name) is not None]))
        offsets = Counter(r["best_offset"] for r in live)
        top_offset, count = offsets.most_common(1)[0]
        means = {o: float(np.mean([r[f"spearman[{o}]"] for r in live if r.get(f"spearman[{o}]") is not None]))
                 for o in (f"{dr},{dc}" for dr, dc in R.GATE_OFFSETS)}
        best_mean = max(means, key=means.get)
        print(f"  {key:12s} n={len(live):4d}  Spearman {mean('spearman'):+.3f}  top-10% {mean('top_overlap'):.0%}  "
              f"peak rank {np.median([r['peak_rank'] for r in live]):.0f} (median)")
        print(f"  {'':12s} best offset per frame: {top_offset} in {count}/{len(live)} frames "
              f"({', '.join(f'{o}: {c}' for o, c in offsets.most_common(4))})")
        print(f"  {'':12s} mean Spearman by offset: best {best_mean} ({means[best_mean]:+.3f}) vs aligned 0,0 "
              f"({means['0,0']:+.3f})")


def main():
    args = parse_args()
    helper = R.load_module(args.prototype_script, "_pattern_prototype_graph")
    source_dir = Path(args.prototype_graph_dir or helper.OUTPUT_DIR).resolve()
    rows, failures = [], 0
    with PrototypeGroupRetriever(helper, source_dir) as graph:
        manifest = graph.manifest
        R.configure_model_sources(args, helper, manifest)
        frames = pick_frames(graph.con, args)
        print(f"Surveying {len(frames)} frames from {source_dir}…", flush=True)
        scorer = R.MatchScorer(args, helper, manifest)
        try:
            progress = tqdm(frames, desc="Survey frames", unit="frame")
            for i, frame in enumerate(progress, 1):
                progress.set_postfix(video=str(frame["video"]), target=frame["target_index"], refresh=False)
                try:
                    out = scorer.frame_outputs(frame)
                except (OSError, ValueError, KeyError, IndexError, RuntimeError) as error:
                    failures += 1
                    tqdm.write(f"[{i}/{len(frames)}] {frame['video']}/{frame['target_index']}: skipped ({error})")
                    continue
                ctx = {"signals": out["signals"], "scores": out["scores"], "saliency": None, "grid": out["grid"]}
                ctx["gates"] = R.frame_gate_maps(ctx)
                agreement = R.gate_agreement(ctx)
                if not agreement.get("available"):
                    failures += 1
                    tqdm.write(f"[{i}/{len(frames)}] {frame['video']}/{frame['target_index']}: "
                               f"no gates ({agreement.get('reason')})")
                    continue
                rows.extend(frame_rows(frame, agreement))
                s4 = agreement["stages"].get("stage4_gate") or {}
                s3 = agreement["stages"].get("stage3") or {}
                fmt = lambda v: "n/a" if v is None else f"{v:+.2f}"
                tqdm.write(f"[{i}/{len(frames)}] {frame['video']}/{frame['target_index']}: "
                           f"stage-4 ρ {fmt(s4.get('spearman'))} (best {s4.get('best_offset')}), "
                           f"stage-3 ρ {fmt(s3.get('spearman'))} (best {s3.get('best_offset')})")
        finally:
            scorer.close()
    if not rows:
        raise SystemExit(f"No frame produced gate readings ({failures} skipped).")
    columns = list(dict.fromkeys(k for row in rows for k in row))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in tqdm(rows, desc="Write CSV", unit="row"):
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    print(f"\nWrote {len(rows)} rows ({len(rows) and len({(r['video'], r['target_index']) for r in rows})} frames, "
          f"{failures} skipped) to {args.output}")
    summarize(rows)


if __name__ == "__main__":
    main()
