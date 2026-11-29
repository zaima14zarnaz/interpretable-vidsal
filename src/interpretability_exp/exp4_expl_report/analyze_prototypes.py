#!/usr/bin/env python3
"""Find prototypes whose top-N activated patches have high frame-relative saliency.

Run against the graph.sqlite produced by the supplied prototype graph generator:

    python analyze_prototypes.py
    python analyze_prototypes.py --graph-dir /path/to/prototype_graph_outputs
    python analyze_prototypes.py --saliency-source gt

For each stage4 prototype, take its first N positive-activation-ranked patches
and average their cached within-frame saliency percentiles. Select the prototype
only when that mean is STRICTLY greater than the threshold (default: 98/100).
Exactly N patches are required; smaller groups and groups with missing saliency
are excluded. No replacement patches or cross-video constraints are applied.

The default uses pred_percentile, matching the graph viewer. --saliency-source gt
uses gt_percentile instead. Both fields are stored in [0, 1] and are converted
to [0, 100] here. The generator computes them by midranking mean patch saliency
against ALL patch cells in the same frame and stage, preserving ties. We average
those percentiles, not raw saliency values across frames. This is a condition on
the mean of the top-N exemplars, not a requirement that every exemplar exceed 98.

Only Python's standard library is needed. This script opens the graph read-only;
it does not load a model, run inference, or compute visual-similarity edges.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sqlite3
import statistics
import sys
from contextlib import closing


# Defaults match the supplied graph generator. Command-line options override them.
GRAPH_DIR = Path(
    "/data/quantization/zaima/videosal_datasets/dhf1k/"
    "explanation_graphs/prototype_graph_outputs"
)
TOP_N = 10
SALIENCY_THRESHOLD = 80.0  # Percentile scale: 0--100; strict greater-than.
SALIENCY_SOURCE = "pred"  # "pred" or "gt"
STAGE = "stage4"


def load_ranking(con, top_n):
    """Check that the generator's persisted positive-match index is usable."""
    required = {"nodes", "prototype_banks", "prototype_patches",
                "prototype_graph_metadata", "prototype_activation_frames"}
    tables = {r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )}
    missing = required - tables
    if missing:
        raise ValueError(
            f"Missing graph tables: {', '.join(sorted(missing))}. "
            "Run the graph generator with ACTION='cache_similarity' first."
        )
    bank = con.execute(
        "SELECT prototype_count FROM prototype_banks WHERE stage=?", (STAGE,)
    ).fetchone()
    if bank is None or bank[0] < 1:
        raise ValueError("No stage4 prototype bank. Run ACTION='cache_similarity'.")
    prototype_count = int(bank[0])
    row = con.execute(
        "SELECT value FROM prototype_graph_metadata WHERE key='ranking'"
    ).fetchone()
    meta = json.loads(row[0]) if row else {}
    counts = meta.get("positive_patch_counts")
    cutoff = meta.get("min_activation")
    capacity = meta.get("capacity")
    patch_count = con.execute(
        "SELECT COUNT(*) FROM nodes WHERE stage=?", (STAGE,)
    ).fetchone()[0]
    valid = (
        meta.get("version") == "positive_activation_v1"
        and meta.get("activation_source") == "visual_activations"
        and meta.get("prototype_count") == prototype_count
        and meta.get("patch_count") == patch_count
        and patch_count > 0
        and isinstance(cutoff, (int, float))
        and math.isfinite(cutoff) and cutoff >= 0
        and type(capacity) is int and capacity >= top_n
        and isinstance(counts, list) and len(counts) == prototype_count
        and all(type(n) is int and 0 <= n <= patch_count for n in counts)
    )
    if valid:
        cached_count = con.execute(
            "SELECT COUNT(*) FROM prototype_patches WHERE stage=?", (STAGE,)
        ).fetchone()[0]
        valid = cached_count == sum(min(capacity, n) for n in counts)
    if not valid:
        raise ValueError(
            "The positive-activation ranking is missing, stale, or too small. "
            f"Run the graph generator with ACTION='view' or 'serve' and "
            f"PATCHES_PER_PROTOTYPE >= {top_n}; it rebuilds the index from "
            "cached activations without model inference."
        )
    missing_frames = con.execute("""
        SELECT COUNT(*) FROM (
            SELECT n.frame_id FROM nodes n
            LEFT JOIN prototype_activation_frames a
              ON a.frame_id=n.frame_id AND a.stage=n.stage
            WHERE n.stage=? GROUP BY n.frame_id
            HAVING MAX(a.patch_count) IS NULL
                OR COUNT(*) != MAX(a.patch_count)
                OR MAX(a.prototype_count) != ?
        )
    """, (STAGE, prototype_count)).fetchone()[0]
    if missing_frames:
        raise ValueError(
            f"{missing_frames} frames have incomplete activation caches. "
            "Run the generator with ACTION='cache_similarity'."
        )
    return prototype_count, counts, float(cutoff)


def analyze(con, top_n=TOP_N, threshold=SALIENCY_THRESHOLD,
            saliency_source=SALIENCY_SOURCE):
    """Return selected summaries and exclusion counts, without changing the DB."""
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    if not math.isfinite(threshold) or not 0 <= threshold <= 100:
        raise ValueError("threshold must be finite and between 0 and 100.")
    if saliency_source not in ("pred", "gt"):
        raise ValueError("saliency_source must be 'pred' or 'gt'.")
    prototype_count, positive_counts, cutoff = load_ranking(con, top_n)
    # Column is chosen from the validated, fixed allowlist above.
    column = saliency_source + "_percentile"
    groups = {p: [] for p in range(prototype_count)}
    for row in con.execute(f"""
        SELECT p.prototype_id, p.rank, p.node_id, p.activation,
               n.id AS found_node_id, n.stage AS node_stage,
               n.{column} AS percentile
        FROM prototype_patches p LEFT JOIN nodes n ON n.id=p.node_id
        WHERE p.stage=? AND p.rank<=?
        ORDER BY p.prototype_id, p.rank
    """, (STAGE, top_n)):
        if row["prototype_id"] not in groups:
            raise ValueError("Ranking contains an ID outside the prototype bank.")
        groups[row["prototype_id"]].append(row)

    selected = []
    skipped = {"fewer_than_top_n": 0, "missing_saliency": 0}
    for prototype_id, patches in groups.items():
        expected = min(top_n, positive_counts[prototype_id])
        if (len(patches) != expected
                or [r["rank"] for r in patches] != list(range(1, expected + 1))
                or len({r["node_id"] for r in patches}) != len(patches)
                or any(r["found_node_id"] is None or r["node_stage"] != STAGE
                       or not math.isfinite(r["activation"])
                       or r["activation"] <= cutoff for r in patches)):
            raise ValueError(f"Invalid cached matches for prototype {prototype_id}.")
        keys = [(-r["activation"], r["node_id"]) for r in patches]
        if keys != sorted(keys):
            raise ValueError(f"Invalid activation order for prototype {prototype_id}.")
        if len(patches) < top_n:
            skipped["fewer_than_top_n"] += 1
            continue
        values = [r["percentile"] for r in patches]
        if any(v is None for v in values):
            skipped["missing_saliency"] += 1
            continue
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError(f"Invalid saliency percentile for prototype {prototype_id}.")
        # Compare on the stored 0--1 scale; display on the 0--100 scale.
        # mean() uses exact intermediate summation; fmean([0.98] * 10) can
        # round upward and incorrectly pass the strict 98th-percentile boundary.
        mean = statistics.mean(values)
        if mean > threshold / 100.0:
            selected.append({
                "prototype_id": prototype_id,
                "mean_percentile": mean * 100.0,
                "std_percentile": statistics.pstdev(values) * 100.0,
                "min_percentile": min(values) * 100.0,
                "patch_count": top_n,
            })
    return selected, skipped, prototype_count, cutoff


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph-dir", type=Path, default=GRAPH_DIR,
                        help="Directory containing graph.sqlite and manifest.json.")
    parser.add_argument("--top-n", type=int, default=TOP_N,
                        help="Number of strongest activated patches required (default: 10).")
    parser.add_argument("--threshold", type=float, default=SALIENCY_THRESHOLD,
                        help="Strict lower bound on mean percentile, 0--100 (default: 98).")
    parser.add_argument("--saliency-source", choices=("pred", "gt"),
                        default=SALIENCY_SOURCE,
                        help="Predicted or ground-truth within-frame percentile (default: pred).")
    args = parser.parse_args(argv)
    try:
        directory = args.graph_dir.expanduser().resolve()
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("status") != "complete":
            raise ValueError(f"Graph extraction status is {manifest.get('status')!r}; "
                             "a complete extraction is required.")
        db_path = directory / "graph.sqlite"
        if not db_path.is_file():
            raise FileNotFoundError(f"Graph database not found: {db_path}")
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as con:
            con.row_factory = sqlite3.Row
            # Keep metadata, matches and saliency in one read-only snapshot.
            con.execute("BEGIN")
            selected, skipped, total, cutoff = analyze(
                con, args.top_n, args.threshold, args.saliency_source
            )
        label = "predicted" if args.saliency_source == "pred" else "ground-truth"
        print(f"Graph: {db_path}")
        print(f"Saliency: {label}; stage: {STAGE}; activation > {cutoff:g}")
        print(f"Rule: mean within-frame percentile of top-{args.top_n} "
              f"activated patches > {args.threshold:g}")
        print(f"Selected {len(selected)} of {total} prototypes; "
              f"excluded {skipped['fewer_than_top_n']} with fewer than {args.top_n} "
              f"positive matches and {skipped['missing_saliency']} with missing saliency.")
        if selected:
            print("\nPrototype  Mean percentile  Std percentile  Min percentile")
            for item in selected:
                print(f"{item['prototype_id']:9d}  {item['mean_percentile']:15.6f}  "
                      f"{item['std_percentile']:14.6f}  {item['min_percentile']:14.6f}")
        print("\nSelected prototypes:", [r["prototype_id"] for r in selected])
        return 0
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
