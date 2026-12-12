#!/usr/bin/env python3
"""Compare two temporal cluster banks without the viewer.

    python compare_temporal_banks.py --old /path/to/old_bank --new /path/to/new_bank

Reads only manifest.json, temporal_clusters.sqlite and descriptors/*.npy (read-only).

1. Settings that differ between the banks (flow estimator, metric, weights, gaps, thresholds,
   stride, ...).
2. Cluster quality the builder already recorded: silhouette and medoid distance, each
   against its shuffled-label baseline.
3. Motion consistency inside clusters, from the saved raw descriptors (camera motion removed):
     direction agreement R = length of the mean unit motion vector (1 = all the same way,
                             about 0 = random directions)
     speed spread CV       = SD / mean of patch speed (0 = identical speeds)
   for (a) each cluster's gallery (medoid + nearest examples, as the viewer should show),
       (b) random members of each cluster,
       (c) the same groups with cluster labels shuffled (what "random" looks like).
   Moving patches only. Medians over clusters.

How to read it: if (a) and (b) are far better than (c) for the new bank, the clusters are
consistent and the viewer is showing something else. If the new bank's (b) is close to (c),
the clustering itself is weak; then look at the settings that differ in part 1.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

SETTINGS = ("format_version", "source_mode", "clustering", "window_stride", "num_prototypes",
            "fit_sample_size", "moving_fit_video_count", "fit_mean_distance", "weights",
            "normalization", "coverage", "descriptor", "source_cache_index", "flow_provenance",
            "window_len")
QUALITY = (
    ("fit silhouette (moving)", ("clustering_details", "moving_fit_silhouette", "mean")),
    ("   shuffled-label baseline", ("clustering_details", "shuffled_label_baseline", "mean")),
    ("audit silhouette (all roles)", ("cohesion_diagnostics", "silhouette", "mean")),
    ("   shuffled-label baseline", ("cohesion_diagnostics", "shuffled_label_silhouette", "mean")),
    ("mean distance to own medoid", ("cohesion_diagnostics", "mean_distance_to_own_medoid")),
    ("   shuffled assignment", ("cohesion_diagnostics", "shuffled_assignment_mean_distance_to_medoid")),
    ("viewer status", ("viewer_cache", "status")),
)


def flat(value, prefix=""):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            out.update(flat(item, f"{prefix}{key}."))
        return out
    return {prefix.rstrip("."): value}


def dig(manifest, path):
    for key in path:
        if not isinstance(manifest, dict) or key not in manifest:
            return None
        manifest = manifest[key]
    return manifest


def consistency(groups, mean_xy, speed):
    """Median direction agreement and speed CV over groups of at least 3 patches."""
    agreement, spread = [], []
    for idx in groups:
        if len(idx) < 3:
            continue
        idx = np.sort(idx)
        vectors = np.asarray(mean_xy[idx], np.float64)
        speeds = np.asarray(speed[idx], np.float64)
        length = np.linalg.norm(vectors, axis=1)
        moving = length > 1e-9
        if moving.sum() >= 3:
            agreement.append(np.linalg.norm((vectors[moving] / length[moving, None]).mean(0)))
        spread.append(speeds.std() / max(speeds.mean(), 1e-9))
    if not spread:
        return float("nan"), float("nan"), 0
    return float(np.median(agreement)) if agreement else float("nan"), float(np.median(spread)), len(spread)


def analyse(bank: Path, sample_size: int, per_cluster: int, seed: int):
    manifest = json.loads((bank / "manifest.json").read_text())
    d = bank / "descriptors"
    mean_xy = np.load(d / "flow_mean.npy", mmap_mode="r")
    speed = np.load(d / "flow_magnitude.npy", mmap_mode="r")
    role = np.load(d / "role.npy", mmap_mode="r")
    labels = np.load(d / "prototype_ids.npy", mmap_mode="r")
    rng = np.random.default_rng(seed)

    # (a) gallery: viewer_examples table if present, else medoid + nearest by saved distance
    db = bank / manifest.get("database", "temporal_clusters.sqlite")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        has_table = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='viewer_examples'").fetchone()
        if has_table:
            rows = con.execute("SELECT prototype_id,node_id FROM viewer_examples ORDER BY prototype_id,rank").fetchall()
            source = "viewer_examples table"
        else:
            rows = []
            for (pid,) in con.execute("SELECT id FROM prototypes ORDER BY id").fetchall():
                rows += [(pid, r[0]) for r in con.execute(
                    "SELECT descriptor_index FROM patches WHERE prototype_id=? ORDER BY distance,node_id LIMIT 12", (pid,))]
            source = "12 nearest by saved distance"
    gallery = {}
    for pid, node in rows:  # node_id equals descriptor_index in this builder
        if role[node] == 2:
            gallery.setdefault(pid, []).append(node)
    gallery = [np.array(v) for v in gallery.values()]

    # (b) random members, (c) same group sizes with shuffled labels
    n = len(labels)
    pick = np.unique(rng.choice(n, min(sample_size, n), replace=False))
    pick = pick[np.asarray(role[pick]) == 2]
    lab = np.asarray(labels[pick])
    order = np.argsort(lab, kind="stable")
    cuts = np.flatnonzero(np.diff(lab[order])) + 1
    members = [g[:per_cluster] for g in np.split(pick[order], cuts) if len(g) >= 3]
    shuffled_pool = rng.permutation(pick)
    shuffled, start = [], 0
    for g in members:
        shuffled.append(shuffled_pool[start:start + len(g)])
        start += len(g)

    result = {
        "gallery": consistency(gallery, mean_xy, speed),
        "random members": consistency(members, mean_xy, speed),
        "shuffled labels": consistency(shuffled, mean_xy, speed),
    }
    return manifest, result, source, n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--old", type=Path, required=True, help="bank whose clusters looked consistent")
    p.add_argument("--new", type=Path, required=True, help="bank whose clusters look random")
    p.add_argument("--sample-size", type=int, default=500_000, help="random patches drawn per bank for (b) and (c)")
    p.add_argument("--per-cluster", type=int, default=30, help="most random members used per cluster")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    banks = {}
    for name, path in (("old", args.old), ("new", args.new)):
        banks[name] = analyse(path.expanduser(), args.sample_size, args.per_cluster, args.seed)

    print("1. Settings that differ")
    old_s = flat({k: banks["old"][0].get(k) for k in SETTINGS})
    new_s = flat({k: banks["new"][0].get(k) for k in SETTINGS})
    diffs = [k for k in sorted(set(old_s) | set(new_s)) if old_s.get(k) != new_s.get(k)]
    for key in diffs:
        print(f"  {key}\n     old: {old_s.get(key)}\n     new: {new_s.get(key)}")
    if not diffs:
        print("  none")

    print("\n2. Recorded cluster quality            old            new")
    for label, path in QUALITY:
        values = [dig(banks[b][0], path) for b in ("old", "new")]
        show = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in values]
        print(f"  {label:34s}{show[0]:>12s}   {show[1]:>12s}")

    print("\n3. Motion consistency inside clusters (moving patches; medians over clusters)")
    print("                         direction agreement R      speed CV        clusters")
    print("                           old       new          old     new      old    new")
    for kind in ("gallery", "random members", "shuffled labels"):
        (ro, co, no), (rn, cn, nn) = banks["old"][1][kind], banks["new"][1][kind]
        print(f"  {kind:22s}{ro:8.3f}  {rn:8.3f}     {co:7.3f} {cn:7.3f}   {no:6d} {nn:6d}")
    print(f"\n  gallery source: old = {banks['old'][2]}; new = {banks['new'][2]}")
    print(f"  patches in bank: old = {banks['old'][3]:,}; new = {banks['new'][3]:,}")
    print("  R near 1 and CV near 0 = consistent; values near the shuffled row = no better than random.")


if __name__ == "__main__":
    main()
