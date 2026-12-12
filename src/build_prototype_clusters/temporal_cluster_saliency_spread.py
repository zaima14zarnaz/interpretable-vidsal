#!/usr/bin/env python3
"""Do the ORIGINAL temporal clusters say anything about saliency? No model involved.

Reads a cluster bank made by form_temporal_clusters.py, looks up the ground-truth
saliency of every member patch, and reports for each cluster the mean and standard
deviation (SD) of that saliency. Then it compares two spreads:

    within clusters   how much saliency varies among patches of the SAME cluster
    between clusters  how much the cluster means differ from EACH OTHER

Clusters are informative when the means differ a lot compared with the SD inside them.

    python temporal_cluster_saliency_spread.py --bank /path/to/temporal_bank
    python temporal_cluster_saliency_spread.py --bank ... --max-frames 200     # quick trial

--bank is the folder with manifest.json; for the model's own bank use
TEMPORAL_CLUSTER_DIR from train.py.

Saliency unit: each frame's map is averaged over the 7 x 12 patches and divided by the
frame's mean. 1.0 = as salient as the average patch of that frame, 3.0 = three times that.

Outputs (in --output-dir)
    per_cluster.csv   one row per cluster: patches, videos, mean, SD, percentiles ...
    summary.json      the overall numbers that are also printed
    spread.png        cluster means with their SD, and the variance explained
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

MAP_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# ------------------------------------------------------------------------- inputs

def load_bank(bank: Path):
    """(frames, labels [F, N], roles [F, N], cluster roles, grid) of a finished bank."""
    manifest = json.loads((bank / "manifest.json").read_text())
    if manifest.get("status") not in ("complete", "clusters_complete") and not manifest.get("num_prototypes"):
        raise SystemExit(f"{bank} is not a finished bank (status: {manifest.get('status')}).")
    grid = (manifest["stage4_grid"]["H"], manifest["stage4_grid"]["W"])
    n = grid[0] * grid[1]
    labels = np.load(bank / "descriptors/prototype_ids.npy", mmap_mode="r")
    roles = np.load(bank / "descriptors/role.npy", mmap_mode="r")
    database = bank / manifest.get("database", "temporal_clusters.sqlite")
    con = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    frames = con.execute(
        "SELECT id,video,window_start,target_name,source_path FROM frames ORDER BY id"
    ).fetchall()
    if len(labels) != len(frames) * n or len(roles) != len(labels):
        raise SystemExit(f"{len(labels)} labels do not match {len(frames)} frames x {n} patches.")
    # The arrays are used as [frame, row * cols + col]. Check that against the database.
    for frame in {0, len(frames) // 2, len(frames) - 1}:
        for p in con.execute("SELECT descriptor_index,row,col,prototype_id FROM patches WHERE frame_id=?",
                             (frames[frame]["id"],)):
            index = frame * n + p["row"] * grid[1] + p["col"]
            if frames[frame]["id"] != frame or p["descriptor_index"] != index or labels[index] != p["prototype_id"]:
                raise SystemExit("The bank's arrays and database disagree about patch order.")
    con.close()
    cluster_roles = [c["role"] for c in sorted(manifest["clusters"], key=lambda c: c["prototype_id"])]
    return frames, labels.reshape(-1, n), roles.reshape(-1, n), cluster_roles, grid


class MapFinder:
    """Ground-truth saliency map belonging to a frame, matched by file name."""

    def __init__(self, dataset_root, folder):
        self.root, self.folder, self.index = dataset_root, folder, {}

    def video_dir(self, frame) -> Path:
        if self.root is not None:
            return self.root / "train" / frame["video"]
        return Path(frame["source_path"]).parent.parent

    def prepare(self, frames) -> None:
        for frame in frames:
            video = self.video_dir(frame)
            if video in self.index:
                continue
            maps = video / self.folder
            if not maps.is_dir():
                present = sorted(p.name for p in video.iterdir() if p.is_dir()) if video.is_dir() else "nothing"
                raise SystemExit(f"No folder {maps}. Found there: {present}. Set --map-dir (continuous "
                                 "saliency maps, not fixations) or --dataset-root.")
            files = [p for p in maps.iterdir() if p.suffix.lower() in MAP_SUFFIXES]
            by_name = {p.stem: p for p in files}
            by_number = {int(p.stem): p for p in files if p.stem.isdigit()}
            self.index[video] = by_name, by_number

    def path(self, frame) -> Path:
        stem = Path(frame["target_name"]).stem
        by_name, by_number = self.index[self.video_dir(frame)]
        found = by_name.get(stem) or (by_number.get(int(stem)) if stem.isdigit() else None)
        if found is None:
            raise SystemExit(f"No saliency map for {frame['video']}/{frame['target_name']} in "
                             f"{self.video_dir(frame) / self.folder}.")
        return found


def patch_saliency(path: Path, grid) -> np.ndarray:
    """Average saliency of each patch, divided by the frame mean; NaN if the map is empty."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise SystemExit(f"Cannot read {path}")
    cells = cv2.resize(image.astype(np.float32), (grid[1], grid[0]), interpolation=cv2.INTER_AREA).ravel()
    mean = cells.mean()
    return cells / mean if mean > 0 else np.full(cells.size, np.nan, np.float32)


# --------------------------------------------------------------------- statistics

def group_stats(ids, values, size):
    """(count, mean, SD) per id; SD uses n - 1 and is NaN below two patches."""
    count = np.bincount(ids, minlength=size).astype(float)
    total = np.bincount(ids, values, minlength=size)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
        square = np.bincount(ids, (values - mean[ids]) ** 2, minlength=size)
        sd = np.where(count > 1, np.sqrt(square / (count - 1)), np.nan)
    return count, mean, sd


def spread(ids, values, size):
    """Within-group SD, between-group SD of the means, and share of variance between groups."""
    count, mean, _ = group_stats(ids, values, size)
    seen = count > 0
    overall = values.mean()
    between = (count[seen] * (mean[seen] - overall) ** 2).sum() / len(values)
    within = ((values - mean[ids]) ** 2).mean()
    return float(np.sqrt(within)), float(np.sqrt(between)), float(between / (between + within))


def held_out(ids, values, videos, size, seed, prior=20.0):
    """Share of variance explained on videos that did not supply the averages (2 halves)."""
    names = np.unique(videos)
    half = np.random.default_rng(seed).permutation(names)[: len(names) // 2]
    first = np.isin(videos, half)
    error = total = 0.0
    for fit, test in ((first, ~first), (~first, first)):
        if not fit.any() or not test.any():
            return float("nan")
        overall = values[fit].mean()
        count = np.bincount(ids[fit], minlength=size)
        average = (np.bincount(ids[fit], values[fit], minlength=size) + prior * overall) / (count + prior)
        error += ((values[test] - average[ids[test]]) ** 2).sum()
        total += ((values[test] - values[test].mean()) ** 2).sum()
    return float(1 - error / total)


# -------------------------------------------------------------------------- figure

def draw(path, mean, sd, count, min_patches, explained) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    keep = np.flatnonzero((count >= min_patches) & np.isfinite(sd))
    order = keep[np.argsort(mean[keep])]
    x, m, s = np.arange(1, len(order) + 1), mean[order], sd[order]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), width_ratios=[2.3, 1], layout="constrained")
    a.fill_between(x, np.maximum(m - s, 0), m + s, color="#f2c79a", lw=0, label="mean ± 1 SD of its patches")
    a.plot(x, m, color="#b35806", lw=1.8, label="cluster mean")
    a.axhline(1, color="0.35", lw=0.9, ls="--", label="average patch")
    a.set(xlabel="Temporal clusters, sorted by mean saliency", ylabel="Patch saliency (frame mean = 1)",
          title="Saliency within and across temporal clusters")
    a.set_ylim(0, (m + s).max() * 1.35)
    a.margins(x=0.02)
    a.legend(loc="upper left")
    names = list(explained)
    values = [100 * max(explained[k], 0) for k in names]
    b.bar(names, values, color=["#b35806", "0.6"], width=0.6)
    for i, v in enumerate(values):
        b.annotate(f"{100 * explained[names[i]]:.1f}%", (i, v), xytext=(0, 3),
                   textcoords="offset points", ha="center", fontsize=8)
    b.set(ylabel="Saliency variance explained (%)", title="On held-out videos")
    b.set_ylim(0, max(max(values) * 1.25, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------- main

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--map-dir", default="maps", help="folder with saliency maps inside each video folder")
    p.add_argument("--dataset-root", type=Path, help="only if the images moved since the bank was built")
    p.add_argument("--output-dir", type=Path, default=Path("evaluation_outputs/temporal_cluster_spread"))
    p.add_argument("--stride", type=int, default=32,
                   help="use windows starting at multiples of this (default 32; 1 = every window in the bank)")
    p.add_argument("--max-frames", type=int, help="trial run: random subset of this many frames")
    p.add_argument("--min-patches", type=int, default=30, help="clusters below this are left out of the rankings")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    frames, labels, roles, cluster_roles, grid = load_bank(args.bank.expanduser())
    k, n = len(cluster_roles), grid[0] * grid[1]
    use = np.array([i for i, f in enumerate(frames) if f["window_start"] % args.stride == 0])
    if not len(use):
        raise SystemExit("No windows match --stride.")
    if args.max_frames and len(use) > args.max_frames:
        use = np.sort(rng.choice(use, args.max_frames, replace=False))
    print(f"Bank: {args.bank} | {k} clusters | using {len(use)} of {len(frames)} frames")

    chosen = [frames[i] for i in use]
    finder = MapFinder(args.dataset_root, args.map_dir)
    finder.prepare(chosen)
    paths = [finder.path(f) for f in chosen]
    with ThreadPoolExecutor(args.workers) as pool:
        saliency = np.stack(list(pool.map(lambda p: patch_saliency(p, grid), paths)))   # [F, N]
    valid = np.isfinite(saliency).all(1)
    if not valid.any():
        raise SystemExit("Every saliency map is empty: is --map-dir right?")
    sample = cv2.imread(str(paths[int(np.flatnonzero(valid)[0])]), cv2.IMREAD_GRAYSCALE)
    if len(np.unique(sample)) <= 2:
        raise SystemExit(f"{args.map_dir} holds two-valued images, so these look like fixations, not "
                         "saliency maps. Set --map-dir.")
    saliency, use = saliency[valid].astype(np.float64), use[valid]
    label_grid, role_grid = np.asarray(labels[use]), np.asarray(roles[use])

    values, ids = saliency.ravel(), label_grid.ravel().astype(np.int64)
    position = np.tile(np.arange(n), len(use))
    video_names = np.array([frames[i]["video"] for i in use])
    _, video_ids = np.unique(video_names, return_inverse=True)
    videos = np.repeat(video_ids, n)
    top = max(1, n // 10)                                         # the 8 most salient patches
    is_top = (np.argsort(np.argsort(-saliency, axis=1, kind="stable"), axis=1) < top).ravel()

    # Per-cluster table
    count, mean, sd = group_stats(ids, values, k)
    order = np.argsort(ids, kind="stable")
    members = np.split(order, np.cumsum(count.astype(np.int64))[:-1])
    table = []
    for c in range(k):
        rows = members[c]
        quantiles = np.percentile(values[rows], [10, 50, 90]) if len(rows) else [np.nan] * 3
        table.append({
            "cluster": c, "role": cluster_roles[c], "patches": int(count[c]),
            "share_of_patches": count[c] / len(values), "videos": len(np.unique(videos[rows])),
            "mean_saliency": mean[c], "sd_saliency": sd[c],
            "sd_over_mean": sd[c] / mean[c] if len(rows) and mean[c] > 0 else np.nan,
            "p10": quantiles[0], "median": quantiles[1], "p90": quantiles[2],
            "share_in_frame_top8": is_top[rows].mean() if len(rows) else np.nan,
        })
    table.sort(key=lambda r: -np.nan_to_num(r["mean_saliency"], nan=-1))

    # Overall comparison
    within, between, share = spread(ids, values, k)
    shuffled = rng.permuted(label_grid, axis=1).ravel().astype(np.int64)   # same clusters, random patches
    _, _, share_shuffled = spread(shuffled, values, k)
    _, _, share_position = spread(position, values, n)
    moving = role_grid.ravel() == 2
    ranked = (count >= args.min_patches) & np.isfinite(sd)
    if not ranked.any():
        raise SystemExit(f"No cluster has {args.min_patches} patches; use more frames or lower --min-patches.")
    distinct = float((np.abs(mean[ranked] - values.mean()) > within).mean())
    summary = {
        "bank": str(args.bank), "clusters": k, "frames": len(use), "patches": len(values),
        "videos": int(len(np.unique(video_ids))), "empty_maps_skipped": int((~valid).sum()),
        "stride": args.stride, "max_frames": args.max_frames,
        "overall_sd": float(values.std()),
        "within_cluster_sd": within, "between_cluster_sd": between,
        "between_over_within": between / within,
        "variance_explained": share,
        "variance_explained_shuffled_labels": share_shuffled,
        "variance_explained_by_location": share_position,
        "held_out_variance_explained": held_out(ids, values, videos, k, args.seed),
        "held_out_variance_explained_by_location": held_out(position, values, videos, n, args.seed),
        "held_out_variance_explained_moving_only":
            held_out(ids[moving], values[moving], videos[moving], k, args.seed) if moving.any() else None,
        "patch_share_by_role": {name: float((role_grid == r).mean())
                                for r, name in enumerate(("invalid", "static", "moving"))},
        "clusters_ranked": int(ranked.sum()), "min_patches": args.min_patches,
        "share_of_clusters_more_than_one_within_sd_from_average": distinct,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "per_cluster.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows({key: round(v, 5) if isinstance(v, float) else v for key, v in r.items()} for r in table)
    clean = json.loads(json.dumps(summary), parse_constant=lambda _: None)
    (args.output_dir / "summary.json").write_text(json.dumps(clean, indent=2) + "\n")
    draw(args.output_dir / "spread.png", mean, sd, count, args.min_patches, {
        "Temporal\ncluster": summary["held_out_variance_explained"],
        "Patch\nlocation": summary["held_out_variance_explained_by_location"],
    })

    # Report
    print(f"{len(use)} frames | {summary['videos']} videos | {len(values)} patches | patches by type: "
          + ", ".join(f"{name} {100 * v:.1f}%" for name, v in summary["patch_share_by_role"].items()))
    shown = [r for r in table if ranked[r["cluster"]]]
    for title, rows in (("Most salient clusters", shown[:5]), ("Least salient clusters", shown[-5:])):
        print(f"\n{title} (at least {args.min_patches} patches)")
        print("  cluster  type     patches  videos   mean     SD   in frame's top 8")
        for r in rows:
            print(f"  {r['cluster']:7d}  {r['role']:8s}{r['patches']:8d}{r['videos']:8d}"
                  f"{r['mean_saliency']:7.2f}{r['sd_saliency']:7.2f}{100 * r['share_in_frame_top8']:12.1f}%")
    print("\nSpread of patch saliency (1.0 = average patch)")
    print(f"  within clusters  (typical SD inside a cluster)   {within:.3f}")
    print(f"  between clusters (SD of the cluster means)       {between:.3f}")
    print(f"  between / within                                 {between / within:.3f}")
    print(f"  clusters whose mean is more than one within-SD from average: {100 * distinct:.1f}%")
    print("\nShare of saliency variance explained             these videos   held-out videos")
    print(f"  temporal cluster                               {100 * share:10.1f}%"
          f"{100 * summary['held_out_variance_explained']:17.1f}%")
    print(f"  temporal cluster, shuffled within each frame   {100 * share_shuffled:10.1f}%")
    print(f"  patch location (centre bias)                   {100 * share_position:10.1f}%"
          f"{100 * summary['held_out_variance_explained_by_location']:17.1f}%")
    if summary["held_out_variance_explained_moving_only"] is not None:
        print(f"  temporal cluster, moving patches only                     "
              f"{100 * summary['held_out_variance_explained_moving_only']:17.1f}%")
    if args.max_frames:
        print("\nTrial run on a subset of frames: do not report these numbers.")
    print(f"\nSaved per_cluster.csv, summary.json and spread.png to {args.output_dir}")


if __name__ == "__main__":
    main()
