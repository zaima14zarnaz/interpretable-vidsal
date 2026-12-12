#!/usr/bin/env python3
"""Are patches that move more also more salient? No model and no clusters involved.

Puts every training patch into a bin by how much it moves AFTER camera motion is removed,
then shows the ground-truth saliency of the patches in each bin.

    python motion_vs_saliency.py --bank /path/to/temporal_bank --max-frames 200    # quick trial
    python motion_vs_saliency.py --bank /path/to/temporal_bank                     # gaps 2, 4 and 8
    python motion_vs_saliency.py --bank /path/to/temporal_bank --flow-gaps 8 --max-frames 2000
    python motion_vs_saliency.py --bank /path/to/temporal_bank --measure contrast

Keep this file next to temporal_cluster_saliency_spread.py and form_temporal_clusters.py;
it reuses their loading and optical-flow code.

--flow-gaps 2 4 8   (default) frames between the two images used for optical flow. Each gap is
                    analysed SEPARATELY: frame t-2 -> t, frame t-4 -> t, frame t-8 -> t. Small gaps
                    suit fast motion, large gaps make slow motion visible. Speeds are divided by
                    the gap, so all are in pixels per frame. Camera-motion removal, validity
                    checks and patch size are taken from the bank's own settings. The bank
                    supplies the list of frames; its stored flow is reused when you ask for the
                    gap it was built with, and everything else is extracted from the images.
--max-frames N      use a random subset of N target frames (the same ones for every gap).

Extracted flow is saved in the output folder and reused by later runs with the same settings.

--measure speed     (default) average speed of the patch's pixels, in pixels per frame on the
                    224 x 384 canvas. form_temporal_clusters.py subtracts the camera's motion
                    VECTOR from every pixel first and then takes the length, so a camera pan
                    does not count as motion.
--measure contrast  how different the patch's motion is from its (up to 8) neighbours': length
                    of (its mean motion vector - the average of theirs).

Bins: by default split at percentiles 20 40 60 80 90 95 99 of the motion measure, so the
fastest patches get bins of their own. Use --edges for fixed limits, e.g. --edges 0.1 0.5 1 2 4.

Saliency: 1.0 = the average patch of that frame. "Salient" = among the 8 most salient of the
84 patches in its frame, so 9.5% of all patches are salient by definition.

"Expected from location": salient share a bin would have if only its patches' positions in
the frame mattered. Moving patches may sit near the centre, where people look anyway; motion
itself matters only as far as the observed share departs from this.

Direction check (made with --measure speed): does the DIRECTION of motion matter?
Every patch goes into one of 10 groups, using its motion after camera motion is removed:
  N NE E SE S SW W NW   direction of the patch's mean motion vector as seen in the image
                        (N = up, E = right), each covering 45 degrees
  Mixed                 the patch moves, but its pixels move in different directions:
                        length of the mean vector / mean speed is below --mixed-below (0.5).
                        1 = all pixels move the same way, 0 = their motions cancel out
  Still                 slower than --still-below; its direction would only be noise.
                        Default: the static threshold the bank was built with
"Expected from location and speed": the salient share a group would have if only its patches'
positions and speeds mattered. Direction itself matters only as far as the bars depart from this.

Outputs, per gap: <measure>_gap<G>_bins.csv, _summary.json and _vs_saliency.png
                  direction_gap<G>_groups.csv, _summary.json and _vs_saliency.png
With several gaps also <measure>_gap_comparison.png
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing
import sqlite3
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

from temporal_cluster_saliency_spread import MapFinder, held_out, load_bank, patch_saliency

PERCENTILES = (20, 40, 60, 80, 90, 95, 99)
MEASURES = {
    "speed": ("Patch speed after removing camera motion (pixels/frame)", "Motion"),
    "contrast": ("Motion difference from neighbouring patches (pixels/frame)", "Motion contrast"),
}
DIRECTIONS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
DIRECTION_GROUPS = (*DIRECTIONS, "Mixed", "Still")
MIXED, STILL = 8, 9


# ------------------------------------------------------------------ flow extraction

def flow_settings(manifest, estimator, seed) -> argparse.Namespace:
    """The bank's own flow settings, as form_temporal_clusters.py expects them."""
    d = manifest["descriptor"]
    return argparse.Namespace(
        resize_to=list(manifest["flow_provenance"]["estimator"]["canvas"]), patch_size=list(d["patch_size"]),
        flow_estimator=estimator, raft_updates=12, seed=manifest.get("viewer_camera_seed", manifest.get("seed", seed)),
        camera_motion=d["camera_motion"], camera_ransac_threshold=d["camera_ransac_threshold"],
        flow_static_threshold=d["flow_static_threshold"], min_flow_valid_fraction=d["min_flow_valid_fraction"],
        flow_fb_absolute=d["forward_backward_absolute"], flow_fb_relative=d["forward_backward_relative"],
    )


_worker = {}


def _start_worker(settings):
    import form_temporal_clusters as ftc
    cv2.setNumThreads(1)
    _worker.update(ftc=ftc, settings=settings, estimator=ftc.FlowEstimator(settings))


def _extract(job):
    """(speed [N], mean motion [N, 2], usable [N]) for one frame pair."""
    previous, current, gap = job
    ftc, s = _worker["ftc"], _worker["settings"]
    a, b = (ftc.read_canvas(p, s.resize_to) for p in (previous, current))
    forward, backward = _worker["estimator"].estimate(a, b)
    valid = ftc.target_flow_validity(forward, backward, s.flow_fb_absolute, s.flow_fb_relative)
    gh, gw = (size // p for size, p in zip(s.resize_to, s.patch_size))
    out, _ = ftc.summarize_flow(backward, valid, gh, gw, s, gap)     # removes camera motion first
    return out["flow_magnitude"], out["flow_mean"], out["flow_valid_fraction"] >= s.min_flow_valid_fraction


def image_pairs(bank, manifest, use, gap, dataset_root):
    """(previous image, target image, gap) for each used frame."""
    import form_temporal_clusters as ftc
    with sqlite3.connect(f"{(bank / manifest.get('database', 'temporal_clusters.sqlite')).resolve().as_uri()}?mode=ro",
                         uri=True) as con:
        table = con.execute("SELECT video,target_index,target_name,source_path FROM frames ORDER BY id").fetchall()
    listing, jobs = {}, []
    for i in use:
        video, target, name, source = table[i]
        folder = dataset_root / "train" / video / "images" if dataset_root else Path(source).parent
        if folder not in listing:
            listing[folder] = sorted((p for p in folder.iterdir() if p.suffix.lower() in ftc.IMAGE_SUFFIXES),
                                     key=lambda p: ftc.natural_key(p.name))
        images = listing[folder]
        if target >= len(images) or images[target].name != name:
            raise SystemExit(f"{folder} no longer matches the bank at frame {name}; check --dataset-root.")
        if gap > target:
            raise SystemExit(f"Gap {gap} reaches before the start of video {video}.")
        jobs.append((images[target - gap], images[target], gap))
    return jobs


def get_flow(bank, manifest, frames, use, n, gap, args):
    """speed [F, N], mean motion [F, N, 2], usable [F, N] for one gap; camera motion removed."""
    if manifest["descriptor"]["flow_frame_gaps"] == [gap]:
        print(f"Gap {gap}: using the flow stored in the bank")

        def read(name, *tail):
            data = np.load(bank / "descriptors" / f"{name}.npy", mmap_mode="r")
            return np.asarray(data.reshape(len(frames), n, *tail)[use])

        return read("flow_magnitude"), read("flow_mean", 2), read("flow_valid").astype(bool)
    settings = flow_settings(manifest, args.flow_estimator, args.seed)
    jobs = image_pairs(bank, manifest, use, gap, args.dataset_root)
    identity = hashlib.sha256(json.dumps(
        [sorted(vars(settings).items()), gap, cv2.__version__, [str(j[1]) for j in jobs]], default=str
    ).encode()).hexdigest()
    cache = args.output_dir / "flow" / f"gap{gap}_{identity[:16]}.npz"
    if cache.is_file():
        print(f"Gap {gap}: reusing {cache}")
        with np.load(cache) as saved:
            return saved["speed"], saved["mean_xy"], saved["valid"]
    print(f"Gap {gap}: extracting flow for {len(jobs)} frames ({args.flow_estimator}, {args.workers} processes)", flush=True)
    results = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_start_worker, initargs=(settings,)) as pool:
        for i, result in enumerate(pool.map(_extract, jobs, chunksize=8), 1):
            results.append(result)
            if i % 1000 == 0:
                print(f"  {i} / {len(jobs)}", flush=True)
    speed, mean_xy, valid = (np.stack(x) for x in zip(*results))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, speed=speed, mean_xy=mean_xy, valid=valid)
    return speed, mean_xy, valid


# ------------------------------------------------------------------------ analysis

def motion_contrast(mean_xy: np.ndarray, valid: np.ndarray, grid) -> np.ndarray:
    """|own motion - average motion of valid 8-neighbours|; NaN without valid neighbours."""
    h, w = grid
    vectors = np.where(valid[..., None], mean_xy, 0).reshape(-1, h, w, 2).astype(np.float64)
    ok = valid.reshape(-1, h, w).astype(np.float64)
    v = np.pad(vectors, ((0, 0), (1, 1), (1, 1), (0, 0)))
    o = np.pad(ok, ((0, 0), (1, 1), (1, 1)))
    total, count = np.zeros_like(vectors), np.zeros_like(ok)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                window = np.s_[:, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
                total += v[window]
                count += o[window]
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.linalg.norm(vectors - total / count[..., None], axis=-1)
    return np.where((count > 0) & (ok > 0), result, np.nan).reshape(valid.shape)


def share_interval(bins, salient, videos, k, seed, repeats=1000):
    """95% interval of the salient share per bin, resampling whole videos."""
    n_videos = videos.max() + 1
    key = videos * k + bins
    count = np.bincount(key, minlength=n_videos * k).reshape(n_videos, k).astype(float)
    hits = np.bincount(key, salient, minlength=n_videos * k).reshape(n_videos, k)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_videos, np.full(n_videos, 1 / n_videos), size=repeats)
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = (weights @ hits) / (weights @ count)
    return np.nanpercentile(shares, [2.5, 97.5], axis=0)


def direction_groups(mean_xy, speed, still_below, mixed_below) -> np.ndarray:
    """Index into DIRECTION_GROUPS for each patch. mean_xy is (x right, y down)."""
    x, y = mean_xy[..., 0].astype(np.float64), mean_xy[..., 1].astype(np.float64)
    clockwise_from_north = np.degrees(np.arctan2(x, -y)) % 360
    group = np.floor((clockwise_from_north + 22.5) / 45).astype(int) % 8
    agreement = np.hypot(x, y) / np.maximum(speed, 1e-12)
    group[agreement < mixed_below] = MIXED
    group[speed < still_below] = STILL
    return group


def analyse_direction(speed, mean_xy, flow_ok, saliency, salient, video_ids, gap, still_below, args):
    """Salient share per motion direction; saves a table, a summary and a figure."""
    n, k = saliency.shape[1], len(DIRECTION_GROUPS)
    valid = flow_ok & np.isfinite(speed) & np.isfinite(mean_xy).all(-1)
    _, videos = np.unique(np.broadcast_to(video_ids[:, None], valid.shape)[valid], return_inverse=True)
    position = np.broadcast_to(np.arange(n), valid.shape)[valid]
    speed, mean_xy, values = speed[valid].astype(np.float64), mean_xy[valid], saliency[valid]
    hit = salient[valid].astype(float)
    group = direction_groups(mean_xy, speed, still_below, args.mixed_below)

    inner = np.percentile(speed, PERCENTILES)
    speed_bin, bins = np.searchsorted(inner, speed, side="right"), len(inner) + 1
    cell = position * bins + speed_bin
    cells = np.bincount(cell, minlength=n * bins)
    expected = (np.bincount(cell, hit, minlength=n * bins) / np.maximum(cells, 1))[cell]
    low, high = share_interval(group, hit, videos, k, args.seed)

    rows = []
    for g, name in enumerate(DIRECTION_GROUPS):
        member = group == g
        count = int(member.sum())
        mean = lambda a: float(a[member].mean()) if count else float("nan")
        rows.append({
            "gap": gap, "direction": name, "patches": count, "share_of_all_patches": count / len(hit),
            "share_of_salient_patches": float(hit[member].sum() / hit.sum()),
            "videos": len(np.unique(videos[member])), "mean_speed": mean(speed), "mean_saliency": mean(values),
            "salient_share": mean(hit), "salient_share_low": float(low[g]), "salient_share_high": float(high[g]),
            "salient_share_expected_from_location_and_speed": mean(expected),
        })
    # What direction adds once speed is known: all patches, then only those with a clear direction.
    explained = {}
    for name, m in (("all_patches", np.ones(len(hit), bool)), ("patches_with_one_of_8_directions", group < 8)):
        if not m.any():
            continue
        explained[name] = {
            "patches": int(m.sum()),
            "speed": held_out(speed_bin[m], values[m], videos[m], bins, args.seed),
            "speed_and_direction": held_out((speed_bin * k + group)[m], values[m], videos[m], bins * k, args.seed),
            "location": held_out(position[m], values[m], videos[m], n, args.seed),
        }
    summary = {
        "bank": str(args.bank), "flow_gap": gap, "frames": len(saliency), "videos": int(videos.max() + 1),
        "patches": len(hit), "still_below_pixels_per_frame": still_below, "mixed_below_agreement": args.mixed_below,
        "max_frames": args.max_frames, "salient_share_all_patches": float(hit.mean()),
        "held_out_variance_explained": explained, "groups": rows,
    }
    stem = args.output_dir / f"direction_gap{gap}"
    with open(f"{stem}_groups.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: round(v, 5) if isinstance(v, float) else v for key, v in r.items()} for r in rows)
    Path(f"{stem}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    draw_direction(f"{stem}_vs_saliency.png", rows, hit.mean(), gap)

    print(f"\nDirection of motion (still: below {still_below:g} pixels/frame; mixed: agreement below {args.mixed_below:g})")
    print("  direction   patches   of all   of salient   salient       95% interval   expected from location and speed")
    for r in rows:
        print(f"  {r['direction']:9s}{r['patches']:10d}{100 * r['share_of_all_patches']:8.1f}%"
              f"{100 * r['share_of_salient_patches']:12.1f}%{100 * r['salient_share']:9.1f}%"
              f"{100 * r['salient_share_low']:11.1f} - {100 * r['salient_share_high']:4.1f}%"
              f"{100 * r['salient_share_expected_from_location_and_speed']:18.1f}%")
    print("  Saliency variance explained on held-out videos")
    for name, e in explained.items():
        print(f"    {name.replace('_', ' '):34s} speed {100 * e['speed']:5.2f}%   speed + direction "
              f"{100 * e['speed_and_direction']:5.2f}%   (location {100 * e['location']:.2f}%)")


def short(v: float) -> str:
    return "<0.01" if 0 < v < 0.01 else f"{v:.2f}" if v < 10 else f"{v:.0f}"


def draw(path, rows, groups, measure, chance, gap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    x = np.arange(len(rows))
    get = lambda name: np.array([r[name] for r in rows], float)
    mean, sd = get("mean_saliency"), get("sd_saliency")
    color, grey = "#b35806", "0.45"
    fig, axes = plt.subplots(3, 1, figsize=(5.2, 7.6), sharex=True, layout="constrained")

    a = axes[0]
    a.errorbar(x, mean, yerr=[np.minimum(sd, mean), sd], fmt="o", ms=5, color=color, ecolor="#e0a36c",
               elinewidth=1.6, capsize=3, label="mean ± 1 SD (cut at 0)")
    a.axhline(1, color=grey, lw=0.9, ls="--", label="average patch")
    a.set(ylabel="Saliency (frame mean = 1)", title=f"Mean saliency in each motion bin (flow over {gap} frames)")
    a.set_ylim(0, (mean + sd).max() * 1.35)
    a.legend(loc="upper left", ncols=2)

    b = axes[1]
    stats = [dict(zip(("whislo", "q1", "med", "q3", "whishi"), np.percentile(g, [10, 25, 50, 75, 90])))
             for g in groups]
    b.bxp(stats, positions=x, widths=0.55, showfliers=False, patch_artist=True,
          boxprops=dict(facecolor="#f2c79a", edgecolor=color), medianprops=dict(color="black", lw=1.6),
          whiskerprops=dict(color=color), capprops=dict(color=color), manage_ticks=False)
    b.axhline(1, color=grey, lw=0.9, ls="--")
    b.set(ylabel="Saliency (frame mean = 1)",
          title="Distribution: median, middle 50%, whiskers 10th to 90th percentile")
    b.set_ylim(bottom=0)

    c = axes[2]
    share, low, high = 100 * get("salient_share"), 100 * get("salient_share_low"), 100 * get("salient_share_high")
    c.bar(x, share, width=0.6, color=color, label="observed, with 95% interval")
    c.errorbar(x, share, yerr=[share - low, high - share], fmt="none", ecolor="black", elinewidth=1, capsize=2)
    c.plot(x, 100 * get("salient_share_expected_from_location"), "D", ms=5, mfc="white", mec="black",
           label="expected from location")
    c.axhline(100 * chance, color=grey, lw=0.9, ls="--", label=f"all patches ({100 * chance:.1f}%)")
    c.set(ylabel="Salient patches (%)", title="Share of patches among the frame's most salient 8")
    c.set_ylim(0, max(high.max(), share.max()) * 1.5)
    c.legend(loc="upper left", ncols=1)
    c.set_xticks(x, [f"{short(r['from'])}\nto {short(r['to'])}\n({100 * r['share_of_patches']:.0f}%)" for r in rows])
    c.set_xlabel(MEASURES[measure][0] + "\nin brackets: share of all patches")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def draw_direction(path, rows, chance, gap):
    """Top: how patches are divided over the directions. Bottom: salient share in each."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
        "xtick.labelsize": 8, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    get = lambda name: 100 * np.array([r[name] for r in rows], float)
    x = np.arange(len(rows)) + np.r_[np.zeros(8), 0.5, 0.5]              # gap before Mixed and Still
    color, light = "#b35806", "#9a9a9a"
    fig, (a, b) = plt.subplots(2, 1, figsize=(5.6, 5.4), sharex=True, layout="constrained")

    every, salient = get("share_of_all_patches"), get("share_of_salient_patches")
    a.bar(x - 0.2, every, 0.38, color=light, label="all patches")
    a.bar(x + 0.2, salient, 0.38, color=color, label="salient patches")
    a.set(ylabel="Patches in each group (%)", title=f"How patches are divided by motion direction (flow over {gap} frames)")
    a.set_ylim(0, max(every.max(), salient.max()) * 1.3)
    a.legend(loc="upper left", ncols=2)

    share, low, high = get("salient_share"), get("salient_share_low"), get("salient_share_high")
    b.bar(x, share, 0.6, color=[color] * 8 + ["#e0a36c"] * 2, label="observed, with 95% interval")
    b.errorbar(x, share, yerr=[np.maximum(share - low, 0), np.maximum(high - share, 0)], fmt="none", ecolor="black",
               elinewidth=1, capsize=2)
    b.plot(x, get("salient_share_expected_from_location_and_speed"), "D", ms=5, mfc="white", mec="black",
           label="expected from location and speed")
    b.axhline(100 * chance, color="0.45", lw=0.9, ls="--", label=f"all patches ({100 * chance:.1f}%)")
    b.set(ylabel="Salient patches (%)", title="Share of each group's patches among the frame's most salient 8")
    b.set_ylim(0, np.nanmax(np.r_[high, share]) * 1.5)
    b.legend(loc="upper left", ncols=2)
    b.set_xticks(x, [f"{r['direction']}\n{arrow}" for r, arrow in zip(rows, "↑↗→↘↓↙←↖  ")])
    b.set_xlabel("Direction of the patch's mean motion in the image, without camera motion")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def draw_comparison(path, results, labels, measure, chance):
    """Mean saliency and salient share per bin, one line per flow gap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
    colors = plt.get_cmap("YlOrBr")(np.linspace(0.45, 0.95, len(results)))
    for color, marker, (gap, rows) in zip(colors, "osD^vP*X" * 4, results.items()):
        x = [r["bin"] - 1 for r in rows]
        a.plot(x, [r["mean_saliency"] for r in rows], marker=marker, ms=4, color=color, label=f"{gap} frames")
        b.plot(x, [100 * r["salient_share"] for r in rows], marker=marker, ms=4, color=color)
    a.axhline(1, color="0.45", lw=0.9, ls="--")
    b.axhline(100 * chance, color="0.45", lw=0.9, ls="--")
    for ax, y, title in ((a, "Mean saliency (frame mean = 1)", "Mean saliency by motion bin"),
                         (b, "Salient patches (%)", "Share among the frame's top 8")):
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
        ax.set_xlabel(MEASURES[measure][1] + (" percentile" if "%" in labels[0] else " (pixels/frame)"), fontsize=9)
        ax.set_ylabel(y, fontsize=9)
        ax.set_title(title, loc="left", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*a.get_legend_handles_labels(), title="Flow gap", fontsize=8, title_fontsize=8, frameon=False,
               loc="outside right center")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--measure", choices=list(MEASURES), default="speed")
    p.add_argument("--flow-gaps", type=int, nargs="+", default=[2, 4, 8], help="default: 2 4 8, analysed separately")
    p.add_argument("--flow-estimator", choices=("farneback", "dis-fast", "dis-ultrafast"), default="farneback")
    p.add_argument("--edges", type=float, nargs="+", help="fixed bin limits between the lowest and highest value")
    p.add_argument("--still-below", type=float,
                   help="direction check: patches slower than this (pixels/frame) count as still; "
                        "default: the bank's static threshold")
    p.add_argument("--mixed-below", type=float, default=0.5,
                   help="direction check: 'mixed' if |mean vector| / mean speed is below this (0 to 1)")
    p.add_argument("--map-dir", default="maps", help="folder with saliency maps inside each video folder")
    p.add_argument("--dataset-root", type=Path, help="only if the images moved since the bank was built")
    p.add_argument("--output-dir", type=Path, default=Path("evaluation_outputs/motion_vs_saliency"))
    p.add_argument("--stride", type=int, default=32)
    p.add_argument("--max-frames", type=int, help="use a random subset of this many target frames")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    args.flow_gaps = sorted(set(args.flow_gaps))
    if min(args.flow_gaps) < 1 or args.workers < 1 or (args.max_frames is not None and args.max_frames < 1):
        p.error("--flow-gaps, --workers and --max-frames must be positive.")
    if not 0 <= args.mixed_below <= 1 or (args.still_below is not None and args.still_below < 0):
        p.error("--mixed-below must be between 0 and 1 and --still-below must not be negative.")
    return args


def main():
    args = parse_args()
    bank = args.bank.expanduser()
    frames, _, _, _, grid = load_bank(bank)
    n = grid[0] * grid[1]
    use = np.array([i for i, f in enumerate(frames) if f["window_start"] % args.stride == 0])
    if not len(use):
        raise SystemExit("No windows match --stride.")
    if args.max_frames and len(use) > args.max_frames:
        use = np.sort(np.random.default_rng(args.seed).choice(use, args.max_frames, replace=False))
    chosen = [frames[i] for i in use]
    finder = MapFinder(args.dataset_root, args.map_dir)
    finder.prepare(chosen)
    paths = [finder.path(f) for f in chosen]
    with ThreadPoolExecutor(args.workers) as pool:
        saliency = np.stack(list(pool.map(lambda p: patch_saliency(p, grid), paths))).astype(np.float64)
    keep = np.isfinite(saliency).all(1)
    if not keep.any():
        raise SystemExit("Every saliency map is empty: is --map-dir right?")
    saliency, use = saliency[keep], use[keep]
    top = max(1, n // 10)
    salient = np.argsort(np.argsort(-saliency, axis=1, kind="stable"), axis=1) < top
    _, video_ids = np.unique([frames[i]["video"] for i in use], return_inverse=True)
    print(f"{len(use)} frames from {video_ids.max() + 1} videos")

    manifest = json.loads((bank / "manifest.json").read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results, summaries = {}, {}
    for gap in args.flow_gaps:
        print()
        speed, mean_xy, flow_ok = get_flow(bank, manifest, frames, use, n, gap, args)
        motion = speed.astype(np.float64) if args.measure == "speed" else motion_contrast(mean_xy, flow_ok, grid)
        results[gap], summaries[gap] = analyse(motion, flow_ok, saliency, salient, video_ids, gap, args)
        if args.measure == "speed":
            still_below = (manifest["descriptor"]["flow_static_threshold"] if args.still_below is None
                           else args.still_below)
            analyse_direction(speed, mean_xy, flow_ok, saliency, salient, video_ids, gap, float(still_below), args)

    if len(results) > 1:
        if args.edges:
            e = [f"{v:g}" for v in sorted(args.edges)]
            labels = [f"< {e[0]}"] + [f"{a}–{b}" for a, b in zip(e, e[1:])] + [f"> {e[-1]}"]
        else:
            e = (0, *PERCENTILES, 100)
            labels = [f"{a}–{b}%" for a, b in zip(e, e[1:])]
        draw_comparison(args.output_dir / f"{args.measure}_gap_comparison.png", results, labels,
                        args.measure, top / n)
        print("\nComparison    rank correlation   variance explained (held-out videos)")
        for gap, r in summaries.items():
            print(f"  gap {gap:3d}{r['spearman_motion_saliency']:16.3f}"
                  f"{100 * r['held_out_variance_explained_by_motion_bin']:18.1f}%")
        print(f"  location{'':14s}{100 * r['held_out_variance_explained_by_location']:18.1f}%")
    if args.max_frames:
        print(f"\nBased on a random subset of at most {args.max_frames} frames.")
    print(f"Saved to {args.output_dir}")


def analyse(motion, flow_ok, saliency, salient, video_ids, gap, args):
    """Bin the patches of one gap, save its table and figure, and return (rows, summary)."""
    n = saliency.shape[1]
    valid = flow_ok & np.isfinite(motion)
    if not valid.any():
        raise SystemExit(f"Gap {gap}: no patch has a reliable motion estimate.")
    expected = np.broadcast_to(salient.mean(0), salient.shape)[valid]    # how often each position is salient
    _, videos = np.unique(np.broadcast_to(video_ids[:, None], valid.shape)[valid], return_inverse=True)
    position = np.broadcast_to(np.arange(n), valid.shape)[valid]
    motion, values, hit = motion[valid], saliency[valid], salient[valid].astype(float)

    inner = np.array(sorted(set(args.edges))) if args.edges else np.percentile(motion, PERCENTILES)
    bins = np.searchsorted(inner, motion, side="right")
    used, bins = np.unique(bins, return_inverse=True)                    # drop empty bins
    k = len(used)
    if k < 2:
        raise SystemExit("Fewer than two motion bins contain patches; change --edges.")
    limits = np.r_[min(motion.min(), inner[0]), inner, max(motion.max(), inner[-1])]
    low, high = share_interval(bins, hit, videos, k, args.seed)

    groups, rows = [values[bins == b] for b in range(k)], []
    for b, group in enumerate(groups):
        member = bins == b
        rows.append({
            "gap": gap, "bin": int(used[b]) + 1, "from": float(limits[used[b]]), "to": float(limits[used[b] + 1]),
            "patches": len(group), "share_of_patches": len(group) / len(values),
            "videos": len(np.unique(videos[member])),
            "mean_saliency": float(group.mean()), "sd_saliency": float(group.std(ddof=1)) if len(group) > 1 else 0.0,
            "median_saliency": float(np.median(group)), "salient_share": float(hit[member].mean()),
            "salient_share_low": float(low[b]), "salient_share_high": float(high[b]),
            "salient_share_expected_from_location": float(expected[member].mean()),
        })
    summary = {
        "bank": str(args.bank), "measure": args.measure, "description": MEASURES[args.measure][0], "flow_gap": gap,
        "flow_estimator_if_extracted": args.flow_estimator,
        "frames": len(saliency), "videos": int(videos.max() + 1), "patches": len(values),
        "patches_without_reliable_motion_excluded": float(1 - valid.mean()),
        "stride": args.stride, "max_frames": args.max_frames,
        "spearman_motion_saliency": float(spearmanr(motion, values)[0]),
        "held_out_variance_explained_by_motion_bin": held_out(bins, values, videos, k, args.seed),
        "held_out_variance_explained_by_location": held_out(position, values, videos, n, args.seed),
        "salient_share_all_patches": float(hit.mean()), "bins": rows,
    }
    stem = args.output_dir / f"{args.measure}_gap{gap}"
    with open(f"{stem}_bins.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: round(v, 5) if isinstance(v, float) else v for key, v in r.items()} for r in rows)
    Path(f"{stem}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    draw(f"{stem}_vs_saliency.png", rows, groups, args.measure, hit.mean(), gap)

    print(f"{len(values)} patches | {100 * (1 - valid.mean()):.1f}% left out (no reliable motion estimate)")
    print(MEASURES[args.measure][0])
    print("  motion bin          patches   mean     SD  median   salient   expected from location")
    for r in rows:
        print(f"  {r['from']:7.3f} - {r['to']:7.3f}{r['patches']:10d}{r['mean_saliency']:7.2f}{r['sd_saliency']:7.2f}"
              f"{r['median_saliency']:8.2f}{100 * r['salient_share']:9.1f}%"
              f"{100 * r['salient_share_expected_from_location']:15.1f}%")
    return rows, summary


if __name__ == "__main__":
    main()
