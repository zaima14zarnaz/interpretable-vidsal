"""How far around a salient patch does saliency reach? Ground truth only: no model, no checkpoint.

    python gt_radius.py                      both datasets, training videos, at most 2000 frames each
    python gt_radius.py --split val          the same on the validation / testing videos
    python gt_radius.py --datasets dhf1k     one dataset

Needs only numpy and Pillow. Reads <root>/<dataset>/<split>/<video>/{maps,fixation}/.
Training videos are the default because the radius is a design choice, and design choices should not be
made on the data the paper reports results on.

Every frame is cut into the patch grids of the model: 7 x 12 (stage 4) and 14 x 24 (stage 3).
"Ring r" = the patches exactly r steps away (diagonals count as one step): 8, 16, 24 and 32 patches.
"Radius r" = rings 1 to r together. Saliency is divided by the frame's average, so 1 = average.

 A. How salient are the rings around a salient patch? Compared with the same places in other videos
    (centre bias) and with the rings around patches that are not salient.
 B. How much does each ring tell us about the patch in the middle? Share of the differences between the patches
    of a frame that is predicted by position + rings 1..r, on videos not used for fitting (5 folds).

Two ground truths: the blurred maps, and the raw fixation points. Blur alone makes neighbours of a salient
patch salient, so the fixation rows are the ones to rely on; B uses fixations only.
Brackets are 95% intervals from resampling whole videos.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

ROOT = "/data/quantization/zaima/videosal_datasets"
SPLITS = {"dhf1k": {"train": "train", "val": "val"}, "ucfsports": {"train": "training", "val": "testing"}}
GRIDS = {"stage 4": (7, 12), "stage 3": (14, 24)}
RADII = (1, 2, 3, 4)
SALIENT, NOT_SALIENT = .05, .60  # top 5% and bottom 60% of a frame's patches, by the blurred map
TARGETS = ("blurred map", "fixations")
FOLDS, DRAWS = 5, 2000


# -------------------------------------------------------------------- data
def find_frames(folder, limit):
    """[(video, frame name)], spread evenly over all frames of all videos that have both ground truths."""
    key = lambda name: [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", name)]
    frames = []
    for video in sorted(os.listdir(folder), key=key):
        maps, fixations = (os.path.join(folder, video, x) for x in ("maps", "fixation"))
        if os.path.isdir(maps) and os.path.isdir(fixations):
            both = set(os.listdir(maps)) & set(os.listdir(fixations))
            frames += [(video, f) for f in sorted(both, key=key) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
    if not frames:
        raise SystemExit(f"No frames with maps/ and fixation/ found in {folder} (use --root to change the folder).")
    total = len(frames)
    if 0 < limit < total:
        frames = [frames[i] for i in np.linspace(0, total - 1, limit).round().astype(int)]
    return frames, total


def load(folder, frame):
    """{grid name: [2, H * W]} mean of both ground truths in every patch, 1 = average of the frame; None if empty."""
    video, name = frame
    pictures = []
    for kind in ("maps", "fixation"):
        with Image.open(os.path.join(folder, video, kind, name)) as image:
            x = np.asarray(image.convert("L"), np.float32)
        pictures.append(Image.fromarray((x > 0).astype(np.float32) if kind == "fixation" else x))
    out = {}
    for grid, (H, W) in GRIDS.items():
        cells = np.stack([np.asarray(p.resize((W, H), Image.BOX), np.float64).ravel() for p in pictures])
        mean = cells.mean(1, keepdims=True)
        if (mean <= 0).any():
            return None
        out[grid] = cells / mean
    return out


# -------------------------------------------------------------- statistics
def ring_mean(x, grid, r):
    """Mean of x [F, P] over the patches of ring r that lie inside the frame."""
    H, W = grid
    x = x.reshape(-1, H, W)
    total, count = np.zeros_like(x), np.zeros((H, W))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if max(abs(dy), abs(dx)) != r or abs(dy) >= H or abs(dx) >= W:
                continue
            here = slice(max(0, -dy), H - max(0, dy)), slice(max(0, -dx), W - max(0, dx))
            there = slice(max(0, dy), H - max(0, -dy)), slice(max(0, dx), W - max(0, -dx))
            total[(slice(None), *here)] += x[(slice(None), *there)]
            count[here] += 1
    return (total / count).reshape(len(x), -1)


class Videos:
    """Averages over frames with an interval from resampling whole videos."""

    def __init__(self, code):
        self.code, self.V = code, int(code.max()) + 1
        self.times = np.random.default_rng(0).multinomial(self.V, np.full(self.V, 1 / self.V), DRAWS).astype(float)

    def ratio(self, top, low):
        """sum(top) / sum(low) over frames, and its interval."""
        t, l = np.bincount(self.code, top, self.V), np.bincount(self.code, low, self.V)
        return t.sum() / l.sum(), np.percentile((self.times @ t) / (self.times @ l), [2.5, 97.5])


def other_videos_mean(x, code):
    """For every frame, the mean of x at every place over all OTHER videos."""
    V = int(code.max()) + 1
    total, count = np.zeros((V, x.shape[1])), np.bincount(code, minlength=V).astype(float)
    np.add.at(total, code, x)
    return ((total.sum(0) - total) / (count.sum() - count)[:, None])[code]


def analyse(data, code, grid):
    """data [F, 2, P]"""
    H, W = grid
    F, _, P = data.shape
    v, out, lines = Videos(code), {}, []
    say = lines.append
    show = lambda m, c, f="{:.2f} [{:.2f}, {:.2f}]": f.format(m, *c)
    say("   Reach of each radius (share of the frame's width / height): " +
        ", ".join(f"{r}: {100 * r / W:.0f}% / {100 * r / H:.0f}%" for r in RADII))
    order = (-data[:, 0]).argsort(1, kind="stable").argsort(1, kind="stable")
    salient = (order < max(1, round(SALIENT * P))).astype(float)
    plain = (order >= P - round(NOT_SALIENT * P)).astype(float)
    mean = lambda x, group: v.ratio((x * group).sum(1), group.sum(1))

    say(f"\n   A. HOW SALIENT ARE THE RINGS AROUND A SALIENT PATCH?   1 = average of the frame")
    say(f"      {'ground truth':<14}{'ring':<6}{'around salient patches':<25}{'same places, other videos':<27}{'difference':<25}"
        f"{'around not salient':<25}ring patches above average")
    out["A"], reach = {}, []
    for i, t in enumerate(TARGETS):
        x = data[:, i]
        usual = other_videos_mean(x, code)
        m, c = mean(x, salient)
        say(f"      {t:<14}{'(the patch itself)':<20}{show(m, c)}")
        out["A"][f"{t} | patch itself"] = (m, c)
        for r in RADII:
            around, expected = ring_mean(x, grid, r), ring_mean(usual, grid, r)
            row = {"around salient": mean(around, salient), "same places, other videos": mean(expected, salient),
                   "difference": mean(around - expected, salient), "around not salient": mean(around, plain),
                   "share above average": mean(ring_mean((x > 1).astype(float), grid, r), salient)}
            out["A"][f"{t} | ring {r}"] = row
            m, c = row["share above average"]
            say(f"      {t:<14}{r:<6}{show(*row['around salient']):<25}{show(*row['same places, other videos']):<27}"
                f"{show(*row['difference'], '{:+.2f} [{:+.2f}, {:+.2f}]'):<25}{show(*row['around not salient']):<25}{show(100 * m, 100 * c, '{:.0f}% [{:.0f}, {:.0f}]')}")
            if t == "fixations":
                reach.append(row["difference"])

    # B: least squares inside every frame, fitted on some videos and scored on the others.
    y = np.log1p(data[:, 1])
    inside = lambda z: z - z.mean(1, keepdims=True)
    target = inside(y)
    rings = [ring_mean(y, grid, r) for r in RADII]
    fold = np.random.default_rng(0).permutation(v.V)[code] % FOLDS
    options = {0: [], **{r: list(range(r)) for r in RADII}}
    alone = {r: [r - 1] for r in RADII}
    error = {("up to", r): np.zeros(F) for r in options} | {("alone", r): np.zeros(F) for r in alone}
    signs = []
    for k in range(FOLDS):
        train, test = fold != k, fold == k
        place = np.broadcast_to(y[train].mean(0), y.shape)
        columns = [inside(place)] + [inside(z) for z in rings]
        for kind, sets in (("up to", options), ("alone", alone)):
            for r, use in sets.items():
                X = [columns[0]] + [columns[1 + j] for j in use]
                w = np.linalg.lstsq(np.stack([z[train].ravel() for z in X], 1), target[train].ravel(), rcond=None)[0]
                guess = sum(a * z[test] for a, z in zip(w, X))
                error[kind, r][test] = ((target[test] - guess) ** 2).sum(1)
                if kind == "up to" and r == RADII[-1]:
                    signs.append(w[1:])
    size = (target ** 2).sum(1)
    say("\n   B. HOW MUCH DOES EACH RING TELL US ABOUT THE PATCH IN THE MIDDLE?   Fixations, videos not used for fitting")
    m, c = v.ratio(100 * (size - error["up to", 0]), size)
    say(f"      Position alone predicts {show(m, c, '{:.1f}% [{:.1f}, {:.1f}]')} of the differences between the patches of a frame.")
    say(f"      {'radius':<9}{'predicted by position + radius':<34}{'added by the outermost ring, points':<38}position + that ring alone")
    out["B"] = {"position": (m, c)}
    for r in RADII:
        total = v.ratio(100 * (size - error["up to", r]), size)
        added = v.ratio(100 * (error["up to", r - 1] - error["up to", r]), size)
        single = v.ratio(100 * (size - error["alone", r]), size)
        out["B"][f"radius {r}"] = {"predicted": total, "added": added, "ring alone": single}
        say(f"      {r:<9}{show(*total, '{:.1f}% [{:.1f}, {:.1f}]'):<34}{show(*added, '{:+.2f} [{:+.2f}, {:+.2f}]'):<38}{show(*single, '{:.1f}% [{:.1f}, {:.1f}]')}")
    out["B"]["ring weights"] = np.mean(signs, 0)
    say("      Weight of rings 1 to 4 when used together (negative: a salient ring makes the middle LESS salient): "
        + ", ".join(f"{x:+.2f}" for x in out["B"]["ring weights"]))

    say("")
    over = [r for r, (m, c) in zip(RADII, reach) if c[0] > 0]
    n = next((r - 1 for r in RADII if r not in over), RADII[-1])
    say("   -> Fixations: " + (f"rings 1 to {n} are more salient than those places usually are." if n > 1 else
        "only ring 1 is more salient than those places usually are." if n == 1 else "not even ring 1 is clearly more salient than those places usually are."))
    if reach[0][0] > 0:
        say("   -> Extra saliency of each ring, relative to ring 1: " + ", ".join(f"{r}: {100 * m / reach[0][0]:.0f}%" for r, (m, _) in zip(RADII, reach)))
    base, best = out["B"]["position"][0], max(out["B"][f"radius {r}"]["predicted"][0] for r in RADII)
    if best > base and out["B"]["radius 1"]["added"][1][0] > 0:
        say("   -> Share of the best radius's gain over position that each radius reaches: " +
            ", ".join(f"{r}: {100 * (out['B'][f'radius {r}']['predicted'][0] - base) / (best - base):.0f}%" for r in RADII))
    return out, "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", choices=list(SPLITS), default=list(SPLITS))
    p.add_argument("--split", choices=("train", "val"), default="train")
    p.add_argument("--root", default=ROOT, help="Folder that holds dhf1k/ and ucfsports/.")
    p.add_argument("--max-frames", type=int, default=2000, help="Per dataset, spread evenly over the videos (0 = all).")
    p.add_argument("--output", default=os.path.join("evaluation_outputs", "gt_radius"))
    args = p.parse_args()
    texts, saved = [], {}
    for dataset in args.datasets:
        folder = os.path.join(args.root, dataset, SPLITS[dataset][args.split])
        frames, total = find_frames(folder, args.max_frames)
        print(f"{dataset}: reading {len(frames)} of {total} frames ...", flush=True)
        with ThreadPoolExecutor(8) as pool:
            loaded = list(pool.map(lambda f: load(folder, f), frames))
        kept = [(f, x) for f, x in zip(frames, loaded) if x is not None]
        code = np.unique([f[0] for f, _ in kept], return_inverse=True)[1] if kept else np.zeros(0, int)
        videos = len(set(code.tolist()))
        if videos < FOLDS:
            raise SystemExit(f"{dataset}: needs at least {FOLDS} videos with ground truth, found {videos}.")
        saved[dataset] = {"folder": folder, "frames": len(kept), "videos": videos}
        texts.append(f"{'=' * 118}\n{dataset.upper()} | {folder} | {len(kept)} frames, {videos} videos | {len(frames) - len(kept)} empty frames left out")
        for name, grid in GRIDS.items():
            saved[dataset][name], text = analyse(np.stack([x[name] for _, x in kept]), code, grid)
            texts.append(f"{dataset}, {name} grid ({grid[0]} x {grid[1]} patches)\n{text}")
    report = "GROUND-TRUTH RADIUS TEST (no model)\n\n" + "\n\n".join(texts)
    print("\n" + report)
    os.makedirs(args.output, exist_ok=True)
    base = os.path.join(args.output, f"gt_radius_{'_'.join(args.datasets)}_{args.split}")
    with open(base + ".txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(saved, f, indent=2, default=lambda x: x.tolist())
    print(f"\nSaved: {base}.txt and .json")


if __name__ == "__main__":
    main()
