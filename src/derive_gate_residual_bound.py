"""Derive the gate-head residual bound (beta) and the starting bias (b) from data.

The final saliency logit is

    logit(x) = a * log(G4(x) + eps) + b + beta * tanh(R(x) / beta)

where the gate term is a 7x12 map upsampled bilinearly in log space. beta is
how far the decoder may move a pixel away from what any such 7x12 map can
express. This script measures that distance on ground-truth saliency maps, so
beta is a constant derived from the data, not a tuned hyperparameter:

  1. Sample about 100 training frames (one per video, fixed seed).
  2. Preprocess each map exactly as the losses do: /255, bilinear resize to the
     224x384 canvas, per-frame min-max to [0, 1].
  3. Convert to log-odds y = logit(clip(t, eps, 1 - eps)). eps = 0.01 treats
     anything under 1% of the frame's peak as background.
  4. Fit the best possible gate term: the 7x12 map v whose bilinear upsampling
     U v is closest to y (least squares). This is what a perfect stage-4 gate
     (with any a, b) could produce.
  5. The residual r = y - U v is the detail the decoder must add. The rule:

         beta = 95th percentile of |r| over the top 20% most salient pixels.

Also reported, for the paper and as a sanity check:
  - b_init = logit(mean target value), so training starts at the right level;
  - for a grid of beta values, the share of salient pixels whose residual fits
    within the bound, and the CC / SIM of the best map the head can express
    (U v + clip(r, -beta, beta), through a sigmoid) against the ground truth.
    These ceilings use the unbounded least-squares v, so they are slightly
    pessimistic for small beta.
  - beta under nearby eps values, to show the rule is not fragile.

Only ground-truth maps are read: no model, checkpoint or GPU is needed.

Example:
    python derive_gate_residual_bound.py \
        --data_dir /data/quantization/zaima/videosal_datasets/dhf1k/train \
        --num_frames 100 --out gate_residual_bound.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DEFAULT_TRAIN_DIR = "/data/quantization/zaima/videosal_datasets/dhf1k/train"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
BETA_GRID = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default=DEFAULT_TRAIN_DIR, help="split root with <video>/maps/")
    p.add_argument("--num_frames", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--canvas", type=int, nargs=2, default=(224, 384), metavar=("H", "W"))
    p.add_argument("--grid", type=int, nargs=2, default=(7, 12), metavar=("H", "W"),
                   help="stage-4 gate grid")
    p.add_argument("--eps", type=float, default=0.01, help="clip for logit(); fraction of the peak")
    p.add_argument("--salient_fraction", type=float, default=0.2,
                   help="residuals are measured on this top fraction of pixels")
    p.add_argument("--percentile", type=float, default=95.0)
    p.add_argument("--out", default="gate_residual_bound.json")
    return p.parse_args()


def sample_frames(data_dir: Path, n: int, seed: int) -> List[Path]:
    """One random non-empty map per video; extra frames from random videos if needed."""
    videos = sorted(p for p in data_dir.iterdir() if (p / "maps").is_dir())
    if not videos:
        raise FileNotFoundError(f"No <video>/maps folders under {data_dir}.")
    rng = random.Random(seed)
    order = videos[:]
    rng.shuffle(order)
    picks: List[Path] = []
    attempts = 0
    while len(picks) < n and attempts < 20 * n:
        video = order[attempts % len(order)]
        attempts += 1
        files = sorted(f for f in (video / "maps").iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            continue
        path = rng.choice(files)
        if path in picks:
            continue
        with Image.open(path) as image:
            if np.asarray(image.convert("L")).max() == 0:
                continue  # empty map: nothing to measure
        picks.append(path)
    if len(picks) < n:
        print(f"Warning: only {len(picks)} usable frames found (asked for {n}).")
    return picks


def load_target(path: Path, canvas: Tuple[int, int]) -> torch.Tensor:
    """Same preprocessing as training: /255, bilinear resize, per-frame min-max."""
    with Image.open(path) as image:
        arr = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    t = torch.from_numpy(arr)[None, None]
    t = F.interpolate(t, size=canvas, mode="bilinear", align_corners=False)[0, 0]
    return (t - t.min()) / (t.max() - t.min() + 1e-8)


def upsampling_operator(grid: Tuple[int, int], canvas: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """U: [H*W, h*w] bilinear upsampling as used for log G4; P: its pseudo-inverse."""
    h, w = grid
    basis = torch.eye(h * w, dtype=torch.float64).view(h * w, 1, h, w)
    up = F.interpolate(basis, size=canvas, mode="bilinear", align_corners=False)
    U = up.view(h * w, -1).T.contiguous()
    return U, torch.linalg.pinv(U)


def logit(t: torch.Tensor, eps: float) -> torch.Tensor:
    t = t.clamp(eps, 1.0 - eps)
    return torch.log(t) - torch.log1p(-t)


def cc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    return float((a * b).mean())


def sim(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Min-max then sum-normalise both maps, as in the SIM loss and metric."""
    def norm(x):
        x = (x - x.min()) / (x.max() - x.min() + 1e-12)
        return x / (x.sum() + 1e-12)
    return float(torch.minimum(norm(pred), norm(target)).sum())


def residuals(t: torch.Tensor, U: torch.Tensor, P: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
    y = logit(t.double().reshape(-1), eps)
    base = U @ (P @ y)
    return base, y - base


def main() -> None:
    args = parse_args()
    canvas, grid = tuple(args.canvas), tuple(args.grid)
    frames = sample_frames(Path(args.data_dir).expanduser(), args.num_frames, args.seed)
    print(f"Using {len(frames)} frames from {args.data_dir}")
    U, P = upsampling_operator(grid, canvas)
    k = max(1, int(round(args.salient_fraction * canvas[0] * canvas[1])))

    targets = [load_target(path, canvas) for path in frames]
    mean_target = float(torch.stack([t.mean() for t in targets]).mean())

    def collect(eps: float):
        salient_abs, all_abs, per_frame = [], [], []
        for t in targets:
            base, r = residuals(t, U, P, eps)
            flat_t = t.reshape(-1)
            top = flat_t.topk(k).indices
            salient_abs.append(r[top].abs())
            all_abs.append(r.abs())
            per_frame.append((t, base, r, top))
        return torch.cat(salient_abs), torch.cat(all_abs), per_frame

    salient_abs, all_abs, per_frame = collect(args.eps)
    q = args.percentile / 100.0
    beta = float(torch.quantile(salient_abs.float(), q))
    b_init = math.log(mean_target / (1.0 - mean_target))

    rows: List[Dict[str, float]] = []
    for value in (0.0,) + BETA_GRID + (beta, float("inf")):
        ccs, sims, cover = [], [], []
        for t, base, r, top in per_frame:
            bounded = r.clamp(-value, value) if math.isfinite(value) else r
            pred = torch.sigmoid(base + bounded).view(canvas).float()
            ccs.append(cc(pred, t))
            sims.append(sim(pred, t))
            cover.append(float((r[top].abs() <= value).double().mean()))
        rows.append({
            "beta": value,
            "salient_pixels_within_bound": float(np.mean(cover)),
            "oracle_cc": float(np.mean(ccs)),
            "oracle_sim": float(np.mean(sims)),
        })

    eps_sensitivity = {}
    for eps in (args.eps / 2, args.eps, args.eps * 2):
        s_abs, _, _ = collect(eps)
        eps_sensitivity[f"{eps:g}"] = float(torch.quantile(s_abs.float(), q))

    print(f"\nbeta  = {beta:.3f}   ({args.percentile:g}th percentile of |residual|, "
          f"top {args.salient_fraction:.0%} salient pixels, eps={args.eps:g})")
    print(f"b_init = {b_init:.3f}   (logit of mean target value {mean_target:.4f})")
    print(f"|residual| over all pixels: median {float(all_abs.median()):.3f}, "
          f"p95 {float(torch.quantile(all_abs.float(), 0.95)):.3f}")
    print("\nbeta     within-bound  oracle CC  oracle SIM   (0 = gate term only, inf = unbounded)")
    for row in rows:
        tag = "  <- derived" if row["beta"] == beta else ""
        print(f"{row['beta']:>6.3g}   {row['salient_pixels_within_bound']:>10.3f}  "
              f"{row['oracle_cc']:>9.3f}  {row['oracle_sim']:>10.3f}{tag}")
    print("\nbeta for other eps:", ", ".join(f"eps={e}: {v:.3f}" for e, v in eps_sensitivity.items()))
    print(f"\nModel kwargs: gate_residual_bound={beta:.3f}, gate_bias_init={b_init:.3f}")

    result = {
        "rule": (f"beta = {args.percentile:g}th percentile of |logit(target) - bilinear-upsampled "
                 f"least-squares {grid[0]}x{grid[1]} logit map| over the top "
                 f"{args.salient_fraction:.0%} salient pixels"),
        "gate_residual_bound": beta,
        "gate_bias_init": b_init,
        "mean_target": mean_target,
        "eps_sensitivity": eps_sensitivity,
        "beta_table": rows,
        "config": {**vars(args), "canvas": list(canvas), "grid": list(grid)},
        "frames": [str(p) for p in frames],
    }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
