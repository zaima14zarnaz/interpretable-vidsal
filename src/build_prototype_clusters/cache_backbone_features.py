#!/usr/bin/env python3
"""Precompute frozen VideoSwin last-slice features for DHF1K / UCF Sports windows.

Set ``dataset_name`` below to choose the dataset layout:
  dhf1k:     <root>/{train,val}/<video>/{images,...}
  ucfsports: <root>/{training,testing}/<video>/{images,fixation,maps}
``--split train`` / ``--split test`` map to ``training/`` / ``testing/`` for
ucfsports, and the on-disk folder name is what goes into the cache key, so it
matches form_patch_clusters.py.

Uses the independent frozen reference backbone from
``model.backbone_feature_cache`` (not the trainable prediction backbone).

Default enumeration matches training-eligible clip starts:
  DatasetLoader(..., window_len=32, stride=1, random_train_sampling=False)

Examples:
  # Dry-run estimate on a tiny subset
  python cache_backbone_features.py --split train --max-windows 8 --dry-run

  # Small pilot write + verification
  python cache_backbone_features.py --split train --max-windows 8 --device cuda:0

  # Full training-split build (large; do not launch casually)
  python cache_backbone_features.py --split train --device cuda:0 --storage-dtype float16
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

# build_prototype_clusters/ -> src/ (where model/ and pre_process/ live)
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch

from model.backbone_feature_cache import (
    CACHE_ROOT,
    DEFAULT_REFERENCE_CHECKPOINT,
    DEFAULT_RESIZE_TO,
    FrozenBackboneFeatureCache,
    STAGES,
    STAGE_CHANNELS,
    fingerprint_rgb_clip,
    make_identity_from_loader_sample,
)
from pre_process.dataloader import DatasetLoader

dataset_name = "ucfsports"  # "dhf1k"

DATASETS_BASE = Path("/data/quantization/zaima/videosal_datasets")
DEFAULT_DATASET_ROOT = DATASETS_BASE / dataset_name
# DHF1K keeps the cache root defined in model.backbone_feature_cache; other
# datasets get their own cache folder (same path form_patch_clusters.py reads).
DEFAULT_CACHE_ROOT = (
    Path(CACHE_ROOT)
    if dataset_name == "dhf1k"
    else DEFAULT_DATASET_ROOT / "cached_vis_feats"
)

# Split argument -> on-disk split folder, per dataset.
SPLIT_DIRS = {
    "dhf1k": {"train": "train", "val": "val"},
    "ucfsports": {
        "train": "training",
        "training": "training",
        "test": "testing",
        "testing": "testing",
    },
}
if dataset_name not in SPLIT_DIRS:
    raise SystemExit(
        f"Unknown dataset_name {dataset_name!r}; expected one of {sorted(SPLIT_DIRS)}"
    )
FRAMES_SUBDIR = "images"
# Per-video subfolders that must exist for each dataset.
REQUIRED_SUBDIRS = {
    "dhf1k": (FRAMES_SUBDIR,),
    "ucfsports": (FRAMES_SUBDIR, "fixation", "maps"),
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cache frozen VideoSwin last-slice features."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=(
            f"{dataset_name} root containing "
            f"{'/ and '.join(sorted(set(SPLIT_DIRS[dataset_name].values())))}/."
        ),
    )
    parser.add_argument(
        "--split",
        choices=tuple(SPLIT_DIRS[dataset_name]),
        default="train",
        help=(
            "Dataset split. For ucfsports, train -> training/ and test -> testing/."
        ),
    )
    parser.add_argument("--window-len", type=int, default=32)
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Deterministic window stride (default 1 covers training starts).",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=DEFAULT_CACHE_ROOT,
        help=f"Feature cache root (default for {dataset_name}: {DEFAULT_CACHE_ROOT}).",
    )
    parser.add_argument(
        "--reference-checkpoint",
        type=Path,
        default=Path(DEFAULT_REFERENCE_CHECKPOINT),
        help=(
            "Frozen reference VideoSwin weights. Must match "
            "reference_feature_provenance.backbone_fingerprint in the fixed "
            "patch-cluster bank (default: Kinetics pack used by training)."
        ),
    )
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--storage-dtype",
        choices=("float16", "float32"),
        default="float16",
        help="On-disk feature precision.",
    )
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Loader batch size for enumeration (features still keyed per sample).",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Estimate storage and count windows without writing features.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute and overwrite existing valid entries.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="After writing/loading, compare against a fresh reference forward.",
    )
    return parser.parse_args()


def _split_name(split: str) -> str:
    """On-disk split folder name (ucfsports: train -> training)."""
    return SPLIT_DIRS[dataset_name][split]


def _split_dir(dataset_root: Path, split: str) -> Path:
    path = dataset_root.expanduser().resolve() / _split_name(split)
    if not path.is_dir():
        raise FileNotFoundError(f"Split directory not found: {path}")
    _check_video_layout(path)
    return path


def _check_video_layout(split_dir: Path) -> None:
    """Fail early if any video folder lacks the expected subfolders."""
    videos = sorted(p for p in split_dir.iterdir() if p.is_dir())
    if not videos:
        raise FileNotFoundError(f"No video folders found in {split_dir}")
    required = REQUIRED_SUBDIRS[dataset_name]
    bad = [
        f"{v.name} (missing {', '.join(s for s in required if not (v / s).is_dir())})"
        for v in videos
        if not all((v / s).is_dir() for s in required)
    ]
    if bad:
        shown = "; ".join(bad[:5]) + (f"; ... {len(bad) - 5} more" if len(bad) > 5 else "")
        raise FileNotFoundError(
            f"{len(bad)}/{len(videos)} videos in {split_dir} do not match the "
            f"<video>/{{{','.join(required)}}} layout: {shown}"
        )


def main() -> None:
    args = _parse_args()
    if args.window_len < 1 or args.stride < 1:
        raise SystemExit("window-len and stride must be >= 1")
    if args.batch_size < 1:
        raise SystemExit("batch-size must be >= 1")

    split_dir = _split_dir(args.dataset_root, args.split)
    # Cache keys use the on-disk folder name ("training" for ucfsports), the
    # same string form_patch_clusters.py passes, so entries are shared.
    split = _split_name(args.split)
    dataset = DatasetLoader(
        str(split_dir),
        window_len=args.window_len,
        stride=args.stride,
        random_train_sampling=False,
    )
    total_windows = len(dataset)
    limit = total_windows if args.max_windows is None else min(total_windows, args.max_windows)

    print(
        f"Dataset {dataset_name} | {split_dir} | windows={total_windows:,} | "
        f"processing={limit:,} | window_len={args.window_len} | stride={args.stride}",
        flush=True,
    )
    print(
        "Note: exhaustive stride-1 caching of all four stages is large "
        "(hundreds of GB possible in float32; float16 roughly halves that).",
        flush=True,
    )

    cache = FrozenBackboneFeatureCache(
        root=args.cache_root,
        checkpoint=str(args.reference_checkpoint),
        device=args.device,
        storage_dtype=args.storage_dtype,
        resize_to=DEFAULT_RESIZE_TO,
        normalize=True,
    )
    bytes_per = cache.estimate_entry_bytes()
    print(
        f"Reference fingerprint={cache.reference_fingerprint[:16]}… | "
        f"legacy_compatible={cache.legacy_reference_sha256 is not None} | "
        f"estimate≈{bytes_per / 1024**2:.2f} MiB / window "
        f"({args.storage_dtype})",
        flush=True,
    )
    print(
        f"Projected for {limit:,} windows ≈ "
        f"{limit * bytes_per / 1024**3:.2f} GiB (feature tensors only).",
        flush=True,
    )
    if args.dry_run:
        print("Dry-run complete; no features written.", flush=True)
        return

    # Enumerate deterministic windows one-by-one so each cache key uses the
    # exact DatasetLoader start/frame list (not a collated padded batch view).
    hits = misses = regenerated = verify_failures = 0
    t0 = time.time()
    for index in range(limit):
        video_id, start = dataset.windows[index]
        frame_names = dataset.video_frame_names[video_id][
            start : start + args.window_len
        ]
        sample = dataset[index]
        sample_video, rgb_np, _, _, n_frames = sample
        if sample_video != video_id:
            raise RuntimeError("Dataset window identity mismatch.")
        identity, rgb = make_identity_from_loader_sample(
            dataset_root=str(split_dir),
            video_id=video_id,
            window_start=start,
            frame_names=frame_names,
            rgb_thwc_or_tchw=torch.as_tensor(rgb_np),
            split=split,
            stride=args.stride,
            view_id="identity",
            preprocess=cache.preprocess,
        )
        if int(n_frames) != args.window_len or rgb.shape[0] != args.window_len:
            raise RuntimeError(
                f"Unexpected window length for {video_id}@{start}: "
                f"n_frames={n_frames}, rgb_t={rgb.shape[0]}"
            )

        existed = cache.entry_path(identity.content_sha256).is_file()
        before_hits = cache.stats["hits"]
        features = cache.get_or_compute(
            rgb, identity=identity, force=args.force
        )
        if cache.stats["hits"] > before_hits and not args.force:
            hits += 1
        else:
            misses += 1
            if args.force and existed:
                regenerated += 1

        if args.verify:
            fresh = cache.compute_last_slice_features(rgb)
            for stage in STAGES:
                if features[stage].shape != fresh[stage].shape:
                    verify_failures += 1
                    print(
                        f"VERIFY FAIL shape {video_id}@{start} {stage}: "
                        f"{tuple(features[stage].shape)} vs {tuple(fresh[stage].shape)}",
                        flush=True,
                    )
                    break
                if not torch.allclose(
                    features[stage].float(),
                    fresh[stage].float(),
                    rtol=1e-3 if args.storage_dtype == "float16" else 1e-5,
                    atol=1e-3 if args.storage_dtype == "float16" else 1e-5,
                ):
                    verify_failures += 1
                    print(
                        f"VERIFY FAIL values {video_id}@{start} {stage}",
                        flush=True,
                    )
                    break
            # Stable key / last-slice checks
            again = fingerprint_rgb_clip(rgb)
            if again != identity.content_sha256:
                verify_failures += 1
                print(f"VERIFY FAIL unstable key {video_id}@{start}", flush=True)
            for stage in STAGES:
                if features[stage].shape[0] != STAGE_CHANNELS[stage]:
                    verify_failures += 1
                if features[stage].shape[1] != 1:
                    verify_failures += 1
                    print(
                        f"VERIFY FAIL temporal slice {stage} T="
                        f"{features[stage].shape[1]}",
                        flush=True,
                    )

            # Distinct keys for a flipped view
            flipped = torch.flip(rgb, dims=[-1])
            flip_id, flip_rgb = make_identity_from_loader_sample(
                dataset_root=str(split_dir),
                video_id=video_id,
                window_start=start,
                frame_names=frame_names,
                rgb_thwc_or_tchw=flipped.permute(0, 2, 3, 1),
                split=split,
                stride=args.stride,
                view_id="hflip",
                preprocess=cache.preprocess,
            )
            if flip_id.content_sha256 == identity.content_sha256:
                verify_failures += 1
                print(
                    f"VERIFY FAIL flip collision {video_id}@{start}",
                    flush=True,
                )
            else:
                cache.get_or_compute(flip_rgb, identity=flip_id, force=False)

        if (index + 1) % 10 == 0 or (index + 1) == limit:
            elapsed = time.time() - t0
            print(
                f"[{index + 1:,}/{limit:,}] hits={hits} misses={misses} "
                f"regenerated={regenerated} writes={cache.stats['writes']} "
                f"rejected={cache.stats['rejected']} "
                f"({elapsed:.1f}s)",
                flush=True,
            )

    # Second pass over the same subset: valid entries should be skipped.
    second_hits = 0
    for index in range(limit):
        video_id, start = dataset.windows[index]
        frame_names = dataset.video_frame_names[video_id][
            start : start + args.window_len
        ]
        _, rgb_np, _, _, _ = dataset[index]
        identity, rgb = make_identity_from_loader_sample(
            dataset_root=str(split_dir),
            video_id=video_id,
            window_start=start,
            frame_names=frame_names,
            rgb_thwc_or_tchw=torch.as_tensor(rgb_np),
            split=split,
            stride=args.stride,
            view_id="identity",
            preprocess=cache.preprocess,
        )
        before = cache.stats["hits"]
        cache.get_or_compute(rgb, identity=identity, force=False)
        if cache.stats["hits"] > before:
            second_hits += 1

    print(
        f"Done. first_pass hits={hits} misses={misses} regenerated={regenerated} | "
        f"second_pass hits={second_hits}/{limit} | "
        f"verify_failures={verify_failures} | cache_stats={cache.stats}",
        flush=True,
    )
    if args.verify and verify_failures:
        raise SystemExit(f"Verification failed on {verify_failures} checks.")
    if second_hits != limit:
        raise SystemExit(
            f"Expected all {limit} entries to hit on second pass; got {second_hits}."
        )


if __name__ == "__main__":
    main()
