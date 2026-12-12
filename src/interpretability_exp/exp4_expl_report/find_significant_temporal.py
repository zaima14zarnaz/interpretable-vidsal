"""Find frames where the temporal concept contribution is significant (w_tmp > 1/3).

w_tmp is the stage-4 source weight, (w_vis, w_tmp, w_pos) = softmax(MLP(r_i)). It is defined
per PATCH (7 x 12 = 84 per frame), so a rule is needed to select a FRAME:

  --patches salient  (default) at least --min-patches of the frame's most salient patches
                     (top 10% of final saliency = 8 patches) have w_tmp > 1/3
  --patches any      at least --min-patches of all 84 patches have w_tmp > 1/3

Output: one row per selected frame, strongest first.

Usage (from exp4_expl_report/ or src/):
  python find_significant_temporal.py --checkpoint path/to/finetuned.pth
  python find_significant_temporal.py --checkpoint ... --limit 5      # quick check first
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Must match DecoderBlock._source_weighted_priority names / softmax dim order in model.py
# (visual=0, temporal=1, position=2). Do not reorder.
SOURCES = ("visual", "temporal", "position")

SCRIPT_DIR = Path(__file__).resolve().parent
# exp4_expl_report/ -> interpretability_exp/ -> src/
SRC_DIR = SCRIPT_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_RUNTIME: Dict[str, Any] = {}


def _load_evaluation_module():
    """Import evaluation.py by path so this script can live under exp4_expl_report/."""
    path = SRC_DIR / "evaluation.py"
    spec = importlib.util.spec_from_file_location("explainable_evaluation", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load evaluation module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _resolve_dataset_dir(args, ev) -> Path:
    if getattr(args, "dataset_dir", None):
        return Path(args.dataset_dir)
    split = str(getattr(args, "split", "val")).lower()
    val_dir = Path(ev.VAL_DATASET_DIR)
    if split in ("val", "validation"):
        return val_dir
    if split in ("train", "training"):
        # DHF1K layout: .../dhf1k/val -> .../dhf1k/train
        return val_dir.parent / "train"
    raise ValueError(f"Unknown --split {args.split!r}; use val/train or pass --dataset-dir")


def _unpack_batch(batch):
    """Support metadata-enabled 7-field collate and legacy 6/5-field batches."""
    if not isinstance(batch, (list, tuple)):
        raise TypeError(f"Expected collate tuple; got {type(batch).__name__}")
    if len(batch) == 7:
        names, rgb, sal, _fix, n_frames, valid, metadata = batch
        return list(names), rgb, sal, n_frames, valid, metadata
    if len(batch) == 6:
        names, rgb, sal, _fix, n_frames, valid = batch
        return list(names), rgb, sal, n_frames, valid, None
    if len(batch) == 5:
        names, rgb, sal, n_frames, valid = batch
        return list(names), rgb, sal, n_frames, valid, None
    raise ValueError(
        "Expected collate (video_names,rgb,sal,[fix,]n_frames,valid_mask[,metadata]); "
        f"got length {len(batch)}"
    )


# ============================ 1. CONNECT TO YOUR REPOSITORY ============================

def build_model(args):
    """Return the model with args.checkpoint loaded, matching evaluation.py / fine-tune."""
    ev = _load_evaluation_module()
    ev.train_cfg.set_seed(ev.SEED)

    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None and torch.cuda.is_available():
        device = torch.device(f"cuda:{ev.EVALUATION_GPU_ID}")

    checkpoint = ev.train_cfg._read_checkpoint(args.checkpoint)
    model_kwargs = ev.get_model_kwargs()
    saved_config = checkpoint.get("model_config") or {}
    # Same decoder keys as evaluation.py: evaluate the way the checkpoint was trained
    # (mask_only_decoder, stage3_refine_max_factor=2, etc. for the fine-tune).
    for key, default in ev.CHECKPOINT_DECODER_KEYS.items():
        model_kwargs[key] = saved_config.get(key, default)
    if "source_weighted_gate" not in model_kwargs or model_kwargs.get("source_weighted_gate") is None:
        state = checkpoint
        for key in ("model_state_dict", "state_dict", "model"):
            if isinstance(checkpoint.get(key), dict):
                state = checkpoint[key]
                break
        model_kwargs["source_weighted_gate"] = any(
            ".source_weight_mlp." in name for name in state
        )

    model = ev.build_model(device, device, model_kwargs=model_kwargs)
    temporal_cache = (
        ev.train_cfg.TemporalFlowCache(model_kwargs["temporal_cache_dir"], model)
        if ev.TEMPORAL_CONCEPTS_ON
        else None
    )
    ev.train_cfg._verify_stage4_patch_cluster_bank(model)
    ev.train_cfg._load_model_checkpoint(model, checkpoint, args.checkpoint)
    ev.train_cfg._verify_patch_cluster_checkpoint_metadata(
        model, checkpoint, is_resume=False, checkpoint_path=args.checkpoint
    )
    model.eval()

    names = getattr(model, "gate_source_names", None) or SOURCES
    if tuple(names)[:3] != SOURCES:
        raise RuntimeError(
            f"SOURCES {SOURCES} does not match model gate order {tuple(names)[:3]}"
        )

    _RUNTIME.clear()
    _RUNTIME.update(
        ev=ev,
        temporal_cache=temporal_cache,
        window_len=int(ev.WINDOW_LEN),
        dataset_dir=_resolve_dataset_dir(args, ev),
        temporal_split=str(getattr(args, "split", "val")),
        model=model,
    )
    print(
        f"Loaded {args.checkpoint} | device={device} | "
        f"mask_only_decoder={model_kwargs.get('mask_only_decoder')} | "
        f"stage3_refine_max_factor={model_kwargs.get('stage3_refine_max_factor')} | "
        f"temporal_cache={'on' if temporal_cache is not None else 'off'}",
        flush=True,
    )
    return model


def iter_batches(args) -> Iterator[Tuple[Dict[str, Any], List[str], List[int]]]:
    """Yield (model_kwargs, video_names, frame_numbers) for each batch.

    frame_numbers are the predicted frame (last index in each window).
    """
    if "ev" not in _RUNTIME:
        raise RuntimeError("Call build_model(args) before iter_batches(args)")
    ev = _RUNTIME["ev"]
    temporal_cache = _RUNTIME["temporal_cache"]
    window_len = int(_RUNTIME["window_len"])
    dataset_dir = Path(_RUNTIME["dataset_dir"])
    # Metadata is always required: predicted frame = window_start + window_len - 1,
    # and the temporal flow cache (when enabled) keys off the same fields.
    dataset = ev.DatasetLoader(
        str(dataset_dir),
        window_len=window_len,
        stride=int(args.stride),
        random_train_sampling=False,
        return_sample_metadata=True,
    )
    loader_kwargs: Dict[str, Any] = {
        "num_workers": int(getattr(args, "num_workers", ev.NUM_WORKERS)),
        "collate_fn": ev.video_saliency_collate_fn,
        "pin_memory": torch.cuda.is_available(),
    }
    if loader_kwargs["num_workers"] > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        **loader_kwargs,
    )
    print(
        f"Dataset {dataset_dir} | windows={len(dataset)} | "
        f"window_len={window_len} | stride={args.stride} | batch_size={args.batch_size}",
        flush=True,
    )

    for batch in loader:
        names, rgb, _sal, n_frames, _valid, metadata = _unpack_batch(batch)
        if metadata is None:
            raise RuntimeError(
                "Sample metadata is required to report predicted frame numbers; "
                "enable return_sample_metadata on the DatasetLoader."
            )
        cached_optical_flow = ev.train_cfg._cached_temporal_view(
            temporal_cache,
            metadata,
            rgb,
            n_frames,
            split=str(_RUNTIME["temporal_split"]),
        )
        # Predicted frame = last frame of the window (same as training/eval target).
        frames = [int(meta["window_start"]) + window_len - 1 for meta in metadata]
        yield (
            {
                "x": rgb,
                "return_details": True,
                "return_concept_losses": False,
                # stage_source_weights live under prediction_out only with diagnostics on
                "return_decoder_diagnostics": True,
                "cached_optical_flow": cached_optical_flow,
            },
            names,
            frames,
        )


# ============================ 2. READ THE MODEL OUTPUT =================================

def walk(obj, path=""):
    """Yield (path, value) for every entry of nested dicts, lists and tuples."""
    if isinstance(obj, dict):
        items = obj.items()
    elif isinstance(obj, (list, tuple)):
        items = enumerate(obj)
    else:
        return
    for key, value in items:
        child = f"{path}.{key}" if path else str(key)
        yield child, value
        yield from walk(value, child)


def find_weights(output, key, n_patches):
    """Return the stage-4 source weights as a (B, n_patches, 3) tensor."""
    entries = list(walk(output))
    if key:
        found = [(p, v) for p, v in entries if p == key]
    else:
        found = [(p, v) for p, v in entries if "source_weight" in p.lower()]

    usable = []
    for path, value in found:
        if torch.is_tensor(value):
            weights = to_patch_weights(value, n_patches)
            if weights is not None:
                usable.append((path, weights))
    stage4 = [u for u in usable if "stage4" in u[0].lower() or "stage_4" in u[0].lower()]
    if len(usable) > 1 and stage4:
        usable = stage4
    if len(usable) == 1:
        return usable[0]

    listing = "\n".join(f"  {p}: {tuple(v.shape)}" for p, v in entries if torch.is_tensor(v))
    problem = "No" if not usable else f"{len(usable)} possible"
    raise SystemExit(
        f"{problem} stage-4 source-weight tensor found in the model output.\n"
        f"Pass the right one with --weights-key. If it is not listed, return the softmax "
        f"weights from _source_weighted_priority in model.py.\nTensors available:\n{listing}")


def to_patch_weights(w, n_patches):
    """(B,3,H,W), (B,H,W,3), (B,N,3) or (B,3,N) -> (B,N,3); None if w is not source weights.

    When a temporal axis is present ((B,T,3,H,W) or (B,T,H,W,3)), keep the predicted
    (last) frame only — that is the window frame the model scores.
    """
    w = w.detach().float()
    if w.ndim == 5:
        if w.shape[2] == 3:  # (B, T, 3, H, W)
            w = w[:, -1]
        elif w.shape[-1] == 3:  # (B, T, H, W, 3)
            w = w[:, -1]
    for dim in range(1, w.ndim):
        if w.shape[dim] != 3 or w.numel() != w.shape[0] * 3 * n_patches:
            continue
        total = w.sum(dim)
        if torch.allclose(total, torch.ones_like(total), atol=1e-2):  # softmax over sources
            return w.movedim(dim, -1).reshape(w.shape[0], n_patches, 3)
    return None


def patch_saliency(saliency, grid):
    """Final saliency averaged over each stage-4 patch: (B, N)."""
    batch = saliency.shape[0]
    saliency = saliency.detach().float().reshape(batch, 1, *saliency.shape[-2:])
    return F.adaptive_avg_pool2d(saliency, grid).flatten(1)


# ============================ 3. SELECT FRAMES =========================================

def frame_row(video, frame, weights, saliency, args):
    """Statistics for one frame. weights: (N, 3), saliency: (N,)."""
    w_tmp = weights[:, SOURCES.index("temporal")]
    k = max(1, int(args.salient_fraction * len(saliency)))
    top = saliency.topk(k).indices                     # most salient patch first
    candidates = top if args.patches == "salient" else torch.arange(len(w_tmp))
    hits = candidates[w_tmp[candidates] > args.threshold]
    hits = hits[w_tmp[hits].argsort(descending=True)]  # strongest temporal patch first
    cols = args.grid[1]
    return {
        "video_name": video,
        "frame_number": int(frame),
        "n_significant_patches": len(hits),
        "n_patches_checked": len(candidates),
        "max_w_tmp": round(w_tmp[candidates].max().item(), 4),
        "mean_w_tmp": round(w_tmp[candidates].mean().item(), 4),
        "w_tmp_at_saliency_peak": round(w_tmp[top[0]].item(), 4),
        "significant_patches_row_col": ";".join(
            f"({i // cols},{i % cols})" for i in hits.tolist()),
    }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", default="significant_tmp_concept_contritbion.csv")
    p.add_argument("--split", default="val")
    p.add_argument("--dataset-dir", type=Path,
                   help="Override dataset root (default: evaluation.py VAL_DATASET_DIR, or "
                        "its sibling train/ when --split train)")
    p.add_argument("--stride", type=int, default=32, help="evaluate one frame every N")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--threshold", type=float, default=1 / 3)
    p.add_argument("--patches", choices=("salient", "any"), default="salient")
    p.add_argument("--salient-fraction", type=float, default=0.10)
    p.add_argument("--min-patches", type=int, default=1)
    p.add_argument("--grid", type=int, nargs=2, default=(7, 12), metavar=("ROWS", "COLS"))
    p.add_argument("--weights-key",
                   default="prediction_out.stage_source_weights.stage4",
                   help="dotted path of the stage-4 weights in the output")
    p.add_argument("--saliency-key", default="saliency_map")
    p.add_argument("--limit", type=int, help="stop after this many batches")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    args.grid = tuple(args.grid)
    if args.num_workers is None:
        args.num_workers = 0
    return args


@torch.no_grad()
def main():
    args = parse_args()
    model = build_model(args).to(args.device).eval()
    if args.num_workers == 0:
        # Default workers after evaluation module is available.
        args.num_workers = int(getattr(_RUNTIME["ev"], "NUM_WORKERS", 0) or 0)
    n_patches = args.grid[0] * args.grid[1]
    rows = []

    for step, (inputs, videos, frames) in enumerate(iter_batches(args)):
        if args.limit is not None and step >= args.limit:
            break
        prepared = {}
        for key, value in inputs.items():
            if torch.is_tensor(value):
                prepared[key] = value.to(args.device, non_blocking=True)
            elif isinstance(value, dict):
                prepared[key] = {
                    k: v.to(args.device, non_blocking=True) if torch.is_tensor(v) else v
                    for k, v in value.items()
                }
            else:
                prepared[key] = value
        output = model(**prepared)
        path, weights = find_weights(output, args.weights_key, n_patches)
        saliency = patch_saliency(output[args.saliency_key], args.grid).cpu()
        weights = weights.cpu()
        if not len(videos) == len(frames) == len(weights) == len(saliency):
            raise SystemExit("Batch size differs between names, frames, weights and saliency.")
        if step == 0:
            means = weights.mean((0, 1)).tolist()
            print(f"Using '{path}'. Mean weights in the first batch: "
                  + ", ".join(f"{s} {m:.3f}" for s, m in zip(SOURCES, means)))
        for b in range(len(weights)):
            rows.append(frame_row(videos[b], frames[b], weights[b], saliency[b], args))
        if (step + 1) % 100 == 0:
            print(f"{len(rows)} frames done", flush=True)

    if not rows:
        raise SystemExit("No frames were evaluated: check iter_batches().")

    selected = [r for r in rows if r["n_significant_patches"] >= args.min_patches]
    selected.sort(key=lambda r: (-r["n_significant_patches"], -r["mean_w_tmp"]))
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(selected)

    print(f"{len(selected)} of {len(rows)} frames ({100 * len(selected) / len(rows):.1f}%) from "
          f"{len({r['video_name'] for r in selected})} videos selected -> {args.output}")
    print(f"Highest w_tmp among the checked patches: {max(r['max_w_tmp'] for r in rows):.4f}")


if __name__ == "__main__":
    main()
