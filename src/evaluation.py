"""
Evaluate a saved checkpoint on the validation set.

Model construction mirrors train.py: get_model_kwargs → build_model →
verify stage4 bank → load checkpoint → verify patch-cluster metadata →
optional TemporalFlowCache for validation.

Edit the module-level constants below (especially CHECKPOINT_PATH) and run:

    python evaluation.py
"""

from __future__ import annotations

import json
import os

# Reduce CUDA fragmentation (must be set before the first CUDA allocation).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from model.model import ExplainableVidSalModel
from pre_process.collate import video_saliency_collate_fn
from pre_process.dataloader import DatasetLoader

import train as train_cfg

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ---------------------------------------------------------------------------
# Edit these directly (no argparse). Defaults mirror train.py.
# ---------------------------------------------------------------------------
CHECKPOINT_PATH = (
    # "/home/z/zaimazarnaz/research1/ExplainableSaliency/src/training_outputs/saved_weights/empty_prot_ckpt.pth"
    # "/home/z/zaimazarnaz/research1/ExplainableSaliency/src/training_outputs/saved_weights/random_prot_ckpt.pth"
    # "/data/quantization/zaima/videosal_datasets/dhf1k/proto_replaced/projection/projected_best_dhf1k.pth"
    "/home/z/zaimazarnaz/research1/ExplainableSaliency/src/training_outputs/saved_weights/best_dhf1k.pth"
    # "/data/quantization/zaima/videosal_datasets/dhf1k/proto_replaced/projection/projected_best_dhf1k.pth"
)
VAL_DATASET_DIR = "/data/quantization/zaima/videosal_datasets/dhf1k/val"  # "/data/quantization/zaima/videosal_datasets/ucfsports/testing"
WINDOW_LEN = train_cfg.WINDOW_LEN
BATCH_SIZE = train_cfg._dataloader_batch_size()
NUM_WORKERS = train_cfg.NUM_WORKERS
SEED = train_cfg.SEED
OUTPUT_DIR = "evaluation_outputs"
EVALUATION_GPU_ID = 0  # Keep the original evaluation GPU selection explicit.
SAVE_VAL_MAPS = False
MAP_SAVE_INTERVAL = train_cfg.MAP_SAVE_INTERVAL if SAVE_VAL_MAPS else 10**9

# Same knobs train.py exposes via CLI (defaults from train.py constants).
TEMPORAL_CONCEPTS_ON = train_cfg.TEMPORAL_CONCEPTS_ON
TEMPORAL_CACHE_DIR = train_cfg.TEMPORAL_CACHE_DIR
TEMPORAL_CLUSTER_DIR = train_cfg.TEMPORAL_CLUSTER_DIR
TEMPORAL_TOP_K = train_cfg.TEMPORAL_TOP_K
TEMPORAL_EXPECTED_CLUSTERS = train_cfg.TEMPORAL_EXPECTED_CLUSTERS
TEMPORAL_LOSS_WEIGHTS = dict(train_cfg.TEMPORAL_LOSS_WEIGHTS)
VISUAL_CLUSTER_DIR = train_cfg.VISUAL_CLUSTER_DIR
VISUAL_CLUSTER_MAX_PATCHES_PER_PROTOTYPE = (
    train_cfg.VISUAL_CLUSTER_MAX_PATCHES_PER_PROTOTYPE
)
VISUAL_CLUSTER_SEED = train_cfg.VISUAL_CLUSTER_SEED
TEMPORAL_VAL_SPLIT = "val"


def _resolve_devices() -> Tuple[torch.device, torch.device]:
    """Place the backbone and head together on the selected evaluation GPU."""
    gpu_id = EVALUATION_GPU_ID
    if torch.cuda.is_available():
        if gpu_id >= torch.cuda.device_count():
            raise ValueError(
                f"EVALUATION_GPU_ID={gpu_id} is unavailable; "
                f"found {torch.cuda.device_count()} CUDA device(s)."
            )
        device = torch.device(f"cuda:{gpu_id}")
        return device, device
    return torch.device("cpu"), torch.device("cpu")


def get_model_kwargs() -> Dict[str, Any]:
    """Same architecture configuration path as train.py main()."""
    return train_cfg.get_model_kwargs(
        visual_cluster_dir=VISUAL_CLUSTER_DIR,
        visual_cluster_max_patches_per_prototype=VISUAL_CLUSTER_MAX_PATCHES_PER_PROTOTYPE,
        visual_cluster_seed=VISUAL_CLUSTER_SEED,
        temporal_concepts_on=TEMPORAL_CONCEPTS_ON,
        temporal_cache_dir=TEMPORAL_CACHE_DIR,
        temporal_cluster_dir=TEMPORAL_CLUSTER_DIR,
        temporal_top_k=TEMPORAL_TOP_K,
        temporal_expected_clusters=TEMPORAL_EXPECTED_CLUSTERS,
        temporal_loss_weights=TEMPORAL_LOSS_WEIGHTS,
        window_len=WINDOW_LEN,
    )


def build_model(
    backbone_device: torch.device,
    head_device: torch.device,
    *,
    model_kwargs: Optional[Dict[str, Any]] = None,
) -> ExplainableVidSalModel:
    """Construct the model exactly as train.py does."""
    kwargs = get_model_kwargs() if model_kwargs is None else dict(model_kwargs)
    # Full weights come from the evaluated checkpoint; skip ImageNet/Kinetics init.
    kwargs["pretrained_backbone"] = False
    kwargs["backbone_gradient_checkpointing"] = False
    return train_cfg.build_model(
        backbone_device,
        head_device,
        model_kwargs=kwargs,
    )


def build_val_loader() -> Tuple[DataLoader, DatasetLoader]:
    need_metadata = (
        train_cfg.USE_CACHED_BACKBONE_FEATURES or TEMPORAL_CONCEPTS_ON
    )
    val_dataset = DatasetLoader(
        VAL_DATASET_DIR,
        window_len=WINDOW_LEN,
        stride=32,
        random_train_sampling=False,
        return_sample_metadata=need_metadata,
    )

    loader_kwargs = {
        "num_workers": NUM_WORKERS,
        "collate_fn": video_saliency_collate_fn,
        "pin_memory": torch.cuda.is_available(),
    }
    if NUM_WORKERS > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        **loader_kwargs,
    )
    return val_loader, val_dataset


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: str = CHECKPOINT_PATH,
) -> Dict[str, Any]:
    train_cfg.set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    backbone_device, head_device = _resolve_devices()
    device = head_device
    print(f"Backbone device: {backbone_device} | Head device: {head_device}")
    print(f"Loading checkpoint: {checkpoint_path}")
    print(
        "Auxiliary-loss switches | "
        f"visual_concept_on={train_cfg.VISUAL_CONCEPT_ON} | "
        f"temporal_concepts_on={TEMPORAL_CONCEPTS_ON} | "
        f"top_k={train_cfg.MODEL_TOP_K}"
    )

    model_kwargs = get_model_kwargs()
    model = build_model(
        backbone_device, head_device, model_kwargs=model_kwargs
    )
    temporal_cache = (
        train_cfg.TemporalFlowCache(model_kwargs["temporal_cache_dir"], model)
        if TEMPORAL_CONCEPTS_ON
        else None
    )

    # Same pre-batch bank checks as train.py.
    train_cfg._verify_stage4_patch_cluster_bank(model)

    checkpoint = train_cfg._read_checkpoint(checkpoint_path)
    train_cfg._load_model_checkpoint(model, checkpoint, checkpoint_path)
    train_cfg._verify_patch_cluster_checkpoint_metadata(
        model,
        checkpoint,
        is_resume=False,
        checkpoint_path=checkpoint_path,
    )
    print(f"Evaluating with top_k={model.concept_creations['stage4'].top_k}")

    val_loader, val_dataset = build_val_loader()
    print(
        f"Val: {len(val_dataset)} windows ({VAL_DATASET_DIR}) | "
        f"window_len={WINDOW_LEN} | batch_size={BATCH_SIZE} | "
        f"temporal_cache={'on' if temporal_cache is not None else 'off'}"
    )

    # Reuse train.py validation: CC/SIM/NSS with empty fixation maps excluded
    # from metric averaging (sum / valid_count, not sum / batch_size).
    original_map_interval = train_cfg.MAP_SAVE_INTERVAL
    train_cfg.MAP_SAVE_INTERVAL = MAP_SAVE_INTERVAL
    try:
        val_loss, val_metrics, _ = train_cfg.validate_one_epoch(
            model,
            val_loader,
            device,
            epoch=int(checkpoint.get("epoch", 0)),
            output_dir=OUTPUT_DIR,
            temporal_cache=temporal_cache,
            temporal_split=TEMPORAL_VAL_SPLIT,
        )
    finally:
        train_cfg.MAP_SAVE_INTERVAL = original_map_interval

    results: Dict[str, Any] = {
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "val_dir": VAL_DATASET_DIR,
        "num_samples": len(val_dataset),
        "num_windows": len(val_dataset),
        "window_len": WINDOW_LEN,
        "batch_size": BATCH_SIZE,
        "backbone_device": str(backbone_device),
        "head_device": str(head_device),
        "temporal_concepts_on": TEMPORAL_CONCEPTS_ON,
        "mean_loss": float(val_loss),
        "metrics": val_metrics or {},
        "checkpoint_epoch": checkpoint.get("epoch"),
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }

    results_path = os.path.join(OUTPUT_DIR, "evaluation_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\nEvaluation complete.")
    print(f"  Mean val loss: {val_loss:.6f}")
    if val_metrics is not None:
        print(
            "  Val metrics   | "
            f"CC: {val_metrics['CC']:.4f} | "
            f"SIM: {val_metrics['SIM']:.4f} | "
            # f"AUC: {val_metrics['AUC']:.4f} | "
            # f"sAUC: {val_metrics['sAUC']:.4f} | "
            f"NSS: {val_metrics['NSS']:.4f}"
        )
    print(f"  Saved results: {results_path}")

    return results


def main() -> None:
    evaluate_checkpoint(CHECKPOINT_PATH)


if __name__ == "__main__":
    main()
