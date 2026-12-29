"""Training with optional fixed temporal flow inputs (one stage-4 bank).

Defaults use the supplied temporal cache and cluster directories. The cache root
is resolved to one matching namespace. Training uses random window starts, so
precache --window-len 32 --stride 1 --splits train val --augmentations original hflip,
or export the exact trainer window index. Use --no-temporal-concepts for a visual
baseline. The cache_optical_flow.py module belongs under src/build_prototype_clusters/.
No optical flow or trainable temporal embeddings are computed by this loader;
the model's temporal encoder stays live on every forward.
"""

import argparse
import copy
import os
import json
from pathlib import Path

# Reduce CUDA fragmentation (must be set before the first CUDA allocation).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import random
import sys
import math
import pandas as pd
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm

from pre_process.collate import video_saliency_collate_fn
from model.losses import compute_total_loss
from model.metrics import (
    MetricAverager,
    compute_saliency_metrics,
    compute_saliency_metrics_excluding_empty_fixations,
)
from metrics import prepare_target_last_map
from pre_process.dataloader import DatasetLoader
from model.model import (
    ExplainableVidSalModel,
    pack_temporal_flow_batch,
    DEFAULT_PATCH_CLUSTER_DIR,
    DEFAULT_DATASET,
    SUPPORTED_DATASETS,
    TEMPORAL_SPLIT_LABELS,
    dataset_path,
    temporal_bank_cluster_count,
    visual_bank_cluster_count,
    is_bank_tied_state_key,
    VisualConceptCreation,
    build_patch_cluster_reference_checkpoint_metadata,
    CACHE_ROOT as DEFAULT_BACKBONE_FEATURE_CACHE_ROOT,
    DEFAULT_REFERENCE_CHECKPOINT,
    FrozenBackboneFeatureCache,
    SampleIdentity,
    compare_reference_feature_provenance,
    fingerprint_rgb_clip,
    provenance_from_cache,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Hide i8 when stdout is redirected (e.g. nohup ... > out.log).
SHOW_PROGRESS_BAR = sys.stdout.isatty()

# --dataset selects the paths below. These DHF1K values are the reference;
# configure_dataset("ucfsports") maps data and caches to ucfsports (see
# model.model.dataset_path) and keeps the DHF1K visual/temporal cluster banks.
DATASET = DEFAULT_DATASET
# Which cluster banks the model uses (--bank-source):
#   dhf1k:   the DHF1K visual and temporal banks, for any --dataset (default).
#   dataset: the --dataset's own visual and temporal banks (ucfsports/...); a
#            DHF1K checkpoint then loads everything except the bank-tied prototypes,
#            which are re-initialised from the new banks.
BANK_SOURCES = ("dhf1k", "dataset")
DEFAULT_BANK_SOURCE = "dhf1k"
BANK_SOURCE = DEFAULT_BANK_SOURCE
# Stage-4 visual prototype count; None = "num_concepts" (561, the DHF1K bank).
STAGE4_NUM_CONCEPTS: Optional[int] = None
DHF1K_TRAIN_DATASET_DIR = "/data/quantization/zaima/videosal_datasets/dhf1k/train"
DHF1K_VAL_DATASET_DIR = "/data/quantization/zaima/videosal_datasets/dhf1k/val"
TRAIN_DATASET_DIR = DHF1K_TRAIN_DATASET_DIR
VAL_DATASET_DIR = DHF1K_VAL_DATASET_DIR
WINDOW_LEN = 32
# Training window starts are drawn from every Nth frame (0, N, 2N, ...) so they
# match the backbone-feature and optical-flow caches built with --stride N.
# DHF1K and UCF Sports were cached at stride 1 (every frame); DADA-2000 is too
# large for that (~308k windows), so its caches are built at stride 8.
# --train-start-stride overrides the per-dataset default.
TRAIN_START_STRIDES = {"dhf1k": 1, "ucfsports": 1, "dada2000": 16}
TRAIN_START_STRIDE = 1

INITIAL_EPOCHS = 200
FINETUNE_EPOCHS = 100
BATCH_SIZE = 4  # effective optimizer batch size
FREEZE_BACKBONE = False
# When fine-tuning the backbone, use a smaller per-forward micro-batch and accumulate
# gradients so the optimizer still sees BATCH_SIZE samples per step.
MICRO_BATCH_SIZE = 2
# Gradient checkpointing trades recompute for lower activation memory during backbone fine-tuning.
BACKBONE_GRADIENT_CHECKPOINTING = True
SKIP_VISUAL_EQUIV_WHEN_BACKBONE_TRAINABLE = True

# Frozen reference-feature cache for the fixed stage4 appearance objective.
USE_CACHED_BACKBONE_FEATURES = True
BACKBONE_FEATURE_CACHE_ROOT = str(DEFAULT_BACKBONE_FEATURE_CACHE_ROOT)
REFERENCE_BACKBONE_CHECKPOINT = DEFAULT_REFERENCE_CHECKPOINT
# True: load only; miss raises. False: compute missing with the frozen reference.
BACKBONE_FEATURE_CACHE_READ_ONLY = False
BACKBONE_FEATURE_CACHE_STORAGE_DTYPE = "float16"

# Fixed stage4 patch-cluster appearance references (immutable memberships).
DHF1K_VISUAL_CLUSTER_DIR = DEFAULT_PATCH_CLUSTER_DIR
VISUAL_CLUSTER_DIR = DHF1K_VISUAL_CLUSTER_DIR
VISUAL_CLUSTER_MAX_PATCHES_PER_PROTOTYPE = 0  # 0 = all fixed reference members
VISUAL_CLUSTER_SEED = 42

# Stage4 visual prototype bank <-> fixed cluster bank coupling.
# Init: prototype j <- encoded cluster-j reference patches, then a short CE warm-start of
# the visual encoder (patch -> cluster id). Runs once, only for --phase initial.
VISUAL_INIT_FROM_BANK = True
VISUAL_INIT_POOL_PER_CLUSTER = 128
VISUAL_INIT_MODE = "embedding_mean"  # or "feature_mean"
VISUAL_INIT_WARMSTART_STEPS = 300
VISUAL_INIT_WARMSTART_BATCH_SIZE = 2048
VISUAL_INIT_WARMSTART_LR = 1e-3
# Anchors during train ing: replay CE (reference patch -> own cluster's prototype) and an
# L2 pull of prototype j toward the encoded mean of cluster j. 0 disables.
VISUAL_ANCHOR_WEIGHT = 0.1
VISUAL_ANCHOR_PROTO_WEIGHT = 0.1
VISUAL_ANCHOR_POOL_PER_CLUSTER = 32
VISUAL_ANCHOR_BATCH_SIZE = 512
LR = 5e-5
FINETUNE_LR = 5e-6
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
SEED = 42
OUTPUT_DIR = "training_outputs"
CKPTS_DIR = os.path.join(OUTPUT_DIR, "ckpts")
MAP_SAVE_INTERVAL = 1000
# Validation passes. Finetune runs (also when resumed): every epoch.
# Other runs: epoch 1 and every VAL_EARLY_EVERY_N_EPOCHS epochs up to
# VAL_EARLY_UNTIL_EPOCH, then every VAL_EVERY_N_EPOCHS epochs, then every epoch
# from VAL_EVERY_EPOCH_FROM on.
VAL_EARLY_UNTIL_EPOCH = 100
VAL_EARLY_EVERY_N_EPOCHS = 10
VAL_EVERY_N_EPOCHS = 3
VAL_EVERY_EPOCH_FROM = 150
VAL_METRICS_CSV_COLUMNS = (
    "Epoch_no",
    "Val Loss",
    "CC",
    "SIM",
    "NSS",
    "App_loss_patch_count",
    "app_loss",
)
OVERFIT_ONE_BATCH = False
OVERFIT_STEPS = 300
MAX_SAMPLES = 500
USE_AMP = True
# Default GPU index when --gpu is not provided (backbone + head on same device).
DEFAULT_GPU_ID = 1

# Visual auxiliary-loss switch; the visual prediction modules stay enabled.
VISUAL_CONCEPT_ON = True
# Enable the temporal bank by default; --no-temporal-concepts is an ablation.
TEMPORAL_CONCEPTS_ON = True
DHF1K_TEMPORAL_CACHE_DIR = (
    "/data/quantization/zaima/videosal_datasets/dhf1k/cached_temporal_feats"
)
TEMPORAL_CLUSTER_ROOT = "/data/quantization/zaima/videosal_datasets/dhf1k/concept_clusters/temporal_clusters"
# The same 1034 clusters are in farenback/ and dis_medium/ (reassign_temporal_cache.py
# --output-bank); only the member patches differ, so either fits every DHF1K flow cache.
DHF1K_TEMPORAL_CLUSTER_DIR = os.path.join(TEMPORAL_CLUSTER_ROOT, "farenback")
DHF1K_TEMPORAL_EXPECTED_CLUSTERS = 1048
TEMPORAL_CACHE_DIR = DHF1K_TEMPORAL_CACHE_DIR
TEMPORAL_CLUSTER_DIR = DHF1K_TEMPORAL_CLUSTER_DIR
TEMPORAL_TOP_K = 3  # None inherits MODEL_TOP_K.
# ucfsports: None -> read num_prototypes from its bank manifest at startup.
TEMPORAL_EXPECTED_CLUSTERS: Optional[int] = DHF1K_TEMPORAL_EXPECTED_CLUSTERS
# Window-cache split labels (ucfsports stores train/test, not training/testing).
TEMPORAL_TRAIN_SPLIT = TEMPORAL_SPLIT_LABELS[DEFAULT_DATASET]["train"]
TEMPORAL_VAL_SPLIT = TEMPORAL_SPLIT_LABELS[DEFAULT_DATASET]["val"]
TEMPORAL_LOSS_WEIGHTS = {
    "temporal": 0.1,
    "temporal_div": 1.0,
    "temporal_optical_flow": 1.0,
}
MODEL_TOP_K = 3  # Shared by train/eval; recorded in new checkpoints.
MASK_ONLY_DECODER = True 
# Contextual score at stages 3/4. "relative": how a concept compares with the frame's
# other activated concepts minus how it usually compares, so it cannot repeat the
# unary score. "raw": the earlier comparison. "duel": the unary and the contextual
# score are both read from one table of prototype duels (typical opponents / this
# frame's opponents minus typical), trained with DUEL_LOSS_WEIGHT. "neighborhood": no arena;
# b(concept) x sum of a_j x (unary score of a surrounding concept - what is typical at its
# place), wherever the neighbour lies, trained with lambda_context. Saved in the checkpoint's model_config,
# so evaluation.py applies it automatically. A resumed run must use its own mode.
# Default for --context-mode.
CONTEXT_MODE = "neighborhood"
# context_mode="duel" only: weight of the loss that makes the more salient of two
# concepts in a frame win their duel. Default for --duel-loss-weight.
DUEL_LOSS_WEIGHT = 1.0

# Last-slice residual priority masking at stages3/4:
# guided_last = base_last * ((1 - strength) + strength * priority_mask)
PROTOTYPE_SPATIAL_MASK_STRENGTH = 1.0
# Residual unary mask strength at stage1/stage2 (after refine):
# guided_last = decoded_base_last * ((1 - s) + s * priority_mask_last)
FINE_UNARY_MASK_STRENGTH = 1.0
# When False: stage2 fused = prev_scale  * prev_up (no stage2 backbone/FiLM
# addition into the decode stream). Mask scoring still uses stage2 FiLM features.
# Non-parameter flag; same checkpoint loads for controlled comparison.
STAGE2_BACKBONE_FUSION_ENABLED = True

# Last-frame patch-priority map KL at Stage 3 and Stage 4.
PRIORITY_MAP_LOSS_WEIGHT = 0.1
PRIORITY_LOSS_WEIGHT = PRIORITY_MAP_LOSS_WEIGHT

# Fine-tune phase only: penalise stage-3 gate cells that move more than
# STAGE3_DEPENDENCY_MAX_FACTOR away (either way) from the stage-4 cell covering
# them. Never used in the initial phase; a resumed run keeps whatever its
# checkpoint recorded.
# Set STAGE3_DEPENDENCY_WEIGHT to 0 and STAGE3_DEPENDENCY_MAX_FACTOR to None to 
# disable the stage3 dependency loss
STAGE3_DEPENDENCY_WEIGHT = 1.0
STAGE3_DEPENDENCY_MAX_FACTOR = 2.0

# Fine-tune phase only: stage 3 is a bounded refinement of stage 4 in the forward
# pass (G3 = normalise(G4_up * exp(beta * tanh(r / beta))), beta = ln F), so it can
# move a cell at most this factor away from stage 4. None switches it off. Off in
# the initial phase; a resumed run keeps its checkpoint's value. Saved in the
# checkpoint's model_config, so evaluation.py applies it automatically.
STAGE3_REFINE_MAX_FACTOR = 2.0

# Epochs 1..N: zero dense/CC/SIM/NSS/KL, side-stage, and priority-map loss weights.
# From epoch N+1 onward, restore the values configured in LOSS_LAMBDA below.
INTERPRETABILITY_LOSS_WARMUP_EPOCHS = 0

FIXATION_THRESHOLD = 0.5
TOP_PERCENT = 0.05

# LOSS_LAMBDA = {
#     "lambda_delta": 0.0,
#     "lambda_dense": 0.25,
#     "lambda_bce": 0.0,
#     "lambda_kl": 2.0,
#     "lambda_fid": 1.0,
#     "lambda_cc": 0.5,
#     "lambda_nss": 0.5,
#     "topk_percent": 0.005,
#     "topk_bg_weight": 0.0,
#     "lambda_concept_dense": 0.25,
#     "lambda_concept_kl": 0.25,
#     "lambda_align": 0.25,
#     "lambda_sparse": 0.5,
#     "lambda_div": 0.5,
#     "lambda_gate": 0.0,
#     "lambda_visual_entropy": 0.02,
#     "lambda_visual_usage": 0.05,
#     "lambda_visual_equiv": 0.02,
# #     # Used only if compute_total_loss supports these ConceptCreation losses.
# #     "lambda_visual": 0.5,
# #     "lambda_visual_div": 0.5,
# #     "patch_from_logits": True,
# }
LOSS_LAMBDA = {
    # Old / auxiliary saliency-head losses: off for new decoder
    "lambda_delta": 0.0,
    "lambda_fid": 0.0,
    # Main dense saliency losses
    "lambda_dense": 1.0,
    "lambda_bce": 0.0,
    "lambda_kl": 1.0,
    "lambda_cc": 1.0,
    "lambda_nss": 0.1,
    "lambda_similarity": 0.05,
    # Disable explicit background suppression for now
    "topk_percent": 0.000,
    "topk_bg_weight": 0.0,
    # Disable old concept-map saliency supervision for now
    "lambda_concept_dense": 0.0,
    "lambda_concept_kl": 0.0,
    # Temporarily weaken concept regularizers until maps stop collapsing
    "lambda_align": 0.00,
    "lambda_sparse": 0.00,
    "lambda_div": 0.00,
    "lambda_gate": 0.0,
    # Temporarily reduce visual regularizers
    "lambda_visual_entropy": 0.005,
    "lambda_visual_usage": 3.0,
    "lambda_visual_equiv": 0.00,
    "lambda_temporal_attention_entropy": 0.0,
    "priority_map_loss_weight": PRIORITY_MAP_LOSS_WEIGHT,
    "priority_loss_weight": PRIORITY_MAP_LOSS_WEIGHT,
    "patch_from_logits": False,
    # Set from --duel-loss-weight; does nothing unless context_mode="duel".
    "lambda_duel": DUEL_LOSS_WEIGHT,
    # Same prototype: higher contextual score where it is more salient. Used by
    # context_mode="neighborhood" (two patches of a frame) and "duel" (two frames).
    "lambda_context": 1.0,
    # Deep supervision on per-stage decoder side outputs (training only).
    "side_stage_weights": {
        "stage1": 0.20,
        "stage2": 0.15,
        "stage3": 0.10,
        "stage4": 0.05,
    },
}


def configure_dataset(dataset: str, bank_source: str = DEFAULT_BANK_SOURCE) -> None:
    """Point dataset, cache and cluster-bank paths at ``dataset``.

    Data folders and caches always follow ``dataset`` (dhf1k keeps the DHF1K
    constants above). The cluster banks follow ``bank_source``:
      dhf1k:   the DHF1K visual/temporal banks, so a DHF1K checkpoint's learned
               prototypes keep their meaning (the ucfsports caches must then be
               built against the DHF1K banks).
      dataset: the dataset's own banks, at the DHF1K paths with "dhf1k" swapped
               for the dataset (override with --visual-cluster-dir /
               --temporal-cluster-dir). The stage-4 visual and the temporal
               prototype counts are read from those banks' manifests.
    Call before building the argument parser so its defaults follow.
    """
    global DATASET, BANK_SOURCE, TRAIN_DATASET_DIR, VAL_DATASET_DIR
    global BACKBONE_FEATURE_CACHE_ROOT, VISUAL_CLUSTER_DIR, STAGE4_NUM_CONCEPTS
    global TEMPORAL_CACHE_DIR, TEMPORAL_CLUSTER_DIR, TEMPORAL_EXPECTED_CLUSTERS
    global TEMPORAL_TRAIN_SPLIT, TEMPORAL_VAL_SPLIT, TRAIN_START_STRIDE
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"--dataset must be one of {SUPPORTED_DATASETS}, got {dataset!r}.")
    if bank_source not in BANK_SOURCES:
        raise ValueError(f"--bank-source must be one of {BANK_SOURCES}, got {bank_source!r}.")
    DATASET = dataset
    BANK_SOURCE = bank_source
    TRAIN_DATASET_DIR = dataset_path(DHF1K_TRAIN_DATASET_DIR, dataset)
    VAL_DATASET_DIR = dataset_path(DHF1K_VAL_DATASET_DIR, dataset)
    # Caches follow the dataset ...
    TEMPORAL_CACHE_DIR = dataset_path(DHF1K_TEMPORAL_CACHE_DIR, dataset)
    BACKBONE_FEATURE_CACHE_ROOT = dataset_path(
        str(DEFAULT_BACKBONE_FEATURE_CACHE_ROOT), dataset
    )
    # ... cluster banks follow --bank-source.
    if bank_source == "dataset" and dataset != "dhf1k":
        VISUAL_CLUSTER_DIR = dataset_path(str(DHF1K_VISUAL_CLUSTER_DIR), dataset)
        # Other datasets keep their bank directly in temporal_clusters/.
        TEMPORAL_CLUSTER_DIR = dataset_path(TEMPORAL_CLUSTER_ROOT, dataset)
        TEMPORAL_EXPECTED_CLUSTERS = None  # read from the bank manifest
        STAGE4_NUM_CONCEPTS = None  # resolved from the visual bank manifest
    else:
        VISUAL_CLUSTER_DIR = DHF1K_VISUAL_CLUSTER_DIR
        TEMPORAL_CLUSTER_DIR = DHF1K_TEMPORAL_CLUSTER_DIR
        TEMPORAL_EXPECTED_CLUSTERS = DHF1K_TEMPORAL_EXPECTED_CLUSTERS
        STAGE4_NUM_CONCEPTS = None
    TEMPORAL_TRAIN_SPLIT = TEMPORAL_SPLIT_LABELS[dataset]["train"]
    TEMPORAL_VAL_SPLIT = TEMPORAL_SPLIT_LABELS[dataset]["val"]
    TRAIN_START_STRIDE = TRAIN_START_STRIDES.get(dataset, 1)


def resolve_stage4_num_concepts(visual_cluster_dir: Optional[str]) -> Optional[int]:
    """Stage-4 prototype count: None (num_concepts) for DHF1K banks, else the bank's."""
    if BANK_SOURCE != "dataset" or DATASET == "dhf1k":
        return STAGE4_NUM_CONCEPTS
    return visual_bank_cluster_count(visual_cluster_dir or VISUAL_CLUSTER_DIR)


def resolve_temporal_expected_clusters(
    expected: Optional[int], cluster_dir: Optional[str]
) -> int:
    """Explicit count wins; otherwise read the bank manifest (ucfsports default)."""
    if expected is not None:
        return int(expected)
    if not cluster_dir:
        raise ValueError(
            "No temporal cluster count: pass --temporal-expected-clusters or "
            "--temporal-cluster-dir with a bank manifest."
        )
    return temporal_bank_cluster_count(cluster_dir)


def _parse_dataset_arg(argv: Optional[Sequence[str]] = None) -> Tuple[str, str]:
    """Read only --dataset and --bank-source, so the full parser can take their defaults."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--dataset", choices=SUPPORTED_DATASETS, default=DEFAULT_DATASET)
    pre.add_argument("--bank-source", choices=BANK_SOURCES, default=DEFAULT_BANK_SOURCE)
    known, _ = pre.parse_known_args(argv)
    return known.dataset, known.bank_source

def get_model_kwargs(
    *,
    visual_cluster_dir: Optional[str] = None,
    visual_cluster_max_patches_per_prototype: Optional[int] = None,
    visual_cluster_seed: Optional[int] = None,
    visual_anchor_weight: Optional[float] = None,
    visual_anchor_proto_weight: Optional[float] = None,
    temporal_concepts_on: bool = TEMPORAL_CONCEPTS_ON,
    temporal_cache_dir: Optional[str] = None,
    temporal_cluster_dir: Optional[str] = None,
    temporal_top_k: Optional[int] = TEMPORAL_TOP_K,
    temporal_expected_clusters: Optional[int] = None,
    temporal_loss_weights: Optional[Dict[str, float]] = None,
    window_len: int = WINDOW_LEN,
    stage4_num_concepts: Optional[int] = None,
) -> Dict[str, Any]:
    """One architecture configuration shared by training and evaluation.

    The model reads its fixed temporal references from the verified cache
    snapshot. temporal_cluster_dir verifies that snapshot; it is not an
    unsupported extra model constructor argument.
    """
    resolved_temporal_cache = (
        _resolve_temporal_cache_dir(
            TEMPORAL_CACHE_DIR if temporal_cache_dir is None else temporal_cache_dir,
            (
                TEMPORAL_CLUSTER_DIR
                if temporal_cluster_dir is None
                else temporal_cluster_dir
            ),
            window_len,
        )
        if temporal_concepts_on
        else None
    )
    resolved_cluster_dir = (
        TEMPORAL_CLUSTER_DIR if temporal_cluster_dir is None else temporal_cluster_dir
    )
    if temporal_expected_clusters is None:
        temporal_expected_clusters = (
            resolve_temporal_expected_clusters(
                TEMPORAL_EXPECTED_CLUSTERS, resolved_cluster_dir
            )
            if temporal_concepts_on
            else (TEMPORAL_EXPECTED_CLUSTERS or DHF1K_TEMPORAL_EXPECTED_CLUSTERS)
        )
    return {
        "temporal_cache_dir": resolved_temporal_cache,
        "temporal_top_k": temporal_top_k,
        "temporal_expected_clusters": temporal_expected_clusters,
        "temporal_loss_weights": dict(
            TEMPORAL_LOSS_WEIGHTS
            if temporal_loss_weights is None
            else temporal_loss_weights
        ),
        "backbone_stages": ("stage1", "stage2", "stage3", "stage4"),
        "pretrained_backbone": True,
        "freeze_backbone": FREEZE_BACKBONE,
        "backbone_gradient_checkpointing": BACKBONE_GRADIENT_CHECKPOINTING,
        "input_format": "BTCHW",
        "resize_to": (224, 384),
        "concept_dim": 128,
        "num_concepts": 561,
        "concept_hidden_dim": 256,
        "saliency_hidden_dim": 256,
        "top_k": MODEL_TOP_K,
        "mask_only_decoder": MASK_ONLY_DECODER,
        "context_mode": CONTEXT_MODE,
        "output_activation": "none",
        "return_details": True,
        "visual_concept_residual_weight": 1.0,
        "use_shared_concept_activations": True,
        "prototype_spatial_mask_strength": PROTOTYPE_SPATIAL_MASK_STRENGTH,
        "fine_unary_mask_strength": FINE_UNARY_MASK_STRENGTH,
        "stage2_backbone_fusion_enabled": STAGE2_BACKBONE_FUSION_ENABLED,
        "visual_cluster_dir": (
            VISUAL_CLUSTER_DIR if visual_cluster_dir is None else visual_cluster_dir
        ),
        "visual_cluster_max_patches_per_prototype": (
            VISUAL_CLUSTER_MAX_PATCHES_PER_PROTOTYPE
            if visual_cluster_max_patches_per_prototype is None
            else visual_cluster_max_patches_per_prototype
        ),
        "visual_cluster_seed": (
            VISUAL_CLUSTER_SEED if visual_cluster_seed is None else visual_cluster_seed
        ),
        "visual_anchor_weight": (
            VISUAL_ANCHOR_WEIGHT
            if visual_anchor_weight is None
            else visual_anchor_weight
        ),
        "visual_anchor_proto_weight": (
            VISUAL_ANCHOR_PROTO_WEIGHT
            if visual_anchor_proto_weight is None
            else visual_anchor_proto_weight
        ),
        "visual_anchor_pool_per_cluster": VISUAL_ANCHOR_POOL_PER_CLUSTER,
        "visual_anchor_batch_size": VISUAL_ANCHOR_BATCH_SIZE,
        # None = num_concepts (DHF1K bank); a dataset's own bank sets its count.
        "stage4_num_concepts": (
            stage4_num_concepts
            if stage4_num_concepts is not None
            else resolve_stage4_num_concepts(
                VISUAL_CLUSTER_DIR if visual_cluster_dir is None else visual_cluster_dir
            )
        ),
    }


def build_model(
    backbone_device: torch.device,
    head_device: torch.device,
    *,
    model_kwargs: Optional[Dict[str, Any]] = None,
) -> ExplainableVidSalModel:
    """Construct the consolidated model without obsolete constructor options."""
    kwargs = get_model_kwargs() if model_kwargs is None else dict(model_kwargs)
    return ExplainableVidSalModel(**kwargs).to_split_devices(
        backbone_device, head_device
    )


def _resolve_devices(gpu_id: int = DEFAULT_GPU_ID) -> Tuple[torch.device, torch.device]:
    """Place backbone and head on the same GPU."""
    if torch.cuda.is_available():
        if gpu_id >= torch.cuda.device_count():
            raise ValueError(
                f"GPU_ID={gpu_id} is unavailable; "
                f"found {torch.cuda.device_count()} CUDA device(s)."
            )
        device = torch.device(f"cuda:{gpu_id}")
        return device, device
    device = torch.device("cpu")
    return device, device


def _amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _amp_enabled(device: torch.device) -> bool:
    return USE_AMP and device.type == "cuda"


def _dataloader_batch_size() -> int:
    if FREEZE_BACKBONE:
        return BATCH_SIZE
    return MICRO_BATCH_SIZE


class SameSizeBatchSampler(Sampler):
    """Batches only clips with one frame size, so collate never pads them.

    UCF Sports videos come in several resolutions. Padding a smaller clip to
    the batch size shifts its content on the model canvas, which no longer
    matches the cached optical flow (computed on the unpadded frame). Each
    batch therefore draws from one size group; with shuffle, members and batch
    order are reshuffled every epoch from ``seed``.
    """

    def __init__(
        self,
        groups: Dict[Tuple[int, int], List[int]],
        batch_size: int,
        shuffle: bool,
        seed: int = SEED,
    ):
        self.groups = {hw: list(idx) for hw, idx in groups.items() if idx}
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._epoch = 0

    def _batches(self) -> List[List[int]]:
        rng = np.random.default_rng(self.seed + self._epoch) if self.shuffle else None
        batches = []
        for hw in sorted(self.groups):
            members = list(self.groups[hw])
            if rng is not None:
                rng.shuffle(members)
            batches.extend(
                members[i : i + self.batch_size]
                for i in range(0, len(members), self.batch_size)
            )
        if rng is not None:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        batches = self._batches()
        self._epoch += 1
        return iter(batches)

    def __len__(self) -> int:
        return sum(
            math.ceil(len(idx) / self.batch_size) for idx in self.groups.values()
        )


def _same_size_groups(dataset: DatasetLoader) -> Dict[Tuple[int, int], List[int]]:
    """Dataset indices grouped by their video's frame (H, W); reads image headers only."""
    from PIL import Image

    sizes: Dict[str, Tuple[int, int]] = {}
    groups: Dict[Tuple[int, int], List[int]] = {}
    for idx in range(len(dataset)):
        video = (
            dataset.video_dirs[idx]
            if dataset.random_train_sampling
            else dataset.windows[idx][0]
        )
        if video not in sizes:
            first = dataset.video_frame_names[video][0]
            with Image.open(os.path.join(dataset.dataset_dir, video, "images", first)) as im:
                width, height = im.size
            sizes[video] = (int(height), int(width))
        groups.setdefault(sizes[video], []).append(idx)
    return groups


def make_video_loader(
    dataset: DatasetLoader,
    *,
    batch_size: int,
    shuffle: bool,
    loader_kwargs: Dict[str, Any],
    name: str = "",
    seed: int = SEED,
) -> DataLoader:
    """Plain DataLoader when every video has one frame size (DHF1K, unchanged);
    otherwise batches grouped by frame size so no clip is spatially padded."""
    groups = _same_size_groups(dataset)
    if len(groups) <= 1:
        return DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle, **loader_kwargs
        )
    summary = ", ".join(
        f"{h}x{w}:{len(idx)}" for (h, w), idx in sorted(groups.items())
    )
    print(
        f"{name or 'Loader'}: {len(groups)} frame sizes ({summary}); "
        "batching by size so clips are never padded.",
        flush=True,
    )
    return DataLoader(
        dataset,
        batch_sampler=SameSizeBatchSampler(groups, batch_size, shuffle, seed),
        **loader_kwargs,
    )


def _grad_accum_steps() -> int:
    if FREEZE_BACKBONE:
        return 1
    if BATCH_SIZE % MICRO_BATCH_SIZE != 0:
        raise ValueError(
            f"BATCH_SIZE ({BATCH_SIZE}) must be divisible by "
            f"MICRO_BATCH_SIZE ({MICRO_BATCH_SIZE})"
        )
    return BATCH_SIZE // MICRO_BATCH_SIZE


def _backbone_is_trainable(model: ExplainableVidSalModel) -> bool:
    return not model._backbone_frozen


def _should_run_visual_equiv(
    model: ExplainableVidSalModel, epoch: Optional[int] = None
) -> bool:
    loss_lambda = _effective_loss_lambda(epoch)
    if loss_lambda.get("lambda_visual_equiv", 0.0) <= 0.0 or not VISUAL_CONCEPT_ON:
        return False
    if SKIP_VISUAL_EQUIV_WHEN_BACKBONE_TRAINABLE and _backbone_is_trainable(model):
        return False
    return True


def _optimizer_step(
    optimizer: torch.optim.Optimizer,
    trainable_params: list,
    scaler: Optional[GradScaler],
    device: torch.device,
) -> None:
    if scaler is not None and _amp_enabled(device):
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()


def _effective_loss_lambda(epoch: Optional[int] = None) -> dict:
    """Apply ablation flags and the dense-loss warmup schedule for this epoch.

    For epochs 1..INTERPRETABILITY_LOSS_WARMUP_EPOCHS, zero the main dense/ranking saliency
    losses (dense, KL, CC, NSS, SIM), side-stage deep supervision, and priority
    map losses. From epoch INTERPRETABILITY_LOSS_WARMUP_EPOCHS+1 onward, restore LOSS_LAMBDA.
    When epoch is None, keep the configured LOSS_LAMBDA values (subject to
    branch ablation flags below).
    """
    loss_lambda = dict(LOSS_LAMBDA)
    loss_lambda["side_stage_weights"] = dict(LOSS_LAMBDA["side_stage_weights"])
    if epoch is not None and epoch <= INTERPRETABILITY_LOSS_WARMUP_EPOCHS:
        for key in (
            "lambda_dense",
            "lambda_kl",
            "lambda_cc",
            "lambda_nss",
            "lambda_similarity",
            "priority_map_loss_weight",
            "priority_loss_weight",
            "lambda_duel",
            "lambda_context",
        ):
            loss_lambda[key] = 0.0
        loss_lambda["side_stage_weights"] = {
            stage: 0.0 for stage in loss_lambda["side_stage_weights"]
        }
    if not TEMPORAL_CONCEPTS_ON:
        for key in ("lambda_align", "lambda_sparse", "lambda_div", "lambda_gate"):
            loss_lambda[key] = 0.0
    if not VISUAL_CONCEPT_ON:
        for key in (
            "lambda_visual",
            "lambda_visual_div",
            "lambda_visual_entropy",
            "lambda_visual_usage",
            "lambda_visual_equiv",
        ):
            loss_lambda[key] = 0.0
    return loss_lambda


def _concept_stage(model: ExplainableVidSalModel, stage: str):
    """Look up a concept module from ``nn.ModuleDict`` (no dict ``.get``)."""
    modules = model.concept_creations
    if stage not in modules:
        return None
    return modules[stage]


def _stage4_appearance_enabled(
    model: Optional[ExplainableVidSalModel] = None,
) -> bool:
    """True when stage4's combined appearance objective has any active component."""
    stage4 = _concept_stage(model, "stage4") if model is not None else None
    if stage4 is not None:
        weights = stage4.loss_weights
    else:
        weights = VisualConceptCreation.DEFAULT_LOSS_WEIGHTS
    if float(weights.get("visual_appearance", 0.0)) <= 0.0:
        return False
    return any(
        float(weights.get(name, 0.0)) > 0.0
        for name in ("visual_rgb", "visual_feature", "visual_structure")
    )


def _return_concept_losses(
    model: Optional[ExplainableVidSalModel] = None,
) -> bool:
    """True when concept auxiliaries or stage4 appearance need return_losses=True."""
    loss_lambda = _effective_loss_lambda()
    if model is not None and model.temporal_concept_creation is not None:
        return True
    if any(
        loss_lambda.get(k, 0) > 0
        for k in (
            "lambda_align",
            "lambda_sparse",
            "lambda_div",
            "lambda_gate",
            "lambda_visual",
            "lambda_visual_div",
            "lambda_visual_entropy",
            "lambda_visual_usage",
            "lambda_visual_equiv",
        )
    ):
        return True
    # Appearance lives inside loss_total_concept; allow appearance-only training
    # even when entropy/usage/equiv lambdas are all zero.
    return _stage4_appearance_enabled(model)


def _unpack_loader_batch(batch):
    """Support legacy 6-field batches and metadata-enabled 7-field batches."""
    if len(batch) == 6:
        video_filenames, rgb_batch, sal_batch, fix_batch, n_frames, valid_mask = batch
        return (
            video_filenames,
            rgb_batch,
            sal_batch,
            fix_batch,
            n_frames,
            valid_mask,
            None,
        )
    if len(batch) == 7:
        (
            video_filenames,
            rgb_batch,
            sal_batch,
            fix_batch,
            n_frames,
            valid_mask,
            sample_metadata,
        ) = batch
        return (
            video_filenames,
            rgb_batch,
            sal_batch,
            fix_batch,
            n_frames,
            valid_mask,
            sample_metadata,
        )
    raise ValueError(
        f"Unexpected loader batch length {len(batch)}; expected 6 or 7 fields."
    )


def _needs_reference_features(model: ExplainableVidSalModel) -> bool:
    """Only training with stage4's enabled feature appearance term needs cache I/O."""
    if not USE_CACHED_BACKBONE_FEATURES or not model.training:
        return False
    if not _return_concept_losses(model):
        return False
    stage4 = _concept_stage(model, "stage4")
    if stage4 is None:
        return False
    weights = stage4.loss_weights
    return (
        float(weights.get("visual_appearance", 0.0)) > 0.0
        and float(weights.get("visual_feature", 0.0)) > 0.0
    )


def _verify_stage4_patch_cluster_bank(model: ExplainableVidSalModel) -> None:
    """Fail before the first batch if required stage4 fixed references are missing."""
    if "stage4" not in model.concept_creations:
        raise RuntimeError(
            "ExplainableVidSalModel has no stage4 concept module; "
            "fixed patch-cluster appearance requires stage4."
        )
    stage4 = model.concept_creations["stage4"]
    if stage4.stage_name != "stage4":
        raise RuntimeError(
            f"stage4 concept module reports stage_name={stage4.stage_name!r}; "
            "pass stage_name='stage4' explicitly."
        )
    if not _stage4_appearance_enabled(model):
        print(
            "Stage4 appearance objective disabled "
            "(visual_appearance / component weights); skipping reference-bank check.",
            flush=True,
        )
        return
    if not stage4._cluster_loaded:
        # Constructor loads when the bank exists; missing bank must fail here.
        stage4.load_visual_patch_clusters()
    if not stage4._cluster_loaded:
        raise RuntimeError(
            f"Stage4 fixed patch-cluster bank failed to load from {stage4.visual_cluster_dir}."
        )
    meta = dict(stage4._cluster_metadata)
    full_counts = meta.get("full_counts") or []
    selected_counts = (
        meta.get("selected_counts") or meta.get("reference_patch_counts") or []
    )
    bytes_used = int(meta.get("reference_tensor_bytes") or 0)
    print(
        "Stage4 fixed patch-cluster bank | "
        f"dir={stage4.visual_cluster_dir} | "
        f"fingerprint={meta.get('fingerprint')} | "
        f"clusters={len(selected_counts)} | "
        f"full_members={int(sum(full_counts)) if full_counts else 0} | "
        f"selected_members={int(meta.get('num_reference_patches', sum(selected_counts) if selected_counts else 0))} | "
        f"rgb_descriptor_size={stage4.visual_appearance_patch_size} | "
        f"reference_memory_bytes={bytes_used} "
        f"({bytes_used / (1024**2):.2f} MiB) | "
        f"max_patches_per_prototype={stage4.visual_cluster_max_patches_per_prototype} | "
        f"seed={stage4.visual_cluster_seed}",
        flush=True,
    )


def _build_reference_cache(
    device: torch.device,
    model: Optional[ExplainableVidSalModel] = None,
) -> Optional[FrozenBackboneFeatureCache]:
    if not USE_CACHED_BACKBONE_FEATURES or (
        model is not None and not _needs_reference_features(model)
    ):
        return None
    cache = FrozenBackboneFeatureCache(
        root=BACKBONE_FEATURE_CACHE_ROOT,
        checkpoint=REFERENCE_BACKBONE_CHECKPOINT,
        device=device,
        storage_dtype=BACKBONE_FEATURE_CACHE_STORAGE_DTYPE,
        resize_to=(224, 384),
        normalize=True,
    )
    print(
        "Frozen reference-feature cache | "
        f"root={BACKBONE_FEATURE_CACHE_ROOT} | "
        f"read_only={BACKBONE_FEATURE_CACHE_READ_ONLY} | "
        f"checkpoint={REFERENCE_BACKBONE_CHECKPOINT} | "
        f"fingerprint={cache.reference_fingerprint[:16]}… | "
        f"legacy_compatible={cache.legacy_reference_sha256 is not None}",
        flush=True,
    )
    return cache


def _verify_reference_feature_provenance(
    model: ExplainableVidSalModel,
    feature_cache: Optional[FrozenBackboneFeatureCache],
) -> None:
    """Once at startup: cluster descriptors vs training cache must share a backbone."""
    if not _needs_reference_features(model):
        print(
            "Reference-feature provenance check skipped "
            "(stage4 feature appearance term inactive or cache unused).",
            flush=True,
        )
        return
    if feature_cache is None:
        raise RuntimeError(
            "Stage4 visual_feature appearance is enabled but FrozenBackboneFeatureCache "
            "was not constructed. Enable USE_CACHED_BACKBONE_FEATURES and keep "
            "REFERENCE_BACKBONE_CHECKPOINT aligned with the cluster bank."
        )
    stage4 = _concept_stage(model, "stage4")
    if stage4 is None or not stage4._cluster_loaded:
        raise RuntimeError(
            "Stage4 feature appearance requires a loaded fixed patch-cluster bank "
            "before provenance verification."
        )
    cluster_prov = (stage4._cluster_metadata or {}).get("reference_feature_provenance")
    cache_prov = provenance_from_cache(feature_cache)
    print(
        "Reference-feature provenance | "
        f"cache_fp={cache_prov.get('backbone_fingerprint', '')[:16]}… | "
        f"cluster_status={(stage4._cluster_metadata or {}).get('reference_feature_provenance_status')} | "
        f"cluster_fp="
        f"{(cluster_prov or {}).get('backbone_fingerprint', 'MISSING')[:16] if cluster_prov else 'MISSING'}…",
        flush=True,
    )
    compare_reference_feature_provenance(cluster_prov, cache_prov)


def _content_hw_from_meta(meta: Dict[str, Any]) -> Tuple[int, int]:
    content_hw = meta.get("content_hw")
    if content_hw is None and meta.get("padded_input_geometry"):
        content_hw = meta["padded_input_geometry"].get("content_hw")
    if content_hw is None:
        content_hw = meta.get("original_spatial_hw")
    if content_hw is None or len(content_hw) != 2:
        raise ValueError(f"sample metadata missing content_hw: {meta!r}")
    return int(content_hw[0]), int(content_hw[1])


def _identities_for_rgb_view(
    sample_metadata: Sequence[Dict[str, Any]],
    rgb_batch: torch.Tensor,
    n_frames: torch.Tensor,
    *,
    view_id: str,
    preprocess: Dict[str, Any],
) -> Tuple[List[SampleIdentity], List[Tuple[int, int]]]:
    identities: List[SampleIdentity] = []
    content_hw_list: List[Tuple[int, int]] = []
    for index, meta in enumerate(sample_metadata):
        height, width = _content_hw_from_meta(meta)
        frames = int(n_frames[index])
        clip = (
            rgb_batch[index, :frames, :, :height, :width]
            .detach()
            .to(dtype=torch.float32)
        )
        if clip.numel() > 0 and float(clip.max()) > 2.0:
            clip = clip / 255.0
        content_sha = fingerprint_rgb_clip(clip)
        padded = dict(meta.get("padded_input_geometry") or {})
        padded["view_id"] = view_id
        identities.append(
            SampleIdentity(
                dataset_root=str(meta.get("dataset_root") or meta.get("dataset_dir")),
                video_id=str(meta["video_id"]),
                window_start=int(meta["window_start"]),
                frame_names=tuple(meta["frame_names"]),
                window_len=int(meta.get("window_len", frames)),
                content_sha256=content_sha,
                split=meta.get("split"),
                temporal_sampling={
                    "mode": "contiguous",
                    "stride": int(meta.get("stride", 1)),
                },
                view_id=str(view_id),
                input_shape=tuple(int(x) for x in clip.shape),
                padded_input_geometry=padded,
                preprocess=dict(preprocess),
            )
        )
        content_hw_list.append((height, width))
    return identities, content_hw_list


def _resolve_cached_backbone_features(
    cache: Optional[FrozenBackboneFeatureCache],
    rgb_batch: torch.Tensor,
    sample_metadata: Optional[Sequence[Dict[str, Any]]],
    n_frames: torch.Tensor,
    *,
    view_id: str = "identity",
) -> Optional[Dict[str, torch.Tensor]]:
    """Resolve frozen reference last-slice features for the exact RGB view."""
    if cache is None or not USE_CACHED_BACKBONE_FEATURES:
        return None
    if sample_metadata is None:
        raise ValueError(
            "USE_CACHED_BACKBONE_FEATURES requires DatasetLoader "
            "return_sample_metadata=True and collated sample metadata."
        )
    identities, content_hw = _identities_for_rgb_view(
        sample_metadata,
        rgb_batch,
        n_frames,
        view_id=view_id,
        preprocess=cache.preprocess,
    )
    with torch.no_grad():
        return cache.resolve_batch(
            rgb_batch.detach(),
            identities=identities,
            n_frames=n_frames,
            content_hw=content_hw,
            view_id=view_id,
            force=False,
            allow_compute=not BACKBONE_FEATURE_CACHE_READ_ONLY,
            # Identity was hashed from this exact CPU view immediately above.
            verify_identity_content=False,
        )


def _resolve_temporal_cache_dir(
    directory: str, cluster_dir: Optional[str], window_len: int
) -> str:
    """Accept a cache namespace or its output root; never guess among banks."""
    root = Path(directory).expanduser().resolve()
    if root.is_file() and root.name == "index.sqlite":
        root = root.parent
    bank = None
    if cluster_dir:
        bank = json.loads(
            (Path(cluster_dir).expanduser() / "manifest.json").read_text()
        )
        if (
            bank.get("status") != "complete"
            or bank.get("format_version")
            != "fixed_stage4_temporal_clusters_v2_flow_only"
        ):
            raise ValueError(
                "temporal_cluster_dir must contain a complete flow-only temporal bank."
            )
    candidates = (
        [root]
        if (root / "index.sqlite").is_file()
        else sorted(
            set(
                p.parent
                for pattern in (
                    "optical_flow_training_inputs_v1/*/index.sqlite",
                    "*/index.sqlite",
                )
                for p in root.glob(pattern)
            )
        )
    )
    matches = []
    rejected = []
    for candidate in candidates:
        manifest = json.loads((candidate / "manifest.json").read_text())
        contract = manifest.get("contract", {})
        built_from = manifest.get("bank_directory", "?")
        if (
            manifest.get("schema") != "optical_flow_training_inputs_v1"
            or manifest.get("status") != "complete"
        ):
            rejected.append(
                f"{candidate.name[:12]}: status={manifest.get('status')!r} (not complete) | bank={built_from}"
            )
            continue
        if int(contract.get("window_len", -1)) != window_len:
            rejected.append(
                f"{candidate.name[:12]}: window_len={contract.get('window_len')} != {window_len} | bank={built_from}"
            )
            continue
        if bank is not None and any(
            (
                contract.get("bank_reference_sha256") != bank.get("references_sha256"),
                contract.get("num_prototypes") != bank.get("num_prototypes"),
                contract.get("descriptor") != bank.get("descriptor"),
                contract.get("normalization") != bank.get("normalization"),
                # cache_optical_flow --gpu may overlay Farneback→CUDA Farneback while
                # keeping the frozen bank; that sets flow_backend_changed and a different
                # contract.flow_config. Still require identity on references/descriptor.
                (
                    contract.get("flow_config") != bank.get("flow_provenance")
                    and not manifest.get("flow_backend_changed")
                ),
            )
        ):
            rejected.append(
                f"{candidate.name[:12]}: built against a different temporal bank ({built_from}), "
                f"not {cluster_dir}"
            )
            continue
        matches.append(candidate)
    if len(matches) != 1:
        splits = " ".join(TEMPORAL_SPLIT_LABELS[DATASET].values())
        found = (
            "\n  Caches found and rejected:\n    " + "\n    ".join(rejected)
            if rejected
            else "\n  No cache namespaces exist under this root yet."
        )
        raise ValueError(
            f"Expected one complete temporal cache for window_len={window_len} and the selected bank under {root}; found {len(matches)}."
            f"{found}\n"
            "Pass --temporal-cache-dir pointing directly to the matching namespace, or build one with:\n"
            f"  cache_optical_flow.py --bank-dir {cluster_dir} --cache-root {root} "
            f"--window-len {window_len} --stride {TRAIN_START_STRIDE} --splits {splits} --augmentations original hflip"
        )
    return str(matches[0])


class TemporalFlowCache:
    """Load fixed descriptors only; no flow estimator or learned embeddings.

    Batch metadata selects the exact sample window and augmentation. Missing
    entries fail instead of changing the flow gap or computing flow in training.
    """

    def __init__(self, directory: str, model: ExplainableVidSalModel):
        from build_prototype_clusters.cache_optical_flow import load_cached_window

        self.load_window = load_cached_window
        self.index = Path(directory) / "index.sqlite"
        if not self.index.is_file():
            raise FileNotFoundError(self.index)
        temporal = model.temporal_concept_creation
        self.bank_identity = temporal.bank_identity
        self.window_len = int(temporal.contract["window_len"])
        print(
            f"Temporal flow cache | {self.index} | bank={self.bank_identity[:12]} | gaps={temporal.flow_gaps}"
        )

    def resolve(
        self, sample_metadata, rgb_batch, n_frames, *, split: str, flipped: bool = False
    ):
        if sample_metadata is None or len(sample_metadata) != rgb_batch.shape[0]:
            raise ValueError(
                "Temporal flow requires one DatasetLoader metadata record per RGB clip."
            )
        items = []
        for i, meta in enumerate(sample_metadata):
            frames = int(n_frames[i])
            if (
                frames != self.window_len
                or frames != rgb_batch.shape[1]
                or int(meta.get("window_len", frames)) != frames
            ):
                raise ValueError(
                    "Temporal cache/model window lengths differ or the RGB window contains temporal padding."
                )
            content_hw = meta.get("content_hw") or (
                meta.get("padded_input_geometry") or {}
            ).get("content_hw")
            if content_hw is not None and tuple(content_hw) != tuple(
                rgb_batch.shape[-2:]
            ):
                raise ValueError(
                    "Spatial RGB padding changes flow coordinates. Use fixed-size unpadded RGB inputs matching the cached preprocessing."
                )
            view = meta.get(
                "view_id",
                meta.get(
                    "augmentation",
                    (meta.get("padded_input_geometry") or {}).get(
                        "view_id", "identity"
                    ),
                ),
            )
            if view not in ("identity", "original", "hflip"):
                raise ValueError(
                    f"Unsupported cached temporal view: {view!r}; only original/hflip are available."
                )
            augmentation = "hflip" if (view == "hflip") != flipped else "original"
            video, start = str(meta["video_id"]), int(meta["window_start"])
            try:
                item = self.load_window(
                    self.index,
                    split,
                    video,
                    start,
                    augmentation=augmentation,
                    load_dense=False,
                    expected_bank_identity=self.bank_identity,
                )
            except KeyError as exc:
                raise KeyError(
                    f"Missing temporal cache entry: {split}/{video}, start={start}, view={augmentation}. "
                    f"Training samples random starts on a stride-{TRAIN_START_STRIDE} grid "
                    f"(--train-start-stride), so build the cache with --stride {TRAIN_START_STRIDE} "
                    "(or 1), or export the exact trainer window index."
                ) from exc
            cached = item["metadata"]
            names = [Path(str(name)).name for name in meta["frame_names"]]
            if len(names) != frames or names[-1] != cached["target_name"]:
                raise ValueError(
                    "Temporal cache target frame does not match the RGB window."
                )
            for pair in cached["pairs"]:
                if names[-1 - int(pair["gap"])] != pair["previous_name"]:
                    raise ValueError(
                        "Temporal cache flow endpoints do not match the sampled RGB frames."
                    )
            items.append(item)
        return pack_temporal_flow_batch(items)


def _cached_temporal_view(
    cache, sample_metadata, rgb_batch, n_frames, *, split, flipped=False
):
    return (
        None
        if cache is None
        else cache.resolve(
            sample_metadata, rgb_batch, n_frames, split=split, flipped=flipped
        )
    )


def _parse_args() -> argparse.Namespace:
    global TRAIN_START_STRIDE, CONTEXT_MODE
    # --dataset first: it sets the dataset/temporal defaults used below.
    configure_dataset(*_parse_dataset_arg())
    parser = argparse.ArgumentParser(description="Train ExplainableSaliency model.")
    parser.add_argument(
        "--dataset",
        choices=SUPPORTED_DATASETS,
        default=DEFAULT_DATASET,
        help=(
            "dhf1k: DHF1K train/val and caches. ucfsports: ucfsports/training "
            "and ucfsports/testing with the ucfsports caches; the DHF1K visual and "
            "temporal cluster banks are kept (use with --phase finetune --checkpoint "
            f"<DHF1K checkpoint>). Default: {DEFAULT_DATASET}."
        ),
    )
    parser.add_argument(
        "--bank-source",
        choices=BANK_SOURCES,
        default=DEFAULT_BANK_SOURCE,
        help=(
            "Cluster banks to use. dhf1k (default): the DHF1K visual and temporal "
            "banks for every --dataset. dataset: the --dataset's own banks "
            "(<root>/<dataset>/concept_clusters/...); with --phase finetune a DHF1K "
            "checkpoint then loads everything except the bank-tied prototypes, which "
            "are re-initialised from the new banks."
        ),
    )
    parser.add_argument(
        "--bank-swap-warmstart-steps",
        type=int,
        default=0,
        help=(
            "--bank-source dataset + finetune: encoder warm-start steps when the "
            "stage-4 prototypes are re-initialised from the new visual bank. 0 "
            "(default) keeps the checkpoint's visual encoder unchanged."
        ),
    )
    parser.add_argument(
        "--reinit-stage123-prototypes",
        action="store_true",
        help=(
            "--bank-source dataset + finetune: also leave the stage 1-3 visual "
            "prototypes at their fresh initialisation instead of loading them from "
            "the checkpoint (they are not tied to a bank)."
        ),
    )
    parser.add_argument(
        "--phase",
        choices=("initial", "finetune", "resume"),
        required=True,
        help=(
            "Training phase: 'initial' trains for 200 epochs from scratch; "
            "'finetune' loads model weights and trains for 100 epochs with "
            "finetune hyperparameters; 'resume' continues an interrupted run: it "
            "restores model, optimizer, LR schedule, epoch count and history, and "
            "trains the epochs that run still had left."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to a checkpoint file (required when --phase finetune or resume).",
    )
    parser.add_argument(
        "--extra-epochs",
        type=int,
        default=None,
        help="--phase resume with a finished run only: train this many more epochs, with a "
             "new cosine LR schedule (see --extra-lr). Everything else continues.",
    )
    parser.add_argument(
        "--extra-lr",
        type=float,
        default=None,
        help="Starting LR of --extra-epochs. Default: the checkpoint's LR. A much higher "
             "one undoes training (5e-5 after a run that ended at 1e-6 cost 0.07 CC).",
    )
    parser.add_argument(
        "--allow-loss-change",
        action="store_true",
        help="--phase resume only: continue even if loss weights or model settings "
             "differ from the checkpoint's (the current ones are used).",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=DEFAULT_GPU_ID,
        help=(
            "CUDA device index for the full model (backbone + head). "
            f"Default: {DEFAULT_GPU_ID}."
        ),
    )
    parser.add_argument(
        "--visual-cluster-dir",
        type=str,
        default=VISUAL_CLUSTER_DIR,
        help=(
            "Directory with fixed stage4 patch-cluster references "
            f"(manifest.json + descriptors). Default: {VISUAL_CLUSTER_DIR}."
        ),
    )
    parser.add_argument(
        "--visual-cluster-max-patches-per-prototype",
        type=int,
        default=VISUAL_CLUSTER_MAX_PATCHES_PER_PROTOTYPE,
        help=(
            "Cap on fixed reference members per prototype (0 = use all). "
            f"Default: {VISUAL_CLUSTER_MAX_PATCHES_PER_PROTOTYPE}."
        ),
    )
    parser.add_argument(
        "--visual-cluster-seed",
        type=int,
        default=VISUAL_CLUSTER_SEED,
        help=(
            "Seed for optional per-prototype reference subsetting. "
            f"Default: {VISUAL_CLUSTER_SEED}."
        ),
    )
    parser.add_argument(
        "--init-prototypes-from-bank",
        action=argparse.BooleanOptionalAction,
        default=VISUAL_INIT_FROM_BANK,
        help=(
            "Initialize stage4 visual prototypes from the fixed cluster bank and "
            "warm-start the visual encoder. Only applied for --phase initial."
        ),
    )
    parser.add_argument(
        "--visual-init-warmstart-steps",
        type=int,
        default=VISUAL_INIT_WARMSTART_STEPS,
        help=f"Encoder warm-start steps. Default: {VISUAL_INIT_WARMSTART_STEPS}.",
    )
    parser.add_argument(
        "--visual-anchor-weight",
        type=float,
        default=VISUAL_ANCHOR_WEIGHT,
        help=(
            "Weight of the replay cross-entropy anchor (reference patch -> own "
            f"cluster prototype). 0 disables. Default: {VISUAL_ANCHOR_WEIGHT}."
        ),
    )
    parser.add_argument(
        "--visual-anchor-proto-weight",
        type=float,
        default=VISUAL_ANCHOR_PROTO_WEIGHT,
        help=(
            "Weight of the L2 pull of prototype j toward the encoded mean of "
            f"cluster j. 0 disables. Default: {VISUAL_ANCHOR_PROTO_WEIGHT}."
        ),
    )
    parser.add_argument(
        "--context-mode",
        choices=("raw", "relative", "duel", "neighborhood"),
        default=CONTEXT_MODE,
        help="Contextual score. raw: the earlier comparison. relative: minus how the concept "
             "usually compares. duel: unary and contextual score both come from prototype "
             "duels. Fine-tuning a raw checkpoint with relative or duel (or a relative one "
             "with duel) keeps all weights except the contextual-score heads; relative also "
             "restarts lambda, duel has none. neighborhood: no arena, uses the unary scores of "
             "the surrounding concepts; starts from a raw or relative checkpoint. "
             f"Default: {CONTEXT_MODE}.",
    )
    parser.add_argument(
        "--duel-loss-weight",
        type=float,
        default=DUEL_LOSS_WEIGHT,
        help="--context-mode duel only: weight of the duel loss (the more salient of two "
             f"concepts in a frame should win). Default: {DUEL_LOSS_WEIGHT}.",
    )
    parser.add_argument("--window-len", type=int, default=WINDOW_LEN)
    parser.add_argument(
        "--train-start-stride",
        type=int,
        default=TRAIN_START_STRIDE,
        help=(
            "Draw random training window starts from every Nth frame (0, N, 2N, ...). "
            "Must equal the --stride used to build this dataset's training caches "
            "(backbone features and optical flow). Default for this dataset: "
            f"{TRAIN_START_STRIDE} (dhf1k/ucfsports 1, dada2000 8)."
        ),
    )
    parser.add_argument(
        "--temporal-concepts",
        action=argparse.BooleanOptionalAction,
        default=TEMPORAL_CONCEPTS_ON,
    )
    parser.add_argument(
        "--temporal-cache-dir",
        default=TEMPORAL_CACHE_DIR,
        help="Namespaced flow cache or root containing optical_flow_training_inputs_v1/<namespace>.",
    )
    parser.add_argument(
        "--temporal-cluster-dir",
        default=TEMPORAL_CLUSTER_DIR,
        help="Original fixed temporal bank; verifies cached bank identity.",
    )
    parser.add_argument(
        "--temporal-top-k",
        type=int,
        default=TEMPORAL_TOP_K,
        help="Temporal top-k; default inherits MODEL_TOP_K.",
    )
    parser.add_argument(
        "--temporal-expected-clusters",
        type=int,
        default=TEMPORAL_EXPECTED_CLUSTERS,
        help=(
            "Fixed temporal cluster count (default 1034, the DHF1K bank). If set to "
            "None in code, it is read from the --temporal-cluster-dir manifest."
        ),
    )
    parser.add_argument(
        "--temporal-loss-weight", type=float, default=TEMPORAL_LOSS_WEIGHTS["temporal"]
    )
    parser.add_argument(
        "--temporal-div-weight",
        type=float,
        default=TEMPORAL_LOSS_WEIGHTS["temporal_div"],
    )
    parser.add_argument(
        "--temporal-optical-flow-weight",
        type=float,
        default=TEMPORAL_LOSS_WEIGHTS["temporal_optical_flow"],
    )
    parser.add_argument(
        "--temporal-train-split",
        default=TEMPORAL_TRAIN_SPLIT,
        help="Window-cache split label for training windows.",
    )
    parser.add_argument(
        "--temporal-val-split",
        default=TEMPORAL_VAL_SPLIT,
        help="Window-cache split label for validation windows (ucfsports: test).",
    )
    args = parser.parse_args()
    if args.train_start_stride < 1:
        parser.error("--train-start-stride must be >= 1.")
    TRAIN_START_STRIDE = int(args.train_start_stride)
    CONTEXT_MODE = args.context_mode
    if not math.isfinite(args.duel_loss_weight) or args.duel_loss_weight < 0:
        parser.error("--duel-loss-weight must be finite and nonnegative.")
    LOSS_LAMBDA["lambda_duel"] = float(args.duel_loss_weight)
    if args.phase in ("finetune", "resume") and not args.checkpoint:
        parser.error(
            f"{args.phase.capitalize()} (--phase {args.phase}) requires --checkpoint <path>."
        )
    if args.extra_epochs is not None and (args.phase != "resume" or args.extra_epochs < 1):
        parser.error("--extra-epochs needs --phase resume and a value >= 1.")
    if args.extra_lr is not None:
        if args.extra_epochs is None:
            parser.error("--extra-lr needs --extra-epochs.")
        if not math.isfinite(args.extra_lr) or args.extra_lr <= 0:
            parser.error("--extra-lr must be finite and positive.")
    if args.visual_cluster_max_patches_per_prototype < 0:
        parser.error("--visual-cluster-max-patches-per-prototype must be >= 0.")
    if args.visual_cluster_seed < 0:
        parser.error("--visual-cluster-seed must be >= 0.")
    if args.visual_init_warmstart_steps < 0 or args.bank_swap_warmstart_steps < 0:
        parser.error("Warm-start step counts must be >= 0.")
    if args.bank_source == "dataset" and args.dataset == "dhf1k":
        parser.error("--bank-source dataset is for non-DHF1K datasets; DHF1K already uses its own banks.")
    for name in ("visual_anchor_weight", "visual_anchor_proto_weight"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative.")
    if args.temporal_expected_clusters is None:
        if args.temporal_concepts:
            try:
                args.temporal_expected_clusters = resolve_temporal_expected_clusters(
                    None, args.temporal_cluster_dir
                )
            except (OSError, ValueError) as exc:
                parser.error(str(exc))
        else:
            args.temporal_expected_clusters = DHF1K_TEMPORAL_EXPECTED_CLUSTERS
    if (
        args.window_len < 1
        or args.temporal_expected_clusters < 1
        or (args.temporal_top_k is not None and args.temporal_top_k < 1)
    ):
        parser.error(
            "Window length, temporal cluster count, and temporal top-k must be positive."
        )
    for name in (
        "temporal_loss_weight",
        "temporal_div_weight",
        "temporal_optical_flow_weight",
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative.")
    return args


def _read_checkpoint(checkpoint_path: str) -> dict:
    if not checkpoint_path:
        raise ValueError("A checkpoint path is required.")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load checkpoint '{checkpoint_path}': {exc}"
        ) from exc

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Invalid checkpoint '{checkpoint_path}': expected a dict containing "
            "'model_state_dict'."
        )
    return checkpoint


def _is_allowed_missing_fine_unary_key(key: str) -> bool:
    """Newly added stage1/stage2 unary-mask modules may be absent in old ckpts."""
    for stage in ("stage1", "stage2"):
        prefix = f"saliency_prediction.fusion_blocks.{stage}."
        if not key.startswith(prefix):
            continue
        suffix = key[len(prefix) :]
        allowed_roots = (
            "feature_token_proj.",
            "concept_proto_proj.",
            "unary_priority_mlp.",
            "shared_patch_proj.",
            "null_prototype",
        )
        if any(
            suffix == root.rstrip(".") or suffix.startswith(root)
            for root in allowed_roots
        ):
            return True
    return False


# Obsolete FIFO appearance buffers that may exist only in pre-fixed-cluster ckpts.
# Ignored on load; never restored into the immutable bank.
_OBSOLETE_FIFO_STATE_MARKERS = (
    "_prototype_queue",
    "_prototype_feature_queue",
    "_prototype_feature_count",
    "_prototype_feature_valid",
    "_prototype_feature_pointer",
)


def _is_obsolete_fifo_state_key(key: str) -> bool:
    return any(marker in key for marker in _OBSOLETE_FIFO_STATE_MARKERS)


def _load_model_checkpoint(
    model: ExplainableVidSalModel, checkpoint: dict, checkpoint_path: str
) -> None:
    state_dict = checkpoint["model_state_dict"]
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    allowed_missing = [k for k in missing if _is_allowed_missing_fine_unary_key(k)]
    disallowed_missing = [
        k for k in missing if not _is_allowed_missing_fine_unary_key(k)
    ]
    obsolete_fifo = [k for k in unexpected if _is_obsolete_fifo_state_key(k)]
    disallowed_unexpected = [
        k for k in unexpected if not _is_obsolete_fifo_state_key(k)
    ]
    if disallowed_unexpected or disallowed_missing:
        details = []
        if disallowed_missing:
            details.append(
                "unexpected missing keys:\n  " + "\n  ".join(disallowed_missing)
            )
        if disallowed_unexpected:
            details.append("unexpected keys:\n  " + "\n  ".join(disallowed_unexpected))
        raise RuntimeError(
            f"Failed to load checkpoint '{checkpoint_path}' with selective "
            "compatibility for new stage1/stage2 unary-mask parameters.\n"
            + "\n".join(details)
        )
    print(f"Loaded model weights from checkpoint: {checkpoint_path}")
    if obsolete_fifo:
        print(
            "Ignored obsolete FIFO appearance buffers in checkpoint "
            f"({len(obsolete_fifo)} keys); fixed bank memberships are unchanged."
        )
    if allowed_missing:
        print(
            "Initialized newly added stage1/stage2 unary-mask parameters "
            f"({len(allowed_missing)} missing keys):"
        )
        for key in allowed_missing:
            print(f"  {key}")


def _load_model_checkpoint_except_bank_prototypes(
    model: ExplainableVidSalModel,
    checkpoint: dict,
    checkpoint_path: str,
    *,
    include_unbanked_prototypes: bool = False,
) -> List[str]:
    """Load every weight except those tied to the checkpoint's cluster banks.

    Used when the model is built on another dataset's banks: backbone, encoders,
    decoder, position prior and source-weight MLPs come from the checkpoint; the
    stage-4 visual prototypes, temporal prototypes and temporal bank buffers keep
    the new banks' values. Any other missing key or shape mismatch is an error.
    """
    own = model.state_dict()
    skipped = sorted(
        k
        for k in checkpoint["model_state_dict"]
        if is_bank_tied_state_key(k, include_unbanked_prototypes=include_unbanked_prototypes)
    )
    state_dict = {
        k: v
        for k, v in checkpoint["model_state_dict"].items()
        if not is_bank_tied_state_key(k, include_unbanked_prototypes=include_unbanked_prototypes)
    }
    mismatched = [
        f"{k}: checkpoint {tuple(v.shape)} vs model {tuple(own[k].shape)}"
        for k, v in state_dict.items()
        if k in own and torch.is_tensor(v) and tuple(v.shape) != tuple(own[k].shape)
    ]
    if mismatched:
        raise RuntimeError(
            f"Cannot transfer '{checkpoint_path}' to the new banks: these non-prototype "
            "weights have other shapes (for a temporal_encoder input layer, the two "
            "temporal banks were built with different descriptor settings or weights):\n  "
            + "\n  ".join(mismatched)
        )
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = [
        k
        for k in incompatible.missing_keys
        if not is_bank_tied_state_key(k, include_unbanked_prototypes=include_unbanked_prototypes)
        and not _is_allowed_missing_fine_unary_key(k)
    ]
    unexpected = [
        k for k in incompatible.unexpected_keys if not _is_obsolete_fifo_state_key(k)
    ]
    if missing or unexpected:
        raise RuntimeError(
            f"Failed to transfer '{checkpoint_path}' except bank prototypes.\n"
            + ("missing keys:\n  " + "\n  ".join(missing) + "\n" if missing else "")
            + ("unexpected keys:\n  " + "\n  ".join(unexpected) if unexpected else "")
        )
    print(
        f"Loaded all weights except bank-tied prototypes from {checkpoint_path} "
        f"({len(skipped)} entries kept from the new banks: "
        + ", ".join(skipped)
        + ")",
        flush=True,
    )
    return skipped


def _verify_patch_cluster_checkpoint_metadata(
    model: ExplainableVidSalModel,
    checkpoint: dict,
    *,
    is_resume: bool,
    checkpoint_path: str,
) -> None:
    """Compare checkpoint patch_cluster_reference metadata to the loaded bank.

    Large reference arrays are never restored from the checkpoint; they stay in
    the external bank. Resume rejects fingerprint / subset / feature-space drift.
    Older FIFO checkpoints without this metadata may start the fixed-cluster
    pipeline as a migration (not an exact continuation).
    """
    recorded = checkpoint.get("patch_cluster_reference")
    stage4 = _concept_stage(model, "stage4")
    if stage4 is None:
        return
    if recorded is None:
        if is_resume:
            print(
                "MIGRATION: checkpoint has no patch_cluster_reference metadata "
                f"({checkpoint_path}). Treating this as a move from the old FIFO "
                "appearance objective to fixed patch-cluster supervision — not an "
                "exact continuation. Any historical queue contents are ignored; "
                "immutable bank memberships come only from visual_cluster_dir.",
                flush=True,
            )
        return
    if (
        not isinstance(recorded, dict)
        or recorded.get("format") != "patch_cluster_reference_v1"
    ):
        raise ValueError(
            f"Unrecognized patch_cluster_reference format in {checkpoint_path}: "
            f"{recorded.get('format') if isinstance(recorded, dict) else type(recorded)!r}"
        )
    if not stage4._cluster_loaded or not _stage4_appearance_enabled(model):
        return
    live = build_patch_cluster_reference_checkpoint_metadata(model)
    if live is None:
        return
    checks = (
        ("bank_fingerprint", "Fixed cluster bank fingerprint"),
        ("manifest_sha256", "Cluster manifest fingerprint"),
        ("num_clusters", "Cluster count"),
        ("rgb_descriptor_size", "RGB descriptor size"),
        ("max_patches_per_prototype", "Reference member cap"),
        ("reference_seed", "Reference subset seed"),
    )
    mismatches = []
    for key, label in checks:
        if key not in recorded:
            continue
        if recorded.get(key) != live.get(key):
            mismatches.append(
                f"{label}: checkpoint={recorded.get(key)!r} live={live.get(key)!r}"
            )
    for key, label in (
        ("full_member_counts", "Full member counts"),
        ("selected_member_counts", "Selected member counts"),
    ):
        if key not in recorded:
            continue
        if list(recorded.get(key) or []) != list(live.get(key) or []):
            mismatches.append(f"{label} disagree between checkpoint and live bank")
    rec_prov = recorded.get("reference_feature_provenance")
    live_prov = live.get("reference_feature_provenance")
    if isinstance(rec_prov, dict) and isinstance(live_prov, dict):
        for key in ("backbone_fingerprint", "temporal_selection"):
            if (
                rec_prov.get(key)
                and live_prov.get(key)
                and rec_prov.get(key) != live_prov.get(key)
            ):
                mismatches.append(
                    f"Reference feature {key}: checkpoint={rec_prov.get(key)!r} "
                    f"live={live_prov.get(key)!r}"
                )
        rec_pre = rec_prov.get("preprocess") or {}
        live_pre = live_prov.get("preprocess") or {}
        for key in ("resize_to", "normalize", "mean", "std", "input_format"):
            if key in rec_pre and key in live_pre and rec_pre[key] != live_pre[key]:
                mismatches.append(
                    f"Reference preprocess[{key}]: checkpoint={rec_pre[key]!r} "
                    f"live={live_pre[key]!r}"
                )
    if mismatches:
        if is_resume:
            raise RuntimeError(
                f"Resume rejected: patch_cluster_reference in {checkpoint_path} does not "
                "match the currently loaded stage4 bank.\n  " + "\n  ".join(mismatches)
            )
        print(
            "WARNING: checkpoint patch_cluster_reference differs from the loaded "
            f"stage4 bank ({checkpoint_path}); continuing because this is not "
            "--phase resume.\n  " + "\n  ".join(mismatches),
            flush=True,
        )
        return
    print(
        "Verified patch_cluster_reference against loaded stage4 bank | "
        f"fingerprint={(live.get('bank_fingerprint') or '')[:16]}…",
        flush=True,
    )


def _optimizer_hparams_from_checkpoint(
    checkpoint: dict, checkpoint_path: str
) -> Tuple[float, float]:
    optimizer_state = checkpoint.get("optimizer_state_dict")
    if not isinstance(optimizer_state, dict):
        raise ValueError(
            f"Resume checkpoint '{checkpoint_path}' must contain "
            "'optimizer_state_dict' with saved LR and weight decay."
        )
    param_groups = optimizer_state.get("param_groups")
    if not param_groups:
        raise ValueError(
            f"Resume checkpoint '{checkpoint_path}' has an invalid optimizer_state_dict: "
            "missing param_groups."
        )
    lr = float(param_groups[0]["lr"])
    weight_decay = float(param_groups[0].get("weight_decay", WEIGHT_DECAY))
    return lr, weight_decay


def _runs_validation(epoch: int, every_epoch: bool = False) -> bool:
    if every_epoch or epoch >= VAL_EVERY_EPOCH_FROM:
        return True
    if epoch <= VAL_EARLY_UNTIL_EPOCH:
        return epoch == 1 or epoch % VAL_EARLY_EVERY_N_EPOCHS == 0
    return (epoch - VAL_EARLY_UNTIL_EPOCH) % VAL_EVERY_N_EPOCHS == 0


def _resume_epochs(
    checkpoint: dict, checkpoint_path: str, extra_epochs: Optional[int] = None
) -> Tuple[int, int]:
    """(epochs already trained, epoch to stop at).

    Without extra_epochs: the rest of the checkpoint's LR schedule. With it: that many
    epochs after a finished schedule. The schedule of such an extension counts from its
    own start, so its position can be behind 'epoch'."""
    schedule = checkpoint.get("scheduler_state_dict")
    if not isinstance(schedule, dict) or "T_max" not in schedule or "epoch" not in checkpoint:
        raise ValueError(
            f"Resume checkpoint '{checkpoint_path}' must contain 'epoch' and "
            "'scheduler_state_dict'."
        )
    done = int(checkpoint["epoch"])
    left = int(schedule["T_max"]) - int(schedule["last_epoch"])
    if left > 0:
        if extra_epochs is not None:
            raise ValueError(
                f"'{checkpoint_path}' (epoch {done}) still has {left} epochs of its run left; "
                "resume it without --extra-epochs first."
            )
        return done, done + left
    if extra_epochs is None:
        raise ValueError(
            f"'{checkpoint_path}' is from the end of its run (epoch {done} of {done}). "
            "To train past it, add --extra-epochs N (and optionally --extra-lr); "
            "--phase finetune starts a new run with the stage 3-4 constraint instead."
        )
    return done, done + extra_epochs


def _restore_optimizer(
    optimizer: torch.optim.Optimizer, checkpoint: dict, checkpoint_path: str
) -> None:
    """Load the optimizer state; load_state_dict itself does not compare shapes."""
    saved = checkpoint["optimizer_state_dict"]
    params = [p for group in optimizer.param_groups for p in group["params"]]
    ids = [i for group in saved["param_groups"] for i in group["params"]]
    if len(ids) != len(params) or any(
        i in saved["state"] and saved["state"][i]["exp_avg"].shape != param.shape
        for i, param in zip(ids, params)
    ):
        raise ValueError(
            f"The optimizer state in '{checkpoint_path}' does not fit this model's "
            "trainable parameters, so the run cannot be continued."
        )
    optimizer.load_state_dict(saved)


# model_config entries that do not change what is trained; the banks behind the two
# folders are checked by fingerprint.
_RESUME_IGNORED_CONFIG = (
    "temporal_cache_dir",
    "visual_cluster_dir",
    "pretrained_backbone",
    "backbone_gradient_checkpointing",
    "return_details",
)


def _check_resume_settings(
    checkpoint: dict, model_kwargs: Dict[str, Any], checkpoint_path: str, allow_change: bool
) -> bool:
    """Stop if the loss weights or model settings are not the ones trained with.

    True if they are unchanged (or not recorded), so earlier val losses still compare."""
    saved_config = checkpoint.get("model_config") or {}
    pairs = [
        (key, saved_config[key], value)
        for key, value in model_kwargs.items()
        if key in saved_config and key not in _RESUME_IGNORED_CONFIG
    ]
    pairs += [
        (key, checkpoint[key], value)
        for key, value in (("dataset", DATASET), ("bank_source", BANK_SOURCE))
        if key in checkpoint
    ]
    saved_loss = checkpoint.get("loss_lambda")
    if saved_loss is None:
        print(
            f"WARNING: {checkpoint_path} does not record its loss weights, so they cannot "
            "be checked. Make sure LOSS_LAMBDA in train.py is what this run was trained "
            f"with. Now: {LOSS_LAMBDA}",
            flush=True,
        )
    else:
        pairs += [
            (key, saved_loss.get(key), LOSS_LAMBDA.get(key))
            for key in sorted(set(saved_loss) | set(LOSS_LAMBDA))
        ]
    changed = [f"{key}: checkpoint={old!r} now={new!r}" for key, old, new in pairs if old != new]
    if not changed:
        return True
    message = f"Settings differ from {checkpoint_path}:\n  " + "\n  ".join(changed)
    if not allow_change:
        raise ValueError(
            message + "\nRestore them in train.py / on the command line, or pass "
            "--allow-loss-change to continue with the current ones."
        )
    print(f"WARNING: {message}\nContinuing with the current ones.", flush=True)
    return False


def _rng_state(device: torch.device) -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng_state(state: Dict[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def _init_saliency_head_prior_bias(model: ExplainableVidSalModel) -> None:
    """Initialize final saliency logits to the observed dataset prior."""
    target_prior = 0.0177
    bias_value = math.log(target_prior / (1.0 - target_prior))
    initialized = []

    final_head = getattr(model.saliency_prediction, "final_upsample_head", None)
    if final_head is not None and hasattr(final_head, "head"):
        final_conv = final_head.head
        if hasattr(final_conv, "bias") and final_conv.bias is not None:
            final_conv.bias.fill_(bias_value)
            initialized.append("final_upsample_head.head")

    patch_head = getattr(model.saliency_prediction, "patch_logit_head", None)
    if (
        patch_head is not None
        and hasattr(patch_head, "bias")
        and patch_head.bias is not None
    ):
        patch_head.bias.fill_(bias_value)
        initialized.append("patch_logit_head")

    pred_head = getattr(model.saliency_prediction, "pred_head", None)
    if pred_head is not None and len(pred_head) > 0:
        final_conv = pred_head[-1]
        if hasattr(final_conv, "bias") and final_conv.bias is not None:
            final_conv.bias.fill_(bias_value)
            initialized.append("pred_head[-1]")

    if initialized:
        print(
            f"Initialized saliency bias to logit({target_prior}) = {bias_value:.4f} "
            f"for: {', '.join(initialized)}"
        )
    else:
        print(
            "Skipped saliency bias initialization: no known decoder output bias parameter found."
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def prepare_last_saliency_for_visualization(sal_batch: torch.Tensor) -> torch.Tensor:
    """
    First sample, last temporal frame -> [H, W] normalized to [0, 1] for display.
    """
    if not isinstance(sal_batch, torch.Tensor):
        raise ValueError("sal_batch must be a torch.Tensor")

    x = sal_batch.detach().float()
    if x.dim() == 3:
        # [B, H, W]
        x = x[0]
    elif x.dim() == 4:
        if x.shape[1] == 1:
            # [B, 1, H, W]
            x = x[0, 0]
        else:
            # [B, T, H, W]
            x = x[0, -1]
    elif x.dim() == 5:
        if x.shape[1] == 1:
            # [B, 1, T, H, W]
            x = x[0, 0, -1]
        elif x.shape[2] == 1:
            # [B, T, 1, H, W]
            x = x[0, -1, 0]
        else:
            raise ValueError(f"Unsupported 5D saliency shape {tuple(x.shape)}")
    else:
        raise ValueError(f"Unsupported saliency shape {tuple(sal_batch.shape)}")

    x = x - x.min()
    x = x / (x.max() + 1e-8)
    return x


def prepare_pred_for_visualization(pred_saliency: torch.Tensor) -> torch.Tensor:
    """First sample -> [H, W] normalized to [0, 1] for display."""
    x = pred_saliency.detach().float()
    if x.dim() == 4:
        if x.shape[1] == 1:
            x = x[0, 0]
        else:
            raise ValueError(f"Expected [B,1,H,W], got {tuple(pred_saliency.shape)}")
    elif x.dim() == 3:
        x = x[0]
    else:
        raise ValueError(f"Unsupported pred shape {tuple(pred_saliency.shape)}")

    x = x - x.min()
    x = x / (x.max() + 1e-8)
    return x


def prepare_patch_map_for_visualization(x: torch.Tensor) -> torch.Tensor:
    """
    First sample, first channel -> [H, W] normalized to [0, 1].
    Accepts [B, 1, H, W] or [B, C, H, W].
    """
    x = x.detach().float()
    if x.dim() != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(x.shape)}")
    x = x[0, 0]
    x = x - x.min()
    x = x / (x.max() + 1e-8)
    return x


def prepare_last_rgb_for_visualization(rgb_batch: torch.Tensor) -> torch.Tensor:
    """First sample, last temporal frame -> [H, W, 3] in [0, 1]."""
    if not isinstance(rgb_batch, torch.Tensor):
        raise ValueError("rgb_batch must be a torch.Tensor")

    x = rgb_batch.detach().float()
    if x.dim() == 5:
        if x.shape[-1] == 3:
            x = x[0, -1]
        elif x.shape[2] == 3:
            x = x[0, -1].permute(1, 2, 0)
        else:
            raise ValueError(f"Unsupported 5D rgb shape {tuple(rgb_batch.shape)}")
    elif x.dim() == 4:
        if x.shape[-1] == 3:
            x = x[0]
        elif x.shape[1] == 3:
            x = x[0].permute(1, 2, 0)
        else:
            raise ValueError(f"Unsupported 4D rgb shape {tuple(rgb_batch.shape)}")
    else:
        raise ValueError(f"Unsupported rgb shape {tuple(rgb_batch.shape)}")

    if x.numel() > 0 and x.max() > 2.0:
        x = x / 255.0
    return x.clamp(0.0, 1.0)


def save_map_png(map_tensor: torch.Tensor, save_path: str) -> None:
    arr = map_tensor.detach().cpu().numpy()
    plt.imsave(save_path, arr, cmap="gray", vmin=0.0, vmax=1.0)


def save_rgb_png(rgb_tensor: torch.Tensor, save_path: str) -> None:
    arr = rgb_tensor.detach().cpu().numpy()
    plt.imsave(save_path, arr)


def save_batch_maps(
    model_out: dict,
    sal_batch: torch.Tensor,
    fix_batch: torch.Tensor,
    rgb_batch: torch.Tensor,
    output_dir: str,
    epoch: int,
    batch_idx: int,
    maps_subdir: str = "maps",
) -> None:
    vis_dir = os.path.join(
        output_dir,
        maps_subdir,
        f"epoch_{epoch:03d}",
        f"batch_{batch_idx:05d}",
    )
    os.makedirs(vis_dir, exist_ok=True)

    gt_map = prepare_last_saliency_for_visualization(sal_batch)
    fix_map = prepare_last_saliency_for_visualization(fix_batch)
    pred_map = prepare_pred_for_visualization(model_out["saliency_map"])
    rgb_frame = prepare_last_rgb_for_visualization(rgb_batch)
    save_map_png(gt_map, os.path.join(vis_dir, "gt_sal_map.png"))
    save_map_png(fix_map, os.path.join(vis_dir, "gt_fixation_map.png"))
    save_map_png(pred_map, os.path.join(vis_dir, "pred_sal_map.png"))
    save_rgb_png(rgb_frame, os.path.join(vis_dir, "rgb_frame.png"))

    pred_out = model_out.get("prediction_out")
    if pred_out is not None:
        optional_patch_maps = {
            "patch_transition_region.png": pred_out.get("patch_transition_region"),
            "patch_persistence_region.png": pred_out.get("patch_persistence_region"),
            "concept_context_patch_logits.png": pred_out.get(
                "concept_context_patch_logits"
            ),
            "temporal_saliency_map.png": pred_out.get("temporal_saliency_map"),
            "visual_saliency_map.png": pred_out.get("visual_saliency_map"),
        }

        for filename, tensor in optional_patch_maps.items():
            if tensor is not None and torch.is_tensor(tensor):
                vis = prepare_patch_map_for_visualization(tensor)
                save_map_png(vis, os.path.join(vis_dir, filename))


def save_first_batch_maps(
    model_out: dict,
    sal_batch: torch.Tensor,
    fix_batch: torch.Tensor,
    rgb_batch: torch.Tensor,
    output_dir: str,
) -> None:
    save_batch_maps(
        model_out, sal_batch, fix_batch, rgb_batch, output_dir, epoch=1, batch_idx=0
    )


def update_loss_curve(
    train_losses: list,
    val_losses: list,
    output_dir: str,
) -> None:
    epochs = np.arange(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, label="Train", marker="o")
    # ax.plot(epochs, val_losses, label="Validation", marker="o")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "loss_progress.png"), dpi=150)
    plt.close(fig)


def _compute_batch_loss(
    model_out: dict,
    sal_batch: torch.Tensor,
    fix_batch: Optional[torch.Tensor] = None,
    equiv_model_out: Optional[dict] = None,
    epoch: Optional[int] = None,
    enable_side_aux: bool = True,
) -> dict:
    return compute_total_loss(
        model_out,
        sal_batch,
        equiv_model_out=equiv_model_out,
        fixation_maps=fix_batch,
        enable_side_aux=enable_side_aux,
        **_effective_loss_lambda(epoch),
    )


def tensor_stats(name: str, x: torch.Tensor) -> None:
    x = x.detach().float()
    print(
        f"{name}: shape={tuple(x.shape)} "
        f"min={x.min().item():.4f} max={x.max().item():.4f} "
        f"mean={x.mean().item():.4f} std={x.std().item():.4f}"
    )


def _print_first_batch_debug(model_out: dict, sal_batch: torch.Tensor) -> None:
    tensor_stats("pred_saliency", model_out["saliency_map"])
    tensor_stats("sal_batch", sal_batch.float())
    if "features_shape" in model_out:
        print("DEBUG features_shape:", model_out["features_shape"])
    pred_out = model_out.get("prediction_out")
    if pred_out is not None and "patch_coverage_count" in pred_out:
        cov = pred_out["patch_coverage_count"].detach().float()
        print(
            f"patch_coverage_count: shape={tuple(cov.shape)} "
            f"min={cov.min().item():.4f} max={cov.max().item():.4f} "
            f"mean={cov.mean().item():.4f}"
        )


def _print_decoder_priority_debug(
    model: ExplainableVidSalModel,
    model_out: dict,
) -> None:
    """Print the actual priority masks and contextual comparison diagnostics."""
    decoder = getattr(model, "saliency_prediction", None)
    if decoder is None:
        print("DEBUG decoder gates: no saliency_prediction module found")
        return

    pred_out = model_out.get("prediction_out")
    stage_gates = pred_out.get("stage_gates") if isinstance(pred_out, dict) else None

    fusion_blocks = getattr(decoder, "fusion_blocks", None)
    if fusion_blocks is not None:
        for stage, block in fusion_blocks.items():
            msg = f"DEBUG decoder priority mask [{stage}]"
            if isinstance(stage_gates, dict) and stage in stage_gates:
                gamma = stage_gates[stage].detach().float()
                gamma_mean = float(gamma.mean().cpu())
                gamma_std = float(gamma.std().cpu())
                gamma_min = float(gamma.min().cpu())
                gamma_max = float(gamma.max().cpu())
                msg += (
                    f" | priority_mask mean/std/min/max="
                    f"{gamma_mean:.4f}/{gamma_std:.4f}/{gamma_min:.4f}/{gamma_max:.4f}"
                )
            else:
                msg += (
                    " | priority_mask=unavailable "
                    "(pass return_decoder_diagnostics=True)"
                )
            if getattr(block, "priority_mode", "none") in ("pairwise", "unary_mask"):
                msg += (
                    " | prototype_spatial_mask_strength="
                    f"{float(block.prototype_spatial_mask_strength if block.priority_mode == 'pairwise' else block.fine_unary_mask_strength):.4f}"
                    " | prototype_application_position="
                    f"{block.prototype_application_position}"
                )
            print(msg)

    if isinstance(pred_out, dict):
        factorized_stats = pred_out.get("stage_factorized_comparison_stats")
        if isinstance(factorized_stats, dict) and factorized_stats:
            for stage in sorted(factorized_stats.keys()):
                stats = factorized_stats[stage]
                if not isinstance(stats, dict):
                    continue
                print(
                    f"DEBUG factorized comparison [{stage}] | "
                    f"query_norm_mean={float(stats.get('query_norm_mean', float('nan'))):.4f} | "
                    f"key_norm_mean={float(stats.get('key_norm_mean', float('nan'))):.4f} | "
                    f"context_mean={float(stats.get('context_mean', float('nan'))):.4f} | "
                    f"context_std={float(stats.get('context_std', float('nan'))):.4f} | "
                    f"context_min={float(stats.get('context_min', float('nan'))):.4f} | "
                    f"context_max={float(stats.get('context_max', float('nan'))):.4f} | "
                    f"total_candidate_weight={float(stats.get('total_candidate_weight', float('nan'))):.4f} | "
                    f"spatial_strength={float(stats.get('spatial_strength', float('nan'))):.4f} | "
                    f"spatial_freq_entropy={float(stats.get('spatial_frequency_weight_entropy', float('nan'))):.4f} | "
                    f"spatial_freq_weight_mean={float(stats.get('spatial_frequency_weights', float('nan'))):.4f} | "
                    f"rank={float(stats.get('factorized_rank', float('nan'))):.0f}"
                )
                if "neighborhood_beta_std" in stats:
                    # beta near 0: the contextual score is not used.
                    print(
                        f"DEBUG neighborhood [{stage}, visual] | "
                        f"beta mean={float(stats['neighborhood_beta_mean']):.4f} "
                        f"std={float(stats['neighborhood_beta_std']):.4f} | "
                        f"unary_std={float(stats['neighborhood_unary_std']):.4f} | "
                        f"surroundings-typical std={float(stats['neighborhood_difference_std']):.4f} | "
                        f"context_std={float(stats['context_std']):.4f}"
                    )
                if "duel_strength_std" in stats:
                    # Matchup near 0: the duels are just a fixed ranking of concepts.
                    print(
                        f"DEBUG duels [{stage}, visual] | "
                        f"strength_std={float(stats['duel_strength_std']):.4f} | "
                        f"matchup_std={float(stats['duel_matchup_std']):.4f} | "
                        f"unary_std={float(stats['duel_unary_std']):.4f}"
                    )


def _print_patch_priority_diagnostics(model_out: dict) -> None:
    """Print per-stage patch-priority map diagnostics."""
    pred_out = model_out.get("prediction_out")
    if not isinstance(pred_out, dict):
        print("DEBUG patch-priority map: unavailable (missing prediction_out)")
        return

    stage_diag = pred_out.get("stage_mask_diagnostics")
    if not isinstance(stage_diag, dict) or not stage_diag:
        print(
            "DEBUG patch-priority map: unavailable "
            "(pass return_decoder_diagnostics=True on the logging batch)"
        )
        return

    for stage in sorted(stage_diag.keys()):
        diag = stage_diag.get(stage)
        if not isinstance(diag, dict):
            continue
        ratio = diag.get(
            "prototype_to_base_norm_ratio",
            diag.get("prototype_to_film_norm_ratio", float("nan")),
        )
        print(
            f"patch-priority map [{stage}] | "
            f"mean={float(diag.get('patch_priority_mean', float('nan'))):.6f} | "
            f"std={float(diag.get('patch_priority_std', float('nan'))):.6f} | "
            f"min={float(diag.get('patch_priority_min', float('nan'))):.6f} | "
            f"max={float(diag.get('patch_priority_max', float('nan'))):.6f} | "
            f"prototype_application_position="
            f"{diag.get('prototype_application_position', 'n/a')} | "
            f"prototype_spatial_mask_strength="
            f"{float(diag.get('prototype_spatial_mask_strength', float('nan'))):.6f} | "
            f"prototype_to_base_norm_ratio={float(ratio):.6f}"
        )


def _print_visual_anchor_debug(model_out: dict) -> None:
    """Print the stage4 cluster-label anchor losses (detached scalars)."""
    concept_out = model_out.get("concept_out")
    stage_out = concept_out.get("stage4") if isinstance(concept_out, dict) else None
    losses = stage_out.get("losses") if isinstance(stage_out, dict) else None
    if not isinstance(losses, dict) or "loss_visual_anchor_weighted" not in losses:
        return
    print(
        "DEBUG visual anchor [stage4] | "
        f"cls={_detached_diag_scalar(losses.get('loss_visual_anchor_cls')):.4f} | "
        f"proto={_detached_diag_scalar(losses.get('loss_visual_anchor_proto')):.4f} | "
        f"weighted={_detached_diag_scalar(losses.get('loss_visual_anchor_weighted')):.4f}",
        flush=True,
    )


def _print_visual_concept_usage_debug(model_out: dict, top_n: int = 10) -> None:
    concept_out = model_out.get("concept_out")
    if not isinstance(concept_out, dict):
        return

    for stage, stage_out in concept_out.items():
        if not isinstance(stage_out, dict):
            continue

        indices = stage_out.get("visual_concept_indices")
        logits = stage_out.get("visual_concept_logits")

        if not torch.is_tensor(indices):
            continue

        idx = indices.detach().reshape(-1).cpu()
        unique, counts = idx.unique(return_counts=True)

        total = max(int(idx.numel()), 1)
        pairs = sorted(
            zip(unique.tolist(), counts.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )[:top_n]

        print(f"DEBUG visual concept usage [{stage}] top {top_n}:")
        for concept_id, count in pairs:
            print(
                f"  concept {int(concept_id)}: "
                f"{int(count)} patches ({100.0 * count / total:.2f}%)"
            )

        if torch.is_tensor(logits):
            probs = F.softmax(logits.detach().float(), dim=-1)
            mean_probs = probs.mean(dim=0)
            usage_entropy = -(mean_probs * (mean_probs + 1e-8).log()).sum() / max(
                math.log(mean_probs.numel()), 1e-8
            )
            print(f"  normalized usage entropy: {float(usage_entropy.cpu()):.4f}")


def _compute_batch_metrics(
    model_out: dict,
    sal_batch: torch.Tensor,
    fix_batch: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    return compute_saliency_metrics(
        model_out["saliency_map"],
        target_density=sal_batch,
        fixation_target=fix_batch,
        fixation_threshold=0.5,
        top_percent=None,
        allow_pseudo_fixations=False,
        dh1k_exact=True,
    )


def _compute_batch_metrics_excluding_empty_fixations(
    model_out: dict,
    sal_batch: torch.Tensor,
    fix_batch: torch.Tensor,
) -> Tuple[Optional[Dict[str, torch.Tensor]], int]:
    """Compute CC/SIM/NSS on samples with non-empty fixation maps only."""
    return compute_saliency_metrics_excluding_empty_fixations(
        model_out["saliency_map"],
        sal_batch,
        fix_batch,
        fixation_threshold=0.5,
        top_percent=None,
        allow_pseudo_fixations=False,
        dh1k_exact=True,
    )


def _detached_diag_scalar(value: Any) -> float:
    """Convert a diagnostics scalar to a Python float without retaining graphs."""
    if value is None:
        return 0.0
    if torch.is_tensor(value):
        return float(value.detach().float().reshape(()).cpu())
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _iter_train_concept_stages(
    concept_out: Any,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Stage outputs from the main training forward's concept_out dict."""
    if not isinstance(concept_out, dict) or not concept_out:
        return []
    first_val = next(iter(concept_out.values()))
    if isinstance(first_val, dict) and (
        "losses" in first_val
        or "visual_appearance_diagnostics" in first_val
        or "visual_concept_logits" in first_val
    ):
        return [
            (str(stage), stage_out)
            for stage, stage_out in concept_out.items()
            if isinstance(stage_out, dict)
        ]
    return [("default", concept_out)] if isinstance(concept_out, dict) else []


def _collect_main_forward_appearance_stats(model_out: dict) -> Dict[str, Any]:
    """Detached stage4 appearance coverage + raw loss from the main forward only.

    Reads diagnostics/losses embedded in ``model_out`` immediately so flipped or
    diagnostic forwards cannot overwrite mutable module state after the fact.

    ``app_loss`` is stage4 ``loss_visual_appearance`` only (internal RGB / feature
    / structure weights included; **before** ``loss_weights['visual_appearance']``
    and **before** gradient-accumulation scaling). Stage1/2/3 zeros are ignored.

    ``App_loss_patch_count`` counts each evaluated stage4 query patch once
    (not once per prototype, reference member, or metric).

    Relationship to the optimized total (optimizer aggregation unchanged):

        stage4 loss_total_concept += w_visual_appearance * loss_visual_appearance
        loss_total_concept = mean_s(stage_s.loss_total_concept)   # N stages
        loss_total += loss_total_concept   # appearance is NOT added again

    So with four contributing stages, the raw logged value contributes

        (w_visual_appearance * app_loss) / 4

    to ``loss_total`` (before grad-accum division).
    """
    stage_rows: Dict[str, Dict[str, float]] = {}
    batch_app_loss: Optional[float] = None
    patch_count = 0.0

    stages = dict(_iter_train_concept_stages(model_out.get("concept_out")))
    stage_out = stages.get("stage4")
    if isinstance(stage_out, dict):
        diag = stage_out.get("visual_appearance_diagnostics")
        if not isinstance(diag, dict):
            diag = {}
        evaluated = _detached_diag_scalar(diag.get("app_loss_patch_count"))
        total = _detached_diag_scalar(diag.get("app_loss_patch_count_total"))
        rgb = _detached_diag_scalar(diag.get("app_loss_rgb_patch_count"))
        feature = _detached_diag_scalar(diag.get("app_loss_feature_patch_count"))
        structure = _detached_diag_scalar(diag.get("app_loss_structure_patch_count"))
        stage_rows["stage4"] = {
            "evaluated": evaluated,
            "total": total,
            "rgb": rgb,
            "feature": feature,
            "structure": structure,
        }
        patch_count = evaluated
        losses = stage_out.get("losses")
        if isinstance(losses, dict):
            loss_app = losses.get("loss_visual_appearance")
            if torch.is_tensor(loss_app):
                batch_app_loss = float(loss_app.detach().float().reshape(()).cpu())

    return {
        "App_loss_patch_count": patch_count,
        "app_loss": batch_app_loss,
        "stages": stage_rows,
    }


def _new_appearance_epoch_accumulator() -> Dict[str, Any]:
    return {
        "patch_count_sum": 0.0,
        # sum(raw_stage4_app_loss * evaluated_count) for patch-weighted epoch mean
        "weighted_app_loss_sum": 0.0,
        "num_batches": 0,
        "stages": {},  # stage4 -> evaluated/total/rgb/feature/structure sums
    }


def _accumulate_appearance_epoch_stats(
    acc: Dict[str, Any],
    batch_stats: Dict[str, Any],
) -> None:
    """Accumulate one microbatch of main-forward stage4 appearance stats (no graph)."""
    acc["num_batches"] += 1
    evaluated = float(batch_stats.get("App_loss_patch_count", 0.0))
    acc["patch_count_sum"] += evaluated
    batch_app = batch_stats.get("app_loss")
    # Zero-evaluated batches contribute nothing (do not dilute the weighted mean).
    if evaluated > 0.0 and batch_app is not None:
        acc["weighted_app_loss_sum"] += float(batch_app) * evaluated
    for stage, row in batch_stats.get("stages", {}).items():
        slot = acc["stages"].setdefault(
            stage,
            {
                "evaluated": 0.0,
                "total": 0.0,
                "rgb": 0.0,
                "feature": 0.0,
                "structure": 0.0,
            },
        )
        for key in ("evaluated", "total", "rgb", "feature", "structure"):
            slot[key] += float(row.get(key, 0.0))


def _finalize_appearance_epoch_stats(acc: Dict[str, Any]) -> Dict[str, Any]:
    """Epoch stage4 patch sum and patch-weighted mean of raw appearance loss.

    app_loss = sum(batch_raw_stage4_app_loss * batch_evaluated_patch_count)
               / sum(batch_evaluated_patch_count)

    Batches with no evaluated queries are excluded from both sums. If the epoch
    has no evaluated queries, ``app_loss`` is NaN (CSV writes an empty cell).
    """
    patch_count = float(acc["patch_count_sum"])
    if patch_count > 0.0:
        app_loss = float(acc["weighted_app_loss_sum"]) / patch_count
    else:
        app_loss = float("nan")
    return {
        "App_loss_patch_count": patch_count,
        "app_loss": app_loss,
        "stages": {
            stage: {
                "evaluated": float(row["evaluated"]),
                "total": float(row["total"]),
                "rgb": float(row["rgb"]),
                "feature": float(row["feature"]),
                "structure": float(row.get("structure", 0.0)),
            }
            for stage, row in acc["stages"].items()
        },
    }


def _print_appearance_coverage_summary(
    epoch: int, appearance_stats: Dict[str, Any]
) -> None:
    """Print stage4 evaluated/total coverage and RGB / feature / structure counts."""
    stages = appearance_stats.get("stages") or {}
    row = stages.get("stage4")
    patch_count = appearance_stats.get("App_loss_patch_count", 0.0)
    app_loss = appearance_stats.get("app_loss")
    if app_loss is None or app_loss != app_loss:
        app_loss_txt = "n/a"
    else:
        app_loss_txt = f"{float(app_loss):.6f}"
    if not isinstance(row, dict):
        print(
            f"Appearance coverage epoch {epoch}: stage4 unavailable | "
            f"App_loss_patch_count={patch_count} | app_loss={app_loss_txt}",
            flush=True,
        )
        return
    total = max(float(row.get("total", 0.0)), 0.0)
    print(
        f"Appearance coverage epoch {epoch}: stage4 "
        f"evaluated {row.get('evaluated', 0.0):.0f}/{total:.0f} | "
        f"rgb {row.get('rgb', 0.0):.0f}/{total:.0f} | "
        f"feature {row.get('feature', 0.0):.0f}/{total:.0f} | "
        f"structure {row.get('structure', 0.0):.0f}/{total:.0f} | "
        f"App_loss_patch_count={float(patch_count):.0f} | "
        f"app_loss={app_loss_txt} "
        f"(raw loss_visual_appearance; contrib to loss_total ≈ "
        f"w_visual_appearance*app_loss/N_stages)",
        flush=True,
    )


def train_one_epoch(
    model: ExplainableVidSalModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    trainable_params: list,
    device: torch.device,
    epoch: int,
    output_dir: str,
    calculate_metrics: bool = True,
    scaler: Optional[GradScaler] = None,
    feature_cache: Optional[FrozenBackboneFeatureCache] = None,
    temporal_cache: Optional[TemporalFlowCache] = None,
    temporal_split: str = "train",
) -> Tuple[float, Optional[Dict[str, float]], Dict[str, Any]]:
    model.train()
    reference_stats_before = (
        dict(feature_cache.stats) if feature_cache is not None else {}
    )
    running_loss = 0.0
    num_batches = 0
    metric_averager = MetricAverager()
    appearance_acc = _new_appearance_epoch_accumulator()
    accum_steps = _grad_accum_steps()
    duel_sums = {
        "loss_duel": [0.0, 0],
        "duel_accuracy": [0.0, 0],
        "loss_context": [0.0, 0],
        "context_accuracy": [0.0, 0],
    }
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(
        loader,
        desc=f"Train epoch {epoch}",
        leave=False,
        disable=not SHOW_PROGRESS_BAR,
    )
    for batch_idx, batch in enumerate(pbar):
        (
            video_filenames,
            rgb_batch,
            sal_batch,
            fix_batch,
            n_frames,
            valid_mask,
            sample_metadata,
        ) = _unpack_loader_batch(batch)
        if not torch.is_tensor(sal_batch):
            raise ValueError("sal_batch must be a torch.Tensor for loss calculation.")
        # Hash/read before uploading RGB; retain the CPU view for optional flips.
        rgb_batch_cpu, n_frames_cpu = rgb_batch, n_frames
        cached_optical_flow = _cached_temporal_view(
            temporal_cache,
            sample_metadata,
            rgb_batch_cpu,
            n_frames_cpu,
            split=temporal_split,
        )
        cached_backbone_features = None
        if _needs_reference_features(model):
            cached_backbone_features = _resolve_cached_backbone_features(
                feature_cache,
                rgb_batch_cpu,
                sample_metadata,
                n_frames_cpu,
                view_id="identity",
            )
        rgb_batch, sal_batch, fix_batch = model.prepare_training_batch(
            rgb_batch,
            sal_batch,
            fix_batch,
        )
        fix_batch = (fix_batch > 0).float()

        equiv_model_out = None
        with autocast(
            device.type,
            dtype=_amp_dtype(device),
            enabled=_amp_enabled(device),
        ):
            model_out = model(
                rgb_batch,
                saliency_maps=sal_batch,
                return_details=True,
                return_concept_losses=_return_concept_losses(model),
                return_decoder_diagnostics=(batch_idx == 0),
                cached_backbone_features=cached_backbone_features,
                cached_optical_flow=cached_optical_flow,
            )
            # Capture main-forward appearance stats before any flipped forward.
            appearance_batch_stats = _collect_main_forward_appearance_stats(model_out)
            _accumulate_appearance_epoch_stats(appearance_acc, appearance_batch_stats)

            if _should_run_visual_equiv(model, epoch):
                rgb_batch_flip = torch.flip(rgb_batch, dims=[-1])
                cached_backbone_features_flip = None
                if _needs_reference_features(model):
                    cached_backbone_features_flip = _resolve_cached_backbone_features(
                        feature_cache,
                        torch.flip(rgb_batch_cpu, dims=[-1]),
                        sample_metadata,
                        n_frames_cpu,
                        view_id="hflip",
                    )
                cached_optical_flow_flip = _cached_temporal_view(
                    temporal_cache,
                    sample_metadata,
                    rgb_batch_cpu,
                    n_frames_cpu,
                    split=temporal_split,
                    flipped=True,
                )
                equiv_model_out = model(
                    rgb_batch_flip,
                    saliency_maps=sal_batch,
                    return_details=True,
                    return_concept_losses=_return_concept_losses(model),
                    return_decoder_diagnostics=False,
                    cached_backbone_features=cached_backbone_features_flip,
                    cached_optical_flow=cached_optical_flow_flip,
                )

            if batch_idx == 0:
                _print_first_batch_debug(model_out, sal_batch)
                _print_decoder_priority_debug(model, model_out)
                _print_patch_priority_diagnostics(model_out)
                _print_visual_concept_usage_debug(model_out)
                _print_visual_anchor_debug(model_out)

            if batch_idx % MAP_SAVE_INTERVAL == 0:
                save_batch_maps(
                    model_out,
                    sal_batch,
                    fix_batch,
                    rgb_batch,
                    output_dir,
                    epoch,
                    batch_idx,
                )

            loss_dict = _compute_batch_loss(
                model_out,
                sal_batch,
                fix_batch=fix_batch,
                equiv_model_out=equiv_model_out,
                epoch=epoch,
            )
            loss = loss_dict["loss_total"] / accum_steps

        if batch_idx == 0:
            with torch.no_grad():
                pred = model_out["saliency_map"].detach()
                target_last = prepare_target_last_map(sal_batch).detach().float()
                if target_last.numel() > 0 and target_last.max() > 2.0:
                    target_last = target_last / 255.0

                print(
                    "DEBUG pred min/max/mean/std:",
                    float(pred.min().cpu()),
                    float(pred.max().cpu()),
                    float(pred.mean().cpu()),
                    float(pred.std().cpu()),
                )
                print(
                    "DEBUG target min/max/mean/std:",
                    float(target_last.min().cpu()),
                    float(target_last.max().cpu()),
                    float(target_last.mean().cpu()),
                    float(target_last.std().cpu()),
                )
                target_fix_last = prepare_target_last_map(fix_batch).detach().float()
                print(
                    "DEBUG fixation pixels per sample:",
                    target_fix_last.flatten(1).sum(dim=1).detach().cpu().tolist(),
                )
                print(
                    "DEBUG fix_batch min/max/mean/std:",
                    float(fix_batch.min().detach().cpu()),
                    float(fix_batch.max().detach().cpu()),
                    float(fix_batch.mean().detach().cpu()),
                    float(fix_batch.std().detach().cpu()),
                )
                print(
                    "DEBUG losses:",
                    {
                        k: float(v.detach().cpu())
                        for k, v in loss_dict.items()
                        if torch.is_tensor(v) and v.ndim == 0
                    },
                )

        if scaler is not None and _amp_enabled(device):
            scaler.scale(loss).backward()
        else:
            loss.backward()

        should_step = (batch_idx + 1) % accum_steps == 0
        is_last_batch = batch_idx + 1 == len(loader)
        if should_step or is_last_batch:
            _optimizer_step(optimizer, trainable_params, scaler, device)
            optimizer.zero_grad(set_to_none=True)

        if calculate_metrics:
            with torch.no_grad():
                metric_dict = _compute_batch_metrics(model_out, sal_batch, fix_batch)
                metric_averager.update(metric_dict, batch_size=rgb_batch.shape[0])

        running_loss += loss.item() * accum_steps
        num_batches += 1
        if (CONTEXT_MODE in ("duel", "neighborhood") and LOSS_LAMBDA["lambda_context"] > 0
                and not torch.is_tensor(loss_dict.get("loss_context"))):
            raise RuntimeError("lambda_context > 0 but the contextual loss was not computed: "
                               "model/model.py or model/losses.py is an old version.")
        for key, entry in duel_sums.items():
            if torch.is_tensor(loss_dict.get(key)):
                value = float(loss_dict[key].detach())
                if math.isfinite(value):  # accuracy is NaN if a batch has no pairs
                    entry[0] += value
                    entry[1] += 1

        pbar.set_postfix(loss=f"{loss.item():.4f}")

        # Drop graph references so activations can be freed before the next batch.
        del (
            model_out,
            loss_dict,
            loss,
            rgb_batch,
            sal_batch,
            fix_batch,
            rgb_batch_cpu,
            cached_backbone_features,
            cached_optical_flow,
        )
        if equiv_model_out is not None:
            del equiv_model_out

    mean_loss = running_loss / max(num_batches, 1)
    appearance_stats = _finalize_appearance_epoch_stats(appearance_acc)
    _print_appearance_coverage_summary(epoch, appearance_stats)
    if duel_sums["context_accuracy"][1]:
        print(
            f"Context epoch {epoch}: "
            f"loss={duel_sums['loss_context'][0] / duel_sums['loss_context'][1]:.4f} | "
            f"accuracy={duel_sums['context_accuracy'][0] / duel_sums['context_accuracy'][1]:.4f} "
            f"(0.5 = chance) | weight={LOSS_LAMBDA['lambda_context']}",
            flush=True,
        )
    if duel_sums["duel_accuracy"][1]:
        print(
            f"Duels epoch {epoch}: "
            f"loss={duel_sums['loss_duel'][0] / duel_sums['loss_duel'][1]:.4f} | "
            f"accuracy={duel_sums['duel_accuracy'][0] / duel_sums['duel_accuracy'][1]:.4f} "
            "(0.5 = chance)",
            flush=True,
        )
    if feature_cache is not None:
        delta = {
            k: int(v) - int(reference_stats_before.get(k, 0))
            for k, v in feature_cache.stats.items()
        }
        print(
            f"Reference cache epoch {epoch}: hits={delta.get('hits', 0)} "
            f"misses={delta.get('misses', 0)} rejected={delta.get('rejected', 0)} "
            f"teacher_forwards={delta.get('reference_forwards', 0)} writes={delta.get('writes', 0)}",
            flush=True,
        )
    if calculate_metrics:
        return mean_loss, metric_averager.mean(), appearance_stats
    else:
        return mean_loss, None, appearance_stats


def _format_val_metrics_csv_row(
    epoch: int,
    val_loss: Optional[float],
    val_metrics: Optional[Dict[str, float]],
    appearance_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, object]:
    row: Dict[str, object] = {"Epoch_no": epoch}
    if val_loss is None or val_loss != val_loss:
        row["Val Loss"] = "-"
    else:
        row["Val Loss"] = val_loss

    if val_metrics is not None:
        row["CC"] = val_metrics["CC"]
        row["SIM"] = val_metrics["SIM"]
        row["NSS"] = val_metrics["NSS"]
    else:
        row["CC"] = "-"
        row["SIM"] = "-"
        row["NSS"] = "-"

    # Training-epoch appearance columns (empty when unavailable / no queries).
    if appearance_stats is None:
        row["App_loss_patch_count"] = ""
        row["app_loss"] = ""
    else:
        patch_count = appearance_stats.get("App_loss_patch_count")
        app_loss = appearance_stats.get("app_loss")
        if patch_count is None:
            row["App_loss_patch_count"] = ""
        else:
            row["App_loss_patch_count"] = float(patch_count)
        if app_loss is None or app_loss != app_loss:
            row["app_loss"] = ""
        else:
            row["app_loss"] = float(app_loss)
    return row


@torch.no_grad()
def validate_one_epoch(
    model: ExplainableVidSalModel,
    loader: DataLoader,
    device: torch.device,
    epoch: int,
    output_dir: str,
    feature_cache: Optional[FrozenBackboneFeatureCache] = None,
    temporal_cache: Optional[TemporalFlowCache] = None,
    temporal_split: str = "val",
) -> Tuple[float, Dict[str, float], None]:
    model.eval()
    running_loss = 0.0
    num_batches = 0
    metric_averager = MetricAverager()

    pbar = tqdm(
        loader,
        desc=f"Val epoch {epoch}",
        leave=False,
        disable=not SHOW_PROGRESS_BAR,
    )
    context_accuracies: List[float] = []
    for batch_idx, batch in enumerate(pbar):
        (
            video_filenames,
            rgb_batch,
            sal_batch,
            fix_batch,
            n_frames,
            valid_mask,
            sample_metadata,
        ) = _unpack_loader_batch(batch)
        if not torch.is_tensor(sal_batch):
            raise ValueError("sal_batch must be a torch.Tensor for loss calculation.")
        cached_optical_flow = _cached_temporal_view(
            temporal_cache, sample_metadata, rgb_batch, n_frames, split=temporal_split
        )
        rgb_batch, sal_batch, fix_batch = model.prepare_training_batch(
            rgb_batch,
            sal_batch,
            fix_batch,
        )
        fix_batch = (fix_batch > 0).float()
        # Appearance losses skip eval/no_grad. Keep ordinary validation losses,
        # but never load or compute unused frozen-reference targets here.
        cached_backbone_features = None

        with autocast(
            device.type,
            dtype=_amp_dtype(device),
            enabled=_amp_enabled(device),
        ):
            model_out = model(
                rgb_batch,
                saliency_maps=sal_batch,
                return_details=True,
                return_concept_losses=_return_concept_losses(model),
                return_decoder_diagnostics=(batch_idx == 0),
                cached_backbone_features=cached_backbone_features,
                cached_optical_flow=cached_optical_flow,
            )
            if batch_idx == 0:
                _print_decoder_priority_debug(model, model_out)
                _print_patch_priority_diagnostics(model_out)
            if batch_idx % MAP_SAVE_INTERVAL == 0:
                save_batch_maps(
                    model_out,
                    sal_batch,
                    fix_batch,
                    rgb_batch,
                    output_dir,
                    epoch,
                    batch_idx,
                    maps_subdir="val_maps",
                )
            loss_dict = _compute_batch_loss(
                model_out,
                sal_batch,
                fix_batch=fix_batch,
                epoch=epoch,
                enable_side_aux=False,
            )
            batch_loss = loss_dict["loss_total"].item()
        running_loss += batch_loss
        num_batches += 1
        accuracy = model_out.get("context_accuracy")
        if torch.is_tensor(accuracy) and math.isfinite(float(accuracy)):
            context_accuracies.append(float(accuracy))

        metric_dict, valid_count = _compute_batch_metrics_excluding_empty_fixations(
            model_out,
            sal_batch,
            fix_batch,
        )
        if metric_dict is not None:
            metric_averager.update(metric_dict, batch_size=valid_count)
        running_means = metric_averager.mean()
        postfix = {"loss": f"{batch_loss:.4f}"}
        if metric_dict is not None:
            postfix.update(
                CC=f"{running_means['CC']:.4f}",
                SIM=f"{running_means['SIM']:.4f}",
                NSS=f"{running_means['NSS']:.4f}",
            )
        pbar.set_postfix(postfix)

        del model_out, loss_dict, rgb_batch, sal_batch, fix_batch

    mean_loss = running_loss / max(num_batches, 1)
    if context_accuracies:
        # Same prototype, two patches of a frame: is the more salient one scored higher?
        print(
            f"Context validation epoch {epoch}: "
            f"accuracy={sum(context_accuracies) / len(context_accuracies):.4f} (0.5 = chance)",
            flush=True,
        )
    return mean_loss, metric_averager.mean(), None


def main() -> None:
    args = _parse_args()
    is_finetune = args.phase == "finetune"
    is_resume = args.phase == "resume"
    loads_checkpoint = is_finetune or is_resume
    train_weight_decay = WEIGHT_DECAY
    start_epoch = 0  # epochs already trained; only a resumed run starts later
    checkpoint = None

    if is_finetune:
        num_epochs = FINETUNE_EPOCHS
        train_lr = FINETUNE_LR
        scheduler_t_max = FINETUNE_EPOCHS
        scheduler_eta_min = 1e-7
    elif is_resume:
        checkpoint = _read_checkpoint(args.checkpoint)
        start_epoch, num_epochs = _resume_epochs(
            checkpoint, args.checkpoint, args.extra_epochs
        )
        train_lr, train_weight_decay = _optimizer_hparams_from_checkpoint(
            checkpoint, args.checkpoint
        )
        if args.extra_lr is not None:
            train_lr = args.extra_lr
        scheduler_t_max = num_epochs
        # Never above the starting LR, or the schedule would rise.
        scheduler_eta_min = min(train_lr, float(checkpoint["scheduler_state_dict"]["eta_min"]))
    else:
        num_epochs = INITIAL_EPOCHS
        train_lr = LR
        scheduler_t_max = INITIAL_EPOCHS
        scheduler_eta_min = 1e-6

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_ckpt_dir = os.path.join(CKPTS_DIR, run_timestamp)
    os.makedirs(run_ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(run_ckpt_dir, "best_checkpoint.pth")
    last_ckpt_path = os.path.join(run_ckpt_dir, "last_checkpoint.pth")
    set_seed(SEED)

    backbone_device, head_device = _resolve_devices(args.gpu)
    device = head_device
    print(f"Using single device: {device} (gpu={args.gpu})")
    if is_resume:
        print(
            f"Training phase: {args.phase} | epochs {start_epoch + 1}-{num_epochs} | "
            + (
                "optimizer and LR schedule from the checkpoint"
                if args.extra_epochs is None
                else f"optimizer from the checkpoint, new LR schedule from {train_lr:.1e}"
            )
        )
    else:
        print(
            f"Training phase: {args.phase} | epochs={num_epochs} | "
            f"lr={train_lr:.1e} | weight_decay={train_weight_decay:.1e}"
        )
    print(
        f"Dataset: {DATASET} | train={TRAIN_DATASET_DIR} | val={VAL_DATASET_DIR} | "
        f"train_start_stride={args.train_start_stride} | "
        f"temporal_cluster_dir={args.temporal_cluster_dir} | "
        f"temporal_cache_dir={args.temporal_cache_dir} | "
        f"temporal_splits={args.temporal_train_split}/{args.temporal_val_split} | "
        f"temporal_clusters={args.temporal_expected_clusters} | "
        f"bank_source={BANK_SOURCE} | "
        f"visual_cluster_dir={args.visual_cluster_dir} | "
        f"backbone_feature_cache={BACKBONE_FEATURE_CACHE_ROOT} | "
        f"freeze_backbone={FREEZE_BACKBONE} | finetune_lr={FINETUNE_LR:.1e}"
    )
    if DATASET != "dhf1k" and args.phase == "initial":
        print(
            f"NOTE: --dataset {DATASET} keeps the DHF1K cluster banks and is meant "
            "for --phase finetune --checkpoint <DHF1K checkpoint>.",
            flush=True,
        )
    if loads_checkpoint:
        print(f"Checkpoint: {args.checkpoint}")
    print(f"Run checkpoints will be saved to: {run_ckpt_dir}")
    print(
        "Auxiliary-loss switches | "
        f"visual_concept_on={VISUAL_CONCEPT_ON} | "
        f"temporal_concepts_on={args.temporal_concepts} | "
        f"priority_map_loss_weight={PRIORITY_MAP_LOSS_WEIGHT} | "
        f"top_k={MODEL_TOP_K}"
    )
    print(
        "Dense-loss warmup | "
        f"epochs 1-{INTERPRETABILITY_LOSS_WARMUP_EPOCHS}: "
        "lambda_dense/kl/cc/nss/similarity, side_stage_weights, "
        "priority_map_loss_weight, and priority_loss_weight = 0; "
        f"from epoch {INTERPRETABILITY_LOSS_WARMUP_EPOCHS + 1}: restore LOSS_LAMBDA values"
    )
    print(
        "Stage4 prototype-bank coupling | "
        f"init_from_bank={args.init_prototypes_from_bank and args.phase == 'initial'} | "
        f"anchor_cls_weight={args.visual_anchor_weight} | "
        f"anchor_proto_weight={args.visual_anchor_proto_weight}",
        flush=True,
    )
    print(
        "Stage4 fixed patch clusters | "
        f"dir={args.visual_cluster_dir} | "
        f"max_patches_per_prototype={args.visual_cluster_max_patches_per_prototype} | "
        f"seed={args.visual_cluster_seed}"
    )
    print(
        "Appearance CSV logging (train-epoch measurements in val_metrics_hw2.csv) | "
        "App_loss_patch_count = sum of evaluated stage4 query patches from main "
        "training forwards only (one count per query; exclude flips/validation); "
        "app_loss = patch-weighted mean of raw stage4 loss_visual_appearance "
        "(before visual_appearance weight and before grad-accum scaling). "
        "Route into the optimizer: loss_visual_appearance -> "
        "w_visual_appearance * loss inside stage4 loss_total_concept -> "
        "mean over stages in _aggregate_concept_total_loss -> loss_total "
        "(not added again). With four stages, stage4 appearance is divided by 4; "
        "weights are not re-scaled to compensate. Prior CSV rows keep their old "
        "definitions and are not rewritten.",
        flush=True,
    )

    model_kwargs = get_model_kwargs(
        visual_cluster_dir=args.visual_cluster_dir,
        visual_cluster_max_patches_per_prototype=args.visual_cluster_max_patches_per_prototype,
        visual_cluster_seed=args.visual_cluster_seed,
        visual_anchor_weight=args.visual_anchor_weight,
        visual_anchor_proto_weight=args.visual_anchor_proto_weight,
        temporal_concepts_on=args.temporal_concepts,
        temporal_cache_dir=args.temporal_cache_dir,
        temporal_cluster_dir=args.temporal_cluster_dir,
        temporal_top_k=args.temporal_top_k,
        temporal_expected_clusters=args.temporal_expected_clusters,
        temporal_loss_weights={
            "temporal": args.temporal_loss_weight,
            "temporal_div": args.temporal_div_weight,
            "temporal_optical_flow": args.temporal_optical_flow_weight,
        },
        window_len=args.window_len,
        stage4_num_concepts=resolve_stage4_num_concepts(args.visual_cluster_dir),
    )
    # stride is recorded in each sample's metadata and the backbone-cache identity,
    # so it matches the cache's --stride; train_start_stride sets the start grid.
    train_dataset = DatasetLoader(
        TRAIN_DATASET_DIR,
        window_len=args.window_len,
        stride=args.train_start_stride,
        random_train_sampling=True,
        return_sample_metadata=USE_CACHED_BACKBONE_FEATURES or args.temporal_concepts,
        train_start_stride=args.train_start_stride,
    )
    val_dataset = DatasetLoader(
        VAL_DATASET_DIR,
        window_len=args.window_len,
        stride=32,
        random_train_sampling=False,
        return_sample_metadata=USE_CACHED_BACKBONE_FEATURES or args.temporal_concepts,
    )

    # g = torch.Generator().manual_seed(SEED)
    # idx = torch.randperm(len(train_dataset), generator=g)[:MAX_SAMPLES].tolist()
    # train_dataset = Subset(train_dataset, idx)

    # g = torch.Generator().manual_seed(SEED + 1)
    # idx = torch.randperm(len(val_dataset), generator=g)[:MAX_SAMPLES].tolist()
    # val_dataset = Subset(val_dataset, idx)

    loader_kwargs = {
        "num_workers": NUM_WORKERS,
        "collate_fn": video_saliency_collate_fn,
        "pin_memory": torch.cuda.is_available(),
    }
    if NUM_WORKERS > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    train_loader = make_video_loader(
        train_dataset,
        batch_size=_dataloader_batch_size(),
        shuffle=True,
        loader_kwargs=loader_kwargs,
        name="Train",
    )
    val_loader = make_video_loader(
        val_dataset,
        batch_size=_dataloader_batch_size(),
        shuffle=False,
        loader_kwargs=loader_kwargs,
        name="Val",
    )

    print(
        f"Train: {len(train_dataset)} videos, "
        f"{sum(len(v) for v in train_dataset.video_random_starts.values())} candidate starts "
        f"(stride {args.train_start_stride}) ({TRAIN_DATASET_DIR}) | "
        f"Val: {len(val_dataset)} windows ({VAL_DATASET_DIR}) | "
        f"window_len={args.window_len}"
    )

    model = build_model(backbone_device, head_device, model_kwargs=model_kwargs)
    temporal_cache = (
        TemporalFlowCache(model_kwargs["temporal_cache_dir"], model)
        if args.temporal_concepts
        else None
    )

    # Immutable stage4 appearance bank must be loaded/compatible before any batch.
    _verify_stage4_patch_cluster_bank(model)

    if loads_checkpoint:
        if checkpoint is None:
            checkpoint = _read_checkpoint(args.checkpoint)
        trained_mode = (checkpoint.get("model_config") or {}).get("context_mode", "raw")
        if trained_mode != CONTEXT_MODE:
            # Allowed (finetune only): raw -> relative, raw or relative -> duel or neighborhood.
            if is_resume or CONTEXT_MODE == "raw" or trained_mode in ("duel", "neighborhood"):
                raise ValueError(
                    f"{args.checkpoint} was trained with context_mode={trained_mode!r}; "
                    f"use --context-mode {trained_mode} to continue from it."
                )
            print(
                f"Contextual score changes: {trained_mode!r} -> {CONTEXT_MODE!r}. "
                + (
                    "The unary MLP becomes the duel strength, the matchup heads start "
                    "fresh, the typical shares start empty and fill during training; "
                    "all other weights are kept."
                    if CONTEXT_MODE == "duel"
                    else "The arena is dropped; the unary scores and all other weights are "
                    "kept; the contextual score starts at 0 (beta = 0) and is learned."
                    if CONTEXT_MODE == "neighborhood"
                    else "The concept co-occurrence tables start empty and fill during "
                    "training; the contextual-score heads and lambda start fresh, all "
                    "other weights are kept."
                ),
                flush=True,
            )
        bank_swap = is_finetune and BANK_SOURCE == "dataset" and checkpoint.get(
            "bank_source", "dhf1k"
        ) != "dataset"
        if bank_swap:
            # New banks: transfer everything but the bank-tied prototypes, then
            # re-initialise those from the new banks with the transferred encoders.
            _load_model_checkpoint_except_bank_prototypes(
                model,
                checkpoint,
                args.checkpoint,
                include_unbanked_prototypes=args.reinit_stage123_prototypes,
            )
            init_report = model.initialize_visual_prototypes_from_bank(
                directory=args.visual_cluster_dir,
                pool_per_cluster=VISUAL_INIT_POOL_PER_CLUSTER,
                init=VISUAL_INIT_MODE,
                warmstart_steps=args.bank_swap_warmstart_steps,
                warmstart_batch_size=VISUAL_INIT_WARMSTART_BATCH_SIZE,
                warmstart_lr=VISUAL_INIT_WARMSTART_LR,
                seed=SEED,
            )
            for stage_name, report in init_report.items():
                print(
                    f"Visual prototypes re-initialised from {args.visual_cluster_dir} "
                    f"[{stage_name}] | mode={report['init']} | pool={report['pool_patches']} | "
                    f"warmstart_steps={report['warmstart_steps']} | "
                    f"before={report['before']} | after={report['after']}",
                    flush=True,
                )
            if model.reinitialize_temporal_concepts_from_references():
                print(
                    "Temporal prototypes re-initialised from the "
                    f"{DATASET} temporal bank ({args.temporal_cluster_dir}) "
                    "with the checkpoint's temporal encoder.",
                    flush=True,
                )
            print(
                "Skipped patch_cluster_reference check: the visual bank changed on purpose.",
                flush=True,
            )
        else:
            _load_model_checkpoint(model, checkpoint, args.checkpoint)
            _verify_patch_cluster_checkpoint_metadata(
                model,
                checkpoint,
                is_resume=is_resume,
                checkpoint_path=args.checkpoint,
            )
        if is_resume:
            # Bank already loaded from disk; re-confirm after weight restore.
            _verify_stage4_patch_cluster_bank(model)
    else:
        if args.init_prototypes_from_bank:
            # Fresh run only: a checkpoint's learned prototypes must never be overwritten.
            init_report = model.initialize_visual_prototypes_from_bank(
                directory=args.visual_cluster_dir,
                pool_per_cluster=VISUAL_INIT_POOL_PER_CLUSTER,
                init=VISUAL_INIT_MODE,
                warmstart_steps=args.visual_init_warmstart_steps,
                warmstart_batch_size=VISUAL_INIT_WARMSTART_BATCH_SIZE,
                warmstart_lr=VISUAL_INIT_WARMSTART_LR,
                seed=SEED,
            )
            for stage_name, report in init_report.items():
                print(
                    f"Visual prototype bank init [{stage_name}] | "
                    f"mode={report['init']} | pool={report['pool_patches']} | "
                    f"warmstart_steps={report['warmstart_steps']} | "
                    f"before={report['before']} | after={report['after']}",
                    flush=True,
                )
        with torch.no_grad():
            _init_saliency_head_prior_bias(model)

    if checkpoint is not None and CONTEXT_MODE == "relative" and trained_mode == "raw":
        model.reset_context_heads()
    print(
        f"Contextual score: context_mode={CONTEXT_MODE}"
        + (f" | duel_loss_weight={args.duel_loss_weight}" if CONTEXT_MODE == "duel" else ""),
        flush=True,
    )

    # Stage-3 dependency loss: on for finetune, restored from the checkpoint for
    # resume, and never touched for initial (model and losses stay as before).
    stage3_dependency = None
    if is_finetune:
        stage3_dependency = {
            "weight": STAGE3_DEPENDENCY_WEIGHT,
            "max_factor": STAGE3_DEPENDENCY_MAX_FACTOR,
        }
    elif is_resume and checkpoint is not None:
        stage3_dependency = checkpoint.get("stage3_dependency")
    # Bounded stage-3 refinement (forward pass): on for finetune, the checkpoint's
    # value for resume, off for initial.
    if is_finetune:
        stage3_refine = STAGE3_REFINE_MAX_FACTOR
    elif is_resume and checkpoint is not None:
        stage3_refine = (checkpoint.get("model_config") or {}).get("stage3_refine_max_factor")
    else:
        stage3_refine = None
    model.set_stage3_refine_max_factor(stage3_refine)
    model_kwargs["stage3_refine_max_factor"] = model.stage3_refine_max_factor
    print(
        f"Stage-3 bounded refinement: "
        f"{'ON | max_factor=' + str(model.stage3_refine_max_factor) if model.stage3_refine_max_factor else 'OFF'}",
        flush=True,
    )
    if stage3_dependency is not None:
        model.enable_stage3_dependency_loss(stage3_dependency["max_factor"])
        LOSS_LAMBDA["lambda_stage3_dependency"] = float(stage3_dependency["weight"])
        print(
            "Stage-3 dependency loss ON | "
            f"weight={stage3_dependency['weight']} | "
            f"max_factor={stage3_dependency['max_factor']}",
            flush=True,
        )

    if is_resume:
        same_settings = _check_resume_settings(
            checkpoint, model_kwargs, args.checkpoint, args.allow_loss_change
        )

    if not FREEZE_BACKBONE:
        print(
            "Backbone fine-tuning enabled | "
            f"effective_batch_size={BATCH_SIZE} | "
            f"micro_batch_size={_dataloader_batch_size()} | "
            f"grad_accum_steps={_grad_accum_steps()} | "
            f"gradient_checkpointing={BACKBONE_GRADIENT_CHECKPOINTING} | "
            f"visual_equiv={'off' if SKIP_VISUAL_EQUIV_WHEN_BACKBONE_TRAINABLE else 'on'}"
        )

    trainable_params = list(model.get_trainable_parameters())
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=train_lr,
        weight_decay=train_weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=scheduler_t_max,
        eta_min=scheduler_eta_min,
    )
    if is_resume:
        # After the scheduler exists: creating it sets the LR for epoch 1.
        _restore_optimizer(optimizer, checkpoint, args.checkpoint)
        if args.extra_epochs is None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        else:
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] = train_lr
            scheduler_t_max = args.extra_epochs
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=scheduler_t_max, eta_min=scheduler_eta_min
            )
    print(
        f"Optimizer | lr={optimizer.param_groups[0]['lr']:.1e} | "
        f"weight_decay={optimizer.param_groups[0]['weight_decay']:.1e} | "
        f"scheduler T_max={scheduler_t_max} eta_min={scheduler_eta_min:.1e}"
    )
    scaler = GradScaler(device.type, enabled=_amp_enabled(device))
    if is_resume and checkpoint.get("scaler_state_dict"):
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    feature_cache = _build_reference_cache(device, model=model)
    # Fail before any batch when cluster descriptors and the query cache disagree.
    _verify_reference_feature_provenance(model, feature_cache)

    if OVERFIT_ONE_BATCH:
        _run_overfit_one_batch(
            model,
            train_loader,
            optimizer,
            trainable_params,
            device,
            OUTPUT_DIR,
            feature_cache=feature_cache,
            temporal_cache=temporal_cache,
            temporal_split=args.temporal_train_split,
        )
        return

    train_losses: list = []
    val_losses: list = []
    train_metrics_history: list = []
    val_metrics_history: list = []
    best_val_loss = float("inf")
    val_metrics_csv_path = os.path.join(OUTPUT_DIR, "val_metrics_hw2.csv")
    csv_epoch_offset = 0
    if is_resume:
        # The checkpoint's own history, so rows after the resumed epoch are dropped.
        train_losses = list(checkpoint.get("train_losses") or [])
        val_losses = list(checkpoint.get("val_losses") or [])
        train_metrics_history = list(checkpoint.get("train_metrics_history") or [])
        val_metrics_history = list(checkpoint.get("val_metrics_history") or [])
        if same_settings:  # val losses under other loss weights are not comparable
            best_val_loss = min(
                (v for v in val_losses if math.isfinite(v)), default=best_val_loss
            )
        if val_metrics_history:
            # Nonzero only for runs resumed before epochs were counted on.
            csv_epoch_offset = int(val_metrics_history[-1]["Epoch_no"]) - start_epoch
        if os.path.isfile(val_metrics_csv_path):
            backup = val_metrics_csv_path.replace(".csv", f"_before_{run_timestamp}.csv")
            os.replace(val_metrics_csv_path, backup)
            print(f"Kept the existing metrics file as {backup}", flush=True)
        for loader in (train_loader, val_loader):
            if isinstance(loader.batch_sampler, SameSizeBatchSampler):
                loader.batch_sampler._epoch = start_epoch
        if checkpoint.get("rng_state"):
            _restore_rng_state(checkpoint["rng_state"], device)
        else:
            # Not recorded: at least do not repeat the clips drawn from epoch 1 on.
            set_seed(SEED + start_epoch)
            print("WARNING: the checkpoint has no random state; reseeded.", flush=True)
        print(
            f"Resuming after epoch {start_epoch} of {num_epochs} | "
            f"lr={optimizer.param_groups[0]['lr']:.3e} | best val loss so far="
            f"{best_val_loss:.6f} (best_checkpoint.pth is only written if this is beaten)",
            flush=True,
        )
    checkpoint = None  # free the loaded copy
    # Only finetune runs have this set; a resumed one gets it from its checkpoint.
    val_every_epoch = stage3_dependency is not None

    for epoch in range(start_epoch + 1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        if epoch == 1 and INTERPRETABILITY_LOSS_WARMUP_EPOCHS > 0:
            print(
                f"  Dense/CC/SIM/NSS/KL + side-stage + priority losses "
                f"disabled for epochs 1-{INTERPRETABILITY_LOSS_WARMUP_EPOCHS}."
            )
        if epoch == INTERPRETABILITY_LOSS_WARMUP_EPOCHS + 1:
            print(
                "  Restoring dense/CC/SIM/NSS/KL + side-stage + priority "
                "losses to LOSS_LAMBDA values."
            )

        train_loss, train_metrics, appearance_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            trainable_params,
            device,
            epoch,
            OUTPUT_DIR,
            calculate_metrics=False,
            scaler=scaler,
            feature_cache=feature_cache,
            temporal_cache=temporal_cache,
            temporal_split=args.temporal_train_split,
        )
        run_validation = _runs_validation(epoch, val_every_epoch)
        if run_validation:
            val_loss, val_metrics, _ = validate_one_epoch(
                model,
                val_loader,
                device,
                epoch,
                OUTPUT_DIR,
                feature_cache=feature_cache,
                temporal_cache=temporal_cache,
                temporal_split=args.temporal_val_split,
            )
        else:
            val_loss = None
            val_metrics = None
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss if val_loss is not None else float("nan"))
        train_metrics_history.append(train_metrics)
        val_metrics_history.append(
            _format_val_metrics_csv_row(
                csv_epoch_offset + epoch,
                val_loss,
                val_metrics,
                appearance_stats=appearance_stats,
            )
        )

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch}/{num_epochs}")
        print(f"  Mean train loss: {train_loss:.6f}")
        if run_validation:
            print(f"  Mean val loss:   {val_loss:.6f}")
        else:
            next_val = next((e for e in range(epoch + 1, num_epochs + 1) if _runs_validation(e, val_every_epoch)), None)
            print(f"  Validation:    skipped (next: {'none left' if next_val is None else f'epoch {next_val}'})")
        print(f"  Current LR:      {current_lr:.2e}")
        app_loss = appearance_stats.get("app_loss") if appearance_stats else None
        app_count = (
            appearance_stats.get("App_loss_patch_count") if appearance_stats else None
        )
        if app_loss is None or app_loss != app_loss:
            app_txt = "n/a"
        else:
            app_txt = f"{float(app_loss):.6f}"
        print(
            f"  Train appearance | App_loss_patch_count="
            f"{0.0 if app_count is None else float(app_count):.0f} | "
            f"app_loss={app_txt}"
        )
        if train_metrics is not None:
            print(
                f"Train metrics | CC: {train_metrics['CC']:.4f} | "
                f"SIM: {train_metrics['SIM']:.4f} | "
                # f"AUC: {train_metrics['AUC']:.4f} | "
                # f"sAUC: {train_metrics['sAUC']:.4f} | "
                f"NSS: {train_metrics['NSS']:.4f}"
            )
        if val_metrics is not None:
            print(
                f"Val metrics   | CC: {val_metrics['CC']:.4f} | "
                f"SIM: {val_metrics['SIM']:.4f} | "
                f"NSS: {val_metrics['NSS']:.4f}"
            )

        update_loss_curve(train_losses, val_losses, OUTPUT_DIR)

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "model_config": dict(model_kwargs),
            "dataset": DATASET,
            "bank_source": BANK_SOURCE,
            "temporal_data_config": {
                "dataset": DATASET,
                "cluster_dir": (
                    args.temporal_cluster_dir if args.temporal_concepts else None
                ),
                "cache_dir": model_kwargs["temporal_cache_dir"],
                "bank_identity": (
                    model.temporal_concept_creation.bank_identity
                    if args.temporal_concepts
                    else None
                ),
                "window_len": args.window_len,
                "train_start_stride": args.train_start_stride,
                "train_split": args.temporal_train_split,
                "val_split": args.temporal_val_split,
            },
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "rng_state": _rng_state(device),
            "loss_lambda": copy.deepcopy(LOSS_LAMBDA),
            "train_losses": train_losses,
            "val_losses": val_losses,
            "train_metrics_history": train_metrics_history,
            "val_metrics_history": val_metrics_history,
            # Identity only — large fixed reference arrays stay in visual_cluster_dir.
            "patch_cluster_reference": build_patch_cluster_reference_checkpoint_metadata(
                model
            ),
        }
        if stage3_dependency is not None:
            checkpoint["stage3_dependency"] = dict(stage3_dependency)
        epoch_ckpt_path = os.path.join(run_ckpt_dir, f"epoch_{epoch:03d}.pth")
        torch.save(checkpoint, epoch_ckpt_path)
        torch.save(checkpoint, last_ckpt_path)
        print(f"  Saved checkpoint: {epoch_ckpt_path}")

        if run_validation and val_loss is not None and val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, best_ckpt_path)
            print(f"  New best val loss: {best_val_loss:.6f} (saved {best_ckpt_path})")

        # columns= forces the full header. Older resumed/history rows that omit
        # App_loss_patch_count / app_loss become empty cells (NaN), not zeros.
        val_metrics_df = pd.DataFrame(
            val_metrics_history,
            columns=list(VAL_METRICS_CSV_COLUMNS),
        )
        val_metrics_df.to_csv(
            val_metrics_csv_path,
            index=False,
            na_rep="",
        )

    print(f"\nTraining complete. Outputs saved to {OUTPUT_DIR}/")
    print(f"Run checkpoints: {run_ckpt_dir}")
    if os.path.isfile(best_ckpt_path):
        print(f"Best checkpoint: {best_ckpt_path}")
    else:
        print("Best checkpoint: unchanged, in the folder of the run that was resumed")
    print(f"Last checkpoint: {last_ckpt_path}")


def _run_overfit_one_batch(
    model: ExplainableVidSalModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    trainable_params: list,
    device: torch.device,
    output_dir: str,
    feature_cache: Optional[FrozenBackboneFeatureCache] = None,
    temporal_cache: Optional[TemporalFlowCache] = None,
    temporal_split: str = "train",
) -> None:
    """Debug mode: repeatedly train on the first batch."""
    print(f"OVERFIT_ONE_BATCH: {OVERFIT_STEPS} steps on first batch")

    batch = next(iter(loader))
    (
        video_filenames,
        rgb_batch,
        sal_batch,
        fix_batch,
        n_frames,
        valid_mask,
        sample_metadata,
    ) = _unpack_loader_batch(batch)
    model.train()
    cached_optical_flow = _cached_temporal_view(
        temporal_cache, sample_metadata, rgb_batch, n_frames, split=temporal_split
    )
    cached_backbone_features = None
    if _needs_reference_features(model):
        cached_backbone_features = _resolve_cached_backbone_features(
            feature_cache,
            rgb_batch,
            sample_metadata,
            n_frames,
            view_id="identity",
        )
    rgb_batch, sal_batch, fix_batch = model.prepare_training_batch(
        rgb_batch,
        sal_batch,
        fix_batch,
    )
    fix_batch = (fix_batch > 0).float()

    model.train()
    for step in range(1, OVERFIT_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        model_out = model(
            rgb_batch,
            saliency_maps=sal_batch,
            return_details=True,
            return_concept_losses=_return_concept_losses(model),
            return_decoder_diagnostics=True,
            cached_backbone_features=cached_backbone_features,
            cached_optical_flow=cached_optical_flow,
        )
        if step == 1:
            save_first_batch_maps(
                model_out, sal_batch, fix_batch, rgb_batch, output_dir
            )
            _print_first_batch_debug(model_out, sal_batch)
            _print_decoder_priority_debug(model, model_out)
            _print_patch_priority_diagnostics(model_out)
        loss_dict = _compute_batch_loss(
            model_out,
            sal_batch,
            fix_batch=fix_batch,
        )
        loss = loss_dict["loss_total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()

        if step % 10 == 0 or step == 1:
            print(f"  step {step}/{OVERFIT_STEPS} loss_total={loss.item():.6f}")

    print("Overfit run complete.")


if __name__ == "__main__":
    main()