"""
Evaluate a saved checkpoint on the validation set.

Model construction mirrors train.py: get_model_kwargs → build_model →
verify stage4 bank → load checkpoint → verify patch-cluster metadata →
optional TemporalFlowCache for validation.

Edit the module-level constants below (especially CHECKPOINT_PATH) and run:

    python evaluation.py                              # final predicted map
    python evaluation.py --stage_map_eval stage4      # stage-4 gate map
    python evaluation.py --stage_map_eval stage3      # stage-3 gate map
    python evaluation.py --stage_map_eval M_tmp       # stage-4 temporal priority alone
    python evaluation.py --stage_map_eval M_vis       # stage-4 visual priority alone
    python evaluation.py --stage_map_eval M_pos       # stage-4 position prior alone
    python evaluation.py --coarse_map_eval stage4     # final map pooled to the stage-4 grid
    python evaluation.py --dataset ucfsports --checkpoint /path/to/best.pth
                                                      # ucfsports/testing + ucfsports caches, DHF1K banks

--stage_map_eval stage3|stage4 scores a decoder gate instead of the final map:
the last frame's gate (prediction_out["stage_patch_priority_gates"][stage], the
same map the decoder multiplies into that stage) is upsampled bilinearly to the
output size, blurred with a Gaussian (STAGE_MAP_BLUR_SIGMA) and min-max scaled
to [0, 1] per sample. That map replaces saliency_map (and saliency_logits) in
the decoder output, so train.validate_one_epoch scores it with the same
CC/SIM/NSS code as the final map. The reported loss is then the training loss
evaluated on the gate map and is not comparable to the final-map loss.

--stage_map_eval M_vis|M_tmp|M_pos scores one source's stage-4 priority map
before the source weights are applied, with the same post-processing as the
gate maps. The gate is sum_s w_s * M_s (scaled to frame mean 1), so M_s is
recovered as source_contributions / source_weights, up to one positive factor
per frame that the min-max scaling removes. It cannot be combined with
--gate_ablation.

--coarse_map_eval stage3|stage4 is the resolution control for --stage_map_eval:
the final predicted map is average-pooled to that stage's gate grid (the shape
of prediction_out["stage_patch_priority_gates"][stage], 7 x 12 at stage 4) and
then post-processed exactly like a gate map (bilinear upsample, Gaussian blur,
per-sample min-max). If it scores about as low as the gate map in SIM / NSS, the
gap between the gate and the final map comes from resolution alone. It cannot be
combined with --stage_map_eval other than final; it can be combined with
--gate_ablation (the ablated final map is then pooled).

--gate_ablation intervenes on the gate of the --ablation_stages decoder blocks
(default stage4 only) and scores the resulting map (causal test):
    none       no intervention
    uniform    gate = 1 at every patch (no spatial gating; each source's
               contribution set to 1/3 so seed_from_mask blocks see the same)
    shuffle    gate cells randomly permuted within each frame (same values,
               spatial layout destroyed; seeded by SEED)
    visual / temporal / position, or a comma list such as visual,temporal
               remove those sources and renormalise the source weights over
               the rest (the model's own ablated_sources mechanism, applied to
               the selected stages only)
    score terms of the concept-token logit z = (unary + lambda*context)/tau + log a,
    alone or as a comma list (model.ablate_score_terms; needs the updated model.py):
        unary_saliency       the unary score is zeroed
        contextual_saliency  lambda = 0 (the contextual score is zeroed)
        activation           the log a term is zeroed (the activation still
                             enters the tokens and the context weights)
    They act on the visual and temporal score heads of the --ablation_stages
    blocks; the position prior and the source weights are unchanged. The
    contextual score exists only at stages 3 and 4 (stages 1 and 2 score tokens
    with the unary head alone), so with --ablation_stages all it is zeroed
    where it exists.

    Score terms and gate sources can be combined, e.g.
    unary_saliency,contextual_saliency,position. A removed source's input to the
    source-weight MLP is zeroed as well (--ablated_source_summaries zeroed, the
    default), so it cannot steer the split between the remaining sources; use
    kept to reproduce source ablations run before 22 December 2026.

--ablation_table runs the whole score-ablation table, every row at all gated
stages, and writes ablation_table.{json,md} with changes against row 1:
     1 nothing removed                 7 contextual + activation
     2 contextual score (lambda = 0)   8 unary + contextual + activation
     3 unary score                     9 unary + contextual + position
     4 unary + contextual             10 unary + contextual + activation + position
     5 activation term (log a)        11 uniform gate (no spatial information)
     6 unary + activation
    python evaluation.py --dataset ucfsports --checkpoint best.pth --ablation_table
    The softmax runs over all of a frame's tokens, so zeroing a term is the same
    as replacing it with one constant for the whole frame. With the bounded
    stage 3, the bound is applied after the ablation (as for source removal).

    python evaluation.py --gate_ablation uniform
    python evaluation.py --gate_ablation contextual_saliency --ablation_stages all
    python evaluation.py --gate_ablation unary_saliency --ablation_stages all
    python evaluation.py --gate_ablation unary_saliency,contextual_saliency,activation --ablation_stages all
    python evaluation.py --gate_ablation visual --ablation_stages stage4
    python evaluation.py --gate_ablation uniform --ablation_stages stage3,stage4

With the bounded stage-3 refinement on (stage3_refine_max_factor > 1), stage 3's
gate is G3 = normalise(G4_up * exp(beta * tanh(r / beta))). By default
(--stage3_ablation_point before_bound) uniform / shuffle at stage 3 act on stage
3's OWN gate (before the bound), and the bound is then applied again around the
stage-4 gate: this tests what stage 3 contributes, while the stage-4 layout stays.
--stage3_ablation_point after_bound intervenes on the applied (bounded) gate
instead, which also destroys the stage-4 layout carried into stage 3.

--pad-start scores every frame, as TMFI-Net's test script does: windows may
start before frame 0, padded with copies of the first frame, so frames 0..30
(and videos shorter than the window) are scored too. Padded windows are not in
the optical-flow cache; their flow is computed here, in memory, with the same
functions and frozen bank as cache_optical_flow.py (nothing is written to the
cache). Any other missing cache entry is still an error.

    python evaluation.py --dataset ucfsports --checkpoint best.pth --pad-start
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from contextlib import contextmanager

# Reduce CUDA fragmentation (must be set before the first CUDA allocation).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model.model import ExplainableVidSalModel, _unwrap_model
from model.model import _bound_gate_to_reference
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
    # "/home/z/zaimazarnaz/research1/ExplainableSaliency/src/training_outputs/saved_weights/best_dhf1k_interpretable.pth"
    # "/data/quantization/zaima/videosal_datasets/dhf1k/proto_replaced/projection/projected_best_dhf1k.pth"
    "/home/z/zaimazarnaz/research1/ExplainableSaliency/src/training_outputs/saved_weights/interpretable/ucfsports.pth"
)
# DHF1K reference path; --dataset ucfsports maps it to .../ucfsports/testing.
DATASET = train_cfg.DEFAULT_DATASET
DHF1K_VAL_DATASET_DIR = "/data/quantization/zaima/videosal_datasets/dhf1k/val"
VAL_DATASET_DIR = DHF1K_VAL_DATASET_DIR
WINDOW_LEN = train_cfg.WINDOW_LEN
BATCH_SIZE = train_cfg._dataloader_batch_size()
NUM_WORKERS = train_cfg.NUM_WORKERS
SEED = train_cfg.SEED
OUTPUT_DIR = "evaluation_outputs"
EVALUATION_GPU_ID = 1  # Keep the original evaluation GPU selection explicit.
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
TEMPORAL_VAL_SPLIT = train_cfg.TEMPORAL_VAL_SPLIT


BANK_SOURCE = train_cfg.DEFAULT_BANK_SOURCE
TEMPORAL_CACHE_OVERRIDE: Optional[str] = None  # --temporal-cache-dir


def configure_dataset(dataset: str, bank_source: str = train_cfg.DEFAULT_BANK_SOURCE) -> None:
    """Use ``dataset``'s validation split and caches, and the banks of ``bank_source``
    (dhf1k: the DHF1K banks; dataset: the dataset's own banks; see train.py)."""
    global DATASET, BANK_SOURCE, VAL_DATASET_DIR, TEMPORAL_CACHE_DIR, TEMPORAL_CLUSTER_DIR
    global TEMPORAL_EXPECTED_CLUSTERS, TEMPORAL_VAL_SPLIT, VISUAL_CLUSTER_DIR
    train_cfg.configure_dataset(dataset, bank_source)
    DATASET = dataset
    BANK_SOURCE = bank_source
    VISUAL_CLUSTER_DIR = train_cfg.VISUAL_CLUSTER_DIR
    VAL_DATASET_DIR = train_cfg.dataset_path(DHF1K_VAL_DATASET_DIR, dataset)
    TEMPORAL_CACHE_DIR = train_cfg.TEMPORAL_CACHE_DIR
    TEMPORAL_CLUSTER_DIR = train_cfg.TEMPORAL_CLUSTER_DIR
    TEMPORAL_EXPECTED_CLUSTERS = train_cfg.TEMPORAL_EXPECTED_CLUSTERS
    TEMPORAL_VAL_SPLIT = train_cfg.TEMPORAL_VAL_SPLIT


def _select_temporal_cache(checkpoint: Dict[str, Any]) -> None:
    """--temporal-cache-dir, else the cache the checkpoint was trained with (same dataset,
    folder still there), else the dataset's default folder."""
    global TEMPORAL_CACHE_DIR
    recorded = (checkpoint.get("model_config") or {}).get("temporal_cache_dir")
    if TEMPORAL_CACHE_OVERRIDE:
        TEMPORAL_CACHE_DIR = TEMPORAL_CACHE_OVERRIDE
    elif (
        recorded
        and checkpoint.get("dataset") == DATASET
        and os.path.isfile(os.path.join(recorded, "index.sqlite"))
    ):
        TEMPORAL_CACHE_DIR = recorded
    print(f"Temporal flow cache: {TEMPORAL_CACHE_DIR}")


# --stage_map_eval post-processing for the stage3 / stage4 gate maps.
# M_* are single-source stage-4 maps: name -> source in GATE_SOURCES.
SOURCE_MAPS = {"M_vis": "visual", "M_tmp": "temporal", "M_pos": "position"}
STAGE_MAP_CHOICES = ("final", "stage3", "stage4", *SOURCE_MAPS)
# --coarse_map_eval: pool the final map to this stage's gate grid ("none" = off).
COARSE_MAP_CHOICES = ("none", "stage3", "stage4")
# Gaussian blur sigma as a fraction of the output map width (0 = no blur).
STAGE_MAP_BLUR_SIGMA = 0.02
_MAP_EPS = 1e-8

GATE_SOURCES = ("visual", "temporal", "position")

# Decoder settings that change the architecture or forward pass. They are read
# from the checkpoint's saved model_config, so a checkpoint is always evaluated
# the way it was trained, whatever train.py is set to now. A key missing from an
# older checkpoint gets the ExplainableVidSalModel default.
CHECKPOINT_DECODER_KEYS = {
    "strict_gated_decoder": False,
    "mask_only_decoder": False,
    "prototype_spatial_mask_strength": 1.0,
    "fine_unary_mask_strength": 1.0,
    "stage2_backbone_fusion_enabled": False,
    "stage3_refine_max_factor": None,
    "context_mode": "raw",
}
GATE_INTERVENTIONS = ("none", "uniform", "shuffle")
# Score-term ablations of the concept-token logit z = (unary + lambda*context)/tau + log a:
# --gate_ablation name -> term of model.ablate_score_terms. Combine with commas.
SCORE_ABLATIONS = {
    "unary_saliency": "unary",
    "contextual_saliency": "context",
    "activation": "activation",
}


def _score_part(ablation: Tuple[str, ...]) -> Tuple[str, ...]:
    """Score-term names in a --gate_ablation value (unary_saliency, ...)."""
    return tuple(name for name in ablation if name in SCORE_ABLATIONS)


def _source_part(ablation: Tuple[str, ...]) -> Tuple[str, ...]:
    """Gate-source names in a --gate_ablation value (visual, temporal, position)."""
    return tuple(name for name in ablation if name in GATE_SOURCES)


def _is_score_ablation(ablation: Tuple[str, ...]) -> bool:
    return bool(_score_part(ablation))
STAGE3_ABLATION_POINTS = ("before_bound", "after_bound")


def _gaussian_blur(maps: torch.Tensor, sigma_px: float) -> torch.Tensor:
    """Separable Gaussian blur of [B,1,H,W] maps (reflect padding)."""
    if sigma_px <= 0:
        return maps
    radius = max(1, int(round(3.0 * sigma_px)))
    radius = min(radius, maps.shape[-2] - 1, maps.shape[-1] - 1)
    x = torch.arange(-radius, radius + 1, device=maps.device, dtype=maps.dtype)
    kernel = torch.exp(-0.5 * (x / sigma_px) ** 2)
    kernel = kernel / kernel.sum()
    maps = F.pad(maps, (radius, radius, 0, 0), mode="reflect")
    maps = F.conv2d(maps, kernel.view(1, 1, 1, -1))
    maps = F.pad(maps, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(maps, kernel.view(1, 1, -1, 1))


def stage_gate_saliency(
    pred_out: Dict[str, Any], stage: str, blur_sigma: float = STAGE_MAP_BLUR_SIGMA
) -> torch.Tensor:
    """Post-processed last-frame gate of ``stage``, shaped like saliency_map.

    gate (patch grid, frame mean 1) -> bilinear upsample to the output size
    -> Gaussian blur -> per-sample min-max to [0, 1]."""
    gates = pred_out.get("stage_patch_priority_gates") or {}
    if stage not in gates or not torch.is_tensor(gates[stage]):
        raise KeyError(
            f"No {stage} gate in prediction_out['stage_patch_priority_gates'] "
            f"(available: {sorted(gates)}). Is the {stage} decoder block gated?"
        )
    return _patch_map_to_saliency(gates[stage], pred_out["saliency_map"], blur_sigma)


def _patch_map_to_saliency(
    gate: torch.Tensor, ref: torch.Tensor, blur_sigma: float = STAGE_MAP_BLUR_SIGMA
) -> torch.Tensor:
    """Last frame of a [B, ..., h, w] patch map, post-processed to ref's shape."""
    batch, (out_h, out_w) = ref.shape[0], ref.shape[-2:]
    # [B, ..., h, w] -> last frame [B, 1, h, w]
    gate = gate.reshape(batch, -1, gate.shape[-2], gate.shape[-1])[:, -1:]
    gate = gate.to(device=ref.device, dtype=torch.float32)
    maps = F.interpolate(gate, size=(out_h, out_w), mode="bilinear", align_corners=False)
    maps = _gaussian_blur(maps, blur_sigma * out_w)
    flat = maps.flatten(1)
    lo = flat.min(dim=1, keepdim=True).values
    hi = flat.max(dim=1, keepdim=True).values
    maps = ((flat - lo) / (hi - lo).clamp_min(_MAP_EPS)).view_as(maps)
    return maps.reshape(ref.shape).to(ref.dtype)


def coarse_final_saliency(
    pred_out: Dict[str, Any], stage: str, blur_sigma: float = STAGE_MAP_BLUR_SIGMA
) -> torch.Tensor:
    """Final map pooled to ``stage``'s gate grid, then post-processed like a gate map.

    saliency_map -> average pool to the gate's (h, w) -> bilinear upsample to the
    output size -> Gaussian blur -> per-sample min-max to [0, 1]."""
    gates = pred_out.get("stage_patch_priority_gates") or {}
    if stage not in gates or not torch.is_tensor(gates[stage]):
        raise KeyError(
            f"No {stage} gate in prediction_out['stage_patch_priority_gates'] "
            f"(available: {sorted(gates)}); its grid size is needed for pooling."
        )
    grid_h, grid_w = gates[stage].shape[-2:]
    final = pred_out["saliency_map"]
    batch, (out_h, out_w) = final.shape[0], final.shape[-2:]
    # [B, ..., H, W] -> last frame [B, 1, H, W], as _patch_map_to_saliency does.
    maps = final.reshape(batch, -1, out_h, out_w)[:, -1:].float()
    pooled = F.adaptive_avg_pool2d(maps, (int(grid_h), int(grid_w)))
    return _patch_map_to_saliency(pooled, final, blur_sigma)


@contextmanager
def evaluate_coarse_map(model, stage: str) -> Iterator[None]:
    """Make the decoder return the final map pooled to ``stage``'s grid. No-op for "none"."""
    if stage == "none":
        yield
        return
    decoder = _unwrap_model(model).saliency_prediction
    original_forward = decoder.forward

    def forward_with_coarse_map(*args, **kwargs):
        out = original_forward(*args, **kwargs)
        return _with_replaced_map(out, coarse_final_saliency(out, stage))

    decoder.forward = forward_with_coarse_map
    try:
        yield
    finally:
        del decoder.forward  # back to the class method


# Filled while a M_vis / M_tmp / M_pos map is scored (printed and saved).
SOURCE_MAP_CHECK: Dict[str, Any] = {}


def _source_priority_map(result: Dict[str, Any], source: str) -> torch.Tensor:
    """Last-frame M_s of one source, [B, H, W], from a _source_weighted_priority result."""
    weights = result["source_weights"].detach()[:, -1].float()  # [B, 3, H, W]
    contrib = result["source_contributions"].detach()[:, -1].float()
    maps = contrib / weights.clamp_min(_MAP_EPS)
    index = GATE_SOURCES.index(source)
    chosen = maps[:, index]

    # Every M_s sums to 1 over the frame, so the three recovered maps must have
    # the same mean (the frame's gate scale). A mismatch means M_s is not what
    # contribution / weight gives in this model.
    means = maps.mean(dim=(-2, -1))  # [B, 3]
    spread = (means.max(dim=1).values / means.min(dim=1).values.clamp_min(_MAP_EPS)) - 1
    flat = chosen.flatten(1)
    is_flat = flat.std(dim=1) <= 1e-4 * flat.mean(dim=1).abs()
    check = SOURCE_MAP_CHECK
    check["frames"] += len(chosen)
    check["flat_frames"] += int(is_flat.sum())
    check["mean_mismatch_frames"] += int((spread > 0.02).sum())
    check["min_weight"] = min(check["min_weight"], float(weights[:, index].min()))
    check["max_weight"] = max(check["max_weight"], float(weights[:, index].max()))
    return chosen


@contextmanager
def _evaluate_source_map(model, name: str) -> Iterator[None]:
    """Make the decoder return one source's stage-4 priority map (M_*) as its map."""
    source = SOURCE_MAPS[name]
    block = _gated_blocks(model, ("stage4",))["stage4"]
    decoder = _unwrap_model(model).saliency_prediction
    original_priority = block._source_weighted_priority
    original_forward = decoder.forward
    captured = []
    SOURCE_MAP_CHECK.clear()
    SOURCE_MAP_CHECK.update(
        source=source, frames=0, flat_frames=0, mean_mismatch_frames=0,
        min_weight=float("inf"), max_weight=0.0,
    )

    def capture_priority(*args, **kwargs):
        result, token_modality = original_priority(*args, **kwargs)
        captured.append(_source_priority_map(result, source))
        return result, token_modality

    def forward_with_source_map(*args, **kwargs):
        captured.clear()
        out = original_forward(*args, **kwargs)
        if len(captured) != 1:
            raise RuntimeError(
                f"Expected one stage-4 _source_weighted_priority call per forward, "
                f"got {len(captured)}."
            )
        return _with_replaced_map(out, _patch_map_to_saliency(captured[0], out["saliency_map"]))

    block._source_weighted_priority = capture_priority
    decoder.forward = forward_with_source_map
    try:
        yield
    finally:
        del decoder.forward  # back to the class methods
        del block._source_weighted_priority
    check = SOURCE_MAP_CHECK
    print(
        f"  {name} check | frames={check['frames']} | flat maps={check['flat_frames']} | "
        f"{source} weight (all patches) {check['min_weight']:.4f} to {check['max_weight']:.4f}"
    )
    if check["mean_mismatch_frames"]:
        print(
            f"  WARNING: in {check['mean_mismatch_frames']} of {check['frames']} frames the "
            "recovered M_vis, M_tmp and M_pos do not share one scale; check that "
            "source_contributions = source_weights * M in _source_weighted_priority."
        )


def _with_replaced_map(out: Dict[str, Any], new_map: torch.Tensor) -> Dict[str, Any]:
    """Copy of the decoder output with new_map as saliency_map / saliency_logits."""
    out = dict(out)
    out["final_saliency_map"] = out["saliency_map"]
    out["saliency_map"] = new_map
    out["saliency_logits"] = torch.logit(
        new_map.float().clamp(1e-6, 1 - 1e-6)
    ).to(new_map.dtype)
    return out


@contextmanager
def evaluate_stage_map(model, stage: str) -> Iterator[None]:
    """Make the decoder return the post-processed ``stage`` gate as its map.

    No-op for stage == "final". Only the decoder's returned saliency_map and
    saliency_logits are replaced; the gates and every other output are unchanged."""
    if stage == "final":
        yield
        return
    if stage in SOURCE_MAPS:
        with _evaluate_source_map(model, stage):
            yield
        return
    decoder = _unwrap_model(model).saliency_prediction
    original_forward = decoder.forward

    def forward_with_stage_map(*args, **kwargs):
        out = original_forward(*args, **kwargs)
        return _with_replaced_map(out, stage_gate_saliency(out, stage))

    decoder.forward = forward_with_stage_map
    try:
        yield
    finally:
        del decoder.forward  # back to the class method


def _parse_gate_ablation(value: str) -> Tuple[str, ...]:
    """'none' | 'uniform' | 'shuffle' | comma list of score terms | comma list of gate sources."""
    value = value.strip().lower()
    if value in GATE_INTERVENTIONS:
        return (value,)
    names = tuple(dict.fromkeys(v.strip() for v in value.split(",") if v.strip()))
    unknown = set(names) - set(SCORE_ABLATIONS) - set(GATE_SOURCES)
    if not names or unknown:
        raise argparse.ArgumentTypeError(
            f"--gate_ablation must be one of {GATE_INTERVENTIONS} (alone), or a comma "
            f"list of score terms {tuple(SCORE_ABLATIONS)} and/or gate sources "
            f"{GATE_SOURCES}; got {value!r}"
        )
    # Fixed order: score terms, then sources.
    names = tuple(n for n in SCORE_ABLATIONS if n in names) + tuple(
        n for n in GATE_SOURCES if n in names
    )
    if set(_source_part(names)) == set(GATE_SOURCES):
        raise argparse.ArgumentTypeError(
            "Removing all three sources leaves no gate; use --gate_ablation uniform."
        )
    return names


ALL_GATED_STAGES = ("stage1", "stage2", "stage3", "stage4")


def _parse_stages(value: str) -> Tuple[str, ...]:
    """Comma list of stage1..stage4, or "all" for every gated stage."""
    if value.strip().lower() == "all":
        return ALL_GATED_STAGES
    stages = tuple(dict.fromkeys(v.strip() for v in value.split(",") if v.strip()))
    if not stages or set(stages) - set(ALL_GATED_STAGES):
        raise argparse.ArgumentTypeError(
            f"--ablation_stages takes a comma list of {', '.join(ALL_GATED_STAGES)}, "
            f"or all; got {value!r}"
        )
    return stages


def _gated_blocks(model, stages: Tuple[str, ...]) -> Dict[str, Any]:
    blocks = _unwrap_model(model).saliency_prediction.fusion_blocks
    out = {}
    for stage in stages:
        if stage not in blocks:
            raise KeyError(f"No decoder block for {stage}.")
        block = blocks[stage]
        if not getattr(block, "source_weighted_gate", False):
            raise ValueError(
                f"The {stage} decoder block has no source-weighted gate; "
                "this ablation needs one."
            )
        out[stage] = block
    return out


def _intervened_gate(result: Dict[str, Any], mode: str, generator) -> Dict[str, Any]:
    """Replace the gate in a _source_weighted_priority result (uniform / shuffle).

    The gate, its distribution and the per-source contributions are changed
    consistently; concept scores, weights and maps are left as computed."""
    gate = result["patch_priority_gate"]  # [B, T, H, W], frame mean 1
    B, T, H, W = gate.shape
    contrib = result["source_contributions"]  # [B, T, 3, H, W], sums to gate
    if mode == "uniform":
        new_gate = torch.ones_like(gate)
        new_contrib = torch.full_like(contrib, 1.0 / contrib.shape[2])
    else:  # shuffle: one random cell permutation per (batch, frame)
        perm = torch.stack(
            [
                torch.randperm(H * W, generator=generator)
                for _ in range(B * T)
            ]
        ).view(B, T, H * W).to(gate.device)
        new_gate = gate.flatten(2).gather(2, perm).view_as(gate)
        flat = contrib.flatten(3)
        new_contrib = flat.gather(
            3, perm.unsqueeze(2).expand(-1, -1, flat.shape[2], -1)
        ).view_as(contrib)
    out = dict(result)
    out["patch_priority_gate"] = new_gate
    out["priority_mask"] = new_gate.unsqueeze(1)
    out["patch_priority_distribution"] = new_gate / float(H * W)
    out["patch_priority_map"] = out["patch_priority_distribution"]
    out["source_contributions"] = new_contrib
    out["gate_intervention"] = mode
    return out


def _unbounded_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """The stage-3 result as it was BEFORE the bound (see model._bound_gate_to_reference).

    The bound rescales the gate and every share of it by one factor per cell
    (applied / raw), so dividing that factor out recovers the raw shares."""
    raw = result["patch_priority_gate_raw"]
    applied = result["patch_priority_gate"].float()
    H, W = raw.shape[-2:]
    inverse = raw / applied.clamp_min(1e-12)
    out = dict(result)
    out["patch_priority_gate"] = raw
    out["priority_mask"] = raw.unsqueeze(1)
    out["patch_priority_distribution"] = raw / float(H * W)
    out["patch_priority_map"] = out["patch_priority_distribution"]
    for key in ("source_contributions", "concept_priorities"):
        if torch.is_tensor(result.get(key)):
            out[key] = result[key] * inverse.unsqueeze(2).to(result[key].dtype)
    for key in ("patch_priority_gate_raw", "refine_reference_gate",
                "refine_log_correction", "refine_max_factor"):
        out.pop(key, None)
    return out


# Filled by gate_ablation(): per stage, evidence that the intervention ran.
GATE_ABLATION_CHECK: Dict[str, Dict[str, Any]] = {}


def _block_mask_strength(block) -> Optional[float]:
    name = (
        "prototype_spatial_mask_strength"
        if getattr(block, "priority_mode", None) == "pairwise"
        else "fine_unary_mask_strength"
    )
    value = getattr(block, name, None)
    return None if value is None else float(value)


def _record_check(check: Dict[str, Any], before: Dict[str, Any], after: Dict[str, Any],
                  ablation: Tuple[str, ...]) -> None:
    """Accumulate per-call evidence that the gate was really changed."""
    g0 = before["patch_priority_gate"].detach().float()
    g1 = after["patch_priority_gate"].detach().float()
    check["calls"] += 1
    check["gate_std_before"] += float(g0.std(dim=(-2, -1)).mean())
    check["gate_std_after"] += float(g1.std(dim=(-2, -1)).mean())
    if ablation[0] == "uniform":
        check["max_abs_gate_minus_1"] = max(
            check["max_abs_gate_minus_1"], float((g1 - 1).abs().max())
        )
    elif ablation[0] == "shuffle":
        flat0, flat1 = g0.flatten(2), g1.flatten(2)
        check["max_sorted_value_diff"] = max(
            check["max_sorted_value_diff"],
            float((flat0.sort(-1).values - flat1.sort(-1).values).abs().max()),
        )
        check["cells_moved"] += float((flat0 != flat1).float().mean())
    elif _source_part(ablation):
        # Score-term evidence is recorded by the model where each term is zeroed.
        weights = after["source_weights"].detach().float()  # [B, T, 3, H, W]
        for name in _source_part(ablation):
            index = GATE_SOURCES.index(name)
            check["max_removed_source_weight"] = max(
                check["max_removed_source_weight"], float(weights[:, :, index].max())
            )


def _finish_checks(ablation: Tuple[str, ...]) -> None:
    """Average the evidence and fail loudly if an intervention did not happen."""
    for stage, check in GATE_ABLATION_CHECK.items():
        calls = check["calls"]
        if calls == 0:
            raise RuntimeError(
                f"Gate ablation at {stage} never ran: the decoder did not call "
                "_source_weighted_priority (wrapped or compiled model?). "
                "These metrics are the unablated model's."
            )
        for key in ("gate_std_before", "gate_std_after", "cells_moved"):
            check[key] /= calls
        problems = []
        term_notes = []
        if _is_score_ablation(ablation):
            stats = check.get("term_stats") or {}
            check["zeroed_term_abs_mean"] = {}
            for name in _score_part(ablation):
                term = SCORE_ABLATIONS[name]
                if term == "context" and check.get("priority_mode") != "pairwise":
                    continue  # no contextual score at this stage
                total, count = stats.get(term, (0.0, 0))
                if count == 0:
                    problems.append(f"the {term} term was never computed, so never zeroed")
                    continue
                mean = total / count
                check["zeroed_term_abs_mean"][term] = mean
                label = {"unary": "|unary|", "context": "|lambda*context|",
                         "activation": "|log a|"}[term]
                term_notes.append(f"{label} {mean:.2e} ({count} calls)")
                if mean < 1e-3:
                    print(
                        f"  WARNING {stage}: {label} was already ~0 ({mean:.2e}) before it was "
                        "zeroed, so this ablation says nothing about whether the term is useful."
                    )
        if ablation[0] == "uniform" and check["max_abs_gate_minus_1"] > 1e-5:
            problems.append("gate is not 1 everywhere")
        if ablation[0] == "shuffle":
            if check["max_sorted_value_diff"] > 1e-5:
                problems.append("shuffled gate does not hold the same values")
            if check["cells_moved"] < 0.5:
                problems.append("fewer than half the cells moved")
        if _source_part(ablation) and check["max_removed_source_weight"] > 1e-6:
            problems.append("a removed source still has weight")
        check["ok"] = not problems
        check["problems"] = problems
        status = "OK" if not problems else "FAILED: " + "; ".join(problems)
        if check.get("bounded_calls"):
            status += f" | bounded stage, intervened {check['ablation_point']}"
        if term_notes:
            status += (
                " | zeroed, mean before zeroing: " + ", ".join(term_notes)
                + f" | lambda={check['pairwise_strength']}"
            )
        print(
            f"  Gate ablation check {stage}: {status} | calls={calls} | "
            f"gate std {check['gate_std_before']:.4f} -> {check['gate_std_after']:.4f} | "
            f"mask strength s={check['mask_strength']} | seed_from_mask={check['seed_from_mask']}"
        )
        if problems:
            raise RuntimeError(f"Gate ablation at {stage} failed its check: {problems}")


def _enable_score_terms(block, ablation: Tuple[str, ...], check: Dict[str, Any],
                        stage: str) -> List[Any]:
    """Zero score terms of a gated block's concept-token logits (model.ablate_score_terms
    mechanism, applied to one block). Returns the undo callables.

    z = (unary + lambda * context) / tau + log a at the pairwise stages (3, 4) and
    z = unary / tau + log a at the unary_mask stages (1, 2), so the contextual
    score exists only at stages 3 and 4. The model records mean |term| before
    zeroing in block.ablated_score_term_stats; gate_ablation copies it into check."""
    if not hasattr(block, "ablated_score_terms"):
        raise RuntimeError(
            "This model.py has no score-term ablation (DecoderBlock.ablated_score_terms); "
            "use the updated model.py."
        )
    priority_mode = getattr(block, "priority_mode", None)
    if priority_mode not in ("pairwise", "unary_mask"):
        raise ValueError(f"The {stage} block has no concept scores ({priority_mode!r}).")
    lam = float(block.pairwise_strength.detach()) if priority_mode == "pairwise" else None
    check.update(
        pairwise_strength=None if lam is None else round(lam, 6),
        priority_mode=priority_mode,
    )
    previous = block.ablated_score_terms
    block.ablated_score_terms = tuple(SCORE_ABLATIONS[name] for name in _score_part(ablation))
    block.ablated_score_term_stats = {}

    def undo(b=block, v=previous, c=check):
        c["term_stats"] = {k: tuple(v2) for k, v2 in b.ablated_score_term_stats.items()}
        b.ablated_score_terms = v

    return [undo]


@contextmanager
def gate_ablation(
    model,
    ablation: Tuple[str, ...],
    stages: Tuple[str, ...],
    stage3_point: str = "before_bound",
    zero_source_summaries: bool = True,
) -> Iterator[None]:
    """Intervene on the gate of the given decoder stages for the duration.

    Score terms and sources can be combined (e.g. unary_saliency,position). With
    zero_source_summaries, a removed source's input to the source-weight MLP is
    zeroed too, so it cannot steer the split between the remaining sources.

    Every call of the stages' _source_weighted_priority is wrapped so that the
    change can be verified afterwards (GATE_ABLATION_CHECK, printed and saved).
    For a bounded stage 3 and stage3_point="before_bound", uniform / shuffle act
    on stage 3's own gate and the bound is applied again afterwards."""
    if stage3_point not in STAGE3_ABLATION_POINTS:
        raise ValueError(f"stage3_point must be one of {STAGE3_ABLATION_POINTS}")
    GATE_ABLATION_CHECK.clear()
    if ablation == ("none",):
        yield
        return
    blocks = _gated_blocks(model, stages)
    intervene = ablation[0] in ("uniform", "shuffle")
    score_ablation = _is_score_ablation(ablation)
    source_names = _source_part(ablation)
    if _score_part(ablation) == ("contextual_saliency",) and not any(
        getattr(block, "priority_mode", None) == "pairwise" for block in blocks.values()
    ):
        raise ValueError(
            "--gate_ablation contextual_saliency needs stage3 or stage4: only those "
            "stages have a contextual score."
        )
    generator = torch.Generator().manual_seed(SEED)
    restore = []
    try:
        for stage, block in blocks.items():
            check = GATE_ABLATION_CHECK[stage] = {
                "calls": 0, "gate_std_before": 0.0, "gate_std_after": 0.0,
                "max_abs_gate_minus_1": 0.0, "max_sorted_value_diff": 0.0,
                "cells_moved": 0.0, "max_removed_source_weight": 0.0,
                "mask_strength": _block_mask_strength(block),
                "seed_from_mask": bool(getattr(block, "seed_from_mask", False)),
                "bounded_calls": 0,
                "ablation_point": None,
            }
            if score_ablation:
                restore.extend(_enable_score_terms(block, ablation, check, stage))
            if source_names:
                previous = block.ablated_sources
                previous_zero = getattr(block, "zero_ablated_source_summaries", None)
                if previous_zero is None and zero_source_summaries:
                    raise RuntimeError(
                        "This model.py cannot zero a removed source's MLP input "
                        "(DecoderBlock.zero_ablated_source_summaries); use the updated "
                        "model.py or --ablated_source_summaries kept."
                    )
                block.ablated_sources = source_names
                if previous_zero is not None:
                    block.zero_ablated_source_summaries = bool(zero_source_summaries)
                check["ablated_source_summaries"] = "zeroed" if zero_source_summaries else "kept"

                def undo_sources(b=block, v=previous, z=previous_zero):
                    b.ablated_sources = v
                    if z is not None:
                        b.zero_ablated_source_summaries = z

                restore.append(undo_sources)
            original = block._source_weighted_priority  # bound class method

            def wrapped(*args, _original=original, _check=check, **kwargs):
                result, token_modality = _original(*args, **kwargs)
                bounded = "patch_priority_gate_raw" in result
                if intervene and bounded and stage3_point == "before_bound":
                    # Intervene on stage 3's own gate, then bound it again around
                    # the (possibly also ablated) stage-4 gate.
                    raw_result = _unbounded_result(result)
                    changed_raw = _intervened_gate(raw_result, ablation[0], generator)
                    _record_check(_check, raw_result, changed_raw, ablation)
                    _check["bounded_calls"] += 1
                    _check["ablation_point"] = "before_bound"
                    changed = _bound_gate_to_reference(
                        changed_raw, result["refine_reference_gate"], result["refine_max_factor"]
                    )
                    changed["gate_intervention"] = ablation[0] + "@before_bound"
                    return changed, token_modality
                if intervene:
                    changed = _intervened_gate(result, ablation[0], generator)
                    # Gate before the intervention, for the check. With source
                    # removal the "before" gate is already the ablated one.
                    _record_check(_check, result, changed, ablation)
                    if bounded:
                        _check["bounded_calls"] += 1
                        _check["ablation_point"] = "after_bound"
                    return changed, token_modality
                _record_check(_check, result, result, ablation)
                return result, token_modality

            block._source_weighted_priority = wrapped
            restore.append(lambda b=block: b.__dict__.pop("_source_weighted_priority", None))
        yield
    finally:
        for undo in reversed(restore):
            undo()
    _finish_checks(ablation)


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


class PaddedStartTemporalFlowCache(train_cfg.TemporalFlowCache):
    """TemporalFlowCache that computes padded windows missing from the cache.

    Only windows with a negative window_start (padded with the first frame, see
    DatasetLoader(pad_start=True)) are computed; every other missing entry still
    raises. Computation reuses cache_optical_flow.py: the same frozen Bank, flow
    estimator, camera compensation, pooling, frozen normalisation and frozen
    nearest-medoid assignment, so a computed window equals what
    cache_optical_flow.py would have cached for it. Raw flow is read from any
    existing raw-pair cache or estimated in memory; nothing is written.
    """

    def __init__(self, directory: str, model, *, flow_backend: str = "auto", gpu: int = 0):
        super().__init__(directory, model)
        self.directory = Path(directory).expanduser().resolve()
        self.flow_backend = flow_backend
        self.gpu = int(gpu)
        self._fallback = None
        self._batch_meta: Dict[Tuple[str, int], Dict[str, Any]] = {}
        self.computed_windows = 0
        cached_load = self.load_window

        def load_window(index, split, video, start, augmentation="original", **kwargs):
            try:
                return cached_load(index, split, video, start, augmentation=augmentation, **kwargs)
            except KeyError:
                if int(start) >= 0 or augmentation != "original":
                    raise
                meta = self._batch_meta.get((str(video), int(start)))
                if meta is None:
                    raise
                return self._compute_padded_window(meta, split)

        self.load_window = load_window

    def resolve(self, sample_metadata, rgb_batch, n_frames, *, split: str, flipped: bool = False):
        self._batch_meta = {
            (str(m["video_id"]), int(m["window_start"])): m for m in (sample_metadata or [])
        }
        try:
            return super().resolve(sample_metadata, rgb_batch, n_frames, split=split, flipped=flipped)
        finally:
            self._batch_meta = {}

    def _setup(self):
        """Rebuild cache_optical_flow.py's frozen bank and flow estimator for this cache."""
        from build_prototype_clusters import cache_optical_flow as cof

        manifest = json.loads((self.directory / "manifest.json").read_text())
        contract = manifest["contract"]
        bank_dir = manifest.get("bank_directory")
        if not bank_dir:
            raise ValueError(
                f"{self.directory}/manifest.json names no bank_directory; cannot "
                "recompute padded windows. Rebuild the cache with cache_optical_flow.py."
            )
        if not (Path(bank_dir) / "manifest.json").is_file():
            bank_dir = TEMPORAL_CLUSTER_DIR  # the bank was moved; its identity is checked below
        recorded = contract["flow_config"]["estimator"]["estimator"]
        backend = self.flow_backend
        if backend == "auto":
            backend = "cuda" if recorded == "farneback-cuda" else "cpu"
        options = SimpleNamespace(
            expected_clusters=int(contract["num_prototypes"]),
            window_len=int(contract["window_len"]),
            raft_weights=None,
            flow_device=None,
            device="cpu",
            gpu=None,
            farneback_backend="cuda" if backend == "cuda" else "bank",
            cuda_device=self.gpu,
        )
        core, _ = cof.load_core(None)
        bank = cof.Bank(bank_dir, core, options)
        cof.configure_flow_backend(bank, options)
        if bank.identity != contract["bank_identity"]:
            raise ValueError(
                f"Bank at {bank_dir} (identity {bank.identity[:12]}) is not the bank of "
                f"cache {self.directory.name[:12]} (identity {contract['bank_identity'][:12]})."
            )
        if cof.digest(bank.flow_config) != cof.digest(contract["flow_config"]):
            print(
                "  NOTE: padded-window flow uses estimator "
                f"{bank.estimator_config['estimator']!r}; the cache contract records "
                f"{recorded!r}. Use --pad-flow-backend to match how the cache's flow was computed.",
                flush=True,
            )
        if bank.window_len != int(contract["window_len"]) or bank.gaps != list(contract["flow_frame_gaps"]):
            raise ValueError("Bank window length or flow gaps differ from the cache contract.")
        raw = cof.RawFlowCache(bank, core, self.directory.parent.parent)
        processed = cof.ProcessedPairs(bank, core, self.directory)
        self._fallback = SimpleNamespace(cof=cof, core=core, bank=bank, raw=raw,
                                         processed=processed, contract=contract)
        print(
            f"  Padded windows: computing flow with {bank.estimator_config['estimator']} "
            f"(bank {bank.identity[:12]}, gaps {bank.gaps}); the cache is not modified.",
            flush=True,
        )

    def _compute_padded_window(self, meta: Dict[str, Any], split: str) -> Dict[str, Any]:
        if self._fallback is None:
            self._setup()
        fb = self._fallback
        cof, core, bank = fb.cof, fb.core, fb.bank
        names = [Path(str(n)).name for n in meta["frame_names"]]
        if len(names) != bank.window_len:
            raise ValueError("Padded window length differs from the cache window length.")
        root = Path(meta.get("dataset_dir") or meta["dataset_root"])
        images = root / str(meta["video_id"]) / "images"
        paths = [images / name for name in names]  # already padded with frame 0
        start = int(meta["window_start"])
        fb.raw.begin_window()
        fb.processed.begin_window()
        # Same steps as cache_optical_flow.process_window, on the padded frame list.
        canvases = cof.prepare_canvases(paths, 0, bank, core)
        prepared = cof.prepare_pairs(paths, 0, bank, core, fb.raw, canvases)
        summaries, pairs = [], []
        for gap, forward, backward, raw_key, raw_path in prepared:
            payload, _ = fb.processed.get(forward, backward, raw_key, raw_path, gap, "original")
            summaries.append(cof.pool_pair(payload, bank, core))
            pairs.append(dict(
                gap=int(gap), previous_index=start + bank.window_len - 1 - int(gap),
                target_index=start + bank.window_len - 1,
                previous_name=names[-1 - int(gap)], target_name=names[-1],
                raw_pair_key=raw_key, raw_path=None, processed_path=None,
            ))
        arrays = cof.merge_pairs(summaries, bank)
        labels, distances, assignment_valid = cof.assign_frozen(arrays, bank, core)
        arrays.update(
            cluster_ids=labels,
            cluster_distances=distances,
            assignment_valid=assignment_valid,
            temporal_train_mask=assignment_valid & arrays["flow_valid"],
        )
        arrays["metadata"] = dict(
            schema=cof.SCHEMA, cache_key=None, bank_identity=bank.identity,
            namespace=fb.contract["namespace"], split=split, video=str(meta["video_id"]),
            window_start=start, window_len=bank.window_len,
            target_index=start + bank.window_len - 1, target_name=names[-1],
            flow_frame_gaps=bank.gaps, augmentation="original",
            grid_hw=list(bank.grid), patch_size=list(bank.patch), canvas_hw=list(bank.canvas),
            row_major_patches=True, pairs=pairs,
            assignment_source="frozen_role_routed_nearest_medoid",
            encoder_input_components=bank.components, flow_units="canvas pixels/frame",
            assignment_invalid_label=-1, learned_embeddings_cached=False, dense_saved=False,
            computed_at_evaluation=True, padded_frames=max(0, -start),
        )
        self.computed_windows += 1
        return arrays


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
        stage4_num_concepts=train_cfg.resolve_stage4_num_concepts(VISUAL_CLUSTER_DIR),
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


def build_val_loader(pad_start: bool = False) -> Tuple[DataLoader, DatasetLoader]:
    need_metadata = (
        train_cfg.USE_CACHED_BACKBONE_FEATURES or TEMPORAL_CONCEPTS_ON
    )
    val_dataset = DatasetLoader(
        VAL_DATASET_DIR,
        window_len=WINDOW_LEN,
        stride=1,
        random_train_sampling=False,
        return_sample_metadata=need_metadata,
        pad_start=pad_start,
    )

    loader_kwargs = {
        "num_workers": NUM_WORKERS,
        "collate_fn": video_saliency_collate_fn,
        "pin_memory": torch.cuda.is_available(),
    }
    if NUM_WORKERS > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    # Same-size batches (UCF Sports has several resolutions; see train.py).
    val_loader = train_cfg.make_video_loader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        loader_kwargs=loader_kwargs,
        name="Val",
    )
    return val_loader, val_dataset


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: str = CHECKPOINT_PATH,
    stage_map_eval: str = "final",
    ablation: Tuple[str, ...] = ("none",),
    ablation_stages: Tuple[str, ...] = ("stage4",),
    bank_source_arg: Optional[str] = None,
    stage3_refine_override: Optional[str] = None,
    pad_start: bool = False,
    pad_flow_backend: str = "auto",
    stage3_ablation_point: str = "before_bound",
    coarse_map_eval: str = "none",
    ablated_source_summaries: str = "zeroed",
) -> Dict[str, Any]:
    if stage_map_eval not in STAGE_MAP_CHOICES:
        raise ValueError(f"stage_map_eval must be one of {STAGE_MAP_CHOICES}")
    if ablated_source_summaries not in ("zeroed", "kept"):
        raise ValueError("ablated_source_summaries must be 'zeroed' or 'kept'")
    if coarse_map_eval not in COARSE_MAP_CHOICES:
        raise ValueError(f"coarse_map_eval must be one of {COARSE_MAP_CHOICES}")
    if coarse_map_eval != "none" and stage_map_eval != "final":
        raise ValueError("--coarse_map_eval pools the final map; use it with --stage_map_eval final.")
    if stage_map_eval in SOURCE_MAPS and ablation != ("none",):
        raise ValueError(f"--stage_map_eval {stage_map_eval} cannot be combined with --gate_ablation.")
    SOURCE_MAP_CHECK.clear()
    train_cfg.set_seed(SEED)
    run_name = stage_map_eval if coarse_map_eval == "none" else f"coarse-final@{coarse_map_eval}"
    if ablation != ("none",):
        run_name += f"__ablate-{'+'.join(ablation)}@{'+'.join(ablation_stages)}"
    if stage3_refine_override is not None:
        run_name += f"__refine-{stage3_refine_override}"
    if (
        stage3_ablation_point != "before_bound"
        and ablation[0] in ("uniform", "shuffle")
        and "stage3" in ablation_stages
    ):
        run_name += f"__stage3-{stage3_ablation_point}"
    if _source_part(ablation) and ablated_source_summaries == "kept":
        run_name += "__summaries-kept"
    if pad_start:
        run_name += "__padstart"
    output_dir = (
        OUTPUT_DIR if run_name == "final" else os.path.join(OUTPUT_DIR, run_name)
    )
    os.makedirs(output_dir, exist_ok=True)

    backbone_device, head_device = _resolve_devices()
    device = head_device
    print(f"Backbone device: {backbone_device} | Head device: {head_device}")
    print(
        f"Dataset: {DATASET} | val={VAL_DATASET_DIR} | "
        f"temporal_cluster_dir={TEMPORAL_CLUSTER_DIR} | "
        f"temporal_cache_dir={TEMPORAL_CACHE_DIR} | temporal_split={TEMPORAL_VAL_SPLIT}"
    )
    print(f"Loading checkpoint: {checkpoint_path}")
    print(
        "Auxiliary-loss switches | "
        f"visual_concept_on={train_cfg.VISUAL_CONCEPT_ON} | "
        f"temporal_concepts_on={TEMPORAL_CONCEPTS_ON} | "
        f"top_k={train_cfg.MODEL_TOP_K}"
    )

    checkpoint = train_cfg._read_checkpoint(checkpoint_path)
    # Build the model on the banks the checkpoint was trained with, unless the
    # user chose --bank-source explicitly.
    ckpt_bank_source = checkpoint.get("bank_source", "dhf1k")
    if bank_source_arg is None and ckpt_bank_source != BANK_SOURCE:
        print(
            f"Using the checkpoint's cluster banks: --bank-source {ckpt_bank_source} "
            f"(trained with them)."
        )
        configure_dataset(DATASET, ckpt_bank_source)
    elif bank_source_arg is not None and bank_source_arg != ckpt_bank_source:
        print(
            f"WARNING: checkpoint was trained with --bank-source {ckpt_bank_source}; "
            f"evaluating with --bank-source {bank_source_arg}. Bank-tied prototypes "
            "will not match unless that is intended."
        )
    print(
        f"Cluster banks | bank_source={BANK_SOURCE} | visual={VISUAL_CLUSTER_DIR} | "
        f"temporal={TEMPORAL_CLUSTER_DIR}"
    )
    trained_on = checkpoint.get("dataset")
    if trained_on is not None and trained_on != DATASET:
        print(
            f"NOTE: checkpoint was trained with --dataset {trained_on}; "
            f"evaluating on {DATASET}."
        )
    _select_temporal_cache(checkpoint)
    model_kwargs = get_model_kwargs()
    saved_config = checkpoint.get("model_config") or {}
    decoder_config = {}
    for key, default in CHECKPOINT_DECODER_KEYS.items():
        value = saved_config.get(key, default)
        decoder_config[key] = value
        if model_kwargs.get(key, default) != value:
            print(
                f"Decoder config from checkpoint: {key}={value!r} "
                f"(train.py currently has {model_kwargs.get(key, default)!r})"
            )
        model_kwargs[key] = value
    if stage3_refine_override is not None:
        # Test-time switch: evaluate a checkpoint with (or without) the bounded
        # stage-3 refinement, whatever it was trained with. No parameters change.
        value = None if stage3_refine_override.lower() == "none" else float(stage3_refine_override)
        print(f"Override: stage3_refine_max_factor={value!r} "
              f"(checkpoint was trained with {decoder_config.get('stage3_refine_max_factor')!r})")
        decoder_config["stage3_refine_max_factor_trained"] = decoder_config.get("stage3_refine_max_factor")
        decoder_config["stage3_refine_max_factor"] = value
        model_kwargs["stage3_refine_max_factor"] = value
    print(
        "Decoder mode | "
        + " | ".join(f"{k}={v}" for k, v in decoder_config.items())
    )
    model = build_model(
        backbone_device, head_device, model_kwargs=model_kwargs
    )
    if not TEMPORAL_CONCEPTS_ON:
        temporal_cache = None
    elif pad_start:
        temporal_cache = PaddedStartTemporalFlowCache(
            model_kwargs["temporal_cache_dir"], model,
            flow_backend=pad_flow_backend, gpu=EVALUATION_GPU_ID,
        )
    else:
        temporal_cache = train_cfg.TemporalFlowCache(model_kwargs["temporal_cache_dir"], model)

    # Same pre-batch bank checks as train.py.
    train_cfg._verify_stage4_patch_cluster_bank(model)

    train_cfg._load_model_checkpoint(model, checkpoint, checkpoint_path)
    train_cfg._verify_patch_cluster_checkpoint_metadata(
        model,
        checkpoint,
        is_resume=False,
        checkpoint_path=checkpoint_path,
    )
    print(f"Evaluating with top_k={model.concept_creations['stage4'].top_k}")
    if coarse_map_eval != "none":
        print(
            f"Scoring: final predicted saliency map pooled to the {coarse_map_eval} gate grid "
            f"(last frame, average pool, bilinear upsample, "
            f"Gaussian blur sigma={STAGE_MAP_BLUR_SIGMA:g} x width, min-max)"
        )
    elif stage_map_eval == "final":
        print("Scoring: final predicted saliency map")
    else:
        what = (
            f"stage-4 {SOURCE_MAPS[stage_map_eval]} priority map {stage_map_eval}, unweighted"
            if stage_map_eval in SOURCE_MAPS else f"{stage_map_eval} gate map"
        )
        print(
            f"Scoring: {what} (last frame, bilinear upsample, "
            f"Gaussian blur sigma={STAGE_MAP_BLUR_SIGMA:g} x width, min-max)"
        )
    if ablation != ("none",):
        if ablation[0] in GATE_INTERVENTIONS:
            what = f"{ablation[0]} gate"
        else:
            parts = []
            if _score_part(ablation):
                parts.append("score terms zeroed: " + ", ".join(
                    {"unary": "unary score", "context": "contextual score (lambda = 0)",
                     "activation": "activation term (log a)"}[SCORE_ABLATIONS[name]]
                    for name in _score_part(ablation)
                ))
            if _source_part(ablation):
                parts.append(
                    f"sources removed: {', '.join(_source_part(ablation))} "
                    f"(their source-weight MLP input {ablated_source_summaries})"
                )
            what = "; ".join(parts)
        print(f"Gate ablation at {', '.join(ablation_stages)}: {what}")

    val_loader, val_dataset = build_val_loader(pad_start=pad_start)
    padded_windows = sum(1 for _, start in val_dataset.windows if start < 0)
    print(
        f"Frames scored: {'every frame (padded start, TMFI-Net protocol)' if pad_start else 'from frame ' + str(WINDOW_LEN) + ' on'} | "
        f"{padded_windows} padded windows"
    )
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
        with gate_ablation(
            model, ablation, ablation_stages, stage3_point=stage3_ablation_point,
            zero_source_summaries=(ablated_source_summaries == "zeroed"),
        ), evaluate_stage_map(
            model, stage_map_eval
        ), evaluate_coarse_map(
            model, coarse_map_eval
        ):
            val_loss, val_metrics, _ = train_cfg.validate_one_epoch(
                model,
                val_loader,
                device,
                epoch=int(checkpoint.get("epoch", 0)),
                output_dir=output_dir,
                temporal_cache=temporal_cache,
                temporal_split=TEMPORAL_VAL_SPLIT,
            )
    finally:
        train_cfg.MAP_SAVE_INTERVAL = original_map_interval

    results: Dict[str, Any] = {
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "dataset": DATASET,
        "val_dir": VAL_DATASET_DIR,
        "temporal_cluster_dir": TEMPORAL_CLUSTER_DIR if TEMPORAL_CONCEPTS_ON else None,
        "temporal_val_split": TEMPORAL_VAL_SPLIT,
        "num_samples": len(val_dataset),
        "num_windows": len(val_dataset),
        "pad_start": pad_start,
        "padded_windows": padded_windows,
        "padded_windows_flow_computed": (
            getattr(temporal_cache, "computed_windows", 0) if temporal_cache is not None else 0
        ),
        "window_len": WINDOW_LEN,
        "batch_size": BATCH_SIZE,
        "backbone_device": str(backbone_device),
        "head_device": str(head_device),
        "temporal_concepts_on": TEMPORAL_CONCEPTS_ON,
        "decoder_config": decoder_config,
        "stage_map_eval": stage_map_eval,
        "coarse_map_eval": coarse_map_eval,
        "gate_ablation": list(ablation),
        "ablated_source_summaries": (
            ablated_source_summaries if _source_part(ablation) else None
        ),
        "ablation_stages": list(ablation_stages) if ablation != ("none",) else [],
        "stage3_refine_max_factor_applied": model.stage3_refine_max_factor,
        "stage3_ablation_point": (
            stage3_ablation_point
            if model.stage3_refine_max_factor is not None
            and "stage3" in ablation_stages
            and ablation[0] in ("uniform", "shuffle")
            else None
        ),
        "gate_ablation_check": copy.deepcopy(GATE_ABLATION_CHECK) or None,
        "source_map_check": dict(SOURCE_MAP_CHECK) or None,
        "stage_map_postprocess": (
            None if stage_map_eval == "final" and coarse_map_eval == "none" else {
                "frame": "last",
                "pool": (
                    f"final map average-pooled to the {coarse_map_eval} gate grid"
                    if coarse_map_eval != "none" else None
                ),
                "upsample": "bilinear",
                "blur_sigma_fraction_of_width": STAGE_MAP_BLUR_SIGMA,
                "normalise": "per-sample min-max to [0, 1]",
                "loss_note": "mean_loss is the training loss on the scored map",
            }
        ),
        "mean_loss": float(val_loss),
        "metrics": val_metrics or {},
        "checkpoint_epoch": checkpoint.get("epoch"),
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }

    os.makedirs(output_dir, exist_ok=True)  # may have been deleted during the run
    results_path = os.path.join(output_dir, "evaluation_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nEvaluation complete ({run_name}).")
    print(f"  Mean val loss: {val_loss:.6f}")
    if val_metrics is not None:
        print(
            "  Val metrics   | "
            f"CC: {val_metrics['CC']:.4f} | "
            f"SIM: {val_metrics['SIM']:.4f} | "
            f"AUC: {val_metrics['AUC']:.4f} | "
            # f"sAUC: {val_metrics['sAUC']:.4f} | "
            f"NSS: {val_metrics['NSS']:.4f}"
        )
    if pad_start and temporal_cache is not None:
        print(f"  Padded windows with flow computed here: {temporal_cache.computed_windows}")
    print(f"  Saved results: {results_path}")

    return results


# --ablation_table rows: (label, --gate_ablation value). Every row runs at all gated
# stages; the contextual score is zeroed only where it exists (stages 3, 4).
U, C, A = "unary_saliency", "contextual_saliency", "activation"
ABLATION_TABLE: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Nothing removed", ("none",)),
    ("Contextual score (lambda = 0)", (C,)),
    ("Unary score", (U,)),
    ("Unary + contextual scores", (U, C)),
    ("Activation term (log a)", (A,)),
    ("Unary + activation", (U, A)),
    ("Contextual + activation", (C, A)),
    ("Unary + contextual + activation", (U, C, A)),
    ("Unary + contextual + position", (U, C, "position")),
    ("Unary + contextual + activation + position", (U, C, A, "position")),
    ("Uniform gate (no spatial information)", ("uniform",)),
)
TABLE_METRICS = ("CC", "SIM", "AUC", "NSS")


def run_ablation_table(args: argparse.Namespace) -> Dict[str, Any]:
    """Run every ABLATION_TABLE row on one checkpoint and write the table."""
    if args.stage_map_eval in SOURCE_MAPS:
        raise ValueError("--ablation_table cannot be combined with --stage_map_eval M_*.")
    if args.coarse_map_eval != "none":
        raise ValueError("--ablation_table cannot be combined with --coarse_map_eval.")
    if args.gate_ablation != ("none",):
        raise ValueError("--ablation_table sets the ablations itself; drop --gate_ablation.")
    import gc

    rows = []
    for index, (label, ablation) in enumerate(ABLATION_TABLE, start=1):
        print(f"\n===== Ablation table row {index}/{len(ABLATION_TABLE)}: {label} =====")
        results = evaluate_checkpoint(
            args.checkpoint,
            bank_source_arg=args.bank_source,
            stage_map_eval=args.stage_map_eval,
            ablation=ablation,
            ablation_stages=ALL_GATED_STAGES,
            stage3_refine_override=args.stage3_refine_max_factor,
            pad_start=args.pad_start,
            pad_flow_backend=args.pad_flow_backend,
            stage3_ablation_point=args.stage3_ablation_point,
            ablated_source_summaries=args.ablated_source_summaries,
        )
        metrics = results.get("metrics") or {}
        rows.append({
            "row": index,
            "label": label,
            "gate_ablation": list(ablation),
            "metrics": {name: metrics.get(name) for name in TABLE_METRICS},
            "num_windows": results.get("num_windows"),
            "gate_ablation_check": results.get("gate_ablation_check"),
        })
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    reference = rows[0]["metrics"]
    for row in rows:
        row["change_vs_row1_percent"] = {
            name: (
                None if row["metrics"][name] is None or not reference.get(name)
                else 100.0 * (row["metrics"][name] / reference[name] - 1.0)
            )
            for name in TABLE_METRICS
        }

    name = "ablation_table" + ("" if args.stage_map_eval == "final" else f"__{args.stage_map_eval}")
    name += "__padstart" if args.pad_start else ""
    out_dir = os.path.join(OUTPUT_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    table = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "dataset": DATASET,
        "scored_map": args.stage_map_eval,
        "ablation_stages": list(ALL_GATED_STAGES),
        "ablated_source_summaries": args.ablated_source_summaries,
        "pad_start": args.pad_start,
        "rows": rows,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(out_dir, "ablation_table.json"), "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2)

    def fmt(value, pct=False):
        if value is None:
            return "—"
        return f"{value:+.1f}%" if pct else f"{value:.4f}"

    header = "| Row | Removed | " + " | ".join(TABLE_METRICS) + " | " + " | ".join(
        f"{m} change" for m in TABLE_METRICS) + " |"
    lines = [
        f"Ablation table: {DATASET}, {args.stage_map_eval} map, all gated stages, "
        f"{rows[0]['num_windows']} windows{', padded start' if args.pad_start else ''}.",
        "Changes are relative to row 1.",
        "",
        header,
        "|" + "---|" * (2 + 2 * len(TABLE_METRICS)),
    ]
    for row in rows:
        values = [fmt(row["metrics"][m]) for m in TABLE_METRICS]
        changes = [
            "—" if row["row"] == 1 else fmt(row["change_vs_row1_percent"][m], pct=True)
            for m in TABLE_METRICS
        ]
        lines.append(f"| {row['row']} | {row['label']} | " + " | ".join(values + changes) + " |")
    markdown = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "ablation_table.md"), "w", encoding="utf-8") as f:
        f.write(markdown)
    print("\n" + markdown)
    print(f"Saved: {out_dir}/ablation_table.json and ablation_table.md")
    return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--dataset",
        choices=train_cfg.SUPPORTED_DATASETS,
        default=train_cfg.DEFAULT_DATASET,
        help=(
            "dhf1k: DHF1K val and caches. ucfsports: ucfsports/testing with the "
            "ucfsports caches and the DHF1K cluster banks. "
            f"Default: {train_cfg.DEFAULT_DATASET}."
        ),
    )
    parser.add_argument(
        "--bank-source",
        choices=train_cfg.BANK_SOURCES,
        default="dataset",
        help=(
            "Cluster banks for the model: dhf1k or the dataset's own. Default: the "
            "banks recorded in the checkpoint (dhf1k for older checkpoints)."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default=CHECKPOINT_PATH,
        help=f"Checkpoint to evaluate. Default: {CHECKPOINT_PATH}",
    )
    parser.add_argument(
        "--temporal-cache-dir",
        default=None,
        help="Optical-flow cache folder. Default: the one recorded in the checkpoint if it "
             "still exists, else the dataset's default folder.",
    )
    parser.add_argument(
        "--stage_map_eval",
        choices=STAGE_MAP_CHOICES,
        default="final",
        help="Which map to score: the final prediction, the post-processed "
             "stage3 / stage4 gate map, or one source's stage-4 priority map "
             "M_vis / M_tmp / M_pos (default: final).",
    )
    parser.add_argument(
        "--coarse_map_eval",
        choices=COARSE_MAP_CHOICES,
        default="none",
        help="Resolution control: score the final map average-pooled to the "
             "stage3 / stage4 gate grid (7 x 12 at stage 4) and post-processed "
             "like a gate map. Use with --stage_map_eval final (default: none).",
    )
    parser.add_argument(
        "--gate_ablation",
        type=_parse_gate_ablation,
        default=("none",),
        help="Gate intervention: none, uniform, shuffle; a comma list of score terms "
             "to zero (unary_saliency, contextual_saliency = lambda 0, activation = "
             "log a), e.g. unary_saliency,contextual_saliency; or a comma list of "
             "sources to remove (visual, temporal, position). Default: none.",
    )
    parser.add_argument(
        "--ablated_source_summaries",
        choices=("zeroed", "kept"),
        default="zeroed",
        help="When a gate source is removed: zero its input to the source-weight MLP "
             "too (zeroed, default; a complete removal), or keep it (kept; the "
             "behaviour of runs before 22 Dec 2026, where only its weight is masked).",
    )
    parser.add_argument(
        "--ablation_table",
        action="store_true",
        help="Run the whole score-ablation table (7 rows, all gated stages) and "
             "write ablation_table.json / .md. Combine with --dataset, --checkpoint, "
             "--pad-start or --stage_map_eval stage3|stage4 as usual.",
    )
    parser.add_argument(
        "--ablation_stages",
        type=_parse_stages,
        default=("stage4",),
        help="Decoder stages the ablation applies to: a comma list of stage1..stage4, "
             "or all (default: stage4). contextual_saliency takes stage3 / stage4 only.",
    )
    parser.add_argument(
        "--pad-start",
        action="store_true",
        help=(
            "Score every frame like TMFI-Net: windows may start before frame 0, "
            "padded with the first frame; their optical flow is computed here."
        ),
    )
    parser.add_argument(
        "--pad-flow-backend",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help=(
            "Flow estimator for padded windows. auto: CUDA Farneback if the cache "
            "records it, else the bank's CPU estimator."
        ),
    )
    parser.add_argument(
        "--stage3_ablation_point",
        choices=STAGE3_ABLATION_POINTS,
        default="before_bound",
        help=(
            "With the bounded stage-3 refinement on: apply stage-3 uniform/shuffle "
            "to stage 3's own gate before the bound (default; the bound is applied "
            "again), or to the applied gate after it."
        ),
    )
    parser.add_argument(
        "--stage3_refine_max_factor",
        default=None,
        help="Override the checkpoint's stage3_refine_max_factor at test time "
             "(a number > 1, or 'none'). Default: use the checkpoint's own setting.",
    )
    return parser.parse_args()


def main() -> None:
    global TEMPORAL_CACHE_OVERRIDE
    args = parse_args()
    TEMPORAL_CACHE_OVERRIDE = args.temporal_cache_dir
    configure_dataset(args.dataset, args.bank_source or train_cfg.DEFAULT_BANK_SOURCE)
    if args.ablation_table:
        run_ablation_table(args)
        return
    evaluate_checkpoint(
        args.checkpoint,
        bank_source_arg=args.bank_source,
        stage_map_eval=args.stage_map_eval,
        ablation=args.gate_ablation,
        ablation_stages=args.ablation_stages,
        stage3_refine_override=args.stage3_refine_max_factor,
        pad_start=args.pad_start,
        pad_flow_backend=args.pad_flow_backend,
        stage3_ablation_point=args.stage3_ablation_point,
        coarse_map_eval=args.coarse_map_eval,
        ablated_source_summaries=args.ablated_source_summaries,
    )


if __name__ == "__main__":
    main()
