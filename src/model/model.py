"""Explainable video saliency model, prototypes, decoder, and diagnostics.

Loss calculations stay in the existing losses.py. Frozen reference-backbone
caching and provenance live in backbone_feature_cache.py; its public helpers
are re-exported here to preserve existing training and clustering imports.
The custom Video Swin backbone remains an external dependency.

Optional temporal_cache_dir enables one stage-4 optical-flow concept bank.
Stage3/4 priority tokens concatenate visual and temporal prototype evidence.
Only the visual concept volume enters FiLM. Temporal inputs and labels come
from cache_optical_flow.py; the learned temporal encoder runs every forward.

Backbone stage features feed the concept modules and decoder directly. The
optional temporal feature infusion branch has been removed. Legacy constructor
options for that branch are accepted only for disabled configurations; loading
old model checkpoints discards only temporal_feature_infusers.* weights.

strict_gated_decoder=True makes the prototype gates the only route to the
final map: every gate is a full gate (strength 1.0), and every decoder stage
after the first uses only the previous stage's gated last frame (no fresh
backbone features, no ungated earlier frames). Parameters are unchanged, so
existing checkpoints load, but behaviour changes and the model needs training.

mask_only_decoder=True (implies strict_gated_decoder) also removes backbone
content and temporal context from the first decode stage: that stage sees only
the last frame, and its content is a learned embedding of its own prototype
gate map. Everything after it is learned upsampling plus the finer gates. The
backbone still produces the patch features that the prototype activations,
and therefore the gates, are computed from.

source_weighted_gate=True (the default) replaces the single slot softmax with per-source gates.
Visual and temporal slots are scored separately (own score heads, no absolute
position in their tokens). An optional learned position prior map (stage 4 by
default) is a third source. Per-patch source weights come from a softmax over
the three sources, using only activation-weighted prototype summaries (never
backbone features). Gate = sum_s weight_s * map_s, normalised to mean 1, so every
patch's gate splits exactly into source shares and then into prototype shares.
The position source can be dropped at random in training, and any source can be
removed at test time with ablate_gate_sources(model, names). Terms of the
concept-token logit z = (unary + lambda * context) / tau + log a can be zeroed at
test time with ablate_score_terms(model, terms, stages).
By default the position prior starts from the dataset centre bias
(position_prior_init="center_bias": mean DHF1K training saliency on the stage-4
grid, computed once and cached; see compute_center_bias_prior).

Older checkpoints trained with the single slot softmax have no source-gate
weights. checkpoint_uses_source_weights() / resolve_checkpoint_model_kwargs()
detect them so they are rebuilt with source_weighted_gate=False; loading one
into a source-weighted model raises an explicit error instead of failing on
missing keys. To train a source-weighted model from such a checkpoint, build
the new model and call model.warm_start_from_checkpoint(path): every tensor
whose shape still matches is copied, the new gate layers start fresh, and the
concept modules are frozen by default (unfreeze_concept_modules() for the
fine-tuning phase). summarize_source_weights() gives per-source means to log.

enable_stage3_dependency_loss(max_factor) (fine-tune only; off by default) makes
the model return stage3_dependency_loss while training: a penalty on stage-3 gate
cells that move more than max_factor away from the stage-4 gate cell covering
them, measured on a log scale against the detached stage-4 gate. It adds no
parameters, so it changes nothing unless switched on; train.py switches it on
for --phase finetune and weights it with lambda_stage3_dependency.

stage3_refine_max_factor=F (> 1) makes stage 3 a bounded refinement of stage 4
in the forward pass: G3 = normalise(G4_up * exp(beta * tanh(r / beta))), with
r = log(G3_raw / G4_up), beta = ln F, and G4_up the stage-4 gate copied onto the
stage-3 cells it covers. Stage 3 can then raise or lower a cell by at most F
relative to stage 4 (before the mean-1 normalisation). It has no parameters;
None or 1 switches it off (stage 3 independent, as before). set_stage3_refine_max_factor()
changes it on a built model.

context_mode="relative" makes the contextual score scene-specific:
    context = how a concept compares with the frame's other activated concepts
              - how it usually compares
The "usual result" is one number per prototype, estimated jointly with the frame
average, so a fixed score per concept (which only repeats the unary score) cancels
exactly. It needs no loss. See DecoderBlock._relative_context. "raw" (the default)
is the earlier score, for existing checkpoints. Changing the mode needs training.

context_mode="duel" scores concepts only by comparing them (stages 3 and 4). Every
pair of a source's prototypes gets one margin, the same in every frame:
    d_nm = 2 (s_n - s_m) + matchup_nm,   g_nm = tanh(d_nm / 2)  in (-1, 1)
(s = general strength; matchup lets B beat A although A is stronger overall), and
    unary_n   = sum_m typical_share_m * g_nm                 (typical opponents)
    context_n = sum_m (frame_share_m - typical_share_m) * g_nm   (this frame's)
    z = (unary + context) / tau + log a                      (no lambda)
so unary + context is the concept's mean duel result against the frame, and there
is no score that bypasses the duels. While training with saliency maps the model
returns duel_loss (the more salient concept of a frame should win its duels); the
caller must add it to the total loss. See DecoderBlock._duel_scores and duel_loss.
It also returns context_loss: the SAME prototype should get a higher contextual score
in the frame where its patches are more salient. Pairs are formed between the current
frames and a memory of recent training frames (see context_loss); the memory is not
saved in checkpoints.

context_mode="neighborhood" has no arena. Concepts are not compared with each other;
the contextual score reads the concepts in the patches AROUND a patch (stages 3 and 4):
    unary_n   = MLP(prototype n)                       same in every frame and place
    e_i       = sum_j a_j (unary_j - typical_j)         the surroundings, one number
    context_i = b_n * e_i
    z = (unary + context) / tau + log a                (no lambda)
j runs over every concept slot with ANOTHER prototype in the patches around patch i
(stage 4: 1 patch away, stage 3: up to 2). Where j lies relative to patch i does not
matter: every neighbour counts with the same weight b_n. a_j: activation share of slot j in
its own patch. typical_j: mean unary score at j's place of the frame, so centre bias
cancels. b_n: one signed number, how strongly concept n reacts to salient surroundings,
from an MLP on the prototype; it starts at 0. Because e_i is a sum,
every neighbour's contribution, b_n a_j (unary_j - typical_j), can be reported exactly. The unary scores inside the context
are detached: a unary score keeps meaning "how salient is this concept". While training
with saliency maps the model returns context_loss (see neighborhood_loss);
context_accuracy also in validation. See DecoderBlock._neighborhood_scores.

detach_decoder_concept_inputs=True gives the decoder detached copies of the concept
modules' outputs (activations, prototypes, concept representation, temporal
evidence). Saliency gradients then cannot reshape the prototype assignments; only
the concept losses train them. Needs use_shared_concept_activations=True.
freeze_prototype_projections=True freezes concept_proto_proj / temporal_proto_proj
at an orthogonal initialisation. compute_projection_isometry=True makes the model
return projection_isometry_loss (cosine geometry of projected prototypes versus the
bank), weighted in losses.compute_total_loss by lambda_projection_isometry.
"""

from __future__ import annotations
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from model.backbones.video_swin_custom import VideoSwinTransformer

if __package__:
    from .losses import (
        VisualConceptLossMixin,
        TemporalConceptLossMixin,
        prepare_saliency_sequence,
    )
else:
    from losses import (
        VisualConceptLossMixin,
        TemporalConceptLossMixin,
        prepare_saliency_sequence,
    )


# ---------------------------------------------------------------------------
# Dataset selection (--dataset dhf1k | ucfsports in train.py / evaluation.py).
# DHF1K paths are the reference; ucfsports paths are derived from them by
# swapping the "dhf1k" directory for "ucfsports" and the split folders
# train/val for training/testing. Temporal window caches store split LABELS,
# not folder names: cache_optical_flow.py writes ucfsports as train/test.
# ---------------------------------------------------------------------------
SUPPORTED_DATASETS = ("dhf1k", "ucfsports")
DEFAULT_DATASET = "dhf1k"
_DATASET_DIR_NAMES = {"dhf1k": "dhf1k", "ucfsports": "ucfsports"}
_DATASET_SPLIT_DIRS = {
    "dhf1k": {"train": "train", "val": "val"},
    "ucfsports": {"train": "training", "val": "testing"},
}
# Split labels stored in the optical-flow window cache index (windows.split).
TEMPORAL_SPLIT_LABELS = {
    "dhf1k": {"train": "train", "val": "val"},
    "ucfsports": {"train": "train", "val": "test"},
}


def _check_dataset(dataset: str) -> str:
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unknown dataset {dataset!r}; expected one of {SUPPORTED_DATASETS}."
        )
    return dataset


def dataset_path(dhf1k_path: Union[str, os.PathLike], dataset: str) -> str:
    """Map a DHF1K path to the same location for ``dataset``.

    Path components equal to "dhf1k" become the dataset folder, and split
    folders "train"/"val" become that dataset's split folders. Other parts are
    unchanged, so dhf1k returns the input path as-is.
    """
    _check_dataset(dataset)
    path = str(dhf1k_path)
    if dataset == "dhf1k":
        return path
    split_dirs = {
        _DATASET_SPLIT_DIRS["dhf1k"][s]: _DATASET_SPLIT_DIRS[dataset][s]
        for s in ("train", "val")
    }
    parts = list(Path(path).parts)
    if "dhf1k" not in parts:
        raise ValueError(f"Expected a DHF1K path containing a 'dhf1k' folder: {path}")
    mapped = [
        _DATASET_DIR_NAMES[dataset]
        if part == "dhf1k"
        else split_dirs.get(part, part)
        for part in parts
    ]
    return str(Path(*mapped))


def temporal_bank_cluster_count(cluster_dir: Union[str, os.PathLike]) -> int:
    """Number of fixed temporal clusters recorded in a flow-only bank manifest."""
    manifest_path = Path(cluster_dir).expanduser() / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Temporal cluster bank manifest not found: {manifest_path}. "
            "Build the bank with form_temporal_clusters.py or pass "
            "--temporal-cluster-dir / --temporal-expected-clusters."
        )
    manifest = json.loads(manifest_path.read_text())
    count = manifest.get("num_prototypes")
    if not isinstance(count, int) or count < 1:
        raise ValueError(f"Temporal bank manifest has no valid num_prototypes: {manifest_path}")
    return count


# State-dict entries tied to a cluster bank. Loading a checkpoint into a model built
# on another bank must skip them: they index that checkpoint's clusters.
_TEMPORAL_BANK_STATE_PREFIX = "temporal_concept_creation."
_TEMPORAL_BANK_STATE_NAMES = (
    "temporal_concepts",
    "reference_flow_hist",
    "reference_magnitude",
    "reference_compact",
    "reference_global_motion",
    "reference_role",
    "reference_inputs",
    "distance_weights",
    "_extra_state",
)


def is_bank_tied_state_key(key: str, *, include_unbanked_prototypes: bool = False) -> bool:
    """True for prototypes/buffers that belong to a specific cluster bank.

    Always: stage-4 visual prototypes, temporal prototypes, temporal reference
    buffers, the temporal bank identity, the concept co-occurrence tables of
    context_mode="relative" and the typical shares of context_mode="duel" and
    "neighborhood". With
    include_unbanked_prototypes,
    also the stage 1-3 visual prototypes (not tied to a bank, but prototypes).
    """
    if key == "concept_creations.stage4.visual_concepts":
        return True
    # Which concepts occur together is a property of the dataset and its banks.
    if (
        ".context_cooccurrence_" in key
        or ".duel_share_" in key
        or ".place_share_" in key
        or key.endswith(".context_updates")
    ):
        return True
    if key.startswith(_TEMPORAL_BANK_STATE_PREFIX) and key[
        len(_TEMPORAL_BANK_STATE_PREFIX):
    ] in _TEMPORAL_BANK_STATE_NAMES:
        return True
    if include_unbanked_prototypes and key in {
        f"concept_creations.{stage}.visual_concepts" for stage in ("stage1", "stage2", "stage3")
    }:
        return True
    return False


def visual_bank_cluster_count(cluster_dir: Union[str, os.PathLike]) -> int:
    """Number of clusters recorded in a fixed stage-4 patch-cluster bank manifest."""
    manifest_path = Path(cluster_dir).expanduser() / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Visual cluster bank manifest not found: {manifest_path}. "
            "Build it with form_patch_clusters.py or pass --visual-cluster-dir."
        )
    manifest = json.loads(manifest_path.read_text())
    count = manifest.get("num_prototypes")
    if not isinstance(count, int) or count < 1 or manifest.get("status") not in (None, "complete"):
        raise ValueError(f"Visual bank manifest is incomplete or has no num_prototypes: {manifest_path}")
    return count


# Cache helpers remain importable from model.model for existing callers.
if __package__:
    from .backbone_feature_cache import (
        CACHE_ROOT as CACHE_ROOT,
        DEFAULT_REFERENCE_CHECKPOINT as DEFAULT_REFERENCE_CHECKPOINT,
        SCHEMA as SCHEMA,
        SCHEMA_VERSION as SCHEMA_VERSION,
        LEGACY_ENTRY_VERSION as LEGACY_ENTRY_VERSION,
        STAGES as STAGES,
        STAGE_CHANNELS as STAGE_CHANNELS,
        DEFAULT_RESIZE_TO as DEFAULT_RESIZE_TO,
        DEFAULT_MEAN as DEFAULT_MEAN,
        DEFAULT_STD as DEFAULT_STD,
        LEGACY_FEATURES_REFERENCE_SHA256 as LEGACY_FEATURES_REFERENCE_SHA256,
        ensure_cache_root as ensure_cache_root,
        sha256_file as sha256_file,
        fingerprint_state_dict as fingerprint_state_dict,
        REFERENCE_FEATURE_PROVENANCE_SCHEMA as REFERENCE_FEATURE_PROVENANCE_SCHEMA,
        extract_backbone_state_dict_from_checkpoint as extract_backbone_state_dict_from_checkpoint,
        backbone_fingerprint_from_checkpoint as backbone_fingerprint_from_checkpoint,
        build_reference_feature_provenance as build_reference_feature_provenance,
        provenance_from_cache as provenance_from_cache,
        compare_reference_feature_provenance as compare_reference_feature_provenance,
        fingerprint_rgb_clip as fingerprint_rgb_clip,
        fingerprint_identity_payload as fingerprint_identity_payload,
        preprocess_config as preprocess_config,
        SampleIdentity as SampleIdentity,
        build_reference_backbone as build_reference_backbone,
        FrozenBackboneFeatureCache as FrozenBackboneFeatureCache,
        make_identity_from_loader_sample as make_identity_from_loader_sample,
    )
else:
    from backbone_feature_cache import (
        CACHE_ROOT as CACHE_ROOT,
        DEFAULT_REFERENCE_CHECKPOINT as DEFAULT_REFERENCE_CHECKPOINT,
        SCHEMA as SCHEMA,
        SCHEMA_VERSION as SCHEMA_VERSION,
        LEGACY_ENTRY_VERSION as LEGACY_ENTRY_VERSION,
        STAGES as STAGES,
        STAGE_CHANNELS as STAGE_CHANNELS,
        DEFAULT_RESIZE_TO as DEFAULT_RESIZE_TO,
        DEFAULT_MEAN as DEFAULT_MEAN,
        DEFAULT_STD as DEFAULT_STD,
        LEGACY_FEATURES_REFERENCE_SHA256 as LEGACY_FEATURES_REFERENCE_SHA256,
        ensure_cache_root as ensure_cache_root,
        sha256_file as sha256_file,
        fingerprint_state_dict as fingerprint_state_dict,
        REFERENCE_FEATURE_PROVENANCE_SCHEMA as REFERENCE_FEATURE_PROVENANCE_SCHEMA,
        extract_backbone_state_dict_from_checkpoint as extract_backbone_state_dict_from_checkpoint,
        backbone_fingerprint_from_checkpoint as backbone_fingerprint_from_checkpoint,
        build_reference_feature_provenance as build_reference_feature_provenance,
        provenance_from_cache as provenance_from_cache,
        compare_reference_feature_provenance as compare_reference_feature_provenance,
        fingerprint_rgb_clip as fingerprint_rgb_clip,
        fingerprint_identity_payload as fingerprint_identity_payload,
        preprocess_config as preprocess_config,
        SampleIdentity as SampleIdentity,
        build_reference_backbone as build_reference_backbone,
        FrozenBackboneFeatureCache as FrozenBackboneFeatureCache,
        make_identity_from_loader_sample as make_identity_from_loader_sample,
    )


# Fixed cached flow inputs and the stage-4 temporal concept bank.

_TEMPORAL_INPUT_FIELDS = (
    "encoder_inputs",
    "flow_hist",
    "magnitude",
    "compact",
    "global_motion",
    "flow_valid",
    "role",
    "cluster_ids",
    "temporal_train_mask",
)


def pack_temporal_flow_batch(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate load_cached_window() results in the SAME order as RGB clips.

    Call in the dataloader collate function. Each RGB augmentation must match
    its cached view. Learned embeddings and cluster IDs are never encoder inputs.
    """
    if not items:
        raise ValueError("Cannot collate an empty optical-flow batch.")
    return {
        **{
            name: torch.stack([torch.as_tensor(item[name]) for item in items])
            for name in _TEMPORAL_INPUT_FIELDS
        },
        "metadata": [item["metadata"] for item in items],
    }


class TemporalConceptCreation(TemporalConceptLossMixin, nn.Module):
    """One learned prototype per immutable flow cluster, only matched at stage 4.

    cache_dir is the namespaced directory containing index.sqlite, manifest.json
    and bank_references.npz produced by cache_optical_flow.py. The encoder runs
    live on fixed descriptors. No RGB flow estimation or feature FiLM occurs here.
    """

    def __init__(
        self,
        cache_dir: str,
        concept_dim: int = 256,
        hidden_dim: int = 512,
        top_k: int = 9,
        expected_clusters: int = 131,
        temperature: float = 0.07,
        entropy_weight: float = 0.01,
        usage_weight: float = 0.02,
        saliency_align_weight: float = 0.05,
        use_saliency_alignment: bool = True,
        loss_weights: Optional[Dict[str, float]] = None,
        diversity_margin: float = 0.2,
    ):
        super().__init__()
        if top_k < 1 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(
                "Temporal top_k and assignment temperature must be positive."
            )
        directory = Path(cache_dir).expanduser()
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest.get("schema") != "optical_flow_training_inputs_v1":
            raise ValueError(
                "temporal_cache_dir must be a namespaced optical-flow training cache."
            )
        self.contract = manifest["contract"]
        contract = self.contract
        if contract["bank_format"] != "fixed_stage4_temporal_clusters_v2_flow_only":
            raise ValueError("A flow-only fixed temporal bank is required.")
        reference_file = directory / "bank_references.npz"
        reference_sha = hashlib.sha256(reference_file.read_bytes()).hexdigest()
        if reference_sha != contract["bank_reference_sha256"]:
            raise ValueError("Temporal bank reference fingerprint mismatch.")
        with np.load(reference_file, allow_pickle=False) as archive:
            refs = {name: archive[name] for name in archive.files}
        self.num_concepts = int(contract["num_prototypes"])
        if self.num_concepts != expected_clusters or not np.array_equal(
            refs["prototype_ids"], np.arange(self.num_concepts)
        ):
            raise ValueError(
                f"Expected {expected_clusters} fixed temporal clusters, found {self.num_concepts}."
            )
        self.bank_identity = contract["bank_identity"]
        self.grid_hw = tuple(contract["grid_hw"])
        self.canvas_hw = tuple(contract["canvas_hw"])
        self.flow_gaps = list(contract["flow_frame_gaps"])
        self.concept_dim = int(concept_dim)
        self.top_k = min(int(top_k), self.num_concepts)
        self.temperature = float(temperature)
        self.entropy_weight = float(entropy_weight)
        self.usage_weight = float(usage_weight)
        self.saliency_align_weight = float(saliency_align_weight)
        self.use_saliency_alignment = bool(use_saliency_alignment)
        self.diversity_margin = float(diversity_margin)
        self.loss_weights = dict(self.DEFAULT_TEMPORAL_LOSS_WEIGHTS)
        if loss_weights:
            unknown = set(loss_weights) - set(self.loss_weights)
            if unknown:
                raise ValueError(f"Unknown temporal loss weights: {sorted(unknown)}")
            self.loss_weights.update(loss_weights)
        if any(
            not math.isfinite(v) or v < 0
            for v in (
                *self.loss_weights.values(),
                entropy_weight,
                usage_weight,
                saliency_align_weight,
            )
        ):
            raise ValueError("Temporal loss weights must be finite and nonnegative.")
        self.metric = contract["descriptor"]["histogram_metric"]
        for name in ("flow_hist", "magnitude", "compact", "global_motion", "role"):
            self.register_buffer(
                "reference_" + name, torch.from_numpy(refs[name].copy())
            )
        self.register_buffer(
            "distance_weights", torch.as_tensor(refs["weights"], dtype=torch.float32)
        )
        # Same fixed encoder-input layout as cache_optical_flow.merge_pairs().
        columns = []
        for name, width in contract["encoder_input_components"]:
            value = (
                refs["magnitude"][:, :1]
                if name == "normalized_flow_magnitude"
                else (
                    refs["magnitude"][:, 1:2]
                    if name == "normalized_cross_gap_std"
                    else refs[name]
                )
            )
            value = np.asarray(value, np.float32).reshape(self.num_concepts, int(width))
            columns.append(value)
        reference_inputs = np.concatenate(columns, axis=1)
        if not np.isfinite(reference_inputs).all():
            raise ValueError("Temporal references contain nonfinite encoder inputs.")
        self.register_buffer(
            "reference_inputs", torch.from_numpy(reference_inputs.copy())
        )
        self.input_dim = reference_inputs.shape[1]
        self.temporal_encoder = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, concept_dim),
            nn.LayerNorm(concept_dim),
        )
        with torch.no_grad():
            initial = F.normalize(self.temporal_encoder(self.reference_inputs), dim=-1)
        self.temporal_concepts = nn.Parameter(initial.clone())
        self.temporal_saliency_head = nn.Sequential(
            nn.Linear(2 * concept_dim + 2, max(hidden_dim // 2, 1)),
            nn.GELU(),
            nn.Linear(max(hidden_dim // 2, 1), 1),
        )

    def get_extra_state(self) -> Dict[str, Any]:
        return {"bank_identity": self.bank_identity}

    @torch.no_grad()
    def reinitialize_concepts_from_references(self) -> None:
        """Set temporal_concepts to the encoded bank references, as at construction,
        but with the current (e.g. checkpoint-loaded) temporal encoder."""
        was_training = self.temporal_encoder.training
        self.temporal_encoder.eval()
        encoded = F.normalize(
            self.temporal_encoder(
                self.reference_inputs.to(self.temporal_concepts.device)
            ),
            dim=-1,
        )
        self.temporal_encoder.train(was_training)
        self.temporal_concepts.copy_(encoded.to(self.temporal_concepts.dtype))

    def set_extra_state(self, state: Dict[str, Any]) -> None:
        if state.get("bank_identity") != self.bank_identity:
            raise RuntimeError(
                "Checkpoint temporal cluster identity differs from the configured bank."
            )

    def _prepare_batch(self, batch, B, H, W, input_window_len, canvas_hw):
        if not isinstance(batch, dict):
            raise ValueError(
                "Temporal concepts require cached_optical_flow=pack_temporal_flow_batch(items)."
            )
        if (H, W) != self.grid_hw or tuple(canvas_hw) != self.canvas_hw:
            raise ValueError(
                "Cached temporal grid/canvas must match stage 4 and the resized RGB input; descriptors cannot be interpolated."
            )
        metadata = batch.get("metadata")
        if not isinstance(metadata, (list, tuple)) or len(metadata) != B:
            raise ValueError(
                "Optical-flow metadata must contain one cache item per RGB clip."
            )
        for meta in metadata:
            if (
                meta["bank_identity"] != self.bank_identity
                or tuple(meta["grid_hw"]) != self.grid_hw
                or tuple(meta["canvas_hw"]) != self.canvas_hw
                or list(meta["flow_frame_gaps"]) != self.flow_gaps
                or int(meta["window_len"]) != input_window_len
                or int(meta["target_index"])
                != int(meta["window_start"]) + input_window_len - 1
                or max(self.flow_gaps) >= input_window_len
                or meta["augmentation"] not in ("original", "hflip")
            ):
                raise ValueError(
                    "Cached flow bank, frame interval, augmentation, or window geometry mismatch."
                )
        device = self.temporal_concepts.device
        widths = {
            "encoder_inputs": self.input_dim,
            "flow_hist": 9,
            "magnitude": 2,
            "compact": 3,
            "global_motion": 2,
        }
        result = {}
        for name in _TEMPORAL_INPUT_FIELDS:
            value = batch.get(name)
            if not torch.is_tensor(value) or value.requires_grad:
                raise ValueError(f"Cached {name} must be a detached tensor.")
            shape = (B, H * W, widths[name]) if name in widths else (B, H * W)
            if tuple(value.shape) != shape:
                raise ValueError(
                    f"Cached {name} must have shape {shape}, got {tuple(value.shape)}."
                )
            if name in ("flow_valid", "temporal_train_mask"):
                value = value.to(device=device, dtype=torch.bool, non_blocking=True)
            elif name in ("role", "cluster_ids"):
                if value.is_floating_point():
                    raise ValueError(f"Cached {name} must use integer IDs.")
                value = value.to(device=device, dtype=torch.long, non_blocking=True)
            else:
                value = value.to(device=device, dtype=torch.float32, non_blocking=True)
                if not torch.isfinite(value).all():
                    raise ValueError(f"Nonfinite cached {name}.")
            result[name] = value.flatten(0, 1)
        if ((result["role"] < 0) | (result["role"] > 2)).any():
            raise ValueError("Unknown temporal reliability/motion role.")
        labels = result["cluster_ids"]
        supervised = result["temporal_train_mask"]
        if ((labels < -1) | (labels >= self.num_concepts)).any() or (
            supervised & (labels < 0)
        ).any():
            raise ValueError("Invalid cached temporal cluster targets.")
        if (
            supervised & (self.reference_role[labels.clamp_min(0)] != result["role"])
        ).any():
            raise ValueError(
                "Temporal cluster target has the wrong motion/reliability role."
            )
        return result

    def forward(
        self,
        batch,
        feature_shape,
        input_window_len,
        canvas_hw,
        saliency_maps=None,
        return_losses=True,
    ):
        B, _, window_T, H, W = feature_shape
        fixed = self._prepare_batch(batch, B, H, W, input_window_len, canvas_hw)
        # Cache values remain fixed; the learned encoder and cosine matches stay live.
        q = F.normalize(
            self.temporal_encoder(
                fixed["encoder_inputs"].to(self.temporal_concepts.dtype)
            ),
            dim=-1,
        )
        prototypes = F.normalize(self.temporal_concepts, dim=-1)
        eligible = fixed["role"][:, None] == self.reference_role[None, :]
        valid = fixed["flow_valid"] & eligible.any(dim=-1)
        eligible = eligible & valid[:, None]
        similarity = q.float() @ prototypes.float().T
        logits = (similarity / self.temperature).masked_fill(~eligible, -1e4)
        probs = torch.softmax(logits, dim=-1) * eligible
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        selected_logits, selected = logits.topk(self.top_k, dim=-1)
        selected_valid = eligible.gather(1, selected)
        weights = torch.softmax(selected_logits, dim=-1) * selected_valid
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        activations = torch.zeros_like(probs).scatter(1, selected, weights)
        representation = activations.to(prototypes.dtype) @ prototypes
        fs = {"B": B, "C": self.concept_dim, "T": 1, "H": H, "W": W}
        out = {
            "temporal_prototype_bank": prototypes,
            "active_temporal_prototypes": prototypes[selected].view(
                B, 1, H, W, self.top_k, -1
            ),
            "active_temporal_prototype_indices": selected.view(B, 1, H, W, self.top_k),
            "temporal_validity_mask": selected_valid.view(B, 1, H, W, self.top_k),
            "temporal_topk_weights": weights.view(B, 1, H, W, self.top_k),
            "temporal_patch_embeddings": q,
            "temporal_concept_representation": representation,
            "temporal_assignment_probs": probs,
            "temporal_activations": activations,
            "temporal_concept_logits": logits,
            "temporal_concept_indices": torch.where(valid, logits.argmax(-1), -1),
            "temporal_patch_valid": valid,
            "temporal_metadata": {
                "feature_shape": fs,
                "window_T": window_T,
                "bank_identity": self.bank_identity,
                "flow_frame_gaps": self.flow_gaps,
            },
            "losses": {},
        }
        if return_losses:
            out["losses"] = self._compute_temporal_losses(out, fixed, saliency_maps)
        return out


# End-to-end model


class ExplainableVidSalModel(nn.Module):
    """Explainable video saliency for the last frame in a window."""

    def __init__(
        self,
        backbone_stage: str = "stage2",
        backbone_stages: Optional[Tuple[str, ...]] = (
            "stage1",
            "stage2",
            "stage3",
            "stage4",
        ),
        pretrained_backbone: bool = True,
        freeze_backbone: bool = True,
        backbone_gradient_checkpointing: bool = False,
        backbone_normalize: bool = True,
        input_format: str = "BTCHW",
        resize_to: Union[int, Tuple[int, int]] = (224, 384),
        concept_dim: int = 256,
        num_concepts: int = 32,
        concept_hidden_dim: int = 512,
        saliency_hidden_dim: int = 96,
        top_k: int = 9,
        output_activation: str = "sigmoid",
        return_details: bool = False,
        visual_concept_residual_weight: float = 0.1,
        visual_assignment_mode: str = "straight_through",
        visual_assignment_temperature: float = 0.07,
        visual_entropy_weight: float = 0.01,
        visual_usage_weight: float = 0.02,
        use_visual_saliency_alignment: bool = True,
        visual_saliency_align_weight: float = 0.05,
        allow_eval_concept_losses: bool = False,
        decoder_use_side_logit_fusion: bool = True,
        use_shared_concept_activations: bool = False,
        prototype_spatial_mask_strength: float = 1.0,
        fine_unary_mask_strength: float = 0.6,
        stage2_backbone_fusion_enabled: bool = True,
        strict_gated_decoder: bool = False,
        mask_only_decoder: bool = False,
        source_weighted_gate: bool = True,
        position_prior_stages: Tuple[str, ...] = ("stage4",),
        position_prior_resolution: Tuple[int, int] = (7, 12),
        position_prior_init: Optional[Any] = "center_bias",
        position_source_dropout: float = 0.1,
        detach_decoder_concept_inputs: bool = False,
        freeze_prototype_projections: bool = False,
        compute_projection_isometry: bool = False,
        visual_cluster_dir: Optional[str] = None,
        visual_cluster_max_patches_per_prototype: int = 0,
        visual_cluster_seed: int = 42,
        visual_cluster_expected_checkpoint_sha256: Optional[str] = None,
        visual_anchor_weight: float = 0.0,
        visual_anchor_proto_weight: float = 0.0,
        visual_anchor_pool_per_cluster: int = 32,
        visual_anchor_batch_size: int = 512,
        visual_appearance_patch_size: int = 16,
        temporal_cache_dir: Optional[str] = None,
        temporal_top_k: Optional[int] = None,
        temporal_expected_clusters: int = 131,
        temporal_loss_weights: Optional[Dict[str, float]] = None,
        stage3_refine_max_factor: float = 1.0,
        stage4_num_concepts: Optional[int] = None,
        context_mode: str = "raw",
        **legacy_temporal_options: Any,
    ):
        super().__init__()
        # Small migration shim; no modules/parameters are created for these.
        allowed_legacy_options = {
            "temporal_dim",
            "temporal_dropout",
            "temporal_use_difference",
            "temporal_num_blocks",
            "temporal_mlp_ratio",
            "temporal_residual_gate_init",
            "temporal_enhance_last_only",
        }
        unknown_options = set(legacy_temporal_options) - allowed_legacy_options
        if unknown_options:
            raise TypeError(f"Unexpected model options: {sorted(unknown_options)}")

        if input_format not in ("BTCHW", "BCTHW"):
            raise ValueError("input_format must be 'BTCHW' or 'BCTHW'")
        if backbone_stages is None:
            backbone_stages = (backbone_stage,)
        else:
            backbone_stages = tuple(backbone_stages)
        self.backbone_stages = backbone_stages
        self.input_format = input_format
        self.return_details = return_details
        self._backbone_frozen = freeze_backbone
        self.allow_eval_concept_losses = bool(allow_eval_concept_losses)
        self.visual_cluster_dir = visual_cluster_dir
        self.visual_cluster_max_patches_per_prototype = int(
            visual_cluster_max_patches_per_prototype
        )
        self.visual_cluster_seed = int(visual_cluster_seed)
        self.visual_cluster_expected_checkpoint_sha256 = (
            visual_cluster_expected_checkpoint_sha256
        )
        self.visual_appearance_patch_size = int(visual_appearance_patch_size)
        self.backbone = VideoSwinTransformer(
            pretrained=pretrained_backbone,
            freeze_backbone=freeze_backbone,
            return_stages=self.backbone_stages,
            input_format=input_format,
            output_format="BCTHW",
            resize_to=resize_to,
            normalize=backbone_normalize,
            gradient_checkpointing=backbone_gradient_checkpointing,
        )
        feature_channels = self.backbone.get_feature_channels()
        self.stage_channels = {
            stage: feature_channels[stage] for stage in self.backbone_stages
        }
        self.concept_creations = nn.ModuleDict()
        for stage in self.backbone_stages:
            self.concept_creations[stage] = VisualConceptCreation(
                in_channels=self.stage_channels[stage],
                concept_dim=concept_dim,
                num_concepts=num_concepts,
                # Stage 4's prototypes are tied to the fixed visual cluster bank, so
                # their count follows that bank; stages 1-3 keep num_concepts.
                num_visual_concepts=(
                    int(stage4_num_concepts)
                    if stage == "stage4" and stage4_num_concepts is not None
                    else None
                ),
                hidden_dim=concept_hidden_dim,
                top_k=top_k,
                visual_concept_residual_weight=visual_concept_residual_weight,
                visual_assignment_mode=visual_assignment_mode,
                visual_assignment_temperature=visual_assignment_temperature,
                visual_entropy_weight=visual_entropy_weight,
                visual_usage_weight=visual_usage_weight,
                use_visual_saliency_alignment=use_visual_saliency_alignment,
                visual_saliency_align_weight=visual_saliency_align_weight,
                stage_name=stage,
                visual_appearance_patch_size=self.visual_appearance_patch_size,
                visual_cluster_dir=self.visual_cluster_dir,
                visual_cluster_max_patches_per_prototype=self.visual_cluster_max_patches_per_prototype,
                visual_cluster_seed=self.visual_cluster_seed,
                visual_cluster_expected_checkpoint_sha256=self.visual_cluster_expected_checkpoint_sha256,
                visual_anchor_weight=visual_anchor_weight,
                visual_anchor_proto_weight=visual_anchor_proto_weight,
                visual_anchor_pool_per_cluster=visual_anchor_pool_per_cluster,
                visual_anchor_batch_size=visual_anchor_batch_size,
            )
        if temporal_cache_dir is not None and "stage4" not in self.backbone_stages:
            raise ValueError("The temporal bank requires stage4 backbone features.")
        self.temporal_concept_creation = (
            TemporalConceptCreation(
                cache_dir=temporal_cache_dir,
                concept_dim=concept_dim,
                hidden_dim=concept_hidden_dim,
                top_k=top_k if temporal_top_k is None else temporal_top_k,
                expected_clusters=temporal_expected_clusters,
                temperature=visual_assignment_temperature,
                entropy_weight=visual_entropy_weight,
                usage_weight=visual_usage_weight,
                saliency_align_weight=visual_saliency_align_weight,
                use_saliency_alignment=use_visual_saliency_alignment,
                loss_weights=temporal_loss_weights,
            )
            if temporal_cache_dir is not None
            else None
        )
        self.saliency_prediction = ConceptGatedMultiScaleSaliencyDecoder(
            stage_channels=self.stage_channels,
            concept_dim=concept_dim,
            decoder_channels=saliency_hidden_dim,
            dropout=0.05,
            output_activation=output_activation,
            use_side_logit_fusion=decoder_use_side_logit_fusion,
            use_shared_concept_activations=use_shared_concept_activations,
            prototype_spatial_mask_strength=prototype_spatial_mask_strength,
            fine_unary_mask_strength=fine_unary_mask_strength,
            stage2_backbone_fusion_enabled=stage2_backbone_fusion_enabled,
            strict_gated_decoder=strict_gated_decoder,
            mask_only_decoder=mask_only_decoder,
            source_weighted_gate=source_weighted_gate,
            position_prior_stages=position_prior_stages,
            position_prior_resolution=position_prior_resolution,
            # Only resolved when the position source exists; a checkpoint's own
            # position_prior parameter replaces this initial value on load.
            position_prior_init=(
                _load_position_prior_array(position_prior_init, position_prior_resolution)
                if source_weighted_gate and position_prior_stages
                else None
            ),
            position_source_dropout=position_source_dropout,
            detach_concept_inputs=detach_decoder_concept_inputs,
            freeze_prototype_projections=freeze_prototype_projections,
            temporal_concept_dim=(
                concept_dim if self.temporal_concept_creation is not None else None
            ),
            stage3_refine_max_factor=stage3_refine_max_factor,
            context_mode=context_mode,
            visual_bank_sizes={
                stage: module.num_visual_concepts
                for stage, module in self.concept_creations.items()
            },
            temporal_bank_size=(
                self.temporal_concept_creation.num_concepts
                if self.temporal_concept_creation is not None
                else None
            ),
        )
        self.compute_projection_isometry = bool(compute_projection_isometry)
        self.source_weighted_gate = bool(source_weighted_gate)
        self._concepts_frozen = False
        self._partial_state_load = False
        # Off unless enable_stage3_dependency_loss() is called (fine-tune phase).
        self.stage3_dependency_max_factor: Optional[float] = None
        if freeze_backbone:
            self.freeze_backbone()
        self._backbone_device: Optional[torch.device] = None
        self._head_device: Optional[torch.device] = None

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Preserve strict validation of all retained layers while allowing
        # model weights from the earlier disabled-branch implementation.
        removed_prefix = prefix + "temporal_feature_infusers."
        for key in list(state_dict):
            if key.startswith(removed_prefix):
                del state_dict[key]
        if (
            self.source_weighted_gate
            and not self._partial_state_load
            and any(".source_weight_mlp." in key for key in self.state_dict(prefix=prefix))
            and not any(
                key.startswith(prefix) and ".source_weight_mlp." in key
                for key in state_dict
            )
        ):
            raise RuntimeError(
                "This checkpoint was trained without source-weighted gates "
                "(no source_weight_mlp weights). Rebuild the model with "
                "source_weighted_gate=False to evaluate it (see "
                "resolve_checkpoint_model_kwargs), or call "
                "model.warm_start_from_checkpoint(path) to train a source-weighted "
                "model from it."
            )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def initialize_visual_prototypes_from_bank(self, **kwargs: Any) -> Dict[str, Any]:
        """Initialize stage4 visual prototypes from the fixed cluster bank and warm-start
        the visual encoder (see VisualConceptCreation.initialize_visual_prototypes_from_bank).
        Call once before training, after moving the model to its device, and not when
        resuming from a checkpoint. Keyword arguments are forwarded unchanged."""
        results = {}
        for name, module in self.concept_creations.items():
            if getattr(module, "stage_name", None) == "stage4":
                results[name] = module.initialize_visual_prototypes_from_bank(**kwargs)
        return results

    def reinitialize_temporal_concepts_from_references(self) -> bool:
        """Re-encode the temporal prototypes from the loaded temporal bank."""
        if self.temporal_concept_creation is None:
            return False
        self.temporal_concept_creation.reinitialize_concepts_from_references()
        return True

    def reset_context_heads(self) -> None:
        """See DecoderBlock.reset_context_heads; call after loading a "raw" checkpoint."""
        for block in self.saliency_prediction.fusion_blocks.values():
            block.reset_context_heads()

    @property
    def stage3_refine_max_factor(self) -> Optional[float]:
        return self.saliency_prediction.stage3_refine_max_factor

    def set_stage3_refine_max_factor(self, max_factor: Optional[float]) -> None:
        """Switch the bounded stage-3 refinement on (F > 1) or off (None / 1)."""
        self.saliency_prediction.set_stage3_refine_max_factor(max_factor)

    def enable_stage3_dependency_loss(self, max_factor: float = 2.0) -> None:
        """Return stage3_dependency_loss while training (used for the fine-tune phase).

        A stage-3 gate cell may differ from the stage-4 cell that covers it by up
        to max_factor (either way) at no cost; beyond that it is penalised."""
        if not math.isfinite(float(max_factor)) or max_factor < 1.0:
            raise ValueError(f"max_factor must be finite and >= 1, got {max_factor}")
        if "stage3" not in self.backbone_stages or "stage4" not in self.backbone_stages:
            raise ValueError("The stage-3 dependency loss needs stage3 and stage4.")
        self.stage3_dependency_max_factor = float(max_factor)

    def disable_stage3_dependency_loss(self) -> None:
        self.stage3_dependency_max_factor = None

    @staticmethod
    def stage3_dependency_loss(
        stage3_gate: torch.Tensor,
        stage4_gate: torch.Tensor,
        max_factor: float,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Mean squared excess of |log G3 - log G4| beyond log(max_factor).

        Both gates are [B, T, H, W] with mean 1 per frame; the last slice is used.
        Each stage-4 cell is copied onto the stage-3 cells it covers. The stage-4
        gate is detached, so only stage 3 is pulled towards stage 4, never the
        reverse."""
        g3 = stage3_gate[:, -1].float()
        g4 = stage4_gate[:, -1].detach().float()
        h3, w3 = g3.shape[-2:]
        h4, w4 = g4.shape[-2:]
        rows = torch.arange(h3, device=g4.device) * h4 // h3
        cols = torch.arange(w3, device=g4.device) * w4 // w3
        g4_up = g4.index_select(-2, rows).index_select(-1, cols)
        log_ratio = torch.log(g3 + eps) - torch.log(g4_up + eps)
        excess = F.relu(log_ratio.abs() - math.log(max_factor))
        return excess.square().mean()

    def prototype_projection_isometry_loss(self) -> torch.Tensor:
        """Keep the decoder's prototype projections faithful to the bank geometry.

        For each stage, compares pairwise cosines of the normalised projected bank
        with those of the normalised bank. The bank is detached, so only the
        projections are pulled; a perfect isometry gives 0."""

        def one(bank: torch.Tensor, proj: nn.Module) -> torch.Tensor:
            c = F.normalize(bank.detach().float(), dim=-1)
            p = F.normalize(proj(c.to(proj.weight.dtype)).float(), dim=-1)
            off = ~torch.eye(c.shape[0], dtype=torch.bool, device=c.device)
            return ((p @ p.T - c @ c.T)[off]).square().mean()

        terms: List[torch.Tensor] = []
        blocks = self.saliency_prediction.fusion_blocks
        for stage, block in blocks.items():
            if block.concept_proto_proj is not None and stage in self.concept_creations:
                terms.append(
                    one(self.concept_creations[stage].visual_concepts, block.concept_proto_proj)
                )
            if (
                block.temporal_proto_proj is not None
                and self.temporal_concept_creation is not None
            ):
                terms.append(
                    one(
                        self.temporal_concept_creation.temporal_concepts,
                        block.temporal_proto_proj,
                    )
                )
        if not terms:
            return next(self.parameters()).sum() * 0.0
        return torch.stack(terms).mean()

    @property
    def input_device(self) -> torch.device:
        """Device for model inputs (video tensors)."""
        if self._backbone_device is not None:
            return self._backbone_device
        return next(self.backbone.parameters()).device

    @property
    def output_device(self) -> torch.device:
        """Device for model outputs and supervision tensors."""
        if self._head_device is not None:
            return self._head_device
        return self.input_device

    def to_split_devices(
        self, backbone_device: torch.device, head_device: torch.device
    ) -> "ExplainableVidSalModel":
        """Place backbone on one device and all downstream modules on another."""
        self.backbone.to(backbone_device)
        self.concept_creations.to(head_device)
        if self.temporal_concept_creation is not None:
            self.temporal_concept_creation.to(head_device)
        self.saliency_prediction.to(head_device)
        self._backbone_device = torch.device(backbone_device)
        self._head_device = torch.device(head_device)
        return self

    def _move_features_dict_to_head(
        self, features_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        head_device = self.output_device
        if head_device == self.input_device:
            return features_dict
        return {
            stage: features.to(head_device, non_blocking=True)
            for stage, features in features_dict.items()
        }

    def prepare_training_batch(
        self, rgb_batch: torch.Tensor, sal_batch: torch.Tensor, fix_batch: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Move a training batch to the backbone/head devices."""
        rgb_batch = rgb_batch.to(self.input_device, non_blocking=True)
        sal_batch = sal_batch.to(self.output_device, non_blocking=True)
        fix_batch = fix_batch.to(self.output_device, non_blocking=True)
        return (rgb_batch, sal_batch, fix_batch)

    def _normalize_video_layout(self, x: torch.Tensor) -> torch.Tensor:
        """Accept dataloader layouts and convert to configured input_format."""
        if x.dim() != 5:
            return x
        if x.shape[2] == 3:
            return x
        if x.shape[-1] == 3:
            return x.permute(0, 1, 4, 2, 3)
        return x

    def _extract_last_rgb_frame(self, x: torch.Tensor) -> torch.Tensor:
        """Last frame from the original (pre-backbone) video tensor."""
        if x.dim() != 5:
            raise ValueError(f"Expected 5D video tensor, got shape {tuple(x.shape)}")
        if self.input_format == "BTCHW":
            if x.shape[2] != 3 and x.shape[-1] == 3:
                x = x.permute(0, 1, 4, 2, 3)
            if x.shape[2] != 3:
                raise ValueError(
                    f"BTCHW input expected 3 channels at dim 2, got shape {tuple(x.shape)}"
                )
            last_rgb = x[:, -1]
        elif self.input_format == "BCTHW":
            if x.shape[1] != 3:
                raise ValueError(
                    f"BCTHW input expected 3 channels at dim 1, got shape {tuple(x.shape)}"
                )
            last_rgb = x[:, :, -1]
        else:
            raise ValueError(f"Unsupported input_format: {self.input_format}")
        last_rgb = last_rgb.float()
        if last_rgb.numel() > 0 and last_rgb.max() > 2.0:
            last_rgb = last_rgb / 255.0
        return last_rgb

    def _prepare_rgb_last_frame_for_concepts(
        self, last_rgb_frame: torch.Tensor
    ) -> torch.Tensor:
        """Match backbone spatial canvas for concept RGB plumbing; no ImageNet norm."""
        rgb = last_rgb_frame.detach().float()
        if rgb.dim() != 4 or rgb.shape[1] != 3:
            raise ValueError(
                f"last_rgb_frame must have shape [B,3,H,W], got {tuple(rgb.shape)}"
            )
        resize_to = getattr(self.backbone, "resize_to", None)
        if resize_to is not None:
            if isinstance(resize_to, int):
                target_hw = (int(resize_to), int(resize_to))
            elif isinstance(resize_to, (tuple, list)) and len(resize_to) == 2:
                target_hw = (int(resize_to[0]), int(resize_to[1]))
            else:
                raise ValueError(
                    f"Unsupported backbone.resize_to={resize_to!r}; expected None, int, or (height, width)."
                )
            if rgb.shape[-2:] != target_hw:
                rgb = F.interpolate(
                    rgb, size=target_hw, mode="bilinear", align_corners=False
                )
        return rgb.to(self.output_device, non_blocking=True)

    def _decoder_output_size(self, last_rgb_frame: torch.Tensor) -> Tuple[int, int]:
        resize_to = getattr(self.backbone, "resize_to", None)
        if resize_to is None:
            return last_rgb_frame.shape[-2:]
        if isinstance(resize_to, int):
            return (int(resize_to), int(resize_to))
        return (int(resize_to[0]), int(resize_to[1]))

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()
        self._backbone_frozen = True

    def unfreeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True
        self.backbone.train()
        self._backbone_frozen = False

    def get_trainable_parameters(self) -> List[nn.Parameter]:
        """Parameters for the optimizer (concept + saliency, optionally backbone).

        Frozen parameters (requires_grad=False, e.g. after freeze_concept_modules)
        are left out."""
        params: List[nn.Parameter] = []
        params.extend(self.concept_creations.parameters())
        if self.temporal_concept_creation is not None:
            params.extend(self.temporal_concept_creation.parameters())
        params.extend(self.saliency_prediction.parameters())
        if not self._backbone_frozen:
            params.extend(self.backbone.parameters())
        return [p for p in params if p.requires_grad]

    def _concept_module_list(self) -> List[nn.Module]:
        modules: List[nn.Module] = [self.concept_creations]
        if self.temporal_concept_creation is not None:
            modules.append(self.temporal_concept_creation)
        return modules

    def freeze_concept_modules(self) -> None:
        """Freeze visual and temporal concept modules (assignments stay fixed).

        They also stay in eval mode while training, so encoder dropout cannot
        change which prototypes a patch is assigned to. Concept losses then
        contribute no gradients; only the decoder (and an unfrozen backbone) train."""
        for module in self._concept_module_list():
            for param in module.parameters():
                param.requires_grad = False
            module.eval()
        self._concepts_frozen = True

    def unfreeze_concept_modules(self) -> None:
        for module in self._concept_module_list():
            for param in module.parameters():
                param.requires_grad = True
            module.train(self.training)
        self._concepts_frozen = False

    def train(self, mode: bool = True) -> "ExplainableVidSalModel":
        super().train(mode)
        if getattr(self, "_concepts_frozen", False):
            for module in self._concept_module_list():
                module.eval()
        return self

    def warm_start_from_checkpoint(
        self,
        checkpoint: Union[str, os.PathLike, Dict[str, Any]],
        *,
        freeze_concepts: bool = True,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Initialise from a checkpoint whose architecture differs (e.g. no source gates).

        Copies every tensor whose name and shape match; layers that are new or
        changed shape (source score heads, source_weight_mlp, position prior,
        single-source token projections) keep their fresh initialisation. Use
        this for a new training run, not to resume one: optimizer/scheduler
        state from the old run does not apply. The position prior keeps its
        centre-bias initialisation unless the checkpoint already has one.
        Do NOT call initialize_visual_prototypes_from_bank() afterwards; that
        would overwrite the trained stage-4 prototypes."""
        source = checkpoint
        if not isinstance(checkpoint, dict):
            source = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        state = checkpoint_state_dict(source)
        own = self.state_dict()
        keep: Dict[str, Any] = {}
        mismatched: List[str] = []
        for key, value in state.items():
            if key not in own:
                continue
            if torch.is_tensor(value) and torch.is_tensor(own[key]):
                if tuple(value.shape) == tuple(own[key].shape):
                    keep[key] = value
                else:
                    mismatched.append(key)
            elif key.endswith("_extra_state"):
                keep[key] = value  # e.g. temporal bank identity, still validated
        self._partial_state_load = True
        try:
            result = self.load_state_dict(keep, strict=False)
        finally:
            self._partial_state_load = False
        fresh = sorted(set(result.missing_keys))
        unused = sorted(k for k in state if k not in own)
        if freeze_concepts:
            self.freeze_concept_modules()
        summary = {
            "loaded": len(keep),
            "model_tensors": len(own),
            "fresh_init": fresh,
            "shape_mismatch_skipped": sorted(mismatched),
            "unused_checkpoint_keys": unused,
            "concepts_frozen": bool(freeze_concepts),
        }
        if verbose:
            groups = sorted({k.split(".")[0] + "." + k.split(".")[1] if k.count(".") else k for k in fresh})
            print(
                f"Warm start: copied {len(keep)}/{len(own)} tensors; "
                f"{len(fresh)} start fresh ({', '.join(groups[:12])}{' …' if len(groups) > 12 else ''}); "
                f"{len(mismatched)} skipped for shape; concept modules "
                f"{'frozen' if freeze_concepts else 'trainable'}.",
                flush=True,
            )
        return summary

    def optimize_for_inference(self) -> "ExplainableVidSalModel":
        """Enable cudnn benchmark and TF32 matmul for fixed-size inference."""
        self.eval()
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")
        return self

    def _prepare_cached_backbone_features_for_stage(
        self,
        cached_backbone_features: Optional[Dict[str, torch.Tensor]],
        stage: str,
        concept_features: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Align a detached reference last-slice tensor to this stage's concept grid."""
        if cached_backbone_features is None:
            return None
        if stage not in cached_backbone_features:
            raise KeyError(
                f"cached_backbone_features missing stage {stage!r}; got keys {sorted(cached_backbone_features)}"
            )
        reference = cached_backbone_features[stage]
        if not torch.is_tensor(reference):
            raise TypeError(
                f"cached_backbone_features[{stage!r}] must be a tensor, got {type(reference).__name__}"
            )
        if reference.requires_grad:
            raise ValueError(
                f"cached_backbone_features[{stage!r}] must have requires_grad=False."
            )
        reference = reference.detach().to(
            device=concept_features.device, dtype=torch.float32
        )
        if reference.dim() != 5:
            raise ValueError(
                f"cached_backbone_features[{stage!r}] must be [B,C,1,H,W], got {tuple(reference.shape)}"
            )
        if reference.shape[0] != concept_features.shape[0]:
            raise ValueError(
                f"cached_backbone_features[{stage!r}] batch {reference.shape[0]} != live features batch {concept_features.shape[0]}"
            )
        expected_c = int(self.stage_channels[stage])
        if reference.shape[1] != expected_c:
            raise ValueError(
                f"cached_backbone_features[{stage!r}] channels {reference.shape[1]} != expected {expected_c}"
            )
        if reference.shape[2] != 1:
            raise ValueError(
                f"cached_backbone_features[{stage!r}] must have temporal length 1, got T={reference.shape[2]}"
            )
        if not torch.isfinite(reference).all():
            raise ValueError(
                f"cached_backbone_features[{stage!r}] contains non-finite values."
            )
        live_last = concept_features[:, :, -1:, :, :]
        if reference.shape[-2:] != live_last.shape[-2:]:
            raise ValueError(
                f"After concept-grid resize, cached_backbone_features[{stage!r}] spatial {tuple(reference.shape[-2:])} != live last-slice {tuple(live_last.shape[-2:])}"
            )
        if reference.shape[1] != live_last.shape[1]:
            raise ValueError(
                f"cached_backbone_features[{stage!r}] channels {reference.shape[1]} != live {live_last.shape[1]}"
            )
        return reference.detach()

    def forward(
        self,
        x: torch.Tensor,
        saliency_maps: Optional[torch.Tensor] = None,
        return_details: Optional[bool] = None,
        return_concept_losses: Optional[bool] = None,
        return_decoder_diagnostics: bool = False,
        cached_backbone_features: Optional[Dict[str, torch.Tensor]] = None,
        cached_optical_flow: Optional[Dict[str, Any]] = None,
    ) -> Union[torch.Tensor, Dict[str, Any]]:
        """Args:
        x: RGB video window from the dataloader.
        saliency_maps: optional GT saliency for auxiliary ConceptCreation losses
            during training (never passed to the final saliency prediction path).
        return_details: if True, return intermediate outputs; default from __init__.
        return_concept_losses: if None, concept losses are computed only while
            training (and when saliency_maps is provided). In eval mode, concept
            losses are disabled unless explicitly requested or
            allow_eval_concept_losses=True.
        return_decoder_diagnostics: if True, include decoder stage maps/gates in
            prediction_out. Off by default so diagnostics never change training.
        cached_backbone_features: optional dict of detached frozen-reference
            last-slice tensors ``{stage: [B,C_stage,1,H,W]}``. Live prediction
            features are still computed from the trainable backbone; reference
            tensors are only forwarded into concept modules for later losses.
        cached_optical_flow: pack_temporal_flow_batch() of matching cache items;
            required when temporal_cache_dir is configured. The live encoder runs
            every forward. IDs are loss targets only, never prediction inputs."""
        if return_details is None:
            return_details = self.return_details
        inference_ctx = torch.inference_mode if not self.training else nullcontext
        with inference_ctx():
            x = self._normalize_video_layout(x)
            x = x.to(self.input_device, non_blocking=True)
            last_rgb_frame = self._extract_last_rgb_frame(x)
            if self._backbone_frozen:
                with torch.no_grad():
                    features_dict = self.backbone.forward_features(x)
            else:
                features_dict = self.backbone.forward_features(x)
            features_dict = self._move_features_dict_to_head(features_dict)
            for stage in self.backbone_stages:
                if stage in features_dict:
                    _diag_record(f"backbone.{stage}", features_dict[stage])
            if saliency_maps is not None:
                saliency_maps = saliency_maps.to(self.output_device, non_blocking=True)
            concept_outs: Dict[str, Dict[str, Any]] = {}
            decoder_features_dict: Dict[str, torch.Tensor] = {}
            concept_features_shape: Optional[Dict[str, Tuple[int, ...]]] = (
                {} if return_details else None
            )
            if return_concept_losses is None:
                if self.training:
                    return_concept_losses = saliency_maps is not None
                else:
                    return_concept_losses = (
                        self.allow_eval_concept_losses and saliency_maps is not None
                    )
            saliency_maps_for_concepts = (
                saliency_maps if return_concept_losses else None
            )
            rgb_last_frame_for_concepts = None
            if self.training and return_concept_losses:
                rgb_last_frame_for_concepts = self._prepare_rgb_last_frame_for_concepts(
                    last_rgb_frame
                )
            concept_creations = self.concept_creations
            for stage in self.backbone_stages:
                stage_features = features_dict[stage]
                concept_features = stage_features
                if return_details:
                    concept_features_shape[stage] = tuple(concept_features.shape)
                reference_stage_features = (
                    self._prepare_cached_backbone_features_for_stage(
                        cached_backbone_features, stage, concept_features
                    )
                )
                concept_creations[stage]._diagnostic_label = f"concept.{stage}"
                visual_out = concept_creations[stage](
                    concept_features,
                    saliency_maps=saliency_maps_for_concepts,
                    return_losses=return_concept_losses,
                    rgb_last_frame=rgb_last_frame_for_concepts,
                    cached_backbone_features=reference_stage_features,
                )
                concept_outs[stage] = visual_out
                decoder_features_dict[stage] = concept_features
                _diag_record(f"decoder_features.{stage}", decoder_features_dict[stage])
            if self.temporal_concept_creation is not None:
                temporal_out = self.temporal_concept_creation(
                    cached_optical_flow,
                    decoder_features_dict["stage4"].shape,
                    input_window_len=int(
                        x.shape[1] if self.input_format == "BTCHW" else x.shape[2]
                    ),
                    canvas_hw=(
                        tuple(rgb_last_frame_for_concepts.shape[-2:])
                        if rgb_last_frame_for_concepts is not None
                        else self._decoder_output_size(last_rgb_frame)
                    ),
                    saliency_maps=saliency_maps_for_concepts,
                    return_losses=return_concept_losses,
                )
                # One bank and one loss contribution; stage3 only reuses evidence.
                for stage in ("stage3", "stage4"):
                    if stage in concept_outs:
                        concept_outs[stage]["temporal_out"] = temporal_out
                if return_concept_losses:
                    stage_losses = concept_outs["stage4"]["losses"]
                    stage_losses.update(temporal_out["losses"])
                    stage_losses["loss_total_concept"] = (
                        stage_losses["loss_total_concept"]
                        + stage_losses["loss_total_temporal"]
                    )
            elif cached_optical_flow is not None:
                raise ValueError(
                    "cached_optical_flow supplied but temporal_cache_dir is not configured."
                )
            pred_out = self.saliency_prediction(
                concept_outs=concept_outs,
                features_dict=decoder_features_dict,
                output_size=self._decoder_output_size(last_rgb_frame),
                return_details=return_decoder_diagnostics,
            )
            # Live tensors for the duel loss only; not part of the public output.
            duel_terms = pred_out.pop("stage_duel_terms", {})
            neighborhood_terms = pred_out.pop("stage_neighborhood_terms", {})
            if not return_details:
                return pred_out["saliency_map"]
            decoder_features_shape = {
                stage: tuple(decoder_features_dict[stage].shape)
                for stage in self.backbone_stages
            }
            extra: Dict[str, Any] = {}
            if self.compute_projection_isometry and self.training:
                extra["projection_isometry_loss"] = (
                    self.prototype_projection_isometry_loss()
                )
            if duel_terms and self.training and saliency_maps is not None:
                extra["duel_loss"], extra["duel_accuracy"] = duel_loss(
                    duel_terms, saliency_maps
                )
                extra["context_loss"], extra["context_accuracy"] = context_loss(
                    duel_terms, saliency_maps
                )
                self.saliency_prediction.remember_context_frames(duel_terms, saliency_maps)
            if neighborhood_terms and saliency_maps is not None:
                loss, accuracy = neighborhood_loss(neighborhood_terms, saliency_maps)
                extra["context_accuracy"] = accuracy
                if self.training:
                    extra["context_loss"] = loss
            if self.stage3_dependency_max_factor is not None and self.training:
                # With the bound on, penalise the stage-3 gate BEFORE the bound, so
                # stage 3 still learns to stay within the factor instead of
                # leaning on tanh saturation.
                gates = dict(pred_out["stage_patch_priority_gates"])
                gates.update(pred_out.get("stage_patch_priority_gates_raw") or {})
                if "stage3" in gates and "stage4" in gates:
                    extra["stage3_dependency_loss"] = self.stage3_dependency_loss(
                        gates["stage3"],
                        gates["stage4"],
                        self.stage3_dependency_max_factor,
                    )
            return {
                **extra,
                "saliency_map": pred_out["saliency_map"],
                "saliency_logits": pred_out["saliency_logits"],
                "concept_out": concept_outs,
                "prediction_out": pred_out,
                "concept_features_shape": concept_features_shape,
                "decoder_features_shape": decoder_features_shape,
                "features_shape": concept_features_shape,
            }


# Optional diagnostic tracing

_TRACE_BUF: ContextVar[Optional[List[Dict[str, Any]]]] = ContextVar(
    "explainable_diag_trace_buf", default=None
)

_TRACE_COUNTS: ContextVar[Optional[Dict[str, int]]] = ContextVar(
    "explainable_diag_trace_counts", default=None
)


def diagnostic_trace_enabled() -> bool:
    return _TRACE_BUF.get() is not None


def _diag_record(op: str, value: Any, *, kind: str = "tensor") -> None:
    """Append a detached snapshot of ``value`` under ``op`` if tracing is on."""
    buf = _TRACE_BUF.get()
    if buf is None:
        return
    counts = _TRACE_COUNTS.get()
    if counts is None:
        counts = {}
        _TRACE_COUNTS.set(counts)
    n = counts.get(op, 0) + 1
    counts[op] = n
    name = op if n == 1 else f"{op}#{n}"
    entry: Dict[str, Any] = {"name": name, "op": op, "call_index": n, "kind": kind}
    if value is None:
        entry["available"] = False
        entry["reason"] = "value_is_none"
    elif torch.is_tensor(value):
        detached = value.detach()
        entry["available"] = True
        entry["tensor"] = detached
        entry["shape"] = list(detached.shape)
        entry["dtype"] = str(detached.dtype)
        entry["device"] = str(detached.device)
    elif isinstance(value, (int, float, bool)):
        entry["available"] = True
        entry["scalar"] = value
        entry["kind"] = "scalar"
    else:
        entry["available"] = False
        entry["reason"] = f"unsupported_type:{type(value).__name__}"
    buf.append(entry)


@contextmanager
def capture_diagnostic_trace() -> Iterator[List[Dict[str, Any]]]:
    """Enable tracing for the duration of the context; yield the buffer."""
    buf: List[Dict[str, Any]] = []
    token_buf = _TRACE_BUF.set(buf)
    token_counts = _TRACE_COUNTS.set({})
    try:
        yield buf
    finally:
        _TRACE_BUF.reset(token_buf)
        _TRACE_COUNTS.reset(token_counts)


# Shared normalization helper


def _pick_num_groups(channels: int, preferred: int = 8) -> int:
    for groups in (preferred, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


# Patch prototypes and immutable reference bank

DEFAULT_PATCH_CLUSTER_DIR = "/data/quantization/zaima/videosal_datasets/dhf1k/concept_clusters/patch_cluster_frozen_ref/patch_cluster_level0"

PATCH_CLUSTER_REFERENCE_FORMAT = "patch_cluster_reference_v1"

DEFAULT_REFERENCE_SNAPSHOT_DIR = (
    "/home/z/zaimazarnaz/research1/ExplainableSaliency/src/training_outputs/prot_queue"
)


class VisualConceptCreation(VisualConceptLossMixin, nn.Module):
    """Patch-level visual concept assignment from backbone features.
    Expected feature input: [B, C, T, H, W].
    Patch-concept assignments are computed on the last frame only; earlier
    frames in the window are retained in metadata via ``window_T`` for the
    decoder. Each normalized last-frame patch feature is encoded and matched
    to a visual concept bank via ``visual_encoder`` and ``visual_concepts``."""

    DROPOUT_P = 0.2

    def __init__(
        self,
        in_channels: int,
        concept_dim: int = 256,
        num_concepts: int = 32,
        hidden_dim: int = 512,
        top_k: int = 8,
        diversity_margin: float = 0.2,
        loss_weights: Optional[Dict[str, float]] = None,
        num_visual_concepts: Optional[int] = None,
        visual_concept_residual_weight: float = 0.1,
        visual_assignment_mode: str = "topk_soft",
        visual_assignment_temperature: float = 0.07,
        visual_entropy_weight: float = 0.01,
        visual_usage_weight: float = 0.1,
        use_visual_saliency_alignment: bool = True,
        visual_saliency_align_weight: float = 0.05,
        visual_appearance_patch_size: int = 16,
        stage_name: Optional[str] = None,
        visual_appearance_query_chunk_size: int = 64,
        visual_cluster_dir: Optional[str] = None,
        visual_cluster_max_patches_per_prototype: int = 0,
        visual_cluster_seed: int = 42,
        visual_cluster_expected_checkpoint_sha256: Optional[str] = None,
        visual_anchor_weight: float = 0.0,
        visual_anchor_proto_weight: float = 0.0,
        visual_anchor_pool_per_cluster: int = 32,
        visual_anchor_batch_size: int = 512,
    ):
        super().__init__()
        self.in_channels = in_channels
        if stage_name is not None and stage_name not in (
            "stage1",
            "stage2",
            "stage3",
            "stage4",
        ):
            raise ValueError(
                "stage_name must be stage1, stage2, stage3, stage4, or None."
            )
        self.stage_name = (
            stage_name
            if stage_name is not None
            else {96: "stage1", 192: "stage2", 384: "stage3", 768: "stage4"}.get(
                in_channels
            )
        )
        self._appearance_stage_source = (
            "explicit" if stage_name is not None else "video_swin_channels"
        )
        self.concept_dim = concept_dim
        self.num_concepts = num_concepts
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        self.top_k = top_k
        self.diversity_margin = diversity_margin
        self.num_visual_concepts = (
            num_visual_concepts if num_visual_concepts is not None else num_concepts
        )
        self.visual_concept_residual_weight = visual_concept_residual_weight
        self.visual_assignment_mode = (
            "topk_soft"
            if visual_assignment_mode in ("straight_through", "soft")
            else visual_assignment_mode
        )
        if (
            not math.isfinite(float(visual_assignment_temperature))
            or visual_assignment_temperature <= 0
        ):
            raise ValueError(
                "visual_assignment_temperature must be positive and finite."
            )
        self.visual_assignment_temperature = visual_assignment_temperature
        self.visual_entropy_weight = visual_entropy_weight
        self.visual_usage_weight = visual_usage_weight
        self.use_visual_saliency_alignment = use_visual_saliency_alignment
        self.visual_saliency_align_weight = visual_saliency_align_weight
        if (
            isinstance(visual_appearance_patch_size, bool)
            or not isinstance(visual_appearance_patch_size, int)
            or visual_appearance_patch_size < 1
        ):
            raise ValueError("visual_appearance_patch_size must be a positive integer.")
        self.visual_appearance_patch_size = visual_appearance_patch_size
        if (
            isinstance(visual_appearance_query_chunk_size, bool)
            or not isinstance(visual_appearance_query_chunk_size, int)
            or visual_appearance_query_chunk_size < 1
        ):
            raise ValueError(
                "visual_appearance_query_chunk_size must be a positive integer."
            )
        self.visual_appearance_query_chunk_size = visual_appearance_query_chunk_size
        self.visual_appearance_dim = 3 * visual_appearance_patch_size**2
        weights = dict(self.DEFAULT_LOSS_WEIGHTS)
        if loss_weights is not None:
            removed = {"visual_queue", "visual_queue_prototype"}.intersection(
                loss_weights
            )
            if removed:
                raise ValueError(
                    "Embedding queue losses were removed; use loss_weights['visual_appearance'] instead."
                )
            weights.update(loss_weights)
        for name in (
            "visual_appearance",
            "visual_rgb",
            "visual_feature",
            "visual_structure",
        ):
            value = weights[name]
            if not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError(
                    f"loss_weights[{name!r}] must be finite and nonnegative."
                )
        self.loss_weights = weights
        if (
            isinstance(visual_cluster_max_patches_per_prototype, bool)
            or not isinstance(visual_cluster_max_patches_per_prototype, int)
            or visual_cluster_max_patches_per_prototype < 0
        ):
            raise ValueError(
                "visual_cluster_max_patches_per_prototype must be an integer >= 0 (0 means all members)."
            )
        if (
            isinstance(visual_cluster_seed, bool)
            or not isinstance(visual_cluster_seed, int)
            or visual_cluster_seed < 0
        ):
            raise ValueError("visual_cluster_seed must be a nonnegative integer.")
        self.visual_cluster_dir = str(
            Path(visual_cluster_dir or DEFAULT_PATCH_CLUSTER_DIR).expanduser().resolve()
        )
        self.visual_cluster_max_patches_per_prototype = (
            visual_cluster_max_patches_per_prototype
        )
        self.visual_cluster_seed = visual_cluster_seed
        self.visual_cluster_expected_checkpoint_sha256 = (
            visual_cluster_expected_checkpoint_sha256
        )
        for _name, _value in (
            ("visual_anchor_weight", visual_anchor_weight),
            ("visual_anchor_proto_weight", visual_anchor_proto_weight),
        ):
            if not isinstance(_value, (int, float)) or isinstance(_value, bool) or _value < 0:
                raise ValueError(f"{_name} must be a number >= 0.")
        for _name, _value in (
            ("visual_anchor_pool_per_cluster", visual_anchor_pool_per_cluster),
            ("visual_anchor_batch_size", visual_anchor_batch_size),
        ):
            if isinstance(_value, bool) or not isinstance(_value, int) or _value < 1:
                raise ValueError(f"{_name} must be a positive integer.")
        # Cluster-label anchoring: replay CE (patch -> its fixed cluster id) trains the
        # encoder and prototypes; the proto term pulls prototype j toward the encoded
        # mean of cluster j. Both are stage4-only and training-only.
        self.visual_anchor_weight = float(visual_anchor_weight)
        self.visual_anchor_proto_weight = float(visual_anchor_proto_weight)
        self.visual_anchor_pool_per_cluster = int(visual_anchor_pool_per_cluster)
        self.visual_anchor_batch_size = int(visual_anchor_batch_size)
        self.visual_encoder = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.GELU(),
            nn.Dropout(self.DROPOUT_P),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, concept_dim),
            nn.LayerNorm(concept_dim),
        )
        self.visual_concepts = nn.Parameter(
            torch.randn(self.num_visual_concepts, concept_dim)
        )
        # The loss uses this head, but it stays here to preserve checkpoint keys.
        self.visual_saliency_head = nn.Sequential(
            nn.Linear(concept_dim * 2 + 2, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(self.DROPOUT_P),
            nn.Linear(hidden_dim // 2, 1),
        )
        self._init_concept_parameters()
        self._grid_cache: Dict[
            Tuple[int, int, torch.device, torch.dtype], torch.Tensor
        ] = {}
        self._visual_meta_cache: Dict[
            Tuple[int, int, int, torch.device], Dict[str, torch.Tensor]
        ] = {}
        self._cluster_loaded = False
        self._cluster_metadata = {}
        self._cluster_feature_mean = torch.empty(0, dtype=torch.float32)
        self._cluster_structure_mean = torch.empty(0, dtype=torch.float32)
        self._cluster_flat_fraction = torch.empty(0, dtype=torch.float32)
        self._cluster_counts = torch.empty(0, dtype=torch.long)
        self._cluster_rgb_sorted = ()
        self._cluster_rgb_prefix = ()
        self._anchor_pool_features = torch.empty(0, dtype=torch.float32)
        self._anchor_cluster_means = torch.empty(0, dtype=torch.float32)
        self._anchor_pool_labels = torch.empty(0, dtype=torch.long)
        self._appearance_forward_count = 0
        self.reset_appearance_forward_counter()
        if (
            self.stage_name == "stage4"
            and self.loss_weights["visual_appearance"] > 0
            and any(
                self.loss_weights[k] > 0
                for k in ("visual_rgb", "visual_feature", "visual_structure")
            )
            and (Path(self.visual_cluster_dir) / "manifest.json").is_file()
        ):
            self.load_visual_patch_clusters()
        if self.stage_name == "stage4" and (
            self.visual_anchor_weight > 0 or self.visual_anchor_proto_weight > 0
        ):
            self.build_visual_anchor_pool()

    _CLUSTER_FLOAT_TENSORS = (
        "_cluster_feature_mean",
        "_cluster_structure_mean",
        "_cluster_flat_fraction",
        "_anchor_pool_features",
        "_anchor_cluster_means",
    )
    _CLUSTER_INT_TENSORS = ("_cluster_counts", "_anchor_pool_labels")

    def _apply(self, fn, recurse=True):
        # References move with the module but retain FP32, including under half().
        result = super()._apply(fn, recurse=recurse)
        for name in self._CLUSTER_FLOAT_TENSORS + self._CLUSTER_INT_TENSORS:
            value = getattr(self, name, None)
            if value is not None:
                device = fn(
                    torch.empty(0, device=value.device, dtype=value.dtype)
                ).device
                setattr(self, name, value.to(device=device))
        for name in ("_cluster_rgb_sorted", "_cluster_rgb_prefix"):
            values = getattr(self, name, ())
            moved = []
            for value in values:
                device = fn(
                    torch.empty(0, device=value.device, dtype=value.dtype)
                ).device
                moved.append(value.to(device=device))
            setattr(self, name, tuple(moved))
        return result

    def _init_concept_parameters(self) -> None:
        with torch.no_grad():
            self.visual_concepts.copy_(F.normalize(self.visual_concepts, dim=-1))

    @torch.no_grad()
    def reset_appearance_forward_counter(self) -> None:
        """Reset the appearance-forward counter only; fixed memberships never clear."""
        self._appearance_forward_count = 0
        self.visual_appearance_diagnostics = self._appearance_status(
            False, "fixed_references_unchanged"
        )

    @torch.no_grad()
    def fixed_reference_identity_state(self) -> Dict[str, Any]:
        """Lightweight identity snapshot for external callers (never reference arrays)."""
        return {
            "format": "fixed_patch_cluster_reference_v1",
            "stage_name": self.stage_name,
            "num_prototypes": self.num_visual_concepts,
            "in_channels": self.in_channels,
            "stage_enabled": self.stage_name == "stage4",
            "loaded": self._cluster_loaded,
            "reference_directory": self.visual_cluster_dir,
            "reference_fingerprint": self._cluster_metadata.get("fingerprint"),
            "max_patches_per_prototype": self.visual_cluster_max_patches_per_prototype,
            "reference_seed": self.visual_cluster_seed,
            "step": self._appearance_forward_count,
        }

    @torch.no_grad()
    def _validated_reference_identity_state(
        self, state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate reference identity; explicitly ignore obsolete FIFO history."""
        if not isinstance(state, dict):
            raise ValueError("Reference snapshot must be a dictionary.")
        if state.get("format") in (
            "prototype_rgb_fifo_v2",
            "prototype_rgb_feature_fifo_v3",
        ):
            if (
                state.get("num_prototypes") != self.num_visual_concepts
                or state.get("in_channels") != self.in_channels
            ):
                raise ValueError("Legacy snapshot dimensions differ from the model.")
            import warnings

            warnings.warn(
                "Ignoring obsolete FIFO history; fixed patch clusters remain the appearance targets.",
                RuntimeWarning,
                stacklevel=2,
            )
            return {"step": 0, "legacy_ignored": True}
        if (
            state.get("format") != "fixed_patch_cluster_reference_v1"
            or state.get("stage_name") != self.stage_name
            or state.get("num_prototypes") != self.num_visual_concepts
            or (state.get("in_channels") != self.in_channels)
        ):
            raise ValueError(
                "Reference snapshot stage/dimensions differ from the model."
            )
        if self.stage_name == "stage4" and state.get("loaded"):
            if not self._cluster_loaded or state.get(
                "reference_fingerprint"
            ) != self._cluster_metadata.get("fingerprint"):
                raise ValueError(
                    "Fixed cluster bank changed since the snapshot; restore the original bank/settings before resuming."
                )
        step = state.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("Invalid appearance-forward count in reference snapshot.")
        return {"step": step, "legacy_ignored": False}

    @torch.no_grad()
    def _restore_validated_reference_identity_state(
        self, state: Dict[str, Any]
    ) -> None:
        """Restore forward counters only; never rewrite fixed memberships."""
        self._appearance_forward_count = state["step"]
        self.visual_appearance_diagnostics = self._appearance_status(
            False,
            (
                "legacy_fifo_ignored"
                if state["legacy_ignored"]
                else "fixed_reference_identity_restored"
            ),
        )

    @torch.no_grad()
    def load_fixed_reference_identity_state(self, state: Dict[str, Any]) -> None:
        """Validate external identity snapshots; ignore obsolete FIFO contents."""
        self._restore_validated_reference_identity_state(
            self._validated_reference_identity_state(state)
        )

    def save_fixed_reference_identity(
        self,
        directory: str = DEFAULT_REFERENCE_SNAPSHOT_DIR,
        filename: str = "prototype_queue.pt",
    ) -> str:
        """Persist identity/counters only (no reference arrays, no FIFO history)."""
        return _atomic_reference_snapshot_save(
            self.fixed_reference_identity_state(), directory, filename
        )

    @staticmethod
    def _build_grid(
        H: int, W: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Normalized patch coordinates in [-1, 1].
        Returns:
            grid: [N, 2] with N=H*W, order (x, y) matching row-major flatten of H x W.
        """
        ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([xx, yy], dim=-1)
        return grid.reshape(H * W, 2)

    def _make_grid(
        self, H: int, W: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        key = (H, W, device, dtype)
        cached = self._grid_cache.get(key)
        if cached is None:
            cached = self._build_grid(H, W, device, dtype)
            self._grid_cache[key] = cached
        return cached

    def _flatten_features(self, features: torch.Tensor) -> torch.Tensor:
        """Args:
            features: [B, C, T, H, W]
        Returns:
            z: [B, T, N, C] with L2-normalized channels (N = H*W)."""
        B, C, T, H, W = features.shape
        z = features.permute(0, 2, 3, 4, 1).reshape(B, T, H * W, C)
        return F.normalize(z, dim=-1)

    def _visual_metadata_indices(
        self, B: int, T: int, N: int, device: torch.device
    ) -> Dict[str, torch.Tensor]:
        key = (B, T, N, device)
        cached = self._visual_meta_cache.get(key)
        if cached is None:
            patch_idx = torch.arange(N, device=device, dtype=torch.long)
            cached = {
                "batch_idx": torch.arange(
                    B, device=device, dtype=torch.long
                ).repeat_interleave(T * N),
                "time_idx": torch.arange(T, device=device, dtype=torch.long)
                .repeat_interleave(N)
                .repeat(B),
                "patch_idx": patch_idx.repeat(B * T),
            }
            self._visual_meta_cache[key] = cached
        return cached

    @staticmethod
    def _extract_active_prototypes(
        activations: torch.Tensor,
        prototypes: torch.Tensor,
        top_k: int,
        *,
        B: int,
        T: int,
        H: int,
        W: int,
        validity_eps: float = 1e-06,
        selected_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather selected prototypes independently at each patch.
        For topk_soft, selected_indices comes from the original similarity
        ranking: every selected slot is valid regardless of its small weight.
        Legacy hard_eval uses activation thresholding. Bank-size padding stays
        invalid in both modes.
        Returns:
            active_prototypes: [B, T, H, W, K, concept_dim]
            validity_mask: [B, T, H, W, K] bool
            active_indices: [B, T, H, W, K] int64 bank indices per patch"""
        num_patches = B * T * H * W
        if activations.shape[0] != num_patches:
            raise ValueError(
                f"activations must be [B*T*H*W, num_concepts], expected {num_patches} rows, got {activations.shape[0]}"
            )
        num_concepts = int(prototypes.shape[0])
        K = min(int(top_k), num_concepts)
        if selected_indices is None:
            topk_vals, topk_idx = activations.topk(K, dim=-1)
            validity = topk_vals > validity_eps
        else:
            if selected_indices.shape != (num_patches, K):
                raise ValueError(
                    "selected_indices must have shape [B*T*H*W, min(top_k, bank_size)]."
                )
            topk_idx = selected_indices
            validity = torch.ones_like(topk_idx, dtype=torch.bool)
        proto_n = F.normalize(prototypes, dim=-1)
        active = proto_n[topk_idx]
        if K < top_k:
            pad_k = top_k - K
            active = F.pad(active, (0, 0, 0, pad_k))
            validity = F.pad(validity, (0, pad_k), value=False)
            topk_idx = F.pad(topk_idx, (0, pad_k), value=0)
        active = active.view(B, T, H, W, top_k, -1)
        validity = validity.view(B, T, H, W, top_k)
        active_indices = topk_idx.view(B, T, H, W, top_k)
        return (active, validity, active_indices)

    def _compute_visual_assignments(
        self, raw_similarity: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Sparse soft assignments over the actual top-k cosine matches.
        Training and evaluation use the same weighted forward for topk_soft.
        Gradients flow through the selected weights, embeddings, and vectors;
        top-k index selection is discrete. "straight_through" and "soft" are
        compatibility aliases for topk_soft. Explicit hard_eval retains top-1.
        Full-bank probabilities are retained for the existing regularizers,
        while visual_activations is the sparse evidence used by prediction."""
        if self.visual_assignment_mode not in (
            "topk_soft",
            "straight_through",
            "soft",
            "hard_eval",
        ):
            raise ValueError(
                f"visual_assignment_mode must be one of 'topk_soft', 'straight_through', 'soft', or 'hard_eval', got {self.visual_assignment_mode!r}"
            )
        temperature = max(float(self.visual_assignment_temperature), 1e-08)
        similarity = (
            raw_similarity.float()
            if raw_similarity.dtype in (torch.float16, torch.bfloat16)
            else raw_similarity
        )
        visual_logits = similarity / temperature
        visual_probs = F.softmax(visual_logits, dim=-1)
        visual_indices = visual_logits.argmax(dim=-1)
        topk_indices = None
        # Preserve full-bank probabilities for losses and sparse top-k for prediction.
        if self.visual_assignment_mode == "hard_eval":
            visual_activations = F.one_hot(
                visual_indices, num_classes=self.num_visual_concepts
            ).to(dtype=visual_probs.dtype)
        else:
            k = min(self.top_k, int(visual_logits.shape[-1]))
            topk_logits, topk_indices = visual_logits.topk(k, dim=-1)
            weights = F.softmax(topk_logits, dim=-1)
            weights = weights.clamp_min(torch.finfo(weights.dtype).tiny)
            weights = weights / weights.sum(dim=-1, keepdim=True)
            visual_activations = torch.zeros_like(visual_logits).scatter(
                dim=-1, index=topk_indices, src=weights
            )
        return {
            "visual_logits": visual_logits,
            "visual_probs": visual_probs,
            "visual_activations": visual_activations,
            "visual_indices": visual_indices,
            "topk_indices": topk_indices,
        }

    def _build_visual_concepts_from_patches(
        self, features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Build visual-only concept assignments from the last-frame patch features.
        Args:
            features: [B, C, T, H, W]
        Returns:
            visual_patch_embeddings: [B*N, concept_dim]
            visual_concept_logits: [B*N, num_visual_concepts]
            visual_concept_indices: [B*N]
            visual_activations: [B*N, num_visual_concepts]
            visual_concept_representation: [B*N, concept_dim]
            visual_feature_concept_agreement: [B*N]
            visual_metadata: dict with batch_idx, time_idx, patch_idx, patch_coords,
                feature_shape (T=1), and window_T (full input temporal length)"""
        B, C, window_T, H, W = features.shape
        device = features.device
        dtype = features.dtype
        N = H * W
        features_last = features[:, :, -1:, :, :]
        T = 1
        z = self._flatten_features(features_last)
        patch_vectors = z.reshape(B * T * N, C)
        q_vis = self.visual_encoder(patch_vectors)
        q_vis = F.normalize(q_vis, dim=-1)
        c_vis = F.normalize(self.visual_concepts, dim=-1)
        raw_similarity = q_vis @ c_vis.T
        assignment_out = self._compute_visual_assignments(raw_similarity)
        visual_logits = assignment_out["visual_logits"]
        visual_probs = assignment_out["visual_probs"]
        visual_indices = assignment_out["visual_indices"]
        visual_activations = assignment_out["visual_activations"]
        visual_repr = visual_activations @ c_vis
        if self.visual_concept_residual_weight > 0:
            visual_repr = visual_repr + self.visual_concept_residual_weight * q_vis
        visual_repr = F.normalize(visual_repr, dim=-1)
        visual_feature_concept_agreement = F.cosine_similarity(
            q_vis, visual_repr, dim=-1
        )
        reg_out = self._visual_assignment_regularizers(visual_probs)
        grid = self._make_grid(H, W, device, dtype)
        meta_idx = self._visual_metadata_indices(B, T, N, device)
        patch_idx = meta_idx["patch_idx"]
        visual_patch_coords = grid[patch_idx]
        visual_metadata: Dict[str, Any] = {
            "batch_idx": meta_idx["batch_idx"],
            "time_idx": meta_idx["time_idx"],
            "patch_idx": patch_idx,
            "patch_coords": visual_patch_coords,
            "feature_shape": {"B": B, "C": C, "T": T, "H": H, "W": W},
            "window_T": window_T,
            "assignment_time_index": window_T - 1,
        }
        (
            active_visual_prototypes,
            visual_validity_mask,
            active_visual_prototype_indices,
        ) = self._extract_active_prototypes(
            visual_activations,
            self.visual_concepts,
            self.top_k,
            B=B,
            T=T,
            H=H,
            W=W,
            selected_indices=assignment_out["topk_indices"],
        )
        _diag_label = getattr(self, "_diagnostic_label", "concept")
        _diag_record(f"{_diag_label}.patch_embeddings", q_vis)
        _diag_record(f"{_diag_label}.prototype_cosine_similarity", raw_similarity)
        _diag_record(f"{_diag_label}.visual_activations", visual_activations)
        _diag_record(f"{_diag_label}.topk_indices", active_visual_prototype_indices)
        _diag_record(f"{_diag_label}.active_prototypes", active_visual_prototypes)
        _diag_record(f"{_diag_label}.concept_representation", visual_repr)
        return {
            "active_visual_prototypes": active_visual_prototypes,
            "active_visual_prototype_indices": active_visual_prototype_indices,
            "visual_validity_mask": visual_validity_mask,
            "visual_patch_embeddings": q_vis,
            "visual_concept_logits": visual_logits,
            "visual_concept_indices": visual_indices,
            "visual_activations": visual_activations,
            "visual_concept_representation": visual_repr,
            "visual_feature_concept_agreement": visual_feature_concept_agreement,
            "visual_patch_coords": visual_patch_coords,
            "visual_assignment_probs": visual_probs,
            "visual_assignment_entropy": reg_out["visual_assignment_entropy"],
            "visual_assignment_usage": reg_out["visual_assignment_usage"],
            "loss_visual_assignment_usage": reg_out["loss_visual_assignment_usage"],
            "visual_metadata": visual_metadata,
        }

    def forward(
        self,
        features: torch.Tensor,
        saliency_maps: Optional[torch.Tensor] = None,
        return_losses: bool = True,
        rgb_last_frame: Optional[torch.Tensor] = None,
        cached_backbone_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Args:
            features: [B, C, T, H, W] backbone features (frozen or trainable).
            saliency_maps: optional GT saliency for training-only auxiliary losses.
            return_losses: whether to compute visual concept auxiliary losses.
            rgb_last_frame: optional unnormalized RGB last frame, float32 in [0, 1],
                shaped [B, 3, H_rgb, W_rgb], on the same device as ``features``.
                Prepared by the parent model to match the backbone spatial canvas
                (``resize_to``) without ImageNet mean/std. Existing callers may omit
                it. Appearance descriptors use the actual ``features`` H,W grid,
                in batch-major, row-major patch order. RGB appearance cost is fixed;
                gradients reach model parameters through live soft assignments.
            cached_backbone_features: optional detached frozen-reference last-slice
                tensor shaped [B, C, 1, H, W], aligned with ``features[:, :, -1:]``.
                Flattening order matches live visual patches:
                [B,C,1,H,W] -> [B,H,W,C] -> [B*H*W,C]. Each frozen vector is
                L2 normalized for fixed-cluster cosine-distance supervision. It remains
                separate from learned ``visual_patch_embeddings``. When the
                feature component is enabled, missing cached features raise an error.
                Zero vectors are excluded from every component.
                Set visual_feature=0 for an RGB/structure-only ablation.
        Returns:
            Visual concept outputs and optional auxiliary losses."""
        if features.dim() != 5:
            raise ValueError(
                f"features must be [B,C,T,H,W], got shape {tuple(features.shape)}"
            )
        if features.size(2) < 1:
            raise ValueError(f"Need T>=1 for visual concepts, got T={features.size(2)}")
        if self.stage_name != "stage4":
            rgb_last_frame = None
            cached_backbone_features = None
        if cached_backbone_features is not None:
            if not torch.is_tensor(cached_backbone_features):
                raise TypeError(
                    "cached_backbone_features must be a torch.Tensor or None."
                )
            if cached_backbone_features.requires_grad:
                raise ValueError(
                    "cached_backbone_features must be detached (requires_grad=False)."
                )
            if not cached_backbone_features.is_floating_point():
                raise TypeError(
                    "cached_backbone_features must be a floating-point tensor."
                )
            ref = cached_backbone_features.detach()
            if ref.dim() != 5 or ref.shape[2] != 1:
                raise ValueError(
                    f"cached_backbone_features must have shape [B,C,1,H,W], got {tuple(ref.shape)}"
                )
            live_last = features[:, :, -1:, :, :]
            if ref.shape[0] != live_last.shape[0]:
                raise ValueError(
                    f"cached_backbone_features batch must match features: {ref.shape[0]} vs {live_last.shape[0]}"
                )
            if ref.shape[1] != live_last.shape[1]:
                raise ValueError(
                    f"cached_backbone_features channels must match features: {ref.shape[1]} vs {live_last.shape[1]}"
                )
            if ref.shape[-2:] != live_last.shape[-2:]:
                raise ValueError(
                    f"cached_backbone_features spatial grid must match features[:, :, -1:]: {tuple(ref.shape[-2:])} vs {tuple(live_last.shape[-2:])}"
                )
            if ref.device != features.device:
                raise ValueError(
                    f"cached_backbone_features must be on the same device as features: {ref.device} vs {features.device}"
                )
            if not torch.isfinite(ref).all():
                raise ValueError("cached_backbone_features contains non-finite values.")
            cached_backbone_features = ref
        else:
            cached_backbone_features = None
        if rgb_last_frame is not None:
            if not torch.is_tensor(rgb_last_frame):
                raise TypeError("rgb_last_frame must be a torch.Tensor or None.")
            if rgb_last_frame.dim() != 4 or rgb_last_frame.shape[1] != 3:
                raise ValueError(
                    f"rgb_last_frame must have shape [B,3,H_rgb,W_rgb], got {tuple(rgb_last_frame.shape)}"
                )
            if rgb_last_frame.dtype != torch.float32:
                raise ValueError(
                    "rgb_last_frame must be unnormalized float32 RGB in [0,1]."
                )
            if min(rgb_last_frame.shape[-2:]) < 1:
                raise ValueError("rgb_last_frame spatial dimensions must be positive.")
            if rgb_last_frame.shape[0] != features.shape[0]:
                raise ValueError(
                    f"rgb_last_frame batch size must match features: {rgb_last_frame.shape[0]} vs {features.shape[0]}"
                )
            if rgb_last_frame.device != features.device:
                raise ValueError(
                    f"rgb_last_frame must be on the same device as features: {rgb_last_frame.device} vs {features.device}"
                )
        visual_out = self._build_visual_concepts_from_patches(features)
        losses, align_out = self._compute_concept_losses(
            visual_out,
            saliency_maps,
            rgb_last_frame,
            cached_backbone_features,
            return_losses,
        )
        if losses and "loss_total_concept" in losses:
            anchor = self._visual_anchor_losses(visual_out["visual_patch_embeddings"])
            losses.update(anchor)
            losses["loss_total_concept"] = (
                losses["loss_total_concept"] + anchor["loss_visual_anchor_weighted"]
            )
        return {
            "losses": losses,
            "active_visual_prototypes": visual_out["active_visual_prototypes"],
            "visual_prototype_bank": F.normalize(self.visual_concepts, dim=-1),
            "active_visual_prototype_indices": visual_out[
                "active_visual_prototype_indices"
            ],
            "visual_validity_mask": visual_out["visual_validity_mask"],
            "visual_patch_embeddings": visual_out["visual_patch_embeddings"],
            "visual_concept_representation": visual_out[
                "visual_concept_representation"
            ],
            "visual_feature_concept_agreement": visual_out[
                "visual_feature_concept_agreement"
            ],
            "visual_activations": visual_out["visual_activations"],
            "visual_concept_logits": visual_out["visual_concept_logits"],
            "visual_concept_indices": visual_out["visual_concept_indices"],
            "visual_assignment_probs": visual_out["visual_assignment_probs"],
            "visual_assignment_entropy": visual_out["visual_assignment_entropy"],
            "visual_assignment_usage": visual_out["visual_assignment_usage"],
            "visual_patch_coords": visual_out["visual_patch_coords"],
            "visual_saliency_patch_logits": align_out["visual_saliency_patch_logits"],
            "visual_saliency_align_valid_frac": align_out[
                "visual_saliency_align_valid_frac"
            ],
            "visual_metadata": visual_out["visual_metadata"],
            "visual_appearance_diagnostics": dict(self.visual_appearance_diagnostics),
        }

    @torch.no_grad()
    def summarize_concepts(self, top_n: int = 5) -> Dict[str, Union[float, int]]:
        """Lightweight visual concept-bank statistics for debugging."""
        c_vis = F.normalize(self.visual_concepts, dim=-1)
        cos = c_vis @ c_vis.T
        mask = ~torch.eye(cos.size(0), dtype=torch.bool, device=cos.device)
        off_diag = cos[mask]
        return {
            "num_concepts": self.num_concepts,
            "num_visual_concepts": self.num_visual_concepts,
            "concept_dim": self.concept_dim,
            "top_n": top_n,
            "visual_norm_mean": c_vis.norm(dim=-1).mean().item(),
            "visual_pairwise_cos_max": (
                off_diag.max().item() if off_diag.numel() > 0 else 0.0
            ),
            "visual_pairwise_cos_mean": (
                off_diag.mean().item() if off_diag.numel() > 0 else 0.0
            ),
        }

    @torch.no_grad()
    # ------------------------------------------------------------------
    # Bank-based prototype initialization and cluster-label anchoring
    # ------------------------------------------------------------------
    def _bank_root(self, directory: Optional[str] = None) -> Path:
        root = Path(directory or self.visual_cluster_dir).expanduser().resolve()
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Fixed patch clusters not found: {manifest_path}. Run form_patch_clusters.py first."
            )
        manifest = json.loads(manifest_path.read_bytes())
        if (
            manifest.get("format_version") != "fixed_stage4_patch_clusters_v1"
            or manifest.get("status") != "complete"
            or manifest.get("stage") != "stage4"
        ):
            raise ValueError(
                "Expected a complete fixed_stage4_patch_clusters_v1 stage4 reference bank."
            )
        if int(manifest["num_prototypes"]) != self.num_visual_concepts:
            raise ValueError(
                f"Cluster count {manifest['num_prototypes']} != stage4 prototype count {self.num_visual_concepts}."
            )
        if int(manifest["feature_dim"]) != self.in_channels:
            raise ValueError(
                f"Cluster feature dimension {manifest['feature_dim']} != stage4 channels {self.in_channels}."
            )
        return root

    def _read_bank_pool(
        self, per_cluster: int, seed: int, directory: Optional[str] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Class-balanced sample of L2-normalized reference features (CPU fp32).

        Uses the same normalization as the live path (``_flatten_features``), so
        pool vectors are in the same space as live patch features.
        Returns (features [n, C], cluster ids [n])."""
        root = self._bank_root(directory)
        feature = np.load(
            root / "descriptors/feature.npy", mmap_mode="r", allow_pickle=False
        )
        labels = np.load(
            root / "descriptors/prototype_ids.npy", mmap_mode="r", allow_pickle=False
        ).astype(np.int64)
        m = self.num_visual_concepts
        if labels.shape[0] != feature.shape[0] or feature.shape[1] != self.in_channels:
            raise ValueError("Cluster descriptor arrays disagree in shape.")
        if labels.min() < 0 or labels.max() >= m:
            raise ValueError("Reference prototype IDs are outside the model bank.")
        counts = np.bincount(labels, minlength=m)
        if (counts == 0).any():
            raise ValueError("Every stage4 prototype requires a nonempty reference cluster.")
        order = np.argsort(labels, kind="stable")
        bounds = np.concatenate(([0], np.cumsum(counts)))
        picks = []
        for j in range(m):
            idx = order[bounds[j] : bounds[j + 1]]
            if per_cluster > 0 and len(idx) > per_cluster:
                rng = np.random.default_rng(np.random.SeedSequence([int(seed), j]))
                idx = np.sort(rng.choice(idx, size=per_cluster, replace=False))
            picks.append(idx)
        index = np.concatenate(picks)
        y = np.concatenate(
            [np.full(len(p), j, dtype=np.int64) for j, p in enumerate(picks)]
        )
        f = np.asarray(feature[index], dtype=np.float64)
        if not np.isfinite(f).all():
            raise ValueError("Non-finite values in reference features.")
        scales = np.max(np.abs(f), axis=1, keepdims=True)
        scaled = f / np.maximum(scales, 1e-12)
        norms = np.linalg.norm(scaled, axis=1, keepdims=True)
        keep = (norms[:, 0] * scales[:, 0]) >= 1e-12
        unit = scaled[keep] / norms[keep]
        y = y[keep]
        if np.bincount(y, minlength=m).min() == 0:
            raise ValueError("A reference cluster has no valid (nonzero) features.")
        return (
            torch.from_numpy(np.ascontiguousarray(unit.astype(np.float32))),
            torch.from_numpy(y),
        )

    def _encode_no_dropout(self, x: torch.Tensor) -> torch.Tensor:
        """``visual_encoder`` forward with dropout bypassed (deterministic)."""
        for layer in self.visual_encoder:
            if isinstance(layer, nn.Dropout):
                continue
            x = layer(x)
        return x

    @staticmethod
    def _class_means(x: torch.Tensor, y: torch.Tensor, m: int) -> torch.Tensor:
        sums = torch.zeros(m, x.shape[1], dtype=x.dtype, device=x.device)
        sums.index_add_(0, y, x)
        counts = torch.bincount(y, minlength=m).clamp_min(1).to(x.dtype)[:, None]
        return sums / counts

    def initialize_visual_prototypes_from_bank(
        self,
        directory: Optional[str] = None,
        *,
        pool_per_cluster: int = 128,
        init: str = "embedding_mean",
        warmstart_steps: int = 300,
        warmstart_batch_size: int = 2048,
        warmstart_lr: float = 1e-3,
        seed: int = 0,
        chunk_size: int = 8192,
    ) -> Dict[str, Any]:
        """Initialize ``visual_concepts`` from the fixed bank and warm-start the encoder.

        1. Prototype j <- normalize(encoder(cluster-j reference features)) where
           ``init="embedding_mean"`` (default) averages the encoded members and
           ``init="feature_mean"`` encodes the mean unit feature of cluster j.
        2. Warm-start: ``warmstart_steps`` of AdamW on the encoder and prototypes with
           cross-entropy (patch -> its cluster id) at the assignment temperature, on a
           class-balanced pool of reference patches.
        3. Re-set each prototype to its cluster's mean embedding under the warmed encoder.
        Call once, before training and not when resuming from a checkpoint.
        Returns before/after diagnostics (top-1 cluster accuracy, mean cosine to own
        prototype) measured on the pool."""
        if self.stage_name != "stage4":
            return {"initialized": False, "reason": "stage_excluded"}
        if init not in ("embedding_mean", "feature_mean"):
            raise ValueError("init must be 'embedding_mean' or 'feature_mean'.")
        param = self.visual_concepts
        device, dtype = param.device, param.dtype
        m = self.num_visual_concepts
        x_cpu, y_cpu = self._read_bank_pool(pool_per_cluster, seed, directory)
        x = x_cpu.to(device=device, dtype=dtype)
        y = y_cpu.to(device=device)
        tau = max(float(self.visual_assignment_temperature), 1e-08)

        def embed_all() -> torch.Tensor:
            with torch.no_grad():
                return torch.cat(
                    [
                        F.normalize(self._encode_no_dropout(x[s : s + chunk_size]), dim=-1)
                        for s in range(0, x.shape[0], chunk_size)
                    ]
                )

        def set_prototypes() -> None:
            with torch.no_grad():
                if init == "feature_mean":
                    means = F.normalize(self._class_means(x, y, m), dim=-1)
                    proto = F.normalize(self._encode_no_dropout(means), dim=-1)
                else:
                    proto = F.normalize(self._class_means(embed_all(), y, m), dim=-1)
                param.copy_(proto)

        def stats() -> Dict[str, float]:
            with torch.no_grad():
                sim = embed_all() @ F.normalize(param, dim=-1).T
                return {
                    "top1_cluster_accuracy": float(
                        (sim.argmax(dim=-1) == y).float().mean().item()
                    ),
                    "mean_cosine_to_own_prototype": float(
                        sim.gather(1, y[:, None]).mean().item()
                    ),
                }

        set_prototypes()
        before = stats()
        if warmstart_steps > 0:
            optimizer = torch.optim.AdamW(
                list(self.visual_encoder.parameters()) + [param],
                lr=float(warmstart_lr),
                weight_decay=0.0,
            )
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(seed))
            batch = min(int(warmstart_batch_size), int(x.shape[0]))
            previous_mode = self.visual_encoder.training
            self.visual_encoder.train()
            with torch.enable_grad():
                for _ in range(int(warmstart_steps)):
                    idx = torch.randint(0, x.shape[0], (batch,), generator=generator).to(device)
                    q = F.normalize(self.visual_encoder(x[idx]), dim=-1)
                    c = F.normalize(param, dim=-1)
                    loss = F.cross_entropy((q @ c.T).float() / tau, y[idx])
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
            self.visual_encoder.train(previous_mode)
            set_prototypes()
        after = stats()
        return {
            "initialized": True,
            "init": init,
            "pool_patches": int(x.shape[0]),
            "warmstart_steps": int(warmstart_steps),
            "before": before,
            "after": after,
        }

    @torch.no_grad()
    def build_visual_anchor_pool(self, directory: Optional[str] = None) -> Dict[str, Any]:
        """Cache a class-balanced reference pool and per-cluster mean features for anchoring."""
        if self.stage_name != "stage4":
            return {"loaded": False, "reason": "stage_excluded"}
        x, y = self._read_bank_pool(
            self.visual_anchor_pool_per_cluster, self.visual_cluster_seed, directory
        )
        device = self.visual_concepts.device
        means = F.normalize(self._class_means(x, y, self.num_visual_concepts), dim=-1)
        self._anchor_pool_features = x.to(device=device)
        self._anchor_pool_labels = y.to(device=device)
        self._anchor_cluster_means = means.to(device=device)
        return {
            "loaded": True,
            "pool_patches": int(x.shape[0]),
            "per_cluster": self.visual_anchor_pool_per_cluster,
        }

    def _visual_anchor_losses(self, reference: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Cluster-label anchors for the visual prototype bank (stage4, training only).

        loss_visual_anchor_cls : replay cross-entropy; reference patches sampled from the
            fixed bank must be assigned to their own cluster's prototype. Trains the
            encoder and prototypes.
        loss_visual_anchor_proto : squared distance between normalized prototype j and the
            (detached) encoding of cluster j's mean reference feature. Trains prototypes only.
        """
        zero = reference.sum() * 0.0
        out = {
            "loss_visual_anchor_cls": zero,
            "loss_visual_anchor_proto": zero,
            "loss_visual_anchor_weighted": zero,
        }
        if (
            self.stage_name != "stage4"
            or not self.training
            or not torch.is_grad_enabled()
            or (self.visual_anchor_weight <= 0 and self.visual_anchor_proto_weight <= 0)
        ):
            return out
        if self._anchor_pool_labels.numel() == 0:
            raise RuntimeError(
                "Anchor pool is empty; call build_visual_anchor_pool() before training."
            )
        c = F.normalize(self.visual_concepts, dim=-1).float()
        total = zero
        if self.visual_anchor_weight > 0:
            pool, labels = self._anchor_pool_features, self._anchor_pool_labels
            batch = min(self.visual_anchor_batch_size, int(pool.shape[0]))
            idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
            q = F.normalize(self.visual_encoder(pool[idx]), dim=-1).float()
            tau = max(float(self.visual_assignment_temperature), 1e-08)
            cls = F.cross_entropy(q @ c.T / tau, labels[idx])
            out["loss_visual_anchor_cls"] = cls
            total = total + self.visual_anchor_weight * cls
        if self.visual_anchor_proto_weight > 0:
            with torch.no_grad():
                target = F.normalize(
                    self._encode_no_dropout(self._anchor_cluster_means), dim=-1
                ).float()
            proto = (c - target).pow(2).sum(dim=-1).mean()
            out["loss_visual_anchor_proto"] = proto
            total = total + self.visual_anchor_proto_weight * proto
        out["loss_visual_anchor_weighted"] = total
        return out

    def load_visual_patch_clusters(
        self, directory: Optional[str] = None
    ) -> Dict[str, Any]:
        """Load/precompute immutable reference groups OUTSIDE forward."""
        if self.stage_name != "stage4":
            return {"loaded": False, "reason": "stage_excluded"}
        import sqlite3

        root = Path(directory or self.visual_cluster_dir).expanduser().resolve()
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Fixed patch clusters not found: {manifest_path}. Run form_patch_clusters.py first."
            )
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        if (
            manifest.get("format_version") != "fixed_stage4_patch_clusters_v1"
            or manifest.get("status") != "complete"
        ):
            raise ValueError(
                "Expected a complete fixed_stage4_patch_clusters_v1 reference bank."
            )
        if manifest.get("stage") != "stage4" or manifest.get("rgb_order") != "HWC":
            raise ValueError("Reference bank must use stage4 and HWC RGB descriptors.")
        if int(manifest["num_prototypes"]) != self.num_visual_concepts:
            raise ValueError(
                f"Cluster count {manifest['num_prototypes']} != stage4 prototype count {self.num_visual_concepts}."
            )
        if int(manifest["feature_dim"]) != self.in_channels:
            raise ValueError(
                f"Cluster feature dimension {manifest['feature_dim']} != stage4 channels {self.in_channels}."
            )
        if int(manifest["rgb_descriptor_size"]) != self.visual_appearance_patch_size:
            raise ValueError(
                f"Cluster RGB size {manifest['rgb_descriptor_size']} != visual_appearance_patch_size {self.visual_appearance_patch_size}; use matching settings."
            )
        resize = str((manifest.get("rgb_settings") or {}).get("rgb_resize", "")).lower()
        if "bilinear" not in resize:
            raise ValueError(
                "Cluster bank must document bilinear RGB crop resizing to match the training descriptor."
            )
        feature_provenance = manifest.get("reference_feature_provenance")
        if not isinstance(feature_provenance, dict):
            feature_provenance = None
        checkpoint = (manifest.get("source_manifest") or {}).get("checkpoint_sha256")
        expected = self.visual_cluster_expected_checkpoint_sha256
        if expected is not None:
            expected_fp = (
                feature_provenance.get("backbone_fingerprint")
                if feature_provenance
                else None
            )
            if expected_fp is not None and expected_fp == expected:
                pass
            elif checkpoint != expected:
                raise ValueError(
                    "Reference bank checkpoint SHA / backbone fingerprint does not match visual_cluster_expected_checkpoint_sha256. Prefer comparing reference_feature_provenance.backbone_fingerprint, not a whole-model checkpoint file hash."
                )
        references_path = root / "cluster_references.npz"
        if not references_path.is_file():
            raise FileNotFoundError(f"Cluster references missing: {references_path}")
        h = hashlib.sha256()
        with references_path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != manifest.get("references_sha256"):
            raise ValueError(
                "cluster_references.npz fingerprint differs from the completed manifest."
            )
        count, m, d = (
            int(manifest["num_patches"]),
            self.num_visual_concepts,
            self.visual_appearance_dim,
        )
        if count < m:
            raise ValueError("Reference bank has fewer patches than prototypes.")
        feature = np.load(
            root / "descriptors/feature.npy", mmap_mode="r", allow_pickle=False
        )
        rgb = np.load(root / "descriptors/rgb.npy", mmap_mode="r", allow_pickle=False)
        labels = np.load(
            root / "descriptors/prototype_ids.npy", mmap_mode="r", allow_pickle=False
        )
        node_ids = np.load(
            root / "descriptors/node_ids.npy", mmap_mode="r", allow_pickle=False
        )
        if (
            feature.shape != (count, self.in_channels)
            or rgb.shape != (count, d)
            or labels.shape != (count,)
            or (node_ids.shape != (count,))
        ):
            raise ValueError(
                "Cluster descriptor arrays disagree with manifest dimensions."
            )
        if (
            feature.dtype.kind != "f"
            or rgb.dtype.kind != "f"
            or labels.dtype.kind not in "iu"
            or (node_ids.dtype.kind not in "iu")
        ):
            raise ValueError("Invalid reference descriptor/identity dtypes.")
        if np.any(labels < 0) or np.any(labels >= m):
            raise ValueError("Reference prototype IDs are outside the model bank.")
        full_counts = np.bincount(labels.astype(np.int64), minlength=m)
        if (full_counts == 0).any():
            raise ValueError(
                "Every stage4 prototype requires a nonempty fixed reference cluster."
            )
        con = sqlite3.connect(
            (root / "patch_clusters.sqlite").as_uri() + "?mode=ro", uri=True
        )
        try:
            cursor = con.execute(
                "SELECT descriptor_index,node_id,prototype_id FROM patches ORDER BY descriptor_index"
            )
            start = 0
            while True:
                rows = cursor.fetchmany(16384)
                if not rows:
                    break
                actual = np.asarray(rows, dtype=np.int64)
                stop = start + len(rows)
                if (
                    stop > count
                    or not np.array_equal(actual[:, 0], np.arange(start, stop))
                    or (not np.array_equal(actual[:, 1], node_ids[start:stop]))
                    or (not np.array_equal(actual[:, 2], labels[start:stop]))
                ):
                    raise ValueError(
                        "Reference memberships disagree with patch_clusters.sqlite."
                    )
                start = stop
            if start != count:
                raise ValueError(
                    "Cluster database row count differs from descriptor arrays."
                )
            if con.execute(
                "SELECT id,patch_count FROM prototypes ORDER BY id"
            ).fetchall() != [(j, int(full_counts[j])) for j in range(m)]:
                raise ValueError(
                    "Prototype summary counts disagree with reference memberships."
                )
        finally:
            con.close()
        feature_means, structure_means, flat_fractions = ([], [], [])
        sorted_values, prefix_sums, selected_counts = ([], [], [])
        digest = hashlib.sha256(manifest_bytes)
        digest.update(
            str(
                (
                    self.visual_cluster_max_patches_per_prototype,
                    self.visual_cluster_seed,
                )
            ).encode()
        )
        order = np.argsort(labels, kind="stable")
        boundaries = np.concatenate(([0], np.cumsum(full_counts)))
        for j in range(m):
            indices = order[boundaries[j] : boundaries[j + 1]]
            limit = self.visual_cluster_max_patches_per_prototype
            if limit > 0 and len(indices) > limit:
                rng = np.random.default_rng(
                    np.random.SeedSequence([self.visual_cluster_seed, j])
                )
                indices = np.sort(rng.choice(indices, size=limit, replace=False))
            f = np.asarray(feature[indices], dtype=np.float64)
            r_hwc = np.asarray(rgb[indices], dtype=np.float64)
            if (
                not np.isfinite(f).all()
                or not np.isfinite(r_hwc).all()
                or r_hwc.min() < 0
                or (r_hwc.max() > 1)
            ):
                raise ValueError(
                    f"Invalid feature/RGB values in reference cluster {j}."
                )
            scales = np.max(np.abs(f), axis=1, keepdims=True)
            scaled = f / np.maximum(scales, 1e-12)
            norms = np.linalg.norm(scaled, axis=1, keepdims=True)
            if (norms[:, 0] * scales[:, 0] < 1e-12).any():
                raise ValueError(f"Zero stage4 reference feature in cluster {j}.")
            unit_feature = scaled / norms
            r = self.visual_appearance_patch_size
            pixels = r_hwc.reshape(-1, r * r, 3)
            centered = pixels - pixels.mean(axis=1, keepdims=True)
            structure_norms = np.linalg.norm(centered.reshape(len(indices), -1), axis=1)
            flat = structure_norms < 1e-12
            unit_structure = centered / np.maximum(
                structure_norms[:, None, None], 1e-12
            )
            unit_structure[flat] = 0.0
            structure_chw = (
                unit_structure.reshape(-1, r, r, 3).transpose(0, 3, 1, 2).reshape(-1, d)
            )
            rgb_chw = r_hwc.reshape(-1, r, r, 3).transpose(0, 3, 1, 2).reshape(-1, d)
            # Do not renormalize these means: they encode mean pairwise cosine costs.
            feature_means.append(unit_feature.mean(axis=0).astype(np.float32))
            structure_means.append(structure_chw.mean(axis=0).astype(np.float32))
            flat_fractions.append(float(flat.mean()))
            # Sorted values + prefix sums recover exact mean L1 without pair tensors.
            ordered_rgb = np.sort(rgb_chw.astype(np.float32).T, axis=1)
            prefix = np.concatenate(
                (
                    np.zeros((d, 1), dtype=np.float64),
                    np.cumsum(ordered_rgb, axis=1, dtype=np.float64),
                ),
                axis=1,
            ).astype(np.float32)
            sorted_values.append(torch.from_numpy(np.ascontiguousarray(ordered_rgb)))
            prefix_sums.append(torch.from_numpy(np.ascontiguousarray(prefix)))
            selected_counts.append(len(indices))
            digest.update(np.asarray(indices, dtype="<i8").tobytes())
            digest.update(np.asarray(f, dtype="<f4").tobytes())
            digest.update(np.asarray(rgb_chw, dtype="<f4").tobytes())
        fingerprint = digest.hexdigest()
        if (
            self._cluster_loaded
            and self._cluster_metadata.get("fingerprint") != fingerprint
        ):
            raise ValueError(
                "Cannot replace an already loaded fixed cluster bank; construct a new model for a different bank/reference subset."
            )
        device = self.visual_concepts.device
        fixed_feature = torch.from_numpy(np.stack(feature_means)).to(device=device)
        fixed_structure = torch.from_numpy(np.stack(structure_means)).to(device=device)
        fixed_flat = torch.tensor(flat_fractions, dtype=torch.float32, device=device)
        fixed_counts = torch.tensor(selected_counts, dtype=torch.long, device=device)
        fixed_sorted = tuple(value.to(device=device) for value in sorted_values)
        fixed_prefix = tuple(value.to(device=device) for value in prefix_sums)
        metadata = {
            "fingerprint": fingerprint,
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "source_checkpoint_sha256": checkpoint,
            "source_feature_semantics": manifest.get("source_feature_semantics"),
            "reference_feature_provenance": feature_provenance,
            "reference_feature_provenance_status": manifest.get(
                "reference_feature_provenance_status",
                "verified" if feature_provenance else "unverified_legacy_source",
            ),
            "selected_counts": selected_counts,
            "full_counts": full_counts.tolist(),
            "num_reference_patches": int(sum(selected_counts)),
            "rgb_resize": "bilinear_crop_antialias",
            "descriptor_order": "CHW (converted from bank HWC)",
            "cluster_seed": self.visual_cluster_seed,
            "max_patches_per_prototype": self.visual_cluster_max_patches_per_prototype,
            "source_clustering_weights": manifest.get("weights"),
            "reference_tensor_bytes": sum(
                v.numel() * v.element_size()
                for v in (
                    fixed_feature,
                    fixed_structure,
                    fixed_flat,
                    fixed_counts,
                    *fixed_sorted,
                    *fixed_prefix,
                )
            ),
        }
        self._cluster_feature_mean, self._cluster_structure_mean = (
            fixed_feature,
            fixed_structure,
        )
        self._cluster_flat_fraction, self._cluster_counts = (fixed_flat, fixed_counts)
        self._cluster_rgb_sorted, self._cluster_rgb_prefix = (
            fixed_sorted,
            fixed_prefix,
        )
        self._cluster_metadata, self._cluster_loaded = (metadata, True)
        self.visual_cluster_dir = str(root)
        self.visual_appearance_diagnostics = self._appearance_status(
            False, "fixed_clusters_loaded"
        )
        return dict(metadata)


def _unwrap_model(model):
    if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        return model.module
    return model


def _concept_modules(model):
    """Named VisualConceptCreation modules with stable parallel-wrapper unwrap."""
    model = _unwrap_model(model)
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, VisualConceptCreation)
    }


def _atomic_reference_snapshot_save(
    payload: Dict[str, Any], directory: str, filename: str
) -> str:
    if Path(filename).name != filename or not filename.endswith(".pt"):
        raise ValueError("Reference snapshot filename must be a simple .pt filename.")
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    with tempfile.NamedTemporaryFile(
        dir=directory, prefix=".ref-", suffix=".pt", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return str(path)


def build_patch_cluster_reference_checkpoint_metadata(
    model,
) -> Optional[Dict[str, Any]]:
    """Lightweight identity for ordinary training checkpoints (no reference arrays)."""
    model = _unwrap_model(model)
    concept_creations = getattr(model, "concept_creations", None)
    if concept_creations is None or not hasattr(concept_creations, "__contains__"):
        return None
    if "stage4" not in concept_creations:
        return None
    stage4 = concept_creations["stage4"]
    if stage4 is None or not getattr(stage4, "_cluster_loaded", False):
        return None
    meta = stage4._cluster_metadata
    payload: Dict[str, Any] = {
        "format": PATCH_CLUSTER_REFERENCE_FORMAT,
        "metadata_format_version": 1,
        "bank_fingerprint": meta.get("fingerprint"),
        "manifest_sha256": meta.get("manifest_sha256"),
        "num_clusters": int(stage4.num_visual_concepts),
        "rgb_descriptor_size": int(stage4.visual_appearance_patch_size),
        "rgb_descriptor_dim": int(stage4.visual_appearance_dim),
        "max_patches_per_prototype": int(
            stage4.visual_cluster_max_patches_per_prototype
        ),
        "reference_seed": int(stage4.visual_cluster_seed),
        "full_member_counts": list(meta.get("full_counts") or []),
        "selected_member_counts": list(meta.get("selected_counts") or []),
        "reference_directory": stage4.visual_cluster_dir,
        "reference_feature_provenance_status": meta.get(
            "reference_feature_provenance_status"
        ),
    }
    provenance = meta.get("reference_feature_provenance")
    if isinstance(provenance, dict):
        payload["reference_feature_provenance"] = {
            "backbone_fingerprint": provenance.get("backbone_fingerprint"),
            "temporal_selection": provenance.get("temporal_selection"),
            "preprocess": provenance.get("preprocess"),
            "feature_source": provenance.get("feature_source"),
        }
    return payload


def save_fixed_reference_identities(
    model,
    directory: str = DEFAULT_REFERENCE_SNAPSHOT_DIR,
    filename: str = "prototype_queues.pt",
) -> Optional[str]:
    """Save fixed-reference identities/counters for all stages (no arrays/FIFO)."""
    if (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and (torch.distributed.get_rank() != 0)
    ):
        return None
    modules = _concept_modules(model)
    if not modules:
        raise ValueError("No VisualConceptCreation modules found in model.")
    states = {
        name: module.fixed_reference_identity_state()
        for name, module in modules.items()
    }
    return _atomic_reference_snapshot_save(
        {"format": "fixed_patch_cluster_model_v1", "stages": states},
        directory,
        filename,
    )


def load_fixed_reference_identities(
    model,
    directory: str = DEFAULT_REFERENCE_SNAPSHOT_DIR,
    filename: str = "prototype_queues.pt",
) -> None:
    """Validate external identity snapshots after weights load. Never from forward."""
    if Path(filename).name != filename or not filename.endswith(".pt"):
        raise ValueError("Reference snapshot filename must be a simple .pt filename.")
    payload = torch.load(
        Path(directory).expanduser() / filename, map_location="cpu", weights_only=True
    )
    modules = _concept_modules(model)
    if (
        not isinstance(payload, dict)
        or payload.get("format")
        not in (
            "prototype_rgb_fifo_model_v2",
            "prototype_rgb_feature_fifo_model_v3",
            "fixed_patch_cluster_model_v1",
        )
        or (not isinstance(payload.get("stages"), dict))
        or (set(payload["stages"]) != set(modules))
    ):
        raise ValueError("Reference snapshot format/stages do not match the model.")
    expected_format = {
        "prototype_rgb_fifo_model_v2": "prototype_rgb_fifo_v2",
        "prototype_rgb_feature_fifo_model_v3": "prototype_rgb_feature_fifo_v3",
        "fixed_patch_cluster_model_v1": "fixed_patch_cluster_reference_v1",
    }[payload["format"]]
    validated = {}
    for name, module in modules.items():
        state = payload["stages"][name]
        if not isinstance(state, dict) or state.get("format") != expected_format:
            raise ValueError(
                f"Reference stage {name!r} format disagrees with its model snapshot."
            )
        validated[name] = module._validated_reference_identity_state(state)
    for name, module in modules.items():
        module._restore_validated_reference_identity_state(validated[name])


# Prototype-guided multiscale decoder

_STAGE_ORDER = ("stage4", "stage3", "stage2", "stage1")

_PAIRWISE_PRIORITY_STAGES = ("stage3", "stage4")

_UNARY_MASK_STAGES = ("stage1", "stage2")

_PRIORITY_MODES = ("none", "pairwise", "unary_mask")

# Contextual score: "raw" comparison, "relative" to the concept's usual result, "duel"
# (unary and contextual score both read from one table of prototype duels), or
# "neighborhood" (no comparison: adds up the unary scores of the surrounding concepts).
CONTEXT_MODES = ("raw", "relative", "duel", "neighborhood")
# context_mode="neighborhood": how many patches away the surroundings reach.
_NEIGHBORHOOD_RADIUS = {"stage4": 1, "stage3": 2}
# Update rate of the co-occurrence tables and typical shares once 1 / rate batches have been seen;
# before that they are the plain average of all batches so far.
_CONTEXT_TABLE_RATE = 0.001
# Share of the tables given to "every concept meets every concept", so a concept
# that was rarely or never seen falls back to its average result against the bank.
_CONTEXT_TABLE_PRIOR = 0.001
# context_mode="duel": recent training frames kept per stage and source for context_loss.
_CONTEXT_MEMORY_FRAMES = 256
# Starting lambda for context_mode="relative": softplus(-2.97) = 0.05. The comparison
# vectors are standardised, so 0.69 (the "raw" start) would swamp the unary score.
_RELATIVE_STRENGTH_INIT = -2.97


_SIDE_UPSAMPLE_SCALES: Dict[str, int] = {
    "stage1": 4,
    "stage2": 8,
    "stage3": 16,
    "stage4": 32,
}


def _feature_shape_from_metadata(
    metadata: Dict[str, Any],
) -> Tuple[int, int, int, int, int]:
    feature_shape = metadata.get("feature_shape")
    if feature_shape is None:
        raise ValueError("metadata must contain 'feature_shape'")
    if isinstance(feature_shape, dict):
        return (
            int(feature_shape["B"]),
            int(feature_shape["C"]),
            int(feature_shape["T"]),
            int(feature_shape["H"]),
            int(feature_shape["W"]),
        )
    shape = tuple(int(v) for v in feature_shape)
    if len(shape) != 5:
        raise ValueError(f"feature_shape must have 5 entries (B,C,T,H,W), got {shape}")
    return (shape[0], shape[1], shape[2], shape[3], shape[4])


def _metadata_feature_shape_repr(metadata: Optional[Dict[str, Any]]) -> Any:
    if not isinstance(metadata, dict):
        return None
    return metadata.get("feature_shape")


def _window_temporal_length(metadata: Dict[str, Any]) -> int:
    if "window_T" in metadata:
        return int(metadata["window_T"])
    return int(_feature_shape_from_metadata(metadata)[2])


def _expand_last_frame_volume_to_window(
    volume: torch.Tensor, window_t: int
) -> torch.Tensor:
    """Broadcast a last-frame [B,D,1,H,W] concept volume across the full window."""
    if volume.shape[2] == window_t:
        return volume
    if volume.shape[2] != 1:
        raise ValueError(
            f"Expected a single-frame concept volume to expand across the window, got temporal length {volume.shape[2]} for window_t={window_t}"
        )
    return volume.expand(-1, -1, window_t, -1, -1).contiguous()


def _scatter_last_frame_update(
    base_volume: torch.Tensor, last_frame_update: torch.Tensor
) -> torch.Tensor:
    """Insert a last-frame [B,C,1,H,W] update into a [B,C,T,H,W] tensor."""
    if last_frame_update.shape[2] != 1:
        raise ValueError(
            f"last_frame_update must have temporal length 1, got {tuple(last_frame_update.shape)}"
        )
    out = base_volume.clone()
    out[:, :, -1:] = last_frame_update
    return out


def _scatter_last_frame_mask(
    batch_size: int,
    temporal_len: int,
    last_frame_mask: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build [B,1,T,H,W] with zeros on earlier frames and mask values on the last frame."""
    if last_frame_mask.shape[2] != 1:
        raise ValueError(
            f"last_frame_mask must have temporal length 1, got {tuple(last_frame_mask.shape)}"
        )
    _, _, _, height, width = last_frame_mask.shape
    mask = torch.zeros(
        batch_size, 1, temporal_len, height, width, device=device, dtype=dtype
    )
    mask[:, :, -1:] = last_frame_mask
    return mask


def _gather_active_visual_activations(
    visual_activations: torch.Tensor,
    active_indices: torch.Tensor,
    validity_mask: torch.Tensor,
    visual_metadata: Dict[str, Any],
) -> torch.Tensor:
    """Gather the upstream sparse top-k weights at their actual selected indices."""
    B, _, T, H, W = _feature_shape_from_metadata(visual_metadata)
    num_concepts = int(visual_activations.shape[-1])
    expected = B * T * H * W
    if visual_activations.shape[0] != expected:
        raise ValueError(
            f"visual_activations length mismatch: expected {expected} (=B*T*H*W), got {visual_activations.shape[0]}"
        )
    activations = visual_activations.float().view(B, T, H, W, num_concepts)
    if active_indices.dim() == 5:
        gathered = torch.gather(activations, dim=-1, index=active_indices)
        gathered = gathered.permute(0, 1, 4, 2, 3).contiguous()
        valid = validity_mask.permute(0, 1, 4, 2, 3).to(dtype=gathered.dtype)
        return gathered * valid
    raise ValueError(
        f"active_indices must be [B, T, H, W, K] for per-patch concept selection, got shape {tuple(active_indices.shape)}"
    )


def _detached_concept_out(concept_out: Dict[str, Any]) -> Dict[str, Any]:
    """Shallow copy whose tensors (and nested temporal_out tensors) are detached.

    The original dict is untouched, so the concept losses still see live tensors."""
    copied: Dict[str, Any] = {}
    for key, value in concept_out.items():
        if key == "losses":
            continue
        if torch.is_tensor(value):
            copied[key] = value.detach()
        elif key == "temporal_out" and isinstance(value, dict):
            copied[key] = _detached_concept_out(value)
        else:
            copied[key] = value
    return copied


def _build_shared_visual_modality_from_concept_out(
    concept_out: Dict[str, Any], *, concept_proto_proj: nn.Linear
) -> Dict[str, torch.Tensor]:
    """Use every valid upstream top-k slot, with its original assignment weight."""
    required = (
        "visual_activations",
        "active_visual_prototype_indices",
        "active_visual_prototypes",
        "visual_validity_mask",
        "visual_metadata",
    )
    missing = [key for key in required if key not in concept_out]
    if missing:
        raise ValueError(
            f"concept_out is missing keys required for shared concept activations: {missing}"
        )
    visual_metadata = concept_out["visual_metadata"]
    activations = _gather_active_visual_activations(
        concept_out["visual_activations"],
        concept_out["active_visual_prototype_indices"],
        concept_out["visual_validity_mask"],
        visual_metadata,
    )
    projected_prototypes = concept_proto_proj(concept_out["active_visual_prototypes"])
    return {
        "activations": activations,
        "validity_mask": concept_out["visual_validity_mask"],
        "projected_prototypes": projected_prototypes,
        "similarity_maps": None,
        # For context_mode="relative": which prototype each slot holds, and the bank.
        "prototype_ids": concept_out["active_visual_prototype_indices"],
        "prototype_bank": concept_out.get("visual_prototype_bank"),
    }


def _build_visual_concept_volume(
    concept_out: Dict[str, Any], *, stage: str = "unknown"
) -> Optional[torch.Tensor]:
    visual_repr = concept_out.get("visual_concept_representation")
    visual_metadata = concept_out.get("visual_metadata")
    if not torch.is_tensor(visual_repr) or not isinstance(visual_metadata, dict):
        return None
    if "feature_shape" not in visual_metadata:
        return None
    try:
        B, _, T, H, W = _feature_shape_from_metadata(visual_metadata)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(
            f"Invalid visual_metadata['feature_shape'] at {stage}: {_metadata_feature_shape_repr(visual_metadata)}"
        ) from exc
    expected = B * T * H * W
    if visual_repr.shape[0] != expected:
        raise ValueError(
            f"visual_concept_representation length mismatch at {stage}: expected {expected} (=B*T*H*W from feature_shape {_metadata_feature_shape_repr(visual_metadata)}), got {visual_repr.shape[0]}"
        )
    concept_dim = visual_repr.shape[-1]
    last_frame_volume = (
        visual_repr.reshape(B, T, H, W, concept_dim).permute(0, 4, 1, 2, 3).contiguous()
    )
    window_t = _window_temporal_length(visual_metadata)
    return _expand_last_frame_volume_to_window(last_frame_volume, window_t)


def _build_stage_concept_volume(
    concept_out: Dict[str, Any], *, stage: str = "unknown"
) -> torch.Tensor:
    """Build [B, concept_dim, T, H, W] visual concept volume for one stage."""
    concept_volume = _build_visual_concept_volume(concept_out, stage=stage)
    if concept_volume is None:
        visual_metadata = concept_out.get("visual_metadata")
        raise ValueError(
            f"concept_out at {stage} must provide visual_concept_representation and visual_metadata['feature_shape']; got visual_metadata={_metadata_feature_shape_repr(visual_metadata if isinstance(visual_metadata, dict) else None)}"
        )
    return concept_volume


def _assert_concept_volume_matches_features(
    *,
    stage: str,
    concept_volume: torch.Tensor,
    features_5d: torch.Tensor,
    concept_out: Dict[str, Any],
) -> None:
    if concept_volume.dim() != 5:
        raise ValueError(
            f"Concept volume at {stage} must be 5D [B,concept_dim,T,H,W], got {tuple(concept_volume.shape)}"
        )
    if features_5d.dim() != 5:
        raise ValueError(
            f"features_dict[{stage}] must be 5D [B,C,T,H,W], got {tuple(features_5d.shape)}"
        )
    B_c, concept_dim, T_c, H_c, W_c = concept_volume.shape
    B_f, _, T_f, H_f, W_f = features_5d.shape
    if (
        B_c == B_f
        and T_c == T_f
        and (H_c == H_f)
        and (W_c == W_f)
        and (concept_dim == concept_volume.shape[1])
    ):
        return
    visual_metadata = concept_out.get("visual_metadata")
    metadata = concept_out.get("metadata")
    raise ValueError(
        f"Concept volume / feature volume shape mismatch at {stage}: features_5d shape={tuple(features_5d.shape)}, concept_volume shape={tuple(concept_volume.shape)}, visual_metadata['feature_shape']={_metadata_feature_shape_repr(visual_metadata if isinstance(visual_metadata, dict) else None)}, metadata['feature_shape']={_metadata_feature_shape_repr(metadata if isinstance(metadata, dict) else None)}"
    )


def _crop_or_pad_3d(x: torch.Tensor, target_thw: Tuple[int, int, int]) -> torch.Tensor:
    """Match [T, H, W] via center crop or zero-pad on the temporal/spatial ends."""
    T_t, H_t, W_t = (int(target_thw[0]), int(target_thw[1]), int(target_thw[2]))
    _, _, T, H, W = x.shape
    if T > T_t:
        start = (T - T_t) // 2
        x = x[:, :, start : start + T_t, :, :]
    elif T < T_t:
        x = F.pad(x, (0, 0, 0, 0, 0, T_t - T))
    _, _, T, H, W = x.shape
    if H > H_t:
        start = (H - H_t) // 2
        x = x[:, :, :, start : start + H_t, :]
    elif H < H_t:
        x = F.pad(x, (0, 0, 0, H_t - H))
    _, _, _, H, W = x.shape
    if W > W_t:
        start = (W - W_t) // 2
        x = x[:, :, :, :, start : start + W_t]
    elif W < W_t:
        x = F.pad(x, (0, W_t - W))
    return x


def _align_concept_volume_to_features(
    concept_volume: torch.Tensor, features_5d: torch.Tensor, *, stage: str
) -> torch.Tensor:
    """Align concept volume to decoder features."""
    _, _, T_f, H_f, W_f = features_5d.shape
    _, _, T_c, H_c, W_c = concept_volume.shape
    if T_c != T_f:
        raise ValueError(
            f"Concept volume / feature volume temporal mismatch at {stage}: concept_volume shape={tuple(concept_volume.shape)}, features_5d shape={tuple(features_5d.shape)}"
        )
    if abs(H_c - H_f) > 1 or abs(W_c - W_f) > 1:
        raise ValueError(
            f"Concept volume / feature volume shape mismatch at {stage}: concept_volume shape={tuple(concept_volume.shape)}, features_5d shape={tuple(features_5d.shape)}"
        )
    if (H_c, W_c) != (H_f, W_f):
        concept_volume = _crop_or_pad_3d(concept_volume, (T_f, H_f, W_f))
    return concept_volume


def _crop_or_pad_2d(x: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    """Match [H, W] via center crop or zero-pad on the bottom/right."""
    H_t, W_t = (int(target_hw[0]), int(target_hw[1]))
    _, _, H, W = x.shape
    if H > H_t:
        start = (H - H_t) // 2
        x = x[:, :, start : start + H_t, :]
    elif H < H_t:
        x = F.pad(x, (0, 0, 0, H_t - H))
    _, _, H, W = x.shape
    if W > W_t:
        start = (W - W_t) // 2
        x = x[:, :, :, start : start + W_t]
    elif W < W_t:
        x = F.pad(x, (0, W_t - W))
    return x


class Conv3DGNAct(nn.Module):
    """Conv3d + GroupNorm + ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int | Tuple[int, int, int] = 1,
        padding: int | Tuple[int, int, int] = 0,
        num_groups: int = 8,
    ):
        super().__init__()
        groups = _pick_num_groups(out_channels, num_groups)
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )
        self.norm = nn.GroupNorm(groups, out_channels)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class Conv2DGNAct(nn.Module):
    """Conv2d + GroupNorm + ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 1,
        padding: int = 0,
        num_groups: int = 8,
    ):
        super().__init__()
        groups = _pick_num_groups(out_channels, num_groups)
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )
        self.norm = nn.GroupNorm(groups, out_channels)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class Residual3DRefineBlock(nn.Module):
    """Factorized 3D residual refinement with learnable layer scale."""

    def __init__(
        self,
        channels: int,
        *,
        dropout: float = 0.0,
        num_groups: int = 8,
        layer_scale_init: float = 0.1,
    ):
        super().__init__()
        groups = _pick_num_groups(channels, num_groups)
        self.temporal_dw = nn.Conv3d(
            channels,
            channels,
            kernel_size=(3, 1, 1),
            padding=(1, 0, 0),
            groups=channels,
            bias=False,
        )
        self.spatial_dw = nn.Conv3d(
            channels,
            channels,
            kernel_size=(1, 3, 3),
            padding=(0, 1, 1),
            groups=channels,
            bias=False,
        )
        self.pointwise = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(groups, channels)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout3d(dropout) if dropout > 0.0 else nn.Identity()
        self.layer_scale = nn.Parameter(
            torch.full((1, channels, 1, 1, 1), float(layer_scale_init))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.temporal_dw(x)
        y = self.spatial_dw(y)
        y = self.pointwise(y)
        y = self.norm(y)
        y = self.act(y)
        y = self.dropout(y)
        return residual + self.layer_scale * y


class LearnedSpatialUpsample3D(nn.Module):
    """Learned spatial upsampling for decoder volumes; temporal length is unchanged."""

    def __init__(self, channels: int, *, scale_factor: int = 2, dropout: float = 0.05):
        super().__init__()
        self.scale_factor = int(scale_factor)
        k = self.scale_factor * 2
        p = self.scale_factor // 2
        self.upsample = nn.ConvTranspose3d(
            channels,
            channels,
            kernel_size=(1, k, k),
            stride=(1, self.scale_factor, self.scale_factor),
            padding=(0, p, p),
            output_padding=(0, 0, 0),
            bias=False,
        )
        groups = _pick_num_groups(channels)
        self.norm = nn.GroupNorm(groups, channels)
        self.act = nn.ReLU()
        self.refine = Residual3DRefineBlock(channels, dropout=dropout)

    def forward(
        self, x: torch.Tensor, target_thw: Optional[Tuple[int, int, int]] = None
    ) -> torch.Tensor:
        y = self.upsample(x)
        y = self.act(self.norm(y))
        y = self.refine(y)
        if target_thw is not None:
            y = _crop_or_pad_3d(y, target_thw)
        return y


class LearnedFinalUpsample2D(nn.Module):
    """Learned final upsampling from decoder patch resolution to output resolution."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        *,
        out_channels: int = 1,
        scale_factor: int = 4,
        dropout: float = 0.05,
    ):
        super().__init__()
        if scale_factor < 1 or scale_factor & scale_factor - 1 != 0:
            raise ValueError("scale_factor must be a power of 2")
        self.scale_factor = int(scale_factor)
        num_stages = int(math.log2(self.scale_factor)) if self.scale_factor > 1 else 0
        hidden_channels = max(int(hidden_channels), 1)
        self.upsample_stages = nn.ModuleList()
        ch_in = in_channels
        for _ in range(num_stages):
            self.upsample_stages.append(
                nn.ModuleDict(
                    {
                        "up": nn.ConvTranspose2d(
                            ch_in,
                            hidden_channels,
                            kernel_size=4,
                            stride=2,
                            padding=1,
                            bias=False,
                        ),
                        "refine": Conv2DGNAct(
                            hidden_channels, hidden_channels, kernel_size=3, padding=1
                        ),
                    }
                )
            )
            ch_in = hidden_channels
        head_in = hidden_channels if num_stages > 0 else in_channels
        self.head = nn.Conv2d(head_in, out_channels, kernel_size=1)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()

    def forward(
        self, x: torch.Tensor, target_hw: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        y = x
        for stage in self.upsample_stages:
            y = stage["up"](y)
            y = stage["refine"](y)
            y = self.dropout(y)
        y = self.head(y)
        if target_hw is not None:
            y = _crop_or_pad_2d(y, target_hw)
        return y


_GROUPING_EPS = 1e-06

_PRIORITY_EPS = 1e-06

_MASKED_LOGIT_FILL = -10000.0

_POS_NUM_FREQUENCIES = 8


def _masked_softmax(
    logits: torch.Tensor, validity_mask: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """Numerically safe softmax over valid concept slots."""
    if validity_mask.dim() == 2 and logits.dim() == 3:
        mask = validity_mask.unsqueeze(1).expand(-1, logits.shape[1], -1)
    else:
        mask = validity_mask
    mask = mask.bool()
    masked_logits = logits.float().masked_fill(~mask, -torch.inf)
    has_valid = mask.any(dim=dim, keepdim=True)
    masked_logits = torch.where(
        has_valid, masked_logits, torch.zeros_like(masked_logits)
    )
    weights = torch.softmax(masked_logits, dim=dim)
    weights = weights.clamp_min(torch.finfo(weights.dtype).tiny)
    weights = weights * mask.to(dtype=weights.dtype)
    normalizer = weights.sum(dim=dim, keepdim=True)
    weights = weights / normalizer.clamp_min(_GROUPING_EPS)
    return torch.where(normalizer > 0, weights, torch.zeros_like(weights))


DEFAULT_SALIENCY_TRAIN_ROOT = "/data/quantization/zaima/videosal_datasets/dhf1k/train"
DEFAULT_CENTER_BIAS_DIR = "/data/quantization/zaima/videosal_datasets/dhf1k/position_priors"
CENTER_BIAS_INIT = "center_bias"
_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def compute_center_bias_prior(
    train_root: Union[str, os.PathLike] = DEFAULT_SALIENCY_TRAIN_ROOT,
    size: Tuple[int, int] = (7, 12),
    canvas_hw: Tuple[int, int] = (224, 384),
    frame_step: int = 10,
    cache_dir: Optional[Union[str, os.PathLike]] = DEFAULT_CENTER_BIAS_DIR,
    overwrite: bool = False,
) -> np.ndarray:
    """Mean ground-truth saliency of the TRAINING split on the stage-4 grid.

    Every frame_step-th map of every <video>/maps folder is resized to the model
    canvas (bilinear), area-averaged to ``size`` cells and divided by its own
    sum, so each frame counts equally. The mean is cached as .npy with a .json
    provenance file and reused on later calls. Only training maps are read."""
    from PIL import Image

    h, w = int(size[0]), int(size[1])
    root = Path(train_root).expanduser()
    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir).expanduser() / f"center_bias_{root.name}_{h}x{w}_step{int(frame_step)}.npy"
        if cache.is_file() and not overwrite:
            prior = np.load(cache)
            if prior.shape == (h, w) and np.isfinite(prior).all():
                return prior.astype(np.float32)
    map_dirs = sorted(p for p in root.glob("*/maps") if p.is_dir())
    if not map_dirs:
        raise FileNotFoundError(f"No <video>/maps folders under {root}.")
    canvas_h, canvas_w = int(canvas_hw[0]), int(canvas_hw[1])
    if canvas_h % h or canvas_w % w:
        raise ValueError("canvas_hw must be a multiple of the prior size.")
    total = np.zeros((h, w), np.float64)
    count = 0
    for directory in map_dirs:
        files = sorted(p for p in directory.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
        for path in files[:: max(int(frame_step), 1)]:
            with Image.open(path) as image:
                values = np.asarray(
                    image.convert("F").resize((canvas_w, canvas_h), Image.Resampling.BILINEAR),
                    np.float64,
                )
            cells = values.reshape(h, canvas_h // h, w, canvas_w // w).mean(axis=(1, 3))
            mass = cells.sum()
            if np.isfinite(mass) and mass > 0:
                total += cells / mass
                count += 1
    if count == 0:
        raise ValueError(f"No nonempty saliency maps under {root}.")
    prior = (total / count).astype(np.float32)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".npy", delete=False) as handle:
            np.save(handle, prior)
            temporary = Path(handle.name)
        os.replace(temporary, cache)
        cache.with_suffix(".json").write_text(json.dumps({
            "definition": "mean of per-frame normalised GT saliency, area-averaged to the stage-4 grid",
            "train_root": str(root.resolve()), "size": [h, w], "canvas_hw": [canvas_h, canvas_w],
            "frame_step": int(frame_step), "frames": count, "videos": len(map_dirs)}, indent=2))
    return prior


def _analytic_center_bias(size: Tuple[int, int]) -> np.ndarray:
    """Fallback when the training maps are unavailable: separable Gaussian, sigma = 1/4 extent."""
    h, w = int(size[0]), int(size[1])
    y = np.exp(-0.5 * ((np.arange(h) - (h - 1) / 2) / max(h / 4, 1e-6)) ** 2)
    x = np.exp(-0.5 * ((np.arange(w) - (w - 1) / 2) / max(w / 4, 1e-6)) ** 2)
    return np.outer(y, x).astype(np.float32)


def _load_position_prior_array(
    init: Any, size: Tuple[int, int] = (7, 12)
) -> Optional[torch.Tensor]:
    """Mean-saliency prior as a float32 [h, w] tensor (array, tensor, .npy path, or "center_bias")."""
    if init is None:
        return None
    if isinstance(init, str) and init == CENTER_BIAS_INIT:
        try:
            init = compute_center_bias_prior(size=size)
        except (OSError, ValueError) as error:
            import warnings

            warnings.warn(
                f"Dataset centre bias unavailable ({error}); using an analytic centre Gaussian "
                "as the initial position prior.",
                RuntimeWarning,
                stacklevel=2,
            )
            init = _analytic_center_bias(size)
    elif isinstance(init, (str, os.PathLike)):
        init = np.load(str(init))
    if not torch.is_tensor(init):
        init = np.asarray(init)
    return torch.as_tensor(init, dtype=torch.float32)


def checkpoint_state_dict(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    """The model state dict inside a training checkpoint (or the dict itself)."""
    for key in ("model_state_dict", "state_dict", "model"):
        value = checkpoint.get(key) if isinstance(checkpoint, dict) else None
        if isinstance(value, dict) and any(torch.is_tensor(v) for v in value.values()):
            return value
    return checkpoint


def checkpoint_uses_source_weights(checkpoint: Dict[str, Any]) -> bool:
    """True if the checkpoint has source-weighted gate parameters."""
    return any(".source_weight_mlp." in key for key in checkpoint_state_dict(checkpoint))


def resolve_checkpoint_model_kwargs(
    model_kwargs: Dict[str, Any], checkpoint: Dict[str, Any]
) -> Dict[str, Any]:
    """Fill source_weighted_gate from the checkpoint when the config does not say.

    Older configs omit the flag, and the constructor default is now True; this
    keeps checkpoints trained with the single slot softmax loadable."""
    kwargs = dict(model_kwargs)
    if "source_weighted_gate" not in kwargs:
        kwargs["source_weighted_gate"] = checkpoint_uses_source_weights(checkpoint)
    return kwargs


@torch.no_grad()
def summarize_source_weights(
    prediction_out: Dict[str, Any], stage: str = "stage4"
) -> Optional[Dict[str, float]]:
    """Mean source weight per source over a batch (needs decoder diagnostics).

    Use it to watch that position does not take over: if it dominates, raise
    position_source_dropout."""
    weights = (prediction_out.get("stage_source_weights") or {}).get(stage)
    if weights is None:
        return None
    names = prediction_out.get("gate_source_names") or ("visual", "temporal", "position")
    means = weights.float().mean(dim=tuple(i for i in range(weights.dim()) if i != 2))
    return {name: float(value) for name, value in zip(names, means)}


def _position_prior_logits(prior: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    """Logits of a spatial softmax proportional to a nonnegative mean-saliency map."""
    prior = torch.as_tensor(prior, dtype=torch.float32)
    if prior.dim() != 2:
        raise ValueError(f"position prior must be [h, w], got {tuple(prior.shape)}")
    if tuple(prior.shape) != tuple(size):
        prior = F.interpolate(
            prior[None, None], size=tuple(size), mode="bilinear", align_corners=False
        )[0, 0]
    prior = prior.clamp_min(0.0) + 1e-06
    return (prior / prior.mean()).log()


def _sinusoidal_2d_encoding(
    x: torch.Tensor, y: torch.Tensor, num_frequencies: int
) -> torch.Tensor:
    """Fixed sinusoidal encoding of normalized coordinates in ``[0, 1]``."""
    freqs = (
        2.0 ** torch.arange(num_frequencies, device=x.device, dtype=x.dtype) * math.pi
    )
    x_ang = x.unsqueeze(-1) * freqs
    y_ang = y.unsqueeze(-1) * freqs
    return torch.cat([x_ang.sin(), x_ang.cos(), y_ang.sin(), y_ang.cos()], dim=-1)


def _normalise_refine_factor(max_factor: Optional[float]) -> Optional[float]:
    """None for off (None or 1); otherwise a finite factor > 1."""
    if max_factor is None:
        return None
    value = float(max_factor)
    if not math.isfinite(value) or value < 1.0:
        raise ValueError(f"stage3_refine_max_factor must be None or >= 1, got {max_factor}")
    return None if value == 1.0 else value


def _prototype_frame_saliency(
    terms: Dict[str, torch.Tensor], last: torch.Tensor
) -> torch.Tensor:
    """[F, M] activation-weighted mean ground truth of the patches activating a prototype.

    last: [F, 1, h, w] last-frame saliency. 0 where a prototype is absent."""
    ids = terms["prototype_ids"]
    activations = terms["activations"].detach().float()
    shares = terms["shares"].detach().float()
    H, W = terms["spatial_hw"]
    F_, N = ids.shape
    if last.shape[0] != F_:
        raise ValueError(
            f"The duel losses need one saliency map per frame, got {last.shape[0]} for {F_}"
        )
    cells = F.adaptive_avg_pool2d(last.to(shares.device), (H, W)).reshape(F_, H * W)
    slots = cells.repeat_interleave(N // (H * W), dim=1)  # [F, N], patch order
    mass = torch.zeros_like(shares).scatter_add_(1, ids, activations)
    weighted = torch.zeros_like(shares).scatter_add_(1, ids, activations * slots)
    return weighted / mass.clamp_min(1e-12)


def _context_targets(terms: Dict[str, torch.Tensor], saliency_maps: torch.Tensor) -> torch.Tensor:
    """[F, M] log(1 + prototype saliency / frame mean), detached.

    Relative to the frame because the gate is; the log only keeps a few extreme patches
    from dominating the pair weights (the order of two frames does not change)."""
    last = prepare_saliency_sequence(saliency_maps)[:, :, -1].detach().float()
    last = last / last.mean((-3, -2, -1), keepdim=True).clamp_min(1e-12)
    return torch.log1p(_prototype_frame_saliency(terms, last))


def context_loss(
    stage_terms: Dict[str, Dict[str, Dict[str, torch.Tensor]]],
    saliency_maps: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(loss, accuracy): a prototype's contextual score should rise with its saliency.

    For prototype n active in frames A (current) and B (current or remembered):
        softplus(-(c_n^A - c_n^B) sign(S_n^A - S_n^B) / tau),
    weighted by sqrt(share_n^A share_n^B) |S_n^A - S_n^B|. c is the contextual score minus
    the frame's share-weighted average (the softmax ignores a shift of a whole frame), S is
    _context_targets. The unary score is the same in both frames, so it cancels.
    Remembered frames store only shares and saliency; their contextual scores are
    recomputed here from the CURRENT duel table, so they are never stale and also train
    it. Shares and targets are detached. Averaged over sources and stages. accuracy is the
    weighted share of pairs in the right order (0.5 = chance)."""
    losses: List[torch.Tensor] = []
    accuracies: List[torch.Tensor] = []
    reference = None
    for sources in stage_terms.values():
        for terms in sources.values():
            margins = terms["margins"]
            reference = margins
            with torch.autocast(device_type=margins.device.type, enabled=False):
                result = torch.tanh(0.5 * margins.float())
                current = terms["shares"].detach().float()
                shares = torch.cat([current, terms["memory_shares"].float()])
                target = torch.cat(
                    [_context_targets(terms, saliency_maps), terms["memory_targets"].float()]
                )
                context = (shares - terms["typical"].float()) @ result.T  # [F + Q, M]
                context = context - (shares * context).sum(-1, keepdim=True)
                n = len(current)
                gap = target[:n, None] - target[None]  # [F, F + Q, M]
                # A frame paired with itself has gap 0, so it weighs nothing.
                weight = (shares[:n, None] * shares[None]).sqrt() * gap.abs()
                total = weight.sum()
                if not bool(total > 0):
                    continue
                signed = (context[:n, None] - context[None]) * gap.sign() / terms["tau"]
                losses.append((weight * F.softplus(-signed)).sum() / total)
                right = (signed.detach() > 0).float() + 0.5 * (signed.detach() == 0).float()
                accuracies.append((weight * right).sum() / total)
    if not losses:
        return reference.sum() * 0.0, reference.new_tensor(float("nan"))
    return torch.stack(losses).mean(), torch.stack(accuracies).mean()


def neighborhood_loss(
    stage_terms: Dict[str, Dict[str, Dict[str, Any]]],
    saliency_maps: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(loss, accuracy): of two patches with the SAME best prototype in the SAME frame,
    the more salient one should have the higher contextual score.

        softplus(-(c_i - c_j) sign(y_i - y_j) / tau),  weight sqrt(a_i a_j) |y_i - y_j|

    y = log(1 + patch saliency / frame mean). The unary score is equal in both patches, so
    only the contextual score can lower this loss; it trains b only. Averaged over
    frames, sources and stages. accuracy: weighted share of pairs in the right order (0.5 =
    chance, also while b is 0)."""
    last = prepare_saliency_sequence(saliency_maps)[:, :, -1].detach().float()
    last = last / last.mean((-3, -2, -1), keepdim=True).clamp_min(1e-12)
    losses: List[torch.Tensor] = []
    accuracies: List[torch.Tensor] = []
    reference = None
    for sources in stage_terms.values():
        for terms in sources.values():
            context = terms["context"].float()  # [F, H*W, K]
            reference = context
            F_, P, _ = context.shape
            if last.shape[0] != F_:
                raise ValueError(
                    f"neighborhood_loss needs one saliency map per frame, got {last.shape[0]} for {F_}"
                )
            target = F.adaptive_avg_pool2d(last.to(context.device), terms["spatial_hw"])
            target = torch.log1p(target.reshape(F_, P))
            activation, slot = terms["activations"].detach().float().max(-1)
            ids = terms["prototype_ids"].gather(-1, slot[..., None])[..., 0]
            score = context.gather(-1, slot[..., None])[..., 0]
            gap = target[:, :, None] - target[:, None]  # [F, P, P]
            weight = (activation[:, :, None] * activation[:, None]).clamp_min(0).sqrt()
            weight = weight * gap.abs() * (ids[:, :, None] == ids[:, None])
            total = weight.sum((1, 2))
            ok = total > 0
            if not bool(ok.any()):
                continue
            signed = (score[:, :, None] - score[:, None]) * gap.sign() / terms["tau"]
            losses.append(((weight * F.softplus(-signed)).sum((1, 2))[ok] / total[ok]).mean())
            signed = signed.detach()
            right = (signed > 0).float() + 0.5 * (signed == 0).float()
            accuracies.append(((weight * right).sum((1, 2))[ok] / total[ok]).mean())
    if not losses:
        return reference.sum() * 0.0, reference.new_tensor(float("nan"))
    return torch.stack(losses).mean(), torch.stack(accuracies).mean()


def duel_loss(
    stage_terms: Dict[str, Dict[str, Dict[str, torch.Tensor]]],
    saliency_maps: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(loss, accuracy): the more salient of two concepts in a frame should win.

    stage_terms[stage][source] holds margins [M, M] (d_nm, the log-odds that n is
    more salient than m) and, per frame, prototype_ids / activations [F, N] and
    shares [F, M]. A concept's saliency S_n is the activation-weighted mean ground
    truth of the frame's patches that activate it. Per frame:
        sum_nm w_nm BCE(sigmoid(d_nm), S_n > S_m) / sum_nm w_nm,
        w_nm = share_n share_m |S_n - S_m|,
    averaged over frames, then over sources and stages. Ties weigh nothing. The
    targets and weights are detached, so only the margins are trained. accuracy
    is the same weighted share of pairs whose winner is right (0.5 = chance)."""
    last = prepare_saliency_sequence(saliency_maps)[:, :, -1].detach()  # [B, 1, h, w]
    losses: List[torch.Tensor] = []
    accuracies: List[torch.Tensor] = []
    reference = None
    for sources in stage_terms.values():
        for terms in sources.values():
            margins = terms["margins"].float()
            reference = margins
            shares = terms["shares"].detach().float()
            saliency = _prototype_frame_saliency(terms, last)
            frame_losses, frame_accuracies = [], []
            for frame in range(len(shares)):
                present = shares[frame].nonzero(as_tuple=True)[0]
                share, value = shares[frame, present], saliency[frame, present]
                gap = value[:, None] - value[None, :]
                weight = share[:, None] * share[None, :] * gap.abs()
                total = weight.sum()
                if not bool(total > 0):
                    continue
                signed = margins[present][:, present] * gap.sign()
                frame_losses.append((weight * F.softplus(-signed)).sum() / total)
                right = (signed.detach() > 0).float() + 0.5 * (signed.detach() == 0).float()
                frame_accuracies.append((weight * right).sum() / total)
            if frame_losses:
                losses.append(torch.stack(frame_losses).mean())
                accuracies.append(torch.stack(frame_accuracies).mean())
    if not losses:
        return reference.sum() * 0.0, reference.new_tensor(float("nan"))
    return torch.stack(losses).mean(), torch.stack(accuracies).mean()


def _bound_gate_to_reference(
    result: Dict[str, Any], reference_gate: torch.Tensor, max_factor: float
) -> Dict[str, Any]:
    """Make ``result``'s gate a bounded refinement of ``reference_gate``.

    result: a priority output with patch_priority_gate [B, T, H, W] (mean 1).
    reference_gate: the coarser stage's gate [B, T', h, w]; its last frame is
    copied onto the cells it covers (same indexing as the dependency loss).
    G = normalise(G_ref_up * exp(beta * tanh(r / beta))), r = log(G_raw / G_ref_up),
    beta = ln(max_factor). Everything that splits the gate (source contributions,
    concept priorities) is rescaled per cell by G / G_raw, so the shares still
    add up to the applied gate. The raw gate and the log-correction are kept."""
    raw = result["patch_priority_gate"].float()
    B, T, H, W = raw.shape
    ref = reference_gate[:, -1:].float().to(raw.device)
    h, w = ref.shape[-2:]
    rows = torch.arange(H, device=raw.device) * h // H
    cols = torch.arange(W, device=raw.device) * w // W
    ref_up = ref.index_select(-2, rows).index_select(-1, cols).expand(B, T, H, W)
    beta = math.log(float(max_factor))
    r = torch.log(raw + _PRIORITY_EPS) - torch.log(ref_up + _PRIORITY_EPS)
    correction = beta * torch.tanh(r / beta)
    unnormalised = ref_up * torch.exp(correction)
    gate = unnormalised / unnormalised.mean(dim=(-2, -1), keepdim=True).clamp_min(
        _PRIORITY_EPS
    )
    scale = gate / raw.clamp_min(_PRIORITY_EPS)  # per cell, shared by every share
    distribution = gate / float(H * W)
    out = dict(result)
    out.update(
        {
            "priority_mask": gate.unsqueeze(1),
            "patch_priority_gate": gate,
            "patch_priority_distribution": distribution,
            "patch_priority_map": distribution,
            "patch_priority_gate_raw": raw,
            "refine_reference_gate": ref_up,
            "refine_log_correction": correction,
            "refine_max_factor": max_factor,
        }
    )
    if torch.is_tensor(result.get("concept_priorities")):
        out["concept_priorities"] = result["concept_priorities"] * scale.unsqueeze(2).to(
            result["concept_priorities"].dtype
        )
    if torch.is_tensor(result.get("source_contributions")):
        out["source_contributions"] = result["source_contributions"] * scale.unsqueeze(
            2
        ).to(result["source_contributions"].dtype)
    return out


class DecoderBlock(nn.Module):
    """FiLM, decoder fusion, refinement, then last-slice residual spatial mask."""

    def __init__(
        self,
        feature_channels: int,
        concept_dim: int,
        decoder_channels: int,
        dropout: float = 0.05,
        mask_embed_dim: Optional[int] = None,
        assignment_temperature: float = 0.07,
        priority_temperature: float = 0.1,
        use_null_prototype: bool = True,
        enable_patch_prioritization: bool = False,
        priority_mode: Optional[str] = None,
        use_shared_concept_activations: bool = False,
        factorized_rank: int = 32,
        pos_num_frequencies: int = _POS_NUM_FREQUENCIES,
        prototype_spatial_mask_strength: float = 1.0,
        fine_unary_mask_strength: float = 1.0,
        include_backbone_in_fusion: bool = True,
        temporal_concept_dim: Optional[int] = None,
        seed_from_mask: bool = False,
        source_weighted_gate: bool = False,
        enable_position_source: bool = False,
        position_prior_resolution: Tuple[int, int] = (7, 12),
        position_prior_init: Optional[torch.Tensor] = None,
        position_source_dropout: float = 0.0,
        context_mode: str = "raw",
        context_bank_sizes: Optional[Dict[str, int]] = None,
        neighborhood_radius: int = 1,
        neighborhood_grid: Tuple[int, int] = (7, 12),
    ):
        super().__init__()
        if context_mode not in CONTEXT_MODES:
            raise ValueError(f"context_mode must be one of {CONTEXT_MODES}, got {context_mode!r}")
        if assignment_temperature <= 0.0:
            raise ValueError(
                f"assignment_temperature must be > 0, got {assignment_temperature}"
            )
        if priority_temperature <= 0.0:
            raise ValueError(
                f"priority_temperature must be > 0, got {priority_temperature}"
            )
        if factorized_rank < 1:
            raise ValueError(f"factorized_rank must be >= 1, got {factorized_rank}")
        if pos_num_frequencies < 1:
            raise ValueError(
                f"pos_num_frequencies must be >= 1, got {pos_num_frequencies}"
            )
        if not 0.0 <= prototype_spatial_mask_strength <= 1.0:
            raise ValueError(
                f"prototype_spatial_mask_strength must be in [0, 1], got {prototype_spatial_mask_strength}"
            )
        if not 0.0 <= fine_unary_mask_strength <= 1.0:
            raise ValueError(
                f"fine_unary_mask_strength must be in [0, 1], got {fine_unary_mask_strength}"
            )
        if priority_mode is None:
            priority_mode = "pairwise" if enable_patch_prioritization else "none"
        if priority_mode not in _PRIORITY_MODES:
            raise ValueError(
                f"priority_mode must be one of {_PRIORITY_MODES}, got {priority_mode!r}"
            )
        self.concept_dim = int(concept_dim)
        self.mask_embed_dim = (
            int(mask_embed_dim)
            if mask_embed_dim is not None
            else max(decoder_channels // 2, 32)
        )
        self.assignment_temperature = float(assignment_temperature)
        self.priority_temperature = float(priority_temperature)
        self.use_null_prototype = bool(use_null_prototype)
        self.priority_mode = str(priority_mode)
        self.use_shared_concept_activations = bool(use_shared_concept_activations)
        self.factorized_rank = int(factorized_rank)
        self.pos_num_frequencies = int(pos_num_frequencies)
        self.pos_dim = 4 * self.pos_num_frequencies
        self.temporal_proto_proj = (
            nn.Linear(temporal_concept_dim, self.mask_embed_dim)
            if temporal_concept_dim is not None
            else None
        )
        self.source_weighted_gate = bool(source_weighted_gate) and priority_mode in (
            "pairwise",
            "unary_mask",
        )
        # Source-weighted tokens hold one source each, so no cross-source half.
        self.token_dim = (
            self.mask_embed_dim
            * (
                2
                if (self.temporal_proto_proj is not None and not self.source_weighted_gate)
                else 1
            )
            + self.pos_dim
            + 1
        )
        if not 0.0 <= position_source_dropout < 1.0:
            raise ValueError(
                f"position_source_dropout must be in [0, 1), got {position_source_dropout}"
            )
        self.position_source_dropout = float(position_source_dropout)
        self.enable_position_source = bool(enable_position_source) and self.source_weighted_gate
        self.ablated_sources: Tuple[str, ...] = ()
        # Test-time score-term ablation (see ablate_score_terms); empty = off.
        self.ablated_score_terms: Tuple[str, ...] = ()
        # While terms are ablated: term -> [sum of mean |term| before zeroing, calls].
        # Test-time: also zero the source-weight MLP input of ablated sources, so a
        # removed source cannot steer the split between the others. Off = earlier
        # behaviour (only the removed source's weight is masked).
        self.zero_ablated_source_summaries: bool = False
        self.ablated_score_term_stats: Dict[str, List[float]] = {}
        # Set on the stage-3 block by the decoder (bounded refinement of stage 4).
        self.refine_max_factor: Optional[float] = None
        if self.enable_position_source:
            h0, w0 = int(position_prior_resolution[0]), int(position_prior_resolution[1])
            if h0 < 1 or w0 < 1:
                raise ValueError("position_prior_resolution must be positive.")
            self.position_prior = nn.Parameter(
                torch.zeros(h0, w0)
                if position_prior_init is None
                else _position_prior_logits(position_prior_init, (h0, w0))
            )
            self.position_summary_proj = nn.Linear(1, self.mask_embed_dim)
        else:
            self.position_prior = None
            self.position_summary_proj = None
        self.prototype_spatial_mask_strength = float(prototype_spatial_mask_strength)
        self.prototype_application_position = "post_refine"
        self.fine_unary_mask_strength = float(fine_unary_mask_strength)
        self.include_backbone_in_fusion = bool(include_backbone_in_fusion)
        self.seed_from_mask = bool(seed_from_mask)
        if self.seed_from_mask and self.priority_mode not in ("pairwise", "unary_mask"):
            raise ValueError("seed_from_mask requires a prototype gate (pairwise or unary_mask).")
        priority_hidden = max(int(decoder_channels), 32)
        self.feature_proj = Conv3DGNAct(
            feature_channels, decoder_channels, kernel_size=1, padding=0
        )
        self.concept_proj = Conv3DGNAct(
            concept_dim, decoder_channels, kernel_size=1, padding=0
        )
        self.prev_proj = Conv3DGNAct(
            decoder_channels, decoder_channels, kernel_size=1, padding=0
        )
        self.prev_upsample = LearnedSpatialUpsample3D(
            decoder_channels, scale_factor=2, dropout=dropout
        )
        self.film = nn.Conv3d(decoder_channels, decoder_channels * 2, kernel_size=1)
        self.refine1 = Residual3DRefineBlock(decoder_channels, dropout=dropout)
        self.refine2 = Residual3DRefineBlock(decoder_channels, dropout=dropout)
        self.prev_scale = nn.Parameter(torch.tensor(1.0))
        self.mask_seed = (
            nn.Sequential(
                nn.Conv3d(
                    3 if self.source_weighted_gate else 1,
                    decoder_channels,
                    kernel_size=1,
                ),
                nn.GroupNorm(_pick_num_groups(decoder_channels), decoder_channels),
                nn.ReLU(),
            )
            if self.seed_from_mask
            else None
        )
        if self.priority_mode in ("pairwise", "unary_mask"):
            self.feature_token_proj = (
                None
                if self.use_shared_concept_activations
                else nn.Linear(decoder_channels, self.mask_embed_dim)
            )
            self.concept_proto_proj = nn.Linear(concept_dim, self.mask_embed_dim)
            self.unary_priority_mlp = (
                None
                if self.source_weighted_gate
                else nn.Sequential(
                    nn.Linear(self.token_dim, priority_hidden),
                    nn.ReLU(),
                    nn.Linear(priority_hidden, 1, bias=False),
                )
            )
            self.null_prototype = nn.Parameter(torch.randn(self.concept_dim) * 0.02)
        else:
            self.feature_token_proj = None
            self.concept_proto_proj = None
            self.unary_priority_mlp = None
            self.null_prototype = None
        if self.priority_mode == "pairwise":
            if self.source_weighted_gate:
                self.factor_query = None
                self.factor_key = None
            else:
                self.factor_query = nn.Sequential(
                    nn.Linear(self.token_dim, priority_hidden),
                    nn.ReLU(),
                    nn.Linear(priority_hidden, self.factorized_rank, bias=False),
                )
                self.factor_key = nn.Sequential(
                    nn.Linear(self.token_dim, priority_hidden),
                    nn.ReLU(),
                    nn.Linear(priority_hidden, self.factorized_rank, bias=False),
                )
                nn.init.normal_(self.factor_query[-1].weight, std=0.001)
                nn.init.normal_(self.factor_key[-1].weight, std=0.0012)
            self.raw_spatial_frequency_weights = nn.Parameter(
                torch.zeros(2 * self.pos_num_frequencies)
            )
            self.raw_spatial_strength = nn.Parameter(torch.tensor(-2.1972246))
            self.raw_pairwise_strength = nn.Parameter(
                torch.tensor(_RELATIVE_STRENGTH_INIT if context_mode == "relative" else 0.0)
            )
        else:
            self.factor_query = None
            self.factor_key = None
            self.raw_pairwise_strength = None
            self.raw_spatial_frequency_weights = None
            self.raw_spatial_strength = None
        if self.source_weighted_gate:
            prototype_sources = ["visual"]
            if self.temporal_proto_proj is not None:
                prototype_sources.append("temporal")

            def _unary_head() -> nn.Sequential:
                return nn.Sequential(
                    nn.Linear(self.token_dim, priority_hidden),
                    nn.ReLU(),
                    nn.Linear(priority_hidden, 1, bias=False),
                )

            def _factor_head(std: float) -> nn.Sequential:
                head = nn.Sequential(
                    nn.Linear(self.token_dim, priority_hidden),
                    nn.ReLU(),
                    nn.Linear(priority_hidden, self.factorized_rank, bias=False),
                )
                nn.init.normal_(head[-1].weight, std=std)
                return head

            self.source_unary_mlps = nn.ModuleDict(
                {name: _unary_head() for name in prototype_sources}
            )
            if self.priority_mode == "pairwise" and context_mode != "neighborhood":
                self.source_factor_query = nn.ModuleDict(
                    {name: _factor_head(0.001) for name in prototype_sources}
                )
                self.source_factor_key = nn.ModuleDict(
                    {name: _factor_head(0.0012) for name in prototype_sources}
                )
            else:
                self.source_factor_query = None
                self.source_factor_key = None
            # Order: visual, temporal, position. Zero init gives equal source weights.
            self.source_weight_mlp = nn.Sequential(
                nn.Linear(3 * self.mask_embed_dim, priority_hidden),
                nn.ReLU(),
                nn.Linear(priority_hidden, 3),
            )
            nn.init.zeros_(self.source_weight_mlp[-1].weight)
            nn.init.zeros_(self.source_weight_mlp[-1].bias)
        else:
            self.source_unary_mlps = None
            self.source_factor_query = None
            self.source_factor_key = None
            self.source_weight_mlp = None
        # Stages without a contextual score have nothing to make relative.
        self.context_mode = context_mode if self.priority_mode == "pairwise" else "raw"
        self.source_context_beta = None
        if self.context_mode in ("relative", "duel", "neighborhood"):
            if not (self.source_weighted_gate and self.use_shared_concept_activations):
                raise ValueError(
                    f"context_mode={self.context_mode!r} needs source_weighted_gate=True and "
                    "use_shared_concept_activations=True."
                )
            for name in self.source_unary_mlps:
                size = int((context_bank_sizes or {}).get(name) or 0)
                if size < 2:
                    raise ValueError(
                        f"context_mode={self.context_mode!r} needs the {name} bank size."
                    )
                if self.context_mode == "neighborhood":
                    # Per place: mean over training frames of the activation share of
                    # every prototype in the patch there, [H*W, M].
                    self.register_buffer(
                        f"place_share_{name}",
                        torch.zeros(int(neighborhood_grid[0]) * int(neighborhood_grid[1]), size),
                    )
                    continue
                if self.context_mode == "duel":
                    # Mean over training frames of each prototype's activation share.
                    self.register_buffer(f"duel_share_{name}", torch.zeros(size))
                    # Recent training frames for context_loss; never in checkpoints.
                    for kind in ("shares", "targets"):
                        self.register_buffer(
                            f"context_memory_{kind}_{name}",
                            torch.zeros(_CONTEXT_MEMORY_FRAMES, size),
                            persistent=False,
                        )
                    continue
                # Mean over frames of share_i * share_j, without / with the spatial kernel.
                self.register_buffer(f"context_cooccurrence_{name}", torch.zeros(size, size))
                self.register_buffer(
                    f"context_cooccurrence_spatial_{name}", torch.zeros(size, size)
                )
            self.register_buffer("context_updates", torch.zeros((), dtype=torch.long))
        if self.context_mode == "duel":
            self._context_memory_seen = {name: 0 for name in self.source_factor_query}
            # Marks a checkpoint whose comparison heads were trained as duels.
            self.register_buffer("duel_format", torch.ones((), dtype=torch.long))
        if self.context_mode == "neighborhood":
            self.neighborhood_radius = int(neighborhood_radius)
            self.neighborhood_grid = (int(neighborhood_grid[0]), int(neighborhood_grid[1]))
            # b_n from the prototype; 0 at the start, so the score starts as the unary one.
            self.source_context_beta = nn.ModuleDict(
                {name: nn.Sequential(
                    nn.Linear(self.token_dim, priority_hidden),
                    nn.ReLU(),
                    nn.Linear(priority_hidden, 1),
                ) for name in self.source_unary_mlps}
            )
            for head in self.source_context_beta.values():
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
        if self.context_mode in ("duel", "neighborhood"):
            # Unused here (no lambda, no spatial kernel). Kept, frozen, so checkpoints
            # from the other modes load and code reading them still works.
            for parameter in (
                self.raw_pairwise_strength,
                self.raw_spatial_strength,
                self.raw_spatial_frequency_weights,
            ):
                parameter.requires_grad = False

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        if (
            self.context_mode == "duel"
            and prefix + "duel_format" not in state_dict
            and any(key.startswith(prefix + "source_factor_query.") for key in state_dict)
        ):
            # Checkpoint from another mode. Its unary MLP becomes the duel strength;
            # its comparison heads were trained for another calculation, so they start
            # fresh, and its context statistics do not apply.
            import warnings

            warnings.warn(
                "Loading a checkpoint from another context_mode into a 'duel' model: its "
                "comparison heads are discarded. Right for fine-tuning; to EVALUATE that "
                "checkpoint, build the model with its own context_mode instead.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.reset_context_heads()
            for key in list(state_dict):
                if key.startswith(prefix + "context_"):
                    del state_dict[key]
            for name in ("source_factor_query", "source_factor_key"):
                for key, value in getattr(self, name).state_dict(prefix=f"{prefix}{name}.").items():
                    state_dict[key] = value.detach().clone()
        if self.context_mode == "neighborhood" and not any(
            key.startswith(prefix + "source_context_beta.") for key in state_dict
        ) and any(key.startswith(prefix + "source_unary_mlps.") for key in state_dict):
            # Checkpoint from an arena mode: keep its unary scores, drop its arena.
            if prefix + "duel_format" in state_dict:
                error_msgs.append(
                    "A context_mode='duel' checkpoint has no separate unary score (it is a duel "
                    "result), so it cannot start a 'neighborhood' model. Use a 'raw' or "
                    "'relative' checkpoint."
                )
            import warnings

            warnings.warn(
                "Loading a checkpoint from another context_mode into a 'neighborhood' model: its "
                "arena is discarded and the contextual score starts at 0. Right for fine-tuning; "
                "to EVALUATE that checkpoint, build the model with its own context_mode instead.",
                RuntimeWarning,
                stacklevel=2,
            )
            for key in list(state_dict):
                if key.startswith(tuple(prefix + part for part in (
                    "source_factor_query.", "source_factor_key.", "context_", "duel_"
                ))):
                    del state_dict[key]
            for key, value in self.source_context_beta.state_dict(prefix=f"{prefix}source_context_beta.").items():
                state_dict[key] = value.detach().clone()
        if self.context_mode == "neighborhood":
            self._convert_other_neighborhood_versions(state_dict, prefix, error_msgs)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        # A checkpoint from context_mode="raw" has no tables: start them empty.
        for name, _ in self.named_buffers(recurse=False):
            if name.startswith(("context_", "duel_", "place_share_")) and prefix + name in missing_keys:
                missing_keys.remove(prefix + name)

    def _convert_other_neighborhood_versions(self, state_dict, prefix, error_msgs) -> None:
        """Checkpoints of the versions with other neighbour weights. Only the first, b_n . E[place],
        can be used: b_n becomes its average over the places."""
        switches = [prefix + name for name in ("pair_weights", "typical_kind", "own_concept_gate")]
        if any(int(state_dict[key]) for key in switches if key in state_dict):
            error_msgs.append(
                "This checkpoint was trained with another contextual score (concept pairs, one typical "
                "score per frame, or the own-concept gate). Use the model.py it was trained with."
            )
            return
        for key in list(state_dict):
            if key in switches or key.startswith(prefix + "source_pair_mlp."):
                del state_dict[key]
        converted = False
        for name, head in self.source_context_beta.items():
            embedding = state_dict.pop(f"{prefix}source_neighbor_embedding.{name}", None)
            if embedding is None:
                continue
            average = embedding.float().mean(0)  # over the places, [d]
            last = f"{prefix}source_context_beta.{name}.{len(head) - 1}."
            state_dict[last + "weight"] = (average @ state_dict[last + "weight"].float())[None]
            state_dict[last + "bias"] = (average @ state_dict[last + "bias"].float())[None]
            converted = True
        if converted:
            import warnings

            warnings.warn(
                "Loading a checkpoint trained with weights per relative place (b_n . E): every concept "
                "keeps its average weight over the places. Right for fine-tuning; to EVALUATE that "
                "checkpoint as it was trained, use the model.py with E.",
                RuntimeWarning,
                stacklevel=2,
            )

    @torch.no_grad()
    def reset_context_heads(self) -> None:
        """Fresh comparison heads and starting lambda (no-op for "raw" / no context).

        For fine-tuning a context_mode="raw" checkpoint in "relative" mode: its heads and
        lambda were trained for the other calculation. Every other weight is kept.
        In "duel" mode this restarts the matchups and keeps the strengths; loading a
        checkpoint from another mode already does it."""
        if self.context_mode not in ("relative", "duel"):
            return
        for heads, std in ((self.source_factor_query, 0.001), (self.source_factor_key, 0.0012)):
            for head in heads.values():
                head[0].reset_parameters()
                nn.init.normal_(head[-1].weight, std=std)
        if self.context_mode == "relative":
            self.raw_pairwise_strength.fill_(_RELATIVE_STRENGTH_INIT)

    @property
    def spatial_strength(self) -> torch.Tensor:
        if self.raw_spatial_strength is None:
            raise RuntimeError(
                "spatial_strength is only defined when priority_mode='pairwise'"
            )
        return torch.sigmoid(self.raw_spatial_strength)

    @property
    def pairwise_strength(self) -> torch.Tensor:
        if self.raw_pairwise_strength is None:
            raise RuntimeError(
                "pairwise_strength is only defined when priority_mode='pairwise'"
            )
        if self.context_mode in ("duel", "neighborhood"):  # z = (unary + context) / tau + log a
            return torch.ones_like(self.raw_pairwise_strength)
        return F.softplus(self.raw_pairwise_strength)

    def _normalized_spatial_grid(
        self, height: int, width: int, *, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ys = (torch.arange(height, device=device, dtype=dtype) + 0.5) / float(height)
        xs = (torch.arange(width, device=device, dtype=dtype) + 0.5) / float(width)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        return (grid_y, grid_x)

    def _compute_soft_activations(
        self,
        feature_proj: torch.Tensor,
        active_prototypes: torch.Tensor,
        validity_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Soft concept-patch activations ``a_ij`` with a null prototype in assignment."""
        B, _, T, H, W = feature_proj.shape
        dtype = feature_proj.dtype
        validity = validity_mask.bool()
        if active_prototypes.dim() != 6 or validity.dim() != 5:
            raise ValueError(
                f"Per-patch concept selection requires active_prototypes [B,T,H,W,K,D] and validity_mask [B,T,H,W,K], got prototype shape {tuple(active_prototypes.shape)} and validity shape {tuple(validity.shape)}"
            )
        K = int(active_prototypes.shape[-2])
        projected_features = self.feature_token_proj(
            feature_proj.permute(0, 2, 3, 4, 1)
        )
        projected_prototypes = self.concept_proto_proj(active_prototypes)
        feature_tokens = F.normalize(projected_features, dim=-1)
        proto_tokens = F.normalize(projected_prototypes, dim=-1)
        similarity_hwk = torch.einsum(
            "bthwe,bthwke->bthwk", feature_tokens, proto_tokens
        )
        similarity_maps = similarity_hwk.permute(0, 1, 4, 2, 3).contiguous()
        valid_spatial = validity.permute(0, 1, 4, 2, 3)
        assignment_logits = similarity_maps.float() / self.assignment_temperature
        assignment_logits = assignment_logits.masked_fill(
            ~valid_spatial, _MASKED_LOGIT_FILL
        )
        if self.use_null_prototype:
            null_tokens = F.normalize(
                self.concept_proto_proj(
                    self.null_prototype.to(dtype=dtype).view(1, 1, -1)
                ),
                dim=-1,
            ).expand(B, T, H, W, -1)
            null_similarity = (
                torch.einsum("bthwe,bthwe->bthw", feature_tokens, null_tokens)
                / self.assignment_temperature
            )
            assignment_logits = torch.cat(
                [assignment_logits, null_similarity.unsqueeze(2)], dim=2
            )
            assignment = torch.softmax(assignment_logits.float(), dim=2)
            assignment = assignment.clamp_min(torch.finfo(assignment.dtype).tiny)
            assignment = assignment / assignment.sum(dim=2, keepdim=True)
            activations = assignment[:, :, :K]
        else:
            activations = torch.nan_to_num(
                torch.softmax(assignment_logits.float(), dim=2), nan=0.0
            )
            activations = activations.clamp_min(torch.finfo(activations.dtype).tiny)
        activations = activations * valid_spatial.to(dtype=activations.dtype)
        return {
            "similarity_maps": similarity_maps,
            "activations": activations,
            "validity_mask": validity,
            "prototypes": active_prototypes,
            "projected_prototypes": projected_prototypes,
        }

    def _build_activation_tokens(
        self,
        projected_prototypes: torch.Tensor,
        activations: torch.Tensor,
        concept_id_offset: int = 0,
        include_position: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """One token per activation: [normalized prototype, position, strength].

        include_position=False zeroes the absolute-position part; the pairwise
        spatial kernel still sees coordinates, but only through differences."""
        if projected_prototypes.dim() != 6:
            raise ValueError(
                f"projected_prototypes must be [B,T,H,W,K,embed_dim], got {tuple(projected_prototypes.shape)}"
            )
        B, T, H, W, K, embed_dim = projected_prototypes.shape
        if tuple(activations.shape) != (B, T, K, H, W):
            raise ValueError(
                f"activations must be {(B, T, K, H, W)}, got {tuple(activations.shape)}"
            )
        dtype = projected_prototypes.dtype
        device = projected_prototypes.device
        N = K * H * W
        grid_y, grid_x = self._normalized_spatial_grid(H, W, device=device, dtype=dtype)
        pos_hw = _sinusoidal_2d_encoding(grid_x, grid_y, self.pos_num_frequencies)
        normalized_proto_flat = F.normalize(
            projected_prototypes, dim=-1, eps=_PRIORITY_EPS
        ).reshape(B, T, N, embed_dim)
        pos_flat = (
            pos_hw.reshape(1, 1, H * W, self.pos_dim)
            .unsqueeze(-2)
            .expand(B, T, -1, K, -1)
            .reshape(B, T, N, self.pos_dim)
        )
        act_flat = activations.permute(0, 1, 3, 4, 2).reshape(B, T, N, 1)
        if not include_position:
            pos_flat = torch.zeros_like(pos_flat)
        tokens = torch.cat([normalized_proto_flat, pos_flat, act_flat], dim=-1)
        patch_index = torch.arange(H * W, device=device).repeat_interleave(K)
        concept_index = torch.arange(K, device=device).repeat(H * W) + concept_id_offset
        return {
            "tokens": tokens,
            "activations": act_flat.squeeze(-1),
            "patch_index": patch_index,
            "concept_index": concept_index,
            "x_coords": grid_x.reshape(-1).repeat_interleave(K),
            "y_coords": grid_y.reshape(-1).repeat_interleave(K),
            "num_concepts": activations.new_tensor(K, dtype=torch.long),
            "spatial_hw": (H, W),
        }

    @property
    def factor_scale(self) -> float:
        return float(self.factorized_rank) ** (-0.5)

    def _build_spatial_factors(
        self,
        x_coords: torch.Tensor,
        y_coords: torch.Tensor,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build augmented spatial factors ``eta`` and normalized ``rho`` for ``[N]`` coords."""
        x = x_coords.to(device=device, dtype=dtype)
        y = y_coords.to(device=device, dtype=dtype)
        pos_encoding = _sinusoidal_2d_encoding(x, y, self.pos_num_frequencies)
        beta = (
            F.softplus(self.raw_spatial_frequency_weights.to(dtype=dtype))
            + _PRIORITY_EPS
        )
        num_freq = self.pos_num_frequencies
        beta_x = beta[:num_freq]
        beta_y = beta[num_freq:]
        expanded_beta = torch.cat([beta_x, beta_x, beta_y, beta_y], dim=-1)
        weighted_pos = pos_encoding * expanded_beta.sqrt()
        weighted_pos = F.normalize(weighted_pos, dim=-1, eps=_PRIORITY_EPS)
        rho = torch.cat(
            [torch.ones_like(weighted_pos[..., :1]), weighted_pos], dim=-1
        ) / math.sqrt(2.0)
        spatial_strength = self.spatial_strength.to(dtype=dtype, device=device)
        eta = torch.cat(
            [
                (1.0 - spatial_strength)
                .clamp_min(_PRIORITY_EPS)
                .sqrt()
                .expand(rho.shape[0], 1),
                spatial_strength.clamp_min(0.0).sqrt() * rho,
            ],
            dim=-1,
        )
        return (eta, rho)

    def _spatial_relevance_for_pairs(
        self, eta: torch.Tensor, candidate_n: torch.Tensor, candidate_m: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate the symmetric spatial kernel for selected candidate pairs only."""
        return torch.einsum("ns,ms->nm", eta[candidate_n], eta[candidate_m])

    def _spatial_diagnostic_stats(self, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        beta = (
            F.softplus(self.raw_spatial_frequency_weights.to(dtype=dtype))
            + _PRIORITY_EPS
        )
        beta_norm = beta / beta.sum().clamp_min(_PRIORITY_EPS)
        entropy = -(beta_norm * beta_norm.log()).sum()
        return {
            "spatial_strength": self.spatial_strength.to(dtype=dtype).detach(),
            "spatial_frequency_weights": beta.detach(),
            "spatial_frequency_weight_entropy": entropy.detach(),
        }

    def _factorized_comparison_stats(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        context: torch.Tensor,
        total_weight: torch.Tensor,
        candidate_valid: torch.Tensor,
        dtype: torch.dtype,
    ) -> Dict[str, torch.Tensor]:
        """Detached diagnostics for low-rank factorized antisymmetric comparison."""
        if candidate_valid.dim() == 2:
            valid = candidate_valid.unsqueeze(1).expand_as(context)
        else:
            valid = candidate_valid
        ctx = context.masked_fill(~valid, float("nan")).reshape(-1)
        finite_ctx = ctx[torch.isfinite(ctx)]
        zero = context.new_zeros(())
        q_norm = q.norm(dim=-1).masked_fill(~valid, float("nan"))
        k_norm = k.norm(dim=-1).masked_fill(~valid, float("nan"))
        if finite_ctx.numel() == 0:
            ctx_mean = ctx_std = ctx_min = ctx_max = zero
        else:
            ctx_mean = finite_ctx.mean()
            ctx_std = finite_ctx.std(unbiased=False)
            ctx_min = finite_ctx.min()
            ctx_max = finite_ctx.max()
        stats = {
            "query_norm_mean": q_norm.nanmean().detach(),
            "key_norm_mean": k_norm.nanmean().detach(),
            "context_mean": ctx_mean.detach(),
            "context_std": ctx_std.detach(),
            "context_min": ctx_min.detach(),
            "context_max": ctx_max.detach(),
            "total_candidate_weight": total_weight.mean().detach(),
            "factorized_rank": context.new_tensor(float(self.factorized_rank)),
        }
        stats.update(self._spatial_diagnostic_stats(dtype))
        return stats

    def _factorized_pairwise_context(
        self,
        tokens: torch.Tensor,
        activations: torch.Tensor,
        candidate_valid: torch.Tensor,
        x_coords: torch.Tensor,
        y_coords: torch.Tensor,
        source: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Low-rank factorized antisymmetric concept-patch comparison with spatial kernel."""
        if candidate_valid.dim() == 2:
            valid = candidate_valid[:, None, :].to(dtype=tokens.dtype)
        else:
            valid = candidate_valid.to(dtype=tokens.dtype)
        weights = activations.clamp_min(0.0) * valid
        factor_query = self.factor_query if source is None else self.source_factor_query[source]
        factor_key = self.factor_key if source is None else self.source_factor_key[source]
        q = factor_query(tokens)
        k = factor_key(tokens)
        eta, _ = self._build_spatial_factors(
            x_coords, y_coords, dtype=tokens.dtype, device=tokens.device
        )
        q_global = torch.einsum("btn,btnr,ns->btrs", weights, q, eta)
        k_global = torch.einsum("btn,btnr,ns->btrs", weights, k, eta)
        total_weight = weights.sum(dim=2)
        q_against_k = torch.einsum("btnr,ns,btrs->btn", q, eta, k_global)
        q_against_q = torch.einsum("btrs,btnr,ns->btn", q_global, k, eta)
        numerator = (q_against_k - q_against_q) / math.sqrt(self.factorized_rank)
        denominator = total_weight.unsqueeze(-1) - weights
        context = numerator / denominator.clamp_min(_PRIORITY_EPS)
        context = torch.where(
            denominator > _PRIORITY_EPS, context, torch.zeros_like(context)
        )
        context = context * valid
        stats = self._factorized_comparison_stats(
            q, k, context, total_weight, candidate_valid, tokens.dtype
        )
        return (context, stats)

    @torch.no_grad()
    def _update_context_tables(self, source, ids, shares, eta) -> None:
        """Track which prototypes of ``source`` occur together in a frame.

        ids, shares: [F, N]; a frame's shares sum to 1 (or to 0 if it has no
        activation, and then it is skipped)."""
        used = shares.sum(-1) > 0
        count = int(used.sum())
        if count == 0:
            return
        ids, shares, eta = ids[used], shares[used], eta.float()
        table = getattr(self, f"context_cooccurrence_{source}")
        spatial = getattr(self, f"context_cooccurrence_spatial_{source}")
        frame = shares.new_zeros(count, table.shape[0]).scatter_add_(1, ids, shares)
        located = shares.new_zeros(count, table.shape[0], eta.shape[-1]).scatter_add_(
            1, ids[..., None].expand(-1, -1, eta.shape[-1]), shares[..., None] * eta
        )
        located = located.transpose(1, 2).reshape(-1, table.shape[0])
        rate = max(_CONTEXT_TABLE_RATE, 1.0 / (int(self.context_updates) + 1))
        table.lerp_((frame.T @ frame / count).to(table.dtype), rate)
        spatial.lerp_((located.T @ located / count).to(spatial.dtype), rate)

    def _usual_context(self, source, q_bank, k_bank) -> torch.Tensor:
        """[M] how each prototype usually compares, for the CURRENT comparison heads.

        Least-squares fit of   comparison(concept, frame) = usual(concept) + offset(frame)
        over the frames summarised in the co-occurrence tables C. Its normal equations
        are (diag(C 1) - C) usual = h, with h_i = sum_j Cs_ij (q_i.k_j - k_i.q_j) and Cs
        the table with the spatial kernel. Computed from the live heads (with gradient),
        so a fixed score per concept cancels at every step and is never rewarded."""
        table = getattr(self, f"context_cooccurrence_{source}").double()
        spatial = getattr(self, f"context_cooccurrence_spatial_{source}").double()
        M = table.shape[0]
        mean_kernel = float(spatial.sum() / table.sum()) if float(table.sum()) > 0 else 1.0
        prior = _CONTEXT_TABLE_PRIOR / (M * M)
        table, spatial = table + prior, spatial + prior * mean_kernel
        q_bank, k_bank = q_bank.double(), k_bank.double()
        h = (q_bank * (spatial @ k_bank) - k_bank * (spatial @ q_bank)).sum(-1)
        laplacian = torch.diag(table.sum(1)) - table
        # A constant can move between usual and offset; this picks usual.mean() = 0.
        laplacian = laplacian + laplacian.diagonal().mean() / M
        return torch.linalg.solve(laplacian, h - h.mean())

    @staticmethod
    def _standardise_bank(x: torch.Tensor) -> torch.Tensor:
        """Centre a head's [M, R] output over the bank and scale it to RMS 1.

        Without this, q and k start near 0 and each one's gradient is scaled by the
        other, so the contextual score stays at ~0 for many steps."""
        x = x - x.mean(dim=0, keepdim=True)
        return x / x.square().mean().sqrt().clamp_min(1e-12)

    def _relative_context(
        self,
        projected_bank: torch.Tensor,
        prototype_ids: torch.Tensor,
        activations: torch.Tensor,
        candidate_valid: torch.Tensor,
        x_coords: torch.Tensor,
        y_coords: torch.Tensor,
        source: str,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """context = how a concept compares here - how it usually compares.

        projected_bank: [M, E] the source's whole bank, projected and normalised.
        prototype_ids, activations, candidate_valid: [B, T, N], one per concept slot.

        1. comparison_n = sum_m share_m kernel_nm (q_n.k_m - k_n.q_m) / sqrt(rank), over
           all of the frame's activated concepts; share = activation / frame total.
        2. minus the prototype's usual result (_usual_context).
        3. minus the frame's average (share-weighted), so context averages 0 per frame.
        q and k come from the prototype alone: how strongly it fires sets its weight on
        others, not its own context, which would be another route to a fixed score."""
        with torch.autocast(device_type=activations.device.type, enabled=False):
            B, T, N = prototype_ids.shape
            bank = projected_bank.float()
            tokens = torch.cat([bank, bank.new_zeros(bank.shape[0], self.pos_dim + 1)], dim=-1)
            scale = float(self.factorized_rank) ** -0.25  # q.k then carries 1 / sqrt(rank)
            q_bank = self._standardise_bank(self.source_factor_query[source](tokens)) * scale
            k_bank = self._standardise_bank(self.source_factor_key[source](tokens)) * scale
            ids = prototype_ids.reshape(B * T, N)
            valid = candidate_valid.reshape(B * T, N).float()
            weights = activations.reshape(B * T, N).float().clamp_min(0.0) * valid
            shares = weights / weights.sum(-1, keepdim=True).clamp_min(_PRIORITY_EPS)
            eta, _ = self._build_spatial_factors(
                x_coords, y_coords, dtype=torch.float32, device=ids.device
            )
            if self.training:
                self._update_context_tables(source, ids, shares, eta.detach())
            q, k = q_bank[ids], k_bank[ids]  # [F, N, R]
            q_frame = torch.einsum("fn,fnr,ns->frs", shares, q, eta)
            k_frame = torch.einsum("fn,fnr,ns->frs", shares, k, eta)
            comparison = torch.einsum("fnr,ns,frs->fn", q, eta, k_frame) - torch.einsum(
                "fnr,ns,frs->fn", k, eta, q_frame
            )
            usual = self._usual_context(source, q_bank, k_bank).float()
            context = comparison - usual[ids]
            context = context - (shares * context).sum(-1, keepdim=True)
            context = (context * valid).view(B, T, N)
            stats = self._factorized_comparison_stats(
                q.view(B, T, N, -1), k.view(B, T, N, -1), context,
                weights.sum(-1).view(B, T), candidate_valid.bool(), torch.float32,
            )
            stats["context_usual_std"] = usual.detach().std()
        return (context, stats)

    def _surrounding_patches(self, H: int, W: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Index [H*W, D] of the patches around every patch, and which of them exist."""
        r = self.neighborhood_radius
        dy, dx = torch.meshgrid(
            torch.arange(-r, r + 1, device=device), torch.arange(-r, r + 1, device=device),
            indexing="ij",
        )
        offsets = torch.stack([dy.reshape(-1), dx.reshape(-1)], -1)
        offsets = offsets[offsets.abs().sum(-1) > 0]  # not the patch itself
        cell = torch.arange(H * W, device=device)
        y = cell[:, None] // W + offsets[None, :, 0]
        x = cell[:, None] % W + offsets[None, :, 1]
        inside = (y >= 0) & (y < H) & (x >= 0) & (x < W)
        return (y.clamp(0, H - 1) * W + x.clamp(0, W - 1), inside)

    def _neighborhood_scores(
        self,
        projected_bank: torch.Tensor,
        prototype_ids: torch.Tensor,
        activations: torch.Tensor,
        candidate_valid: torch.Tensor,
        source: str,
        spatial_hw: Tuple[int, int],
        slots_per_patch: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], Dict[str, Any]]:
        """(unary, context, stats, terms) without any contest between concepts.

        projected_bank: [M, E] the source's whole bank, projected and normalised.
        prototype_ids, activations, candidate_valid: [B, T, N], one per concept slot, in
        patch order.

        unary_n is an MLP of the prototype alone. For a slot with prototype n in patch p:
            context = b_n * sum_j a_j (unary_j - typical_j)
        over every slot j with a prototype other than n in the patches around p, wherever j lies
        relative to p. b_n is an MLP of the prototype. typical_j is the mean unary score at j's place of the frame (from a table of
        activation shares, so it always uses the current unary scores). Leaving n out keeps a
        concept from supporting itself; the detached unary scores keep their own meaning."""
        with torch.autocast(device_type=activations.device.type, enabled=False):
            B, T, N = prototype_ids.shape
            H, W = spatial_hw
            P, K, frames = H * W, slots_per_patch, B * T
            bank = projected_bank.float()
            M = bank.shape[0]
            # Same token layout as the unary MLP; position 0, activation fixed at its
            # mean over a patch's slots, so the score depends on the prototype only.
            fires = bank.new_full((M, 1), 1.0 / float(K))
            tokens = torch.cat([bank, bank.new_zeros(M, self.pos_dim), fires], dim=-1)
            unary_bank = self.source_unary_mlps[source](tokens).squeeze(-1).float()
            weight_bank = self.source_context_beta[source](tokens.detach()).squeeze(-1).float()  # b, [M]
            known = unary_bank.detach()

            ids = prototype_ids.reshape(frames, P, K)
            valid = candidate_valid.reshape(frames, P, K).float()
            fired = activations.reshape(frames, P, K).float().detach().clamp_min(0.0) * valid
            weights = fired / fired.sum(-1, keepdim=True).clamp_min(_PRIORITY_EPS)

            table = getattr(self, f"place_share_{source}")
            if self.training:
                with torch.no_grad():
                    if (H, W) != self.neighborhood_grid:
                        raise ValueError(
                            f"Trained patch grid must be {self.neighborhood_grid}, got {(H, W)}"
                        )
                    share = weights.new_zeros(frames, P, M).scatter_add_(2, ids, weights)
                    rate = max(_CONTEXT_TABLE_RATE, 1.0 / (int(self.context_updates) + 1))
                    table.lerp_(share.mean(0).to(table.dtype), rate)
            usual = table.detach().float()  # [P, M]
            if (H, W) != self.neighborhood_grid:  # another input size: nearest place
                h, w = self.neighborhood_grid
                rows = torch.arange(H, device=ids.device) * h // H
                cols = torch.arange(W, device=ids.device) * w // W
                usual = usual[(rows[:, None] * w + cols[None]).reshape(-1)]
            usual_mass = usual.sum(-1)
            typical = (usual @ known) / usual_mass.clamp_min(_PRIORITY_EPS)  # [P]
            # How much more salient than usual for its place every slot's concept is.
            surprise = weights * (known[ids] - typical[None, :, None]) * (usual_mass > 0)[None, :, None]

            around, inside = self._surrounding_patches(H, W, ids.device)  # [P, D]
            near = surprise[:, around] * inside[None, :, :, None]  # [F, P, D, K]
            other = ids[:, around][:, :, None] != ids[..., None, None]  # [F, P, K, D, K]
            scores_around = (near[:, :, None] * other).sum(-1)  # [F, P, K, D]
            weight = weight_bank[ids]  # [F, P, K]
            parts = weight[..., None] * scores_around  # exact contribution of every surrounding patch
            context = parts.sum(-1) * (valid > 0)
            usable = valid > 0
            unary = unary_bank[ids] * valid
            seen = context.detach()[usable] if bool(usable.any()) else context.detach().reshape(-1)
            stats = {
                "context_mean": seen.mean(),
                "context_std": seen.std(unbiased=False),
                "context_min": seen.min(),
                "context_max": seen.max(),
                "total_candidate_weight": fired.sum((1, 2)).mean(),
                "neighborhood_unary_std": known.std(),
                # b over concepts; 0 = the surroundings are not used.
                "neighborhood_beta_mean": weight_bank.detach().mean(),
                "neighborhood_beta_std": weight_bank.detach().std(),
                "neighborhood_difference_std": scores_around.std(),
            }
            terms = {
                "context": context,
                "surroundings": scores_around,
                "contributions": parts,
                "weight_maps": weight_bank[:, None].expand(-1, around.shape[1]),
                "prototype_ids": ids,
                "activations": fired,
                "spatial_hw": (H, W),
                "tau": self.priority_temperature,
            }
        return (unary.view(B, T, N), context.view(B, T, N), stats, terms)

    @torch.no_grad()
    def remember_context_frames(self, source, shares, targets) -> None:
        """Put this step's frames into the memory, over the oldest ones."""
        memory_shares = getattr(self, f"context_memory_shares_{source}")
        memory_targets = getattr(self, f"context_memory_targets_{source}")
        seen, size = self._context_memory_seen[source], len(memory_shares)
        rows = (torch.arange(len(shares), device=shares.device) + seen) % size
        memory_shares[rows] = shares.detach().to(memory_shares.dtype)
        memory_targets[rows] = targets.detach().to(memory_targets.dtype)
        self._context_memory_seen[source] = seen + len(shares)

    def _duel_scores(
        self,
        projected_bank: torch.Tensor,
        prototype_ids: torch.Tensor,
        activations: torch.Tensor,
        candidate_valid: torch.Tensor,
        source: str,
        slots_per_patch: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """(unary, context, stats, loss terms) from one table of prototype duels.

        projected_bank: [M, E] the source's whole bank, projected and normalised.
        prototype_ids, activations, candidate_valid: [B, T, N], one per concept slot.

        d_nm = 2 (s_n - s_m) + (q_n.k_m - k_n.q_m) / sqrt(rank) is the log-odds that n
        beats m, and g = tanh(d / 2) = P(n wins) - P(m wins). d depends on the two
        prototypes only, so the same pair always duels the same way; what changes
        between frames is who the opponents are (activation shares).
            unary_n   = sum_m typical_m g_nm
            context_n = sum_m (frame_m - typical_m) g_nm
        The frame shares average to the typical shares over training, so a
        prototype's context averages 0 over frames: it cannot hold a fixed score.
        The factor 2 makes g about s_n - s_m for close duels, so strengths loaded
        from a unary MLP start on the logit scale they were trained at."""
        with torch.autocast(device_type=activations.device.type, enabled=False):
            B, T, N = prototype_ids.shape
            bank = projected_bank.float()
            M = bank.shape[0]
            # Same token layout as the unary MLP; position 0, activation fixed at its
            # mean over a patch's slots. How strongly a concept fires enters only as
            # log a and as its weight as an opponent.
            fires = bank.new_full((M, 1), 1.0 / float(slots_per_patch))
            tokens = torch.cat([bank, bank.new_zeros(M, self.pos_dim), fires], dim=-1)
            strength = self.source_unary_mlps[source](tokens).squeeze(-1)
            # q has RMS 1 and k starts near 0: matchups start at 0 but learn at once.
            q = self._standardise_bank(self.source_factor_query[source](tokens))
            k = self.source_factor_key[source](tokens)
            matchup = q @ k.T
            matchup = (matchup - matchup.T) * self.factor_scale
            margins = 2.0 * (strength[:, None] - strength[None, :]) + matchup
            result = torch.tanh(0.5 * margins)

            ids = prototype_ids.reshape(B * T, N)
            valid = candidate_valid.reshape(B * T, N).float()
            weights = activations.reshape(B * T, N).float().clamp_min(0.0) * valid
            slot_shares = weights / weights.sum(-1, keepdim=True).clamp_min(_PRIORITY_EPS)
            shares = slot_shares.new_zeros(B * T, M).scatter_add(1, ids, slot_shares)
            typical = getattr(self, f"duel_share_{source}")
            if self.training:
                with torch.no_grad():
                    used = shares.sum(-1) > 0
                    if bool(used.any()):
                        rate = max(_CONTEXT_TABLE_RATE, 1.0 / (int(self.context_updates) + 1))
                        typical.lerp_(shares[used].mean(0).to(typical.dtype), rate)
            # A copy: the buffer is updated in place by the next training forward.
            typical = typical.detach().clone().float()
            total = typical.sum()
            typical = (
                typical / total if float(total) > 0 else torch.full_like(typical, 1.0 / M)
            )
            unary_bank = result @ typical  # [M]
            # A frame without activations of this source keeps its unary scores.
            has_any = (shares.sum(-1, keepdim=True) > 0).to(shares.dtype)
            context_bank = ((shares - typical) * has_any) @ result.T  # [F, M]
            unary = (unary_bank[ids] * valid).view(B, T, N)
            context = (context_bank.gather(1, ids) * valid).view(B, T, N)
            stats = self._factorized_comparison_stats(
                q[ids].view(B, T, N, -1), k[ids].view(B, T, N, -1), context,
                weights.sum(-1).view(B, T), candidate_valid.bool(), torch.float32,
            )
            stats["duel_strength_std"] = strength.detach().std()
            stats["duel_matchup_std"] = matchup.detach().std()
            stats["duel_unary_std"] = unary_bank.detach().std()
            terms = {
                "margins": margins,
                "prototype_ids": ids,
                "activations": weights,
                "shares": shares,
                "typical": typical,
                "tau": self.priority_temperature,
            }
            if self.training:
                # Copies: the memory is overwritten in place before the backward pass.
                filled = min(self._context_memory_seen[source], _CONTEXT_MEMORY_FRAMES)
                for kind in ("shares", "targets"):
                    memory = getattr(self, f"context_memory_{kind}_{source}")
                    terms[f"memory_{kind}"] = memory[:filled].clone()
        return (unary, context, stats, terms)

    def _joint_temporal_modality(self, visual, temporal):
        """Concatenate both modalities inside each activation token, in patch order.

        Visual slots: [visual prototype, temporal weighted set].
        Temporal slots: [visual weighted set, temporal prototype].
        Each selected prototype has its own slot; no Kv*Kt cross-product. All
        slots are interleaved per patch BEFORE priority scoring/aggregation.
        """
        if temporal is None:
            raise ValueError(
                "Joint priority tokens require the stage-4 temporal assignments."
            )
        projected_visual = F.normalize(visual["projected_prototypes"], dim=-1)
        B, T, H, W, Kv, E = projected_visual.shape
        active = temporal["active_temporal_prototypes"]
        valid = temporal["temporal_validity_mask"]
        weights = temporal["temporal_topk_weights"]
        # Stage 3 reuses the stage-4 cell assignment by nearest spatial coverage;
        # it never extracts flow, interpolates descriptors, or creates another bank.
        hs, ws = active.shape[2:4]
        rows = torch.arange(H, device=active.device) * hs // H
        cols = torch.arange(W, device=active.device) * ws // W
        active = active.index_select(2, rows).index_select(3, cols)
        valid = valid.index_select(2, rows).index_select(3, cols)
        weights = weights.index_select(2, rows).index_select(3, cols)
        projected_temporal = F.normalize(self.temporal_proto_proj(active), dim=-1)
        projected_temporal = projected_temporal * valid[..., None]
        a_vis = visual["activations"].permute(0, 1, 3, 4, 2)
        a_temp = weights * valid
        mean_visual = (projected_visual * a_vis[..., None]).sum(-2)
        mean_visual = mean_visual / a_vis.sum(-1, keepdim=True).clamp_min(_PRIORITY_EPS)
        mean_temporal = (projected_temporal * a_temp[..., None]).sum(-2)
        mean_temporal = mean_temporal / a_temp.sum(-1, keepdim=True).clamp_min(
            _PRIORITY_EPS
        )
        Kt = projected_temporal.shape[-2]
        visual_joint = torch.cat(
            [
                projected_visual,
                mean_temporal.unsqueeze(-2).expand(-1, -1, -1, -1, Kv, -1),
            ],
            -1,
        )
        temporal_joint = torch.cat(
            [
                mean_visual.unsqueeze(-2).expand(-1, -1, -1, -1, Kt, -1),
                projected_temporal,
            ],
            -1,
        )
        return {
            "projected_prototypes": torch.cat([visual_joint, temporal_joint], -2),
            "activations": torch.cat([a_vis, a_temp], -1)
            .permute(0, 1, 4, 2, 3)
            .contiguous(),
            "validity_mask": torch.cat([visual["validity_mask"], valid], -1),
        }

    def _temporal_modality(self, temporal, H, W):
        """Temporal slots on their own (no cross-source content in the tokens)."""
        if temporal is None:
            raise ValueError(
                "The temporal gate source requires the stage-4 temporal assignments."
            )
        active = temporal["active_temporal_prototypes"]
        valid = temporal["temporal_validity_mask"]
        weights = temporal["temporal_topk_weights"]
        hs, ws = active.shape[2:4]
        rows = torch.arange(H, device=active.device) * hs // H
        cols = torch.arange(W, device=active.device) * ws // W
        active = active.index_select(2, rows).index_select(3, cols)
        valid = valid.index_select(2, rows).index_select(3, cols)
        weights = weights.index_select(2, rows).index_select(3, cols)
        projected = F.normalize(self.temporal_proto_proj(active), dim=-1)
        projected = projected * valid[..., None]
        return {
            "projected_prototypes": projected,
            "activations": (weights * valid).permute(0, 1, 4, 2, 3).contiguous(),
            "validity_mask": valid,
            "prototype_ids": temporal["active_temporal_prototype_indices"]
            .index_select(2, rows)
            .index_select(3, cols),
            "prototype_bank": temporal.get("temporal_prototype_bank"),
        }

    @staticmethod
    def _source_summary(modality):
        """Activation-weighted sum of a patch's prototype embeddings [B,T,H,W,E].

        Not divided by total activation, so it also carries how strongly the
        slots fire. Built from prototype activations only, never backbone features."""
        activations = modality["activations"].permute(0, 1, 3, 4, 2)
        activations = activations * modality["validity_mask"].to(activations.dtype)
        prototypes = F.normalize(
            modality["projected_prototypes"], dim=-1, eps=_PRIORITY_EPS
        )
        return (prototypes * activations[..., None].to(prototypes.dtype)).sum(-2)

    def _position_prior_logits_map(self, H: int, W: int) -> torch.Tensor:
        prior = self.position_prior
        if tuple(prior.shape) != (H, W):
            prior = F.interpolate(
                prior[None, None], size=(H, W), mode="bilinear", align_corners=False
            )[0, 0]
        return prior.float()

    def _source_weighted_priority(self, visual_out, temporal_out, reference_gate=None):
        """Gate = sum over sources of weight_s(patch) * map_s(patch), mean 1.

        With reference_gate and refine_max_factor set (stage 3), the gate is then
        bounded around reference_gate (see _bound_gate_to_reference).

        Sources: visual slots, temporal slots, learned position prior. Each map_s is
        a spatial distribution (sums to 1 over patches). Weights are a per-patch
        softmax over the available sources. Ablated sources and, in training, a
        randomly dropped position source are removed before the softmax."""
        proto_sources = {"visual": visual_out}
        if self.temporal_proto_proj is not None:
            h0, w0 = visual_out["projected_prototypes"].shape[2:4]
            proto_sources["temporal"] = self._temporal_modality(temporal_out, h0, w0)
        per = {
            name: self._prioritize_concept_patch_activations(
                [modality], source=name, include_position=False
            )
            for name, modality in proto_sources.items()
        }
        if self.context_mode in ("relative", "duel", "neighborhood") and self.training:
            self.context_updates += 1
        B, T, H, W = per["visual"]["patch_priority_distribution"].shape
        device = per["visual"]["patch_priority_distribution"].device
        weight_dtype = self.source_weight_mlp[0].weight.dtype
        names = ("visual", "temporal", "position")
        zeros_embed = torch.zeros(
            B, T, H, W, self.mask_embed_dim, device=device, dtype=weight_dtype
        )
        zeros_map = torch.zeros(B, T, H, W, device=device, dtype=torch.float32)
        summaries: List[torch.Tensor] = []
        maps: List[torch.Tensor] = []
        zero_ablated = self.zero_ablated_source_summaries
        for name in names[:2]:
            if name in proto_sources:
                summaries.append(
                    zeros_embed
                    if zero_ablated and name in self.ablated_sources
                    else self._source_summary(proto_sources[name]).to(weight_dtype)
                )
                maps.append(per[name]["patch_priority_distribution"].float())
            else:
                summaries.append(zeros_embed)
                maps.append(zeros_map)
        position_map = None
        if self.enable_position_source:
            logits = self._position_prior_logits_map(H, W)
            position_map = torch.softmax(logits.reshape(-1), dim=0).view(1, 1, H, W)
            standardized = (logits - logits.mean()) / logits.std(unbiased=False).clamp_min(
                1e-06
            )
            summaries.append(
                zeros_embed
                if zero_ablated and "position" in self.ablated_sources
                else self.position_summary_proj(
                    standardized.view(1, 1, H, W, 1).to(weight_dtype)
                ).expand(B, T, H, W, -1)
            )
            maps.append(position_map.expand(B, T, H, W))
        else:
            summaries.append(zeros_embed)
            maps.append(zeros_map)
        available = [True, "temporal" in proto_sources, self.enable_position_source]
        for index, name in enumerate(names):
            if name in self.ablated_sources:
                available[index] = False
        keep = (
            torch.tensor(available, device=device)
            .view(1, 1, 1, 1, 3)
            .expand(B, T, H, W, 3)
            .clone()
        )
        if "temporal" in proto_sources:
            # Frames where no patch has usable flow (e.g. at a scene cut).
            has_flow = proto_sources["temporal"]["validity_mask"].bool().flatten(2).any(-1)
            keep[..., 1] = keep[..., 1] & has_flow[:, :, None, None]
        if self.training and self.enable_position_source and self.position_source_dropout > 0:
            dropped = torch.rand(B, 1, 1, 1, device=device) < self.position_source_dropout
            keep[..., 2] = keep[..., 2] & ~dropped
        if not bool(keep.any(dim=-1).all().item()):
            raise ValueError("Every patch needs at least one available gate source.")
        source_logits = self.source_weight_mlp(torch.cat(summaries, dim=-1)).float()
        source_weights = torch.softmax(
            source_logits.masked_fill(~keep, float("-inf")), dim=-1
        )
        source_maps = torch.stack(maps, dim=-1)
        contributions = source_weights * source_maps
        raw = contributions.sum(dim=-1)
        total = raw.sum(dim=(-2, -1), keepdim=True).clamp_min(_PRIORITY_EPS)
        distribution = raw / total
        gate = distribution * float(H * W)
        shares = contributions / total.unsqueeze(-1)
        priorities, validity, unary_scores, contexts, activations = [], [], [], [], []
        for index, name in enumerate(names[:2]):
            if name not in proto_sources:
                continue
            scale = source_weights[..., index].unsqueeze(2) / total.unsqueeze(2)
            priorities.append(per[name]["concept_priorities"] * scale)
            validity.append(per[name]["concept_validity"])
            unary_scores.append(per[name]["unary_scores"])
            activations.append(proto_sources[name]["activations"])
            if "pairwise_context" in per[name]:
                contexts.append(per[name]["pairwise_context"])
        result: Dict[str, Any] = {
            "priority_mask": gate.unsqueeze(1),
            "patch_priority_gate": gate,
            "patch_priority_distribution": distribution,
            "patch_priority_map": distribution,
            "concept_priorities": torch.cat(priorities, dim=2),
            "concept_validity": torch.cat(validity, dim=-1),
            "unary_scores": torch.cat(unary_scores, dim=2),
            "priority_mode": self.priority_mode,
            "pairwise_context_used": self.priority_mode == "pairwise",
            "source_names": names,
            "source_available": torch.tensor(available, device=device),
            "source_weights": source_weights.permute(0, 1, 4, 2, 3).contiguous(),
            "source_maps": source_maps.permute(0, 1, 4, 2, 3).contiguous(),
            # Gate units: the three sources add up to the gate at every patch.
            "source_contributions": (shares * float(H * W))
            .permute(0, 1, 4, 2, 3)
            .contiguous(),
        }
        if contexts:
            result["pairwise_context"] = torch.cat(contexts, dim=2)
        duel_terms = {
            name: out["duel_terms"] for name, out in per.items() if "duel_terms" in out
        }
        if duel_terms:
            result["duel_terms"] = duel_terms
        neighborhood_terms = {
            name: out["neighborhood_terms"]
            for name, out in per.items()
            if "neighborhood_terms" in out
        }
        if neighborhood_terms:
            result["neighborhood_terms"] = neighborhood_terms
        if per["visual"].get("factorized_comparison_stats") is not None:
            result["factorized_comparison_stats"] = per["visual"][
                "factorized_comparison_stats"
            ]
        if position_map is not None:
            result["position_prior_map"] = position_map[0, 0].detach()
        if reference_gate is not None and self.refine_max_factor is not None:
            result = _bound_gate_to_reference(result, reference_gate, self.refine_max_factor)
        return result, {"activations": torch.cat(activations, dim=2)}

    def _note_ablated_term(self, name: str, value: torch.Tensor) -> None:
        """Record the mean |value| of a term about to be zeroed (evaluation evidence)."""
        entry = self.ablated_score_term_stats.setdefault(name, [0.0, 0])
        if value.numel():
            entry[0] += float(value.detach().float().abs().mean())
        entry[1] += 1

    def _prioritize_concept_patch_activations(
        self,
        modality_outs: List[Dict[str, torch.Tensor]],
        source: Optional[str] = None,
        include_position: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Score valid activations from prototype, position, and strength tokens.

        source selects that source's own score heads (source-weighted gate)."""
        if not modality_outs:
            raise ValueError("at least one concept modality is required")
        token_parts: List[Dict[str, torch.Tensor]] = []
        concept_offset = 0
        activation_maps: List[torch.Tensor] = []
        validity_masks: List[torch.Tensor] = []
        for modality in modality_outs:
            H, W = modality["activations"].shape[-2:]
            part = self._build_activation_tokens(
                modality["projected_prototypes"],
                modality["activations"],
                concept_id_offset=concept_offset,
                include_position=include_position,
            )
            token_parts.append(part)
            activation_maps.append(modality["activations"])
            validity_masks.append(modality["validity_mask"])
            concept_offset += int(modality["activations"].shape[2])
        tokens = torch.cat([part["tokens"] for part in token_parts], dim=2)
        activations = torch.cat([part["activations"] for part in token_parts], dim=2)
        x_coords = torch.cat([part["x_coords"] for part in token_parts], dim=0)
        y_coords = torch.cat([part["y_coords"] for part in token_parts], dim=0)
        B, T, N, _ = tokens.shape
        H, W = token_parts[0]["spatial_hw"]
        K = N // (H * W)
        validity_parts = []
        for validity_mask in validity_masks:
            if validity_mask.dim() == 5:
                k_local = int(validity_mask.shape[-1])
                validity_parts.append(validity_mask.reshape(B, T, H * W * k_local))
            else:
                raise ValueError(
                    f"validity_mask must be [B,T,H,W,K] for per-patch concept selection, got {tuple(validity_mask.shape)}"
                )
        validity = torch.cat(validity_parts, dim=2)
        candidate_valid = validity
        unary_head = (
            self.unary_priority_mlp if source is None else self.source_unary_mlps[source]
        )
        ablated = self.ablated_score_terms
        duel_terms = neighborhood_terms = None
        if self.context_mode in ("relative", "duel", "neighborhood"):
            modality = modality_outs[0]
            bank, prototype_ids = modality.get("prototype_bank"), modality.get("prototype_ids")
            if bank is None or prototype_ids is None:
                raise ValueError(
                    f"context_mode={self.context_mode!r} needs prototype_ids and "
                    f"prototype_bank for the {source} concepts."
                )
            proj = self.concept_proto_proj if source == "visual" else self.temporal_proto_proj
            bank = F.normalize(proj(bank).float(), dim=-1, eps=_PRIORITY_EPS)
            prototype_ids = prototype_ids.reshape(B, T, N)
        if self.context_mode == "duel":
            unary, context, factorized_stats, duel_terms = self._duel_scores(
                bank, prototype_ids, activations, candidate_valid, source, K
            )
            duel_terms["spatial_hw"] = (H, W)
        elif self.context_mode == "neighborhood":
            unary, context, factorized_stats, neighborhood_terms = self._neighborhood_scores(
                bank, prototype_ids, activations, candidate_valid, source, (H, W), K
            )
        else:
            unary = unary_head(tokens).squeeze(-1)
        if "unary" in ablated:
            self._note_ablated_term("unary", unary)
            unary = torch.zeros_like(unary)
        if self.priority_mode == "unary_mask":
            scores = unary
            context = None
            factorized_stats = None
        else:
            if self.context_mode == "relative":
                context, factorized_stats = self._relative_context(
                    bank, prototype_ids,
                    activations, candidate_valid, x_coords, y_coords, source,
                )
            elif self.context_mode == "raw":
                context, factorized_stats = self._factorized_pairwise_context(
                    tokens, activations, candidate_valid, x_coords, y_coords, source=source
                )
            if "context" in ablated:
                self._note_ablated_term("context", self.pairwise_strength * context)
                context = torch.zeros_like(context)
            scores = unary + self.pairwise_strength * context
        log_activation = torch.log(activations.clamp_min(0.0) + _PRIORITY_EPS)
        if "activation" in ablated:
            self._note_ablated_term(
                "activation", log_activation.masked_select(candidate_valid.bool())
            )
            log_activation = torch.zeros_like(log_activation)
        priority_logits = scores / self.priority_temperature + log_activation
        concept_priorities_flat = _masked_softmax(
            priority_logits, candidate_valid, dim=-1
        )
        # A frame without any usable optical flow has no temporal concept: its temporal
        # map is all zero and _source_weighted_priority gives that source no weight.
        if source != "temporal" and not bool(validity.any(dim=-1).all().item()):
            raise ValueError(
                "Priority softmax requires at least one valid concept prototype in every frame."
            )
        concept_priorities = (
            concept_priorities_flat.view(B, T, H, W, K)
            .permute(0, 1, 4, 2, 3)
            .contiguous()
        )
        patch_priority_distribution = concept_priorities.sum(dim=2)
        spatial_mean = patch_priority_distribution.mean(dim=(-2, -1), keepdim=True)
        patch_priority_gate = patch_priority_distribution / spatial_mean.clamp_min(
            _PRIORITY_EPS
        )
        if len(validity_masks) == 1:
            concept_validity = validity_masks[0]
        else:
            concept_validity = torch.cat(validity_masks, dim=-1)
        result: Dict[str, Any] = {
            "priority_mask": patch_priority_gate.unsqueeze(1),
            "patch_priority_gate": patch_priority_gate,
            "patch_priority_distribution": patch_priority_distribution,
            "patch_priority_map": patch_priority_distribution,
            "concept_priorities": concept_priorities,
            "concept_validity": concept_validity,
            "unary_scores": unary.view(B, T, H, W, K)
            .permute(0, 1, 4, 2, 3)
            .contiguous(),
            "priority_mode": self.priority_mode,
            "pairwise_context_used": self.priority_mode == "pairwise",
        }
        if context is not None:
            result["pairwise_context"] = (
                context.view(B, T, H, W, K).permute(0, 1, 4, 2, 3).contiguous()
            )
        if factorized_stats is not None:
            result["factorized_comparison_stats"] = factorized_stats
        if duel_terms is not None:
            result["duel_terms"] = duel_terms
        if neighborhood_terms is not None:
            result["neighborhood_terms"] = neighborhood_terms
        return result

    def _assert_required_visual_prototypes(
        self, visual_validity_mask: torch.Tensor
    ) -> None:
        validity = visual_validity_mask.bool()
        if validity.dim() != 5:
            raise ValueError(
                f"visual_validity_mask must be [B,T,H,W,K] for per-patch concept selection, got {tuple(validity.shape)}"
            )
        if validity.numel() == 0 or not bool(validity.any(dim=-1).all().item()):
            raise ValueError(
                "Visual concept activations are required for mask construction, but at least one patch has no valid visual prototypes."
            )

    def forward(
        self,
        features: torch.Tensor,
        concept_volume: torch.Tensor,
        prev_decoder: Optional[torch.Tensor] = None,
        *,
        active_visual_prototypes: torch.Tensor,
        visual_validity_mask: torch.Tensor,
        concept_out: Optional[Dict[str, Any]] = None,
        reference_gate: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        feature_proj = self.feature_proj(features)
        concept_proj = self.concept_proj(concept_volume)
        film_params = self.film(concept_proj)
        gamma, beta = film_params.chunk(2, dim=1)
        gamma = 1.0 + 0.1 * torch.tanh(gamma)
        beta = 0.1 * beta
        film_features = feature_proj * gamma + beta
        decoded = None
        if not self.seed_from_mask:
            prev_up = None
            if prev_decoder is not None:
                prev_up = self.prev_upsample(
                    prev_decoder, target_thw=feature_proj.shape[-3:]
                )
                prev_up = self.prev_proj(prev_up)
            if self.include_backbone_in_fusion:
                fused = film_features
                if prev_up is not None:
                    fused = fused + self.prev_scale * prev_up
            else:
                if prev_up is None:
                    raise ValueError(
                        "A decoder stage without backbone fusion requires a previous stage"
                    )
                fused = self.prev_scale * prev_up
            decoded = self.refine2(self.refine1(fused))
        mask_outputs: Dict[str, Any] = {}
        if self.priority_mode in ("pairwise", "unary_mask"):
            self._assert_required_visual_prototypes(visual_validity_mask)
            visual_out = self._resolve_visual_activations(
                film_features[:, :, -1:],
                active_visual_prototypes,
                visual_validity_mask,
                concept_out,
            )
            if self.source_weighted_gate:
                # reference_gate passed by keyword only when used, so wrappers
                # of _source_weighted_priority see the usual call otherwise.
                extra = {} if reference_gate is None else {"reference_gate": reference_gate}
                priority_out, token_modality = self._source_weighted_priority(
                    visual_out, (concept_out or {}).get("temporal_out"), **extra
                )
            else:
                token_modality = (
                    self._joint_temporal_modality(
                        visual_out, (concept_out or {}).get("temporal_out")
                    )
                    if self.temporal_proto_proj is not None
                    else visual_out
                )
                priority_out = self._prioritize_concept_patch_activations(
                    [token_modality]
                )
                if reference_gate is not None and self.refine_max_factor is not None:
                    priority_out = _bound_gate_to_reference(
                        priority_out, reference_gate, self.refine_max_factor
                    )
            priority_mask_last = priority_out["priority_mask"]
            if self.seed_from_mask:
                # Content comes only from this stage's own gate map (per-source
                # shares when the gate is source weighted).
                seed_input = (
                    priority_out["source_contributions"].permute(0, 2, 1, 3, 4)
                    if self.source_weighted_gate
                    else priority_mask_last
                )
                decoded = self.refine2(self.refine1(self.mask_seed(seed_input)))
            expected_mask_shape = (
                decoded.shape[0],
                1,
                1,
                decoded.shape[-2],
                decoded.shape[-1],
            )
            if tuple(priority_mask_last.shape) != expected_mask_shape:
                raise ValueError(
                    f"Last-frame priority mask must be {expected_mask_shape}, got {tuple(priority_mask_last.shape)}"
                )
            mask_strength = (
                self.prototype_spatial_mask_strength
                if self.priority_mode == "pairwise"
                else self.fine_unary_mask_strength
            )
            decoded_base_last = decoded[:, :, -1:]
            mask_multiplier = 1.0 - mask_strength + mask_strength * priority_mask_last
            guided_last = decoded_base_last * mask_multiplier
            decoded = _scatter_last_frame_update(decoded, guided_last)
            priority_mask = _scatter_last_frame_mask(
                decoded.shape[0],
                int(decoded.shape[2]),
                priority_mask_last,
                device=decoded.device,
                dtype=decoded.dtype,
            )
            base_norm = decoded_base_last.detach().norm()
            guided_norm = guided_last.detach().norm()
            norm_ratio = guided_norm / base_norm.clamp_min(1e-06)
            mask_outputs.update(priority_out)
            mask_outputs.update(
                {
                    "priority_mask": priority_mask,
                    "concept_patch_activations": token_modality["activations"],
                    "prototype_application_position": "post_refine_spatial_mask",
                    "spatial_mask_strength": film_features.new_tensor(
                        mask_strength
                    ).detach(),
                    "decoded_base_last_norm": base_norm,
                    "guided_last_norm": guided_norm,
                    "guided_to_base_norm_ratio": norm_ratio,
                    "prototype_spatial_mask_strength": film_features.new_tensor(
                        mask_strength
                    ).detach(),
                    "prototype_branch_norm": guided_norm,
                    "film_last_norm": base_norm,
                    "prototype_to_base_norm_ratio": norm_ratio,
                    "prototype_to_film_norm_ratio": norm_ratio,
                }
            )
            if self.priority_mode == "unary_mask":
                mask_outputs["fine_unary_mask_strength"] = film_features.new_tensor(
                    self.fine_unary_mask_strength
                ).detach()
            if torch.is_tensor(visual_out.get("similarity_maps")):
                mask_outputs["visual_similarity_maps"] = visual_out["similarity_maps"]
        return (decoded, mask_outputs)

    def _resolve_visual_activations(
        self,
        film_last: torch.Tensor,
        active_visual_prototypes: torch.Tensor,
        visual_validity_mask: torch.Tensor,
        concept_out: Optional[Dict[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        if self.use_shared_concept_activations:
            if concept_out is None:
                raise ValueError(
                    "concept_out is required when use_shared_concept_activations=True"
                )
            return _build_shared_visual_modality_from_concept_out(
                concept_out, concept_proto_proj=self.concept_proto_proj
            )
        return self._compute_soft_activations(
            film_last, active_visual_prototypes, visual_validity_mask
        )


class ConceptGatedMultiScaleSaliencyDecoder(nn.Module):
    """Coarse-to-fine decoder with the same residual mask path at every stage."""

    def __init__(
        self,
        stage_channels: Dict[str, int],
        concept_dim: int = 256,
        decoder_channels: int = 96,
        dropout: float = 0.05,
        output_activation: str = "sigmoid",
        use_side_logit_fusion: bool = True,
        use_shared_concept_activations: bool = False,
        assignment_temperature: float = 0.07,
        priority_temperature: float = 0.1,
        factorized_rank: int = 32,
        prototype_spatial_mask_strength: float = 1.0,
        fine_unary_mask_strength: float = 1.0,
        stage2_backbone_fusion_enabled: bool = True,
        temporal_concept_dim: Optional[int] = None,
        strict_gated_decoder: bool = False,
        mask_only_decoder: bool = False,
        source_weighted_gate: bool = False,
        position_prior_stages: Tuple[str, ...] = ("stage4",),
        position_prior_resolution: Tuple[int, int] = (7, 12),
        position_prior_init: Optional[torch.Tensor] = None,
        position_source_dropout: float = 0.1,
        detach_concept_inputs: bool = False,
        freeze_prototype_projections: bool = False,
        stage3_refine_max_factor: Optional[float] = None,
        context_mode: str = "raw",
        visual_bank_sizes: Optional[Dict[str, int]] = None,
        temporal_bank_size: Optional[int] = None,
    ):
        super().__init__()
        self.context_mode = str(context_mode)
        if output_activation not in ("sigmoid", "none"):
            raise ValueError("output_activation must be 'sigmoid' or 'none'")
        if not 0.0 <= prototype_spatial_mask_strength <= 1.0:
            raise ValueError(
                f"prototype_spatial_mask_strength must be in [0, 1], got {prototype_spatial_mask_strength}"
            )
        if not 0.0 <= fine_unary_mask_strength <= 1.0:
            raise ValueError(
                f"fine_unary_mask_strength must be in [0, 1], got {fine_unary_mask_strength}"
            )
        self.mask_only_decoder = bool(mask_only_decoder)
        if self.mask_only_decoder:
            strict_gated_decoder = True
        self.strict_gated_decoder = bool(strict_gated_decoder)
        if self.strict_gated_decoder:
            # Strict mode: every gate is a full gate; passed strengths are overridden.
            prototype_spatial_mask_strength = 1.0
            fine_unary_mask_strength = 1.0
        self.detach_concept_inputs = bool(detach_concept_inputs)
        if self.detach_concept_inputs and not use_shared_concept_activations:
            raise ValueError(
                "detach_decoder_concept_inputs requires use_shared_concept_activations=True: "
                "decoder-recomputed activations would still be trained by the saliency loss."
            )
        self.source_weighted_gate = bool(source_weighted_gate)
        position_prior_stages = tuple(position_prior_stages)
        unknown_position_stages = set(position_prior_stages) - set(_STAGE_ORDER)
        if unknown_position_stages:
            raise ValueError(
                f"Unknown position_prior_stages: {sorted(unknown_position_stages)}"
            )
        self.position_prior_stages = position_prior_stages
        self.stage_channels = dict(stage_channels)
        self.concept_dim = concept_dim
        self.output_activation = output_activation
        self.temporal_aggregation = "last"
        self.use_side_logit_fusion = bool(use_side_logit_fusion)
        self.use_shared_concept_activations = bool(use_shared_concept_activations)
        self.prototype_spatial_mask_strength = float(prototype_spatial_mask_strength)
        self.prototype_application_position = "post_refine"
        self.fine_unary_mask_strength = float(fine_unary_mask_strength)
        self.stage2_backbone_fusion_enabled = bool(stage2_backbone_fusion_enabled)
        self.pairwise_priority_stages = tuple(
            stage for stage in _PAIRWISE_PRIORITY_STAGES if stage in self.stage_channels
        )
        self.unary_mask_stages = tuple(
            stage for stage in _UNARY_MASK_STAGES if stage in self.stage_channels
        )
        hidden_channels = max(decoder_channels // 2, 32)
        first_decode_stage = next(
            (stage for stage in _STAGE_ORDER if stage in self.stage_channels), None
        )

        def _priority_mode_for_stage(stage: str) -> str:
            if stage in _PAIRWISE_PRIORITY_STAGES:
                return "pairwise"
            if stage in _UNARY_MASK_STAGES:
                return "unary_mask"
            return "none"

        self.fusion_blocks = nn.ModuleDict(
            {
                stage: DecoderBlock(
                    feature_channels=channels,
                    concept_dim=concept_dim,
                    decoder_channels=decoder_channels,
                    dropout=dropout,
                    assignment_temperature=assignment_temperature,
                    priority_temperature=priority_temperature,
                    priority_mode=_priority_mode_for_stage(stage),
                    use_shared_concept_activations=use_shared_concept_activations,
                    factorized_rank=factorized_rank,
                    prototype_spatial_mask_strength=self.prototype_spatial_mask_strength,
                    fine_unary_mask_strength=self.fine_unary_mask_strength,
                    include_backbone_in_fusion=(
                        stage == first_decode_stage
                        if self.strict_gated_decoder
                        else (
                            True
                            if stage != "stage2"
                            else self.stage2_backbone_fusion_enabled
                        )
                    ),
                    seed_from_mask=(
                        self.mask_only_decoder and stage == first_decode_stage
                    ),
                    source_weighted_gate=self.source_weighted_gate,
                    enable_position_source=(stage in position_prior_stages),
                    position_prior_resolution=position_prior_resolution,
                    position_prior_init=position_prior_init,
                    position_source_dropout=position_source_dropout,
                    temporal_concept_dim=(
                        temporal_concept_dim
                        if stage in _PAIRWISE_PRIORITY_STAGES
                        else None
                    ),
                    context_mode=self.context_mode,
                    context_bank_sizes={
                        "visual": (visual_bank_sizes or {}).get(stage),
                        "temporal": temporal_bank_size,
                    },
                    neighborhood_radius=_NEIGHBORHOOD_RADIUS.get(stage, 1),
                    # position_prior_resolution is the stage-4 grid; stage 3 is twice as fine.
                    neighborhood_grid=tuple(
                        int(size) * (2 if stage == "stage3" else 1)
                        for size in position_prior_resolution
                    ),
                )
                for stage, channels in self.stage_channels.items()
            }
        )
        self.freeze_prototype_projections = bool(freeze_prototype_projections)
        if self.freeze_prototype_projections:
            # Orthogonal rows keep cosine geometry as far as the sizes allow.
            for block in self.fusion_blocks.values():
                for proj in (block.concept_proto_proj, block.temporal_proto_proj):
                    if proj is None:
                        continue
                    nn.init.orthogonal_(proj.weight)
                    if proj.bias is not None:
                        nn.init.zeros_(proj.bias)
                    for parameter in proj.parameters():
                        parameter.requires_grad = False
        self.stage3_refine_max_factor: Optional[float] = None
        self.set_stage3_refine_max_factor(stage3_refine_max_factor)
        self.patch_logit_head = nn.Conv2d(decoder_channels, 1, kernel_size=1)
        self.side_feature_heads = nn.ModuleDict(
            {
                stage: nn.Conv3d(decoder_channels, decoder_channels, kernel_size=1)
                for stage in self.stage_channels
            }
        )
        self.side_patch_heads = nn.ModuleDict(
            {
                stage: nn.Conv2d(decoder_channels, 1, kernel_size=1)
                for stage in self.stage_channels
            }
        )
        self.side_upsample_heads = nn.ModuleDict(
            {
                stage: LearnedFinalUpsample2D(
                    in_channels=decoder_channels,
                    hidden_channels=hidden_channels,
                    out_channels=1,
                    scale_factor=_SIDE_UPSAMPLE_SCALES.get(stage, 4),
                    dropout=dropout,
                )
                for stage in self.stage_channels
            }
        )
        self._decode_stages = tuple(
            stage for stage in _STAGE_ORDER if stage in self.stage_channels
        )
        num_logits = len(self._decode_stages) + 1
        side_fusion_init = torch.full((num_logits,), -2.0)
        side_fusion_init[0] = 4.0
        self.side_fusion_logits = nn.Parameter(side_fusion_init)

    def set_stage3_refine_max_factor(self, max_factor: Optional[float]) -> None:
        """Bound the stage-3 gate around the stage-4 gate (F > 1), or not (None / 1)."""
        value = _normalise_refine_factor(max_factor)
        if value is not None and not (
            "stage3" in self.fusion_blocks and "stage4" in self.fusion_blocks
        ):
            raise ValueError("stage3_refine_max_factor needs stage3 and stage4 decoder blocks.")
        self.stage3_refine_max_factor = value
        if "stage3" in self.fusion_blocks:
            self.fusion_blocks["stage3"].refine_max_factor = value

    def remember_context_frames(self, stage_terms, saliency_maps) -> None:
        """Store the current frames for context_loss (call after computing it)."""
        for stage, sources in stage_terms.items():
            for source, terms in sources.items():
                self.fusion_blocks[stage].remember_context_frames(
                    source, terms["shares"], _context_targets(terms, saliency_maps)
                )

    def _fuse_main_and_side_logits(
        self,
        main_logits: torch.Tensor,
        side_saliency_logits: Dict[str, torch.Tensor],
        stages: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        logits_to_fuse = [main_logits]
        for stage in stages:
            side_logits = side_saliency_logits.get(stage)
            if side_logits is not None:
                logits_to_fuse.append(side_logits)
        if not self.use_side_logit_fusion or len(logits_to_fuse) == 1:
            return (main_logits, main_logits, None)
        weights = torch.softmax(self.side_fusion_logits[: len(logits_to_fuse)], dim=0)
        fused_logits = sum(
            (weight * logit for weight, logit in zip(weights, logits_to_fuse))
        )
        return (fused_logits, main_logits, weights.detach())

    def _ordered_stages(
        self,
        concept_outs: Dict[str, Dict[str, Any]],
        features_dict: Dict[str, torch.Tensor],
    ) -> List[str]:
        return [
            stage
            for stage in self._decode_stages
            if stage in concept_outs and stage in features_dict
        ]

    @staticmethod
    def _last_decoder_slice(decoded_volume: torch.Tensor) -> torch.Tensor:
        """Keep the original last-slice readout; no temporal averaging."""
        if decoded_volume.dim() != 5:
            raise ValueError(
                f"decoded_volume must be [B,D,T,H,W], got {tuple(decoded_volume.shape)}"
            )
        return decoded_volume[:, :, -1]

    def forward(
        self,
        concept_outs: Dict[str, Dict[str, Any]],
        features_dict: Dict[str, torch.Tensor],
        output_size: Tuple[int, int],
        return_details: bool = False,
    ) -> Dict[str, Any]:
        stages = self._ordered_stages(concept_outs, features_dict)
        if not stages:
            raise ValueError(
                "No overlapping stages found in concept_outs and features_dict"
            )
        if self.detach_concept_inputs:
            concept_outs = {
                stage: _detached_concept_out(stage_out)
                for stage, stage_out in concept_outs.items()
            }
        fusion_blocks = self.fusion_blocks
        side_feature_heads = self.side_feature_heads
        side_patch_heads = self.side_patch_heads
        side_upsample_heads = self.side_upsample_heads
        stage_concept_volumes: Optional[Dict[str, torch.Tensor]] = (
            {} if return_details else None
        )
        stage_feature_volumes: Optional[Dict[str, torch.Tensor]] = (
            {} if return_details else None
        )
        stage_gates: Optional[Dict[str, torch.Tensor]] = {} if return_details else None
        stage_concept_masks: Optional[Dict[str, torch.Tensor]] = (
            {} if return_details else None
        )
        stage_mask_diagnostics: Optional[Dict[str, Dict[str, float]]] = (
            {} if return_details else None
        )
        stage_concept_priorities: Optional[Dict[str, torch.Tensor]] = (
            {} if return_details else None
        )
        stage_concept_validity: Optional[Dict[str, torch.Tensor]] = (
            {} if return_details else None
        )
        stage_visual_similarity_maps: Optional[Dict[str, torch.Tensor]] = (
            {} if return_details else None
        )
        stage_concept_patch_activations: Optional[Dict[str, torch.Tensor]] = (
            {} if return_details else None
        )
        stage_unary_scores: Optional[Dict[str, torch.Tensor]] = (
            {} if return_details else None
        )
        stage_pairwise_context: Optional[Dict[str, torch.Tensor]] = (
            {} if return_details else None
        )
        stage_factorized_comparison_stats: Optional[Dict[str, Dict[str, float]]] = (
            {} if return_details else None
        )
        stage_source_weights: Optional[Dict[str, torch.Tensor]] = (
            {} if return_details else None
        )
        stage_source_contributions: Optional[Dict[str, torch.Tensor]] = (
            {} if return_details else None
        )
        stage_source_maps: Optional[Dict[str, torch.Tensor]] = (
            {} if return_details else None
        )
        stage_position_prior_maps: Optional[Dict[str, torch.Tensor]] = (
            {} if return_details else None
        )
        stage_patch_priority_maps: Dict[str, torch.Tensor] = {}
        stage_patch_priority_distributions: Dict[str, torch.Tensor] = {}
        stage_patch_priority_gates: Dict[str, torch.Tensor] = {}
        stage_patch_priority_gates_raw: Dict[str, torch.Tensor] = {}
        stage_duel_terms: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
        stage_neighborhood_terms: Dict[str, Dict[str, Dict[str, Any]]] = {}
        decoded_stage_volumes: Optional[Dict[str, torch.Tensor]] = (
            {} if return_details else None
        )
        side_saliency_logits: Dict[str, torch.Tensor] = {}
        side_patch_logits: Dict[str, torch.Tensor] = {}
        side_temporal_weights: Dict[str, torch.Tensor] = {}
        prev_decoder: Optional[torch.Tensor] = None
        for stage in stages:
            features_5d = features_dict[stage]
            if features_5d.dim() != 5:
                raise ValueError(
                    f"features_dict[{stage}] must be [B,C,T,H,W], got {tuple(features_5d.shape)}"
                )
            concept_volume = _build_stage_concept_volume(
                concept_outs[stage], stage=stage
            )
            concept_volume = _align_concept_volume_to_features(
                concept_volume, features_5d, stage=stage
            )
            _assert_concept_volume_matches_features(
                stage=stage,
                concept_volume=concept_volume,
                features_5d=features_5d,
                concept_out=concept_outs[stage],
            )
            stage_concept_out = concept_outs[stage]
            active_visual_prototypes = stage_concept_out.get("active_visual_prototypes")
            visual_validity_mask = stage_concept_out.get("visual_validity_mask")
            if not torch.is_tensor(active_visual_prototypes) or not torch.is_tensor(
                visual_validity_mask
            ):
                raise ValueError(
                    f"concept_out at {stage} must provide active_visual_prototypes and visual_validity_mask"
                )
            block_features, block_concepts, block_prev = (
                features_5d,
                concept_volume,
                prev_decoder,
            )
            if self.strict_gated_decoder and (
                prev_decoder is not None or self.mask_only_decoder
            ):
                # Keep only the gated last frame. Ungated earlier frames could carry
                # features back into it through the temporal convolutions.
                block_features = features_5d[:, :, -1:]
                block_concepts = concept_volume[:, :, -1:]
                block_prev = (
                    prev_decoder[:, :, -1:] if prev_decoder is not None else None
                )
            decoded, mask_outputs = fusion_blocks[stage](
                block_features,
                block_concepts,
                prev_decoder=block_prev,
                active_visual_prototypes=active_visual_prototypes,
                visual_validity_mask=visual_validity_mask,
                concept_out=stage_concept_out,
                reference_gate=(
                    stage_patch_priority_gates.get("stage4")
                    if stage == "stage3" and self.stage3_refine_max_factor is not None
                    else None
                ),
            )
            if "duel_terms" in mask_outputs:
                stage_duel_terms[stage] = mask_outputs["duel_terms"]
            if "neighborhood_terms" in mask_outputs:
                stage_neighborhood_terms[stage] = mask_outputs["neighborhood_terms"]
            if "patch_priority_gate_raw" in mask_outputs:
                stage_patch_priority_gates_raw[stage] = mask_outputs["patch_priority_gate_raw"]
            if "patch_priority_distribution" in mask_outputs:
                stage_patch_priority_distributions[stage] = mask_outputs[
                    "patch_priority_distribution"
                ]
                stage_patch_priority_maps[stage] = mask_outputs[
                    "patch_priority_distribution"
                ]
            elif "patch_priority_map" in mask_outputs:
                stage_patch_priority_maps[stage] = mask_outputs["patch_priority_map"]
            if "patch_priority_gate" in mask_outputs:
                stage_patch_priority_gates[stage] = mask_outputs["patch_priority_gate"]
            prev_decoder = decoded
            side_volume = side_feature_heads[stage](decoded)
            side_feature_2d = self._last_decoder_slice(side_volume)
            side_patch_logits[stage] = side_patch_heads[stage](side_feature_2d)
            side_saliency_logits[stage] = side_upsample_heads[stage](
                side_feature_2d, target_hw=output_size
            )
            if return_details:
                stage_concept_volumes[stage] = concept_volume.detach()
                stage_feature_volumes[stage] = features_5d.detach()
                decoded_stage_volumes[stage] = decoded.detach()
                priority_mask = mask_outputs.get("priority_mask")
                if torch.is_tensor(priority_mask):
                    stage_concept_masks[stage] = priority_mask.detach()
                    stage_gates[stage] = priority_mask.detach()
                if "concept_priorities" in mask_outputs:
                    stage_concept_priorities[stage] = mask_outputs[
                        "concept_priorities"
                    ].detach()
                if "concept_validity" in mask_outputs:
                    stage_concept_validity[stage] = mask_outputs[
                        "concept_validity"
                    ].detach()
                visual_similarity_maps = mask_outputs.get("visual_similarity_maps")
                if torch.is_tensor(visual_similarity_maps):
                    stage_visual_similarity_maps[stage] = (
                        visual_similarity_maps.detach()
                    )
                if "concept_patch_activations" in mask_outputs:
                    stage_concept_patch_activations[stage] = mask_outputs[
                        "concept_patch_activations"
                    ].detach()
                if "unary_scores" in mask_outputs:
                    stage_unary_scores[stage] = mask_outputs["unary_scores"].detach()
                for key, store in (
                    ("source_weights", stage_source_weights),
                    ("source_contributions", stage_source_contributions),
                    ("source_maps", stage_source_maps),
                    ("position_prior_map", stage_position_prior_maps),
                ):
                    value = mask_outputs.get(key)
                    if torch.is_tensor(value):
                        store[stage] = value.detach()
                if "pairwise_context" in mask_outputs:
                    stage_pairwise_context[stage] = mask_outputs[
                        "pairwise_context"
                    ].detach()
                factorized_stats = mask_outputs.get("factorized_comparison_stats")
                if isinstance(factorized_stats, dict):
                    stage_factorized_comparison_stats[stage] = {}
                    for key, value in factorized_stats.items():
                        if torch.is_tensor(value):
                            if value.numel() == 1:
                                stage_factorized_comparison_stats[stage][key] = float(
                                    value.detach().cpu()
                                )
                            else:
                                stage_factorized_comparison_stats[stage][key] = float(
                                    value.detach().mean().cpu()
                                )
                        else:
                            stage_factorized_comparison_stats[stage][key] = float(value)
                with torch.no_grad():
                    if torch.is_tensor(priority_mask):
                        bottleneck = mask_outputs.get("prototype_spatial_mask_strength")
                        if torch.is_tensor(bottleneck):
                            bottleneck_value = float(bottleneck.detach().cpu())
                        else:
                            bottleneck_value = float(
                                getattr(
                                    fusion_blocks[stage],
                                    "prototype_spatial_mask_strength",
                                    float("nan"),
                                )
                            )
                        ratio = mask_outputs.get("prototype_to_base_norm_ratio")
                        if not torch.is_tensor(ratio):
                            ratio = mask_outputs.get("prototype_to_film_norm_ratio")
                        ratio_value = (
                            float(ratio.detach().cpu())
                            if torch.is_tensor(ratio)
                            else float("nan")
                        )
                        position = mask_outputs.get(
                            "prototype_application_position",
                            getattr(
                                fusion_blocks[stage],
                                "prototype_application_position",
                                "pre_refine",
                            ),
                        )
                        base_norm = mask_outputs.get("decoded_base_last_norm")
                        base_norm_value = (
                            float(base_norm.detach().cpu())
                            if torch.is_tensor(base_norm)
                            else float("nan")
                        )
                        branch_norm = mask_outputs.get("prototype_branch_norm")
                        branch_norm_value = (
                            float(branch_norm.detach().cpu())
                            if torch.is_tensor(branch_norm)
                            else float("nan")
                        )
                        stage_mask_diagnostics[stage] = {
                            "prototype_application_position": str(position),
                            "prototype_spatial_mask_strength": bottleneck_value,
                            "decoded_base_last_norm": base_norm_value,
                            "prototype_branch_norm": branch_norm_value,
                            "prototype_to_base_norm_ratio": ratio_value,
                            "prototype_to_film_norm_ratio": ratio_value,
                            "film_last_norm": base_norm_value,
                            "patch_priority_mean": float(
                                priority_mask.detach().mean().cpu()
                            ),
                            "patch_priority_std": float(
                                priority_mask.detach().std().cpu()
                            ),
                            "patch_priority_min": float(
                                priority_mask.detach().min().cpu()
                            ),
                            "patch_priority_max": float(
                                priority_mask.detach().max().cpu()
                            ),
                            "priority_mode": str(
                                mask_outputs.get(
                                    "priority_mode",
                                    getattr(
                                        fusion_blocks[stage], "priority_mode", "none"
                                    ),
                                )
                            ),
                            "pairwise_context_used": bool(
                                mask_outputs.get(
                                    "pairwise_context_used",
                                    getattr(
                                        fusion_blocks[stage], "priority_mode", "none"
                                    )
                                    == "pairwise",
                                )
                            ),
                        }
        if prev_decoder is None:
            raise RuntimeError("Decoder produced no stage outputs")
        final_feature_2d = self._last_decoder_slice(prev_decoder)
        patch_logits = self.patch_logit_head(final_feature_2d)
        main_saliency_logits_unfused = F.interpolate(
            patch_logits, size=output_size, mode="bilinear", align_corners=False
        )
        saliency_logits, _, side_fusion_weights = self._fuse_main_and_side_logits(
            main_saliency_logits_unfused, side_saliency_logits, stages
        )
        if self.output_activation == "sigmoid":
            saliency_map = torch.sigmoid(saliency_logits)
        else:
            saliency_map = saliency_logits
        decoder_temporal_diagnostics = {
            "temporal_aggregation": "last",
            "side_stages": [],
        }
        out: Dict[str, Any] = {
            "saliency_logits": saliency_logits,
            "saliency_map": saliency_map,
            "patch_saliency_logits": patch_logits,
            "coarse_saliency_logits": saliency_logits,
            "main_saliency_logits_unfused": main_saliency_logits_unfused,
            "side_fusion_weights": side_fusion_weights,
            "side_saliency_logits": side_saliency_logits,
            "side_patch_saliency_logits": side_patch_logits,
            "temporal_weights": None,
            "side_temporal_weights": side_temporal_weights,
            "output_activation": self.output_activation,
            "decoder_temporal_diagnostics": decoder_temporal_diagnostics,
            "strict_gated_decoder": self.strict_gated_decoder,
            "mask_only_decoder": self.mask_only_decoder,
            "source_weighted_gate": self.source_weighted_gate,
            "gate_source_names": ("visual", "temporal", "position"),
            "stage_patch_priority_maps": stage_patch_priority_maps,
            "stage_patch_priority_distributions": stage_patch_priority_distributions,
            "stage_patch_priority_gates": stage_patch_priority_gates,
            "stage_patch_priority_gates_raw": stage_patch_priority_gates_raw,
            "stage3_refine_max_factor": self.stage3_refine_max_factor,
        }
        if stage_duel_terms:
            # Removed by the model, which turns it into duel_loss and context_loss.
            out["stage_duel_terms"] = stage_duel_terms
        if stage_neighborhood_terms:
            # Removed by the model, which turns it into context_loss / context_accuracy.
            out["stage_neighborhood_terms"] = stage_neighborhood_terms
        if return_details:
            if stage_neighborhood_terms:
                # surroundings: [F, H*W, K, D] a_j (unary_j - typical_j) per surrounding patch.
                # contributions: the same times b_n; they add up to the contextual score.
                # weight_maps: b_n [M, D], the same for all D surrounding places.
                out["stage_context_parts"] = {
                    stage: {
                        name: {
                            key: terms[key].detach()
                            for key in ("surroundings", "contributions", "weight_maps", "prototype_ids")
                        }
                        for name, terms in sources.items()
                    }
                    for stage, sources in stage_neighborhood_terms.items()
                }
            if stage_duel_terms:
                # d_nm per stage and source: log-odds that prototype n beats m.
                out["stage_duel_margins"] = {
                    stage: {name: terms["margins"].detach() for name, terms in sources.items()}
                    for stage, sources in stage_duel_terms.items()
                }
            out["stage_concept_volumes"] = stage_concept_volumes
            out["stage_feature_volumes"] = stage_feature_volumes
            out["stage_gates"] = stage_gates
            out["stage_priority_masks"] = stage_concept_masks
            out["stage_mask_diagnostics"] = stage_mask_diagnostics
            out["stage_concept_priorities"] = stage_concept_priorities
            out["stage_concept_validity"] = stage_concept_validity
            out["stage_visual_similarity_maps"] = stage_visual_similarity_maps
            out["stage_concept_patch_activations"] = stage_concept_patch_activations
            out["stage_unary_scores"] = stage_unary_scores
            out["stage_pairwise_context"] = stage_pairwise_context
            out["stage_factorized_comparison_stats"] = stage_factorized_comparison_stats
            out["decoded_stage_volumes"] = decoded_stage_volumes
            out["stage_source_weights"] = stage_source_weights
            out["stage_source_contributions"] = stage_source_contributions
            out["stage_source_maps"] = stage_source_maps
            out["stage_position_prior_maps"] = stage_position_prior_maps
        return out


@contextmanager
def ablate_gate_sources(model, sources) -> Iterator[None]:
    """Temporarily remove gate sources and renormalise the rest.

    sources: any of "visual", "temporal", "position". Use for the per-source
    ablation in explanation reports; run the model inside the with-block."""
    names = tuple(sources)
    unknown = set(names) - {"visual", "temporal", "position"}
    if unknown:
        raise ValueError(f"Unknown gate sources: {sorted(unknown)}")
    blocks = [
        module
        for module in _unwrap_model(model).modules()
        if isinstance(module, DecoderBlock) and module.source_weighted_gate
    ]
    if not blocks:
        raise ValueError("The model has no source-weighted gate.")
    previous = [block.ablated_sources for block in blocks]
    try:
        for block in blocks:
            block.ablated_sources = names
        yield
    finally:
        for block, value in zip(blocks, previous):
            block.ablated_sources = value

# Terms of a concept token's priority logit,
#   z = (unary + lambda * context) / tau + log a   (lambda = 1 for "duel" and "neighborhood"),
# that ablate_score_terms can remove. "context" exists only at pairwise stages.
SCORE_TERMS = ("unary", "context", "activation")


@contextmanager
def ablate_score_terms(model, terms, stages=None) -> Iterator[None]:
    """Temporarily zero terms of the concept-token priority logits.

    terms: any of "unary", "context" (lambda * context, so lambda = 0) and
    "activation" (log a). stages: decoder stage names (default: every gated
    stage). A zeroed term is the same as one constant for the whole frame,
    because the priority softmax runs over all of a frame's tokens. The
    activation still enters the tokens and the context weights; only the
    log a term is removed. Adds no parameters; nothing changes outside the block.
    """
    names = tuple(dict.fromkeys(terms))
    unknown = set(names) - set(SCORE_TERMS)
    if unknown:
        raise ValueError(f"Unknown score terms: {sorted(unknown)}")
    decoder = _unwrap_model(model).saliency_prediction
    selected = [
        block
        for stage, block in decoder.fusion_blocks.items()
        if (stages is None or stage in stages)
        and block.priority_mode in ("pairwise", "unary_mask")
    ]
    if not selected:
        raise ValueError("No gated decoder block among the selected stages.")
    previous = [block.ablated_score_terms for block in selected]
    try:
        for block in selected:
            block.ablated_score_terms = names
            block.ablated_score_term_stats = {}
        yield
    finally:
        for block, value in zip(selected, previous):
            block.ablated_score_terms = value
