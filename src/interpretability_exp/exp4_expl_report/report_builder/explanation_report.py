#!/usr/bin/env python3
"""Explanation report: visual AND temporal prototype evidence for each salient anchor.

Temporal additions (this version)
---------------------------------
* Visual evidence covers EACH of the anchor's top-3 activated visual prototypes
  (ANCHOR_PROTOTYPE_COUNT): every prototype's graph group is ranked by visual
  similarity to the anchor (same thresholds and one-patch-per-video rule), shown
  in its own clickable tab, and described by its own LLM query (three per patch).
* Temporal retrieval uses the temporal prototype graph (generate_prot_graph.py
  TEMPORAL_OUTPUT_DIR). For each anchor, its top-3 temporal prototypes by native
  temporal activation are candidates. Every graph member of each candidate is
  compared with the anchor's motion: the cached flow-only descriptor of
  form_temporal_clusters.py (8 circular direction bins + static mass, plus mean
  residual speed, pooled over the cached frame gaps), using that bank's
  distance (circular EMD + normalized speed term, bank weights). The prototype
  with the LOWEST mean distance wins; its closest members are shown, one per
  (dataset, video), never from the anchor's video.
* Motion descriptors come from the optical_flow_training_inputs_v1 window cache
  (--temporal-flow-cache; default: the checkpoint's temporal_cache_dir). Raw
  dense flow for the DISPLAYED patches is reused from recorded raw-flow caches
  when present, otherwise estimated with the recorded estimator for just those
  frame pairs (RGB pair hashes are checked against the cache keys). Arrow,
  compass and static-mass graphics use the view_temporal_clusters.py drawing code, built in.
  Arrows are coloured on one white->red log-speed scale (FLOW_COLOR_STOPS); each
  temporal card shows that scale as a bar with a marker at its mean speed.
* Temporal cards show a short clip of the patch (--clip-frames frames ending
  at the target, sprite strip under clips/); a Play button plays all clips of
  the panel once, together, aligned on their target frame.
* The Explanation panel comes first and has two levels, both built by
  explanation_flow_chart.explain_patch. Level 1 is one figure for a general
  viewer: a one-sentence summary, the frame with the outlines of the patch's
  three largest described gate terms, a card with examples and one bar per term, the
  leading concept's priority with and without the contextual score, and one
  similar patch that ranks lower. Level 2 ("Show the numbers behind this
  figure", collapsed) starts with "How the stage-4 gate is computed": the gate in
  four steps with this patch's own values. The fixed numeric template follows: a breadcrumb through the
  computation, the stage-4 coverage line, the source table (M, w, w*M, share of
  the gate; significant = w above 1/3), and per significant source a scoring
  sheet and the patches with a higher source-derived saliency that the model
  ranks lower. Every number is a
  term of the exact gate decomposition. "Print PDF" prints the selected patch
  from the browser (Letter or A4): level 1 on page 1; level 2 from page 2, with
  the gate steps first, then the tables (on a third page if they need the room).
* Each visual and temporal evidence row has a "Where <concept> fires" tile next
  to the anchor: the concept's activation a_ij over this frame.
* explanation_size_survey.py aggregates the explanation size over many reports.
* --stage {stage4,stage3} (default stage4) chooses the decoder stage the report
  explains. With stage3 the anchors are stage-3 patches (14x24 grid), the visual
  evidence comes from a stage-3 prototype graph (generate_prot_graph.py --stage
  stage3; pass it with --prototype-graph-dir), and the Explanation panel
  decomposes the stage-3 gate G_3 = HW * sum_c w_c * M_c with the stage-3
  decoder's own slots, scores and source weights. Temporal concepts are the
  shared stage-4 bank: the stage-3 gate reads them at the stage-4 cell under
  each stage-3 cell, and the temporal evidence uses that cell. The stage is
  recorded in report.json; --view-only and --describe-only reuse it.

Previous description
--------------------
Find recurring visual patterns using the prototype graph and one local Qwen3.5 query per salient anchor.

Layout: file-root/report_builder/explanation_report.py (this script) and
file-root/prot_graphs/generate_prot_graph.py. Companion scripts
(lowlevel_similarity.py, form_temporal_clusters.py) are looked up in
report_builder/, then prot_graphs/, then file-root/. No visual-similarity graph/script is
needed. The prototype graph must have the new all-prototype activation cache,
ranked prototype_patches index, visual_descriptors and generated neighborhood.json.
Run ACTION='cache_similarity' and then ACTION='view'/'serve' in generate_prot_graph.py
once if upgrading an older database.

Example:
  python report_builder/explanation_report.py --video-id 001 --frame-name YOUR_FRAME.png \
      --prototype-graph-dir /path/prototype_graph_outputs --prepare-only

For each salient stage4 anchor, rank ALL native visual_activations and retain
its top 8 prototype IDs (or the whole bank if smaller). For each candidate,
retrieve exactly its N connected graph patches using indexed prototype/rank
lookups. N comes from the generated graph snapshot, not the ranking index's
larger cache capacity. Mean visual similarity is evaluated separately against
every graph member using stage4 cosine + (1 - RGB MAE) + RGB structure cosine.
Choose the prototype with the HIGHEST mean (ties: lowest prototype ID).

After choosing the winning prototype using its full graph group, rank that
group's patches by anchor-to-patch visual similarity and retain up to
--query-patch-count matches (default 8; 0 keeps all, still similarity-ranked).
This count excludes the anchor. No patches outside the winning graph group
are added. Before ranking/limiting, a match must pass ALL three appearance
thresholds: stage4 cosine >= MIN_STAGE4_COSINE - STAGE4_COSINE_RELAXATION
(clamped to -1, or the explicit --min-stage4-cosine), RGB MAE <= MAX_RGB_MAE,
and RGB structure cosine >=
MIN_RGB_STRUCTURE_COSINE. After thresholds, keep at most one match per
(dataset, video), excluding the anchor's own video, then retain up to
--query-patch-count survivors. Groups with too few passing patches stay
smaller; no failing patches are added.
The anchor participates in the group mean if it is already a graph member,
but is removed from matches so it appears exactly once in the model's inputs.
One local LLM query receives the anchor first plus the selected matches in
descending visual-similarity order (ties: node ID), using the unchanged prompt.
Candidate IDs, activations, group scores and winner are saved in report.json;
prototype overlap still uses the original stored top-k candidate IDs.

The HTML template, visible wording, context-crop prompt, image preprocessing,
rate limits, retry/resume behavior and saliency overlay remain unchanged.
--patch-grid-cols controls layout (default capped query count + 1 on new runs).
--top-k and old visual-graph options are accepted for compatibility. Metric
threshold CLI options actively filter matches within the winning prototype.
--min-group-size still controls the minimum number of retrieved matches needed
to query the LLM; the anchor is not counted toward that minimum.

Graph files remain read-only. The requested target need not be stored in the
graph: an absent target is inferred using its exact full-history dataset window,
independently of graph extraction stride. Its descriptors and native activations
are kept in memory under negative report-local IDs. Stored targets retain all
descriptor/assignment/saliency replay checks. Both modes require the graph's
prediction checkpoint and recorded appearance-feature source. A full temporal
history and an eligible DatasetLoader window (including its required files)
are still required. Groups/descriptors are reused across anchors.
--dataset-dir overrides the on-disk root from the graph manifest
(generate_prot_graph DATASET_ROOTS) for both stored-frame replay and on-demand
targets (e.g. a val path while the graph was built from train).

The LLM is Qwen3.5-9B (native vision-language), run locally with a recent Hugging
Face transformers (~19 GB GPU memory in bfloat16), with its thinking mode off. It is loaded after saliency replay
has released the GPU. --prepare-only runs no LLM. --describe-only --output RUN_DIR
resumes saved queries without inference/retrieval; --reset-descriptions archives
old answers before regenerating them. --view-only --output RUN_DIR rebuilds and
serves the saved report at http://127.0.0.1:8765/report.html (no inference/API
requests). Use --no-browser or --port as before. Existing reports retain their
saved retrieval; use a new output directory for prototype-based retrieval.

Outputs: report.html, report.md, report.json, raw prediction arrays, frame.png,
predicted_saliency.png, salient_anchors.png, crops/, api_crops/ and frames/.
Dependencies: existing saliency environment, NumPy and Pillow. Viewing/resuming
saved reports does not require either graph generator or PyTorch inference.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import gc
import hashlib
import html
from io import BytesIO
import importlib.util
import json
import math
import os
import re
from pathlib import Path
import shutil
import sqlite3
import sys
import time
import webbrowser
import zlib
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import numpy as np
from PIL import Image, ImageDraw

# Concept matching (visual and temporal prototype graphs) lives in find_concept_matches.py
# beside this script; import it from here even when this file is run from elsewhere.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from find_concept_matches import (  # noqa: E402
    ANCHOR_PROTOTYPE_COUNT, COMPASS_LABELS, DIRECTION_LABELS, KNOWN_RETRIEVAL_MODES, MAX_RGB_MAE, METRICS,
    MIN_RGB_STRUCTURE_COSINE, MIN_STAGE4_COSINE, MOTION_ROLES, PROTOTYPE_RETRIEVAL_MODE, QUERY_PATCH_COUNT,
    STAGE4_COSINE_RELAXATION, TEMPORAL_PROTOTYPE_COUNT, TEMPORAL_QUERY_PATCH_COUNT, TEMPORAL_RETRIEVAL_MODE,
    PrototypeGroupRetriever, failed_visual_thresholds, group_motion_summary, map_cell, motion_summary,
    prototype_in_top_k, resolve_match_thresholds, select_temporal, top_prototypes, sort_key, unique_video_hits, validate_match_videos,
    validate_retrieved_matches, video_key)
# Rule-based (flow-chart) explanation shown in the Explanation panel.
from explanation_flow_chart import (  # noqa: E402
    explain_patch, frame_score_maps, priority_maps, render_activation_maps, render_frame_maps, slot_table)

SCRIPT_DIR = Path(__file__).resolve().parent        # file-root/report_builder
FILE_ROOT = SCRIPT_DIR.parent                          # file-root
PROT_GRAPH_DIR = FILE_ROOT / "prot_graphs"             # generate_prot_graph.py lives here
COMPANION_DIRS = (SCRIPT_DIR, PROT_GRAPH_DIR, FILE_ROOT)


def companion_script(name):
    """First existing copy of a companion script in COMPANION_DIRS (else the report_builder path)."""
    return next((directory / name for directory in COMPANION_DIRS if (directory / name).is_file()), SCRIPT_DIR / name)
# Local vision-language model (Hugging Face ID or a local directory).
LLM_MODEL = "Qwen/Qwen3.5-9B"
LLM_DEVICE = "cuda:0"       # device_map for the LLM; "auto" spreads it over all GPUs
LLM_DTYPE = "bfloat16"
SALIENCY_PERCENTILE = 0.97
TOP_K = 30  # Legacy CLI default; prototype groups are never truncated.
# Patch clips in the temporal panel: the last CLIP_FRAMES original frames up to
# and including the target, cropped to the patch cell, saved as one sprite strip.
TEMPORAL_CLIP_FRAMES = 16
TEMPORAL_CLIP_FPS = 8.0         # playback rate in the viewer (slowed so motion is visible)
TEMPORAL_CLIP_MAX_SIDE = 128    # pixels per clip frame (longest side)
# Temporal flow inputs. None = defaults described in the CLI help.
DEFAULT_TEMPORAL_BANK_DIR = Path(
    "/data/quantization/zaima/videosal_datasets/dhf1k/concept_clusters/temporal_clusters_flow_only_v2")
# Model outputs used by the explanation panel (stage4 decoder). Per-concept
# scores are only returned with return_decoder_diagnostics=True, which does
# not change the prediction (replay still checks saliency against the graph).
REPLAY_DECODER_DIAGNOSTICS = True
SOURCE_NAMES = ("visual", "temporal", "position")
# Decoder stage the report explains (--stage). set_explain_stage() points every
# stage-dependent output path below at it.
EXPLAIN_STAGE = "stage4"
EXPLAIN_STAGE_CHOICES = ("stage4", "stage3")
# Per-concept-slot outputs, shape [B,T,S,H,W] or [B,T,H,W,S] (S = concept slots).
CONCEPT_SLOT_OUTPUTS = {
    "unary": ("prediction_out", "stage_unary_scores", "stage4"),
    "contextual": ("prediction_out", "stage_pairwise_context", "stage4"),
    "priority": ("prediction_out", "stage_concept_priorities", "stage4"),
    "validity": ("prediction_out", "stage_concept_validity", "stage4"),
    "activation": ("prediction_out", "stage_concept_patch_activations", "stage4"),
}
# Order of the S axis: each source contributes its top-k slots, in this order,
# and its slot prototype IDs come from the listed output. CHECK against model.py.
CONCEPT_SLOT_LAYOUT = (
    ("visual", ("concept_out", "stage4", "active_visual_prototype_indices")),
    ("temporal", ("concept_out", "stage4", "temporal_out", "active_temporal_prototype_indices")),
)
# Per-patch source weights / contributions (per-stage dicts in prediction_out,
# returned with decoder diagnostics), one value per SOURCE_NAMES entry per patch.
# If the weights are missing, the panel falls back to each source's share of
# the decoder concept priorities, labelled as derived.
SOURCE_WEIGHT_OUTPUT = ("prediction_out", "stage_source_weights", "stage4")
SOURCE_CONTRIBUTION_OUTPUT = ("prediction_out", "stage_source_contributions", "stage4")
# Learned position prior M_pos (model.py DecoderBlock._source_weighted_priority):
# softmax of the learned `position_prior` logits over the stage-4 grid, so it sums
# to 1 over patches and does not depend on the input video.
POSITION_PRIOR_OUTPUT = ("prediction_out", "stage_position_prior_maps", "stage4")
# The four stage-4 paths above are the defaults; set_explain_stage() repoints them.
# Per-stage gates (model.py: stage_gates[stage] = the decoder block's priority_mask).
# Gate units: mean 1 over the stage's grid, so a value of 2.0 means twice the frame
# average. Finer stages are averaged over each stage-4 cell's footprint.
GATE_OUTPUT = ("prediction_out", "stage_gates")
GATE_STAGES = ("stage1", "stage2", "stage3", "stage4")


def stage_number(stage=None):
    return str(stage or EXPLAIN_STAGE).replace("stage", "")


def stage_dash(stage=None):
    """'stage-4' / 'stage-3' for prose."""
    return f"stage-{stage_number(stage)}"


def set_explain_stage(stage, helper=None):
    """Explain `stage` (stage4 or stage3): its decoder slots, scores, source weights,
    contributions and position prior, its concept bank, and (through the graph
    helper) its patch grid and descriptor features. Temporal slot IDs always come
    from the shared stage-4 temporal bank; the stage-3 gate samples them at the
    stage-4 cell under each stage-3 cell (model.py _temporal_modality), which
    cell_vector reproduces with map_cell."""
    global EXPLAIN_STAGE, CONCEPT_SLOT_OUTPUTS, CONCEPT_SLOT_LAYOUT
    global SOURCE_WEIGHT_OUTPUT, SOURCE_CONTRIBUTION_OUTPUT, POSITION_PRIOR_OUTPUT
    if stage not in EXPLAIN_STAGE_CHOICES:
        raise ValueError(f"--stage must be one of {EXPLAIN_STAGE_CHOICES}, not {stage!r}")
    EXPLAIN_STAGE = stage
    CONCEPT_SLOT_OUTPUTS = {name: (*path[:-1], stage) for name, path in CONCEPT_SLOT_OUTPUTS.items()}
    CONCEPT_SLOT_LAYOUT = (
        ("visual", ("concept_out", stage, "active_visual_prototype_indices")),
        ("temporal", ("concept_out", "stage4", "temporal_out", "active_temporal_prototype_indices")),
    )
    SOURCE_WEIGHT_OUTPUT = ("prediction_out", "stage_source_weights", stage)
    SOURCE_CONTRIBUTION_OUTPUT = ("prediction_out", "stage_source_contributions", stage)
    POSITION_PRIOR_OUTPUT = ("prediction_out", "stage_position_prior_maps", stage)
    if helper is not None:
        if hasattr(helper, "set_graph_stage"):
            helper.set_graph_stage(stage)
        elif stage != "stage4":
            raise RuntimeError("generate_prot_graph.py has no set_graph_stage(); use the version with --stage "
                               "to explain stage 3.")
# A sharing patch "beats" this patch on the stage-4 gate only by more than this
# relative margin (avoids remarks on ties).
GATE_REMARK_MARGIN = 0.05
# lambda and tau of the stage-4 priority logit z = (u + lambda*c)/tau + log a, for the
# explanation's priority-logit map. None = fit them from the decoder's own priorities
# (explanation_flow_chart.fit_priority_logit); set the model's values to skip the fit.
PRIORITY_LAMBDA = None
PRIORITY_TAU = None
PATCH_GRID_COLS = None  # None selects top_k + 1; CLI can override with an integer.
MIN_GROUP_SIZE = 2
API_IMAGE_MAX_SIDE = 256
API_CONTEXT_PADDING = 2.0  # Fraction of original patch width/height on EACH side.
API_CONTEXT_BOX_WIDTH = 2  # Drawn in transmitted-image pixels, after downscaling.
API_CONTEXT_MODE = "padded_patch_red_box_v1"
CONTEXT_INSTRUCTIONS = """
"""
HEATMAP_ALPHA = 0.5  # Overlay opacity for predicted saliency on the RGB frame.
# Low-level (non-LLM) similarity: lowlevel_similarity.py (see companion_script).
LOWLEVEL_POOL_SIZE = 300      # random visual-graph patches used as the baseline
LOWLEVEL_POOL_SEED = 0
LOWLEVEL_ALPHA = 0.05         # max probability that random groups agree as much
LOWLEVEL_NULL_GROUPS = 2000
PROMPT_VERSION = "lowlevel_semantic_pattern_v2"  # v2: concise statements + boundary geometry rule
HEATMAP_DISPLAY_FORMAT = "jet_overlay_v1"
GROUPS = ("all", "salient", "non_salient")
GROUP_LABELS = {"all": "All patches", "salient": "Salient patches only", "non_salient": "Non-salient patches"}


def jet_colormap(values):
    """Map normalized values in [0, 1] to an RGB JET heatmap (float32 in [0, 1])."""
    t = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    # Piecewise OpenCV-style JET: dark blue → cyan → green → yellow → red.
    r = np.clip(1.5 - 4.0 * np.abs(t - 0.75), 0.0, 1.0)
    g = np.clip(1.5 - 4.0 * np.abs(t - 0.5), 0.0, 1.0)
    b = np.clip(1.5 - 4.0 * np.abs(t - 0.25), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def normalize_saliency_for_display(prediction):
    """Per-frame min-max normalize a single-channel map to [0, 1] for visualization."""
    values = np.asarray(prediction, dtype=np.float64)
    if values.ndim != 2 or not values.size:
        raise ValueError("Predicted saliency must be a non-empty 2-D map.")
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("Predicted saliency contains no finite values.")
    cleaned = np.where(finite, values, np.nan)
    low = float(np.nanmin(cleaned))
    high = float(np.nanmax(cleaned))
    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError("Predicted saliency extrema are non-finite.")
    if high == low:
        normalized = np.full(values.shape, 0.5, dtype=np.float64)
        constant = True
    else:
        normalized = (cleaned - low) / (high - low)
        normalized = np.where(finite, normalized, 0.5)
        constant = False
    return np.clip(normalized, 0.0, 1.0), low, high, constant


def resize_saliency_bilinear(prediction, width, height):
    """Bilinearly resize a float saliency map to (height, width) display pixels."""
    values = np.asarray(prediction, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("Predicted saliency must be 2-D before resizing.")
    if width < 1 or height < 1:
        raise ValueError("Display frame dimensions must be positive.")
    if values.shape == (height, width):
        return values.astype(np.float64, copy=False)
    image = Image.fromarray(values, mode="F")
    resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR", Image.BILINEAR)
    resized = image.resize((int(width), int(height)), resample=resample)
    return np.asarray(resized, dtype=np.float64)


def saliency_heatmap_overlay(frame_rgb, prediction, alpha=HEATMAP_ALPHA):
    """Blend a JET heatmap of predicted saliency onto an RGB frame.

    frame_rgb: HxWx3 uint8 or float RGB in [0,1]/[0,255]
    prediction: 2-D single-channel map (any resolution); resized to the frame.
    Returns (overlay_uint8_rgb, metadata). Does not mutate prediction.npy.
    """
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("Heatmap opacity must be a finite value in [0, 1].")
    frame = np.asarray(frame_rgb)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Frame must be an HxWx3 RGB image.")
    height, width = frame.shape[:2]
    if frame.dtype == np.uint8:
        original = frame.astype(np.float32) / 255.0
    else:
        original = np.asarray(frame, dtype=np.float32)
        if original.max() > 1.5:
            original = original / 255.0
        original = np.clip(original, 0.0, 1.0)

    resized = resize_saliency_bilinear(prediction, width, height)
    normalized, low, high, constant = normalize_saliency_for_display(resized)
    heatmap = jet_colormap(normalized)
    overlay = (1.0 - alpha) * original + alpha * heatmap
    overlay_u8 = np.rint(np.clip(overlay, 0.0, 1.0) * 255.0).astype(np.uint8)
    meta = {
        "minimum": low,
        "maximum": high,
        "constant": constant,
        "alpha": alpha,
        "colormap": "jet",
        "format": HEATMAP_DISPLAY_FORMAT,
        "prediction_shape": [int(n) for n in np.asarray(prediction).shape],
        "frame_shape": [int(height), int(width), 3],
        "scaling": "per-frame min-max to [0,1] for display only; bilinear resize to frame size",
    }
    return overlay_u8, meta


def dump_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def load_module(path, name):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Expected generate_prot_graph.py in {PROT_GRAPH_DIR} and companion "
                                f"scripts in one of {[str(d) for d in COMPANION_DIRS]}, or pass their paths explicitly.")
    # Let the loaded script import its own neighbours (e.g. modules beside generate_prot_graph.py).
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def select_frame(con, video, dataset=None, frame_name=None, frame_no=None, required=True):
    conditions, values = ["video=?"], [video]
    if dataset is not None:
        conditions.append("dataset=?"); values.append(dataset)
    if frame_name is not None:
        conditions.append("target_name=?"); values.append(frame_name)
    else:
        if frame_no is None or frame_no < 1:
            raise ValueError("--frame-no must be a one-based frame position >= 1.")
        conditions.append("target_index=?"); values.append(frame_no - 1)
    rows = con.execute("SELECT * FROM frames WHERE " + " AND ".join(conditions), values).fetchall()
    if not rows:
        if not required:
            return None
        raise ValueError("Requested target frame is absent from the graph. It must be an extracted target frame with a full temporal history; check --frame-name, --frame-no, --dataset and graph extraction stride/coverage. No nearby frame will be substituted.")
    if len(rows) != 1:
        raise ValueError("Frame is ambiguous across graph datasets/windows. Specify --dataset or use a graph with unique target windows.")
    return dict(rows[0])


def deterministic_dataset(ev, root, length, stride, metadata=False):
    """Opt out of training's random sampling when supported by this loader.

    metadata=True requests per-sample metadata, which the temporal flow cache
    needs to find a window's cached optical flow (same contract as train.py).
    """
    import inspect
    kwargs = dict(window_len=length, stride=stride)
    if "random_train_sampling" in inspect.signature(ev.DatasetLoader).parameters:
        kwargs["random_train_sampling"] = False
    if metadata:
        kwargs["return_sample_metadata"] = True
    return ev.DatasetLoader(str(root), **kwargs)


def dataset_roots_for_args(args, manifest):
    """Roots used to locate videos on disk.

    --dataset-dir replaces manifest dataset_roots (from generate_prot_graph
    DATASET_ROOTS). Optional --dataset names the override label.
    """
    override = getattr(args, "dataset_dir", None)
    if override is not None:
        root = Path(override).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"--dataset-dir is not a directory: {root}")
        label = args.dataset or root.name or "dataset"
        return {str(label): str(root)}
    roots = dict(manifest.get("dataset_roots") or {})
    if not roots:
        raise ValueError(
            "Graph manifest has no dataset_roots. Pass --dataset-dir to locate video frames."
        )
    if args.dataset is not None:
        if args.dataset not in roots:
            raise ValueError(f"Unknown dataset {args.dataset!r}; choose from {list(roots)}.")
        return {args.dataset: roots[args.dataset]}
    return roots


def resolve_load_root(args, frame, manifest):
    """Filesystem root for replaying one selected/on-demand frame."""
    override = getattr(args, "dataset_dir", None)
    if override is not None:
        root = Path(override).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"--dataset-dir is not a directory: {root}")
        return str(root)
    if frame.get("dataset_root"):
        return str(Path(frame["dataset_root"]).resolve())
    roots = manifest.get("dataset_roots") or {}
    if frame["dataset"] not in roots:
        raise ValueError(
            f"No filesystem root for dataset {frame['dataset']!r}. "
            "Pass --dataset-dir or rebuild the graph with that root recorded."
        )
    return str(Path(roots[frame["dataset"]]).resolve())


def resolve_query_window(args, helper, ev, manifest, metadata=False):
    """Find the exact requested full-history window independently of graph stride."""
    roots = dataset_roots_for_args(args, manifest)
    length = int(manifest["window_len"])
    found, failures = [], []
    for label, root in roots.items():
        dataset = deterministic_dataset(ev, root, length, stride=1, metadata=metadata)
        mapping = getattr(dataset, "video_frame_names", None)
        if isinstance(mapping, dict) and str(args.video_id) not in mapping:
            continue
        names = helper.frame_names_for_video(dataset, root, str(args.video_id))
        if args.frame_name is not None:
            positions = [i for i, name in enumerate(names) if name == args.frame_name]
            if not positions:
                continue
            if len(positions) != 1:
                raise ValueError("Requested frame filename is ambiguous within the video's loader frame list.")
            target = positions[0]
        else:
            target = int(args.frame_no) - 1
            if target < 0 or target >= len(names):
                failures.append(f"{label}: requested frame position is outside 1..{len(names)}")
                continue
        start = target - length + 1
        if start < 0:
            failures.append(f"{label}/{args.video_id}/{names[target]} needs {length} history frames; only {target+1} available")
            continue
        index = next((i for i, (video, offset) in enumerate(dataset.windows)
                      if str(video) == str(args.video_id) and int(offset) == start), None)
        if index is None:
            failures.append(f"{label}/{args.video_id}/{names[target]}: loader has no eligible full window ending at this target; check required maps/fixations")
            continue
        frame = dict(dataset=str(label), video=str(args.video_id), dataset_index=int(index),
                     window_start=start, target_index=target, target_name=names[target],
                     source_path=str((Path(root)/str(args.video_id)/'images'/names[target]).resolve()),
                     thumb_path=None, window_names=json.dumps(names[start:target+1]),
                     query_mode="on_demand", query_window_stride=1, dataset_root=str(Path(root).resolve()))
        found.append((frame, dataset, index))
    if len(found) > 1:
        raise ValueError("Requested video/frame occurs in multiple dataset roots. Specify --dataset.")
    if not found:
        detail = "; ".join(failures) or "video/frame not found in the configured dataset roots"
        raise ValueError(f"Cannot load the exact requested target: {detail}. No nearby frame is substituted.")
    return found[0]


def llm_selection(args):
    return "qwen_local", getattr(args, "llm_model", LLM_MODEL)


def split_matches(matches, cutoff):
    for node in matches:
        value = node.get("pred_percentile")
        if value is None or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid cached saliency percentile for node {node.get('id')}.")
    return {"all": matches,
            "salient": [n for n in matches if n["pred_percentile"] >= cutoff],
            "non_salient": [n for n in matches if n["pred_percentile"] < cutoff]}


# ---- Flow graphics (copied from view_temporal_clusters.py so the report is self-contained) ----

# Sequential white -> red speed scale (position in [0,1], RGB). The HTML colour
# bar uses these exact stops (report payload flow_color_stops), so arrow colours
# and the bar always agree. Position = log1p(speed) / log1p(display scale).
FLOW_COLOR_STOPS = ((0.0, (255, 255, 255)), (0.25, (252, 187, 161)), (0.5, (251, 106, 74)),
                    (0.75, (222, 45, 38)), (1.0, (165, 15, 21)))


def speed_position(speed, scale):
    """Shared log-speed normalization in [0, 1] for colours and the bar marker."""
    return np.clip(np.log1p(np.maximum(np.asarray(speed, dtype=np.float64), 0)) / np.log1p(scale), 0, 1)


def magnitude_colors(speed, scale):
    """One shared white->red log-speed map for arrows and the colour bar; returns uint8 RGB [...,3]."""
    t = speed_position(speed, scale)
    xs = [stop for stop, _ in FLOW_COLOR_STOPS]
    rgb = np.stack([np.interp(t, xs, [color[i] for _, color in FLOW_COLOR_STOPS]) for i in range(3)], axis=-1)
    return np.round(rgb).astype(np.uint8)


def summarize_patch_motion(
    velocity, valid, threshold, min_valid=0.2, static_fraction=0.9
):
    """Summarize a selected patch without presenting missing data as movement.

    Orientation is the mean of valid MOVING vectors. Color is mean speed over
    ALL valid pixels, matching the per-gap descriptor's speed definition.
    Coherence is ||sum(v)|| / sum(||v||) for moving vectors. Opposing motion
    therefore remains explicitly mixed instead of producing an arbitrary arrow.
    """
    fraction = float(valid.mean())
    result = dict(
        valid_fraction=fraction,
        speed=0.0,
        coherence=0.0,
        angle=0.0,
        moving_fraction=0.0,
        status="invalid",
        label="No reliable flow",
    )
    if fraction < min_valid or not valid.any():
        return result
    vectors = velocity[valid]
    speeds = np.linalg.norm(vectors, axis=-1)
    moving = speeds > threshold
    result.update(speed=float(speeds.mean()), moving_fraction=float(moving.mean()))
    if not moving.any() or float(moving.mean()) <= 1 - static_fraction:
        result.update(status="static", label="Mostly static")
        return result
    selected = vectors[moving]
    mean = selected.mean(axis=0)
    coherence = float(
        np.linalg.norm(selected.sum(axis=0))
        / np.maximum(np.linalg.norm(selected, axis=-1).sum(), 1e-12)
    )
    angle = float(np.arctan2(mean[1], mean[0]))
    result.update(coherence=coherence, angle=angle)
    if coherence < 0.35:
        result.update(status="mixed", label="Mixed directions")
    else:
        labels = (
            "Rightward",
            "Down-right",
            "Downward",
            "Down-left",
            "Leftward",
            "Up-left",
            "Upward",
            "Up-right",
        )
        result.update(
            status="moving",
            label=labels[int(np.floor((angle % (2 * np.pi)) / (np.pi / 4) + 0.5)) % 8],
        )
    return result


def arrow_color(summary, scale):
    return tuple(
        int(c)
        for c in magnitude_colors(np.array([[summary["speed"]]], np.float32), scale)[
            0, 0
        ]
    )


def centered_arrow_svg(summary, scale):
    """Vector glyph drawn in display coordinates, never enlarged from flow pixels."""
    color = "#%02x%02x%02x" % arrow_color(summary, scale)
    angle = np.degrees(summary["angle"])
    if summary["status"] == "moving":
        glyph = f'<g transform="translate(120 120) scale(.8) translate(-120 -120) rotate({angle:.4f} 120 120) translate(0 8)"><path d="M 54 103 L 148 103 L 148 84 L 186 112 L 148 140 L 148 121 L 54 121 Z" fill="{color}" stroke="#24344b" stroke-width="1.4" stroke-linejoin="round"/></g>'
        detail = ""  # magnitude is shown by the arrow colour and the card's colour bar
    elif summary["status"] == "static":
        glyph = '<circle cx="120" cy="112" r="19" fill="#e8edf4" stroke="#67778c" stroke-width="2"/><circle cx="120" cy="112" r="5" fill="#67778c"/>'
        detail = ""
    elif summary["status"] == "mixed":
        glyph = '<g fill="none" stroke="#64748b" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M 75 100 H 165 M 150 86 L 165 100 L 150 114"/><path d="M 165 129 H 75 M 90 115 L 75 129 L 90 143"/></g>'
        detail = "Mixed motion"
    else:
        glyph = '<circle cx="120" cy="112" r="25" fill="#f1f4f8" stroke="#94a3b8" stroke-width="2"/><path d="M 104 128 L 136 96" stroke="#94a3b8" stroke-width="3" stroke-linecap="round"/>'
        detail = "Insufficient valid measurements"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240" role="img" aria-label="{summary["label"]}" preserveAspectRatio="xMidYMid meet">'
        f'<title>{summary["label"]}: {summary["speed"]:.3f} px/frame</title>'
        '<rect width="240" height="240" fill="#ffffff"/>'
        '<text x="120" y="22" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" font-weight="600" letter-spacing="1.5" fill="#7b899b">MEAN FLOW</text>'
        + glyph
        + f'<text x="120" y="193" text-anchor="middle" font-family="system-ui,sans-serif" font-size="17" font-weight="650" fill="#20314a">{summary["label"]}</text>'
        f'<text x="120" y="214" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" fill="#64748b">{detail}</text>'
        f'<text x="120" y="234" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" fill="#7b899b">Valid flow: {100*summary["valid_fraction"]:.0f}%</text></svg>'
    ).encode()


def compass_flow_stats(samples, threshold, min_valid=0.2, min_valid_gaps=0.5):
    """Pool rates from actual cached flows; histogram mass is NOT speed.

    Each sample is (target-aligned residual velocity [H,W,2], validity [H,W]).
    Soft circular membership matches the eight compass centers. Average each
    gap's contributions over its valid pixels, then pool gaps with equal weight.
    Directional mean speed = pooled speed sum / pooled direction membership.
    No image features, flow estimation, per-card scaling or clustering occurs.
    """
    numerator = np.zeros(8, np.float64)
    mass = np.zeros(8, np.float64)
    fractions = []
    static_mass = 0.0
    usable = 0
    for velocity, valid in samples:
        fraction = float(valid.mean())
        fractions.append(fraction)
        if fraction < min_valid or not valid.any():
            continue
        usable += 1
        vectors = velocity[valid].astype(np.float64)
        speed = np.linalg.norm(vectors, axis=-1)
        moving = speed > threshold
        static_mass += float((~moving).mean())
        if not moving.any():
            continue
        vectors = vectors[moving]
        speed = speed[moving]
        bins = (
            np.mod(np.arctan2(vectors[:, 1], vectors[:, 0]), 2 * np.pi)
            * 8
            / (2 * np.pi)
        )
        base = np.floor(bins).astype(int)
        fraction = bins - base
        for indices, weights in ((base % 8, 1 - fraction), ((base + 1) % 8, fraction)):
            mass += np.bincount(indices, weights=weights, minlength=8) / int(
                valid.sum()
            )
            numerator += np.bincount(
                indices, weights=weights * speed, minlength=8
            ) / int(valid.sum())
    good = usable >= math.ceil(len(samples) * min_valid_gaps) and usable > 0
    speeds = np.divide(numerator, mass, out=np.zeros(8), where=mass > 1e-12)
    return dict(
        speeds=speeds.tolist(),
        fractions=(mass / max(usable, 1)).tolist(),
        valid=good,
        valid_fraction=float(np.mean(fractions)) if fractions else 0.0,
        static_fraction=static_mass / max(usable, 1),
        usable_gaps=usable,
        total_gaps=len(samples),
    )


def compass_svg(data, scale, min_arrow_fraction=0.25):
    """Compass with a shared magnitude scale and an explicit visibility floor."""
    if not math.isfinite(min_arrow_fraction) or not 0 <= min_arrow_fraction <= 1:
        raise ValueError("Minimum arrow fraction must be in 0..1.")
    center = 120.0
    radius = 80.0
    labels = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 286" role="img" aria-label="Pooled compass flow magnitudes" preserveAspectRatio="xMidYMid meet">',
        '<rect width="240" height="286" fill="white"/>',
        '<circle cx="120" cy="120" r="80" fill="none" stroke="#b7c3d3" stroke-width="1.3"/>',
        '<circle cx="120" cy="120" r="40" fill="none" stroke="#e3e9f1" stroke-width="1" stroke-dasharray="3 3"/>',
    ]
    for i, label in enumerate(labels):
        angle = i * np.pi / 4
        dx, dy = np.cos(angle), np.sin(angle)
        parts.append(
            f'<line x1="120" y1="120" x2="{center+radius*dx:.3f}" y2="{center+radius*dy:.3f}" stroke="#e6ebf2" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{center+104*dx:.3f}" y="{center+104*dy:.3f}" text-anchor="middle" dominant-baseline="central" font-family="system-ui,sans-serif" font-size="13" font-weight="600" fill="#34465f">{label}</text>'
        )
    drawn = 0
    if data["valid"]:
        for i, (speed, mass) in enumerate(zip(data["speeds"], data["fractions"])):
            if mass <= 1e-8 or speed <= 0:
                continue
            drawn += 1
            angle = i * np.pi / 4
            direction = np.array([np.cos(angle), np.sin(angle)])
            magnitude_length = radius * min(speed / scale, 1.0)
            length = max(radius * min_arrow_fraction, magnitude_length)
            tip = np.array([center, center]) + direction * length
            head = min(12.0, length * 0.4)
            perpendicular = np.array([-direction[1], direction[0]])
            left = tip - direction * head + perpendicular * head * 0.55
            right = tip - direction * head - perpendicular * head * 0.55
            capped = "; at scale limit" if speed > scale else ""
            if magnitude_length < radius * min_arrow_fraction:
                capped += "; enlarged to minimum display length"
            parts.append(
                f'<g data-direction="{labels[i]}" data-speed="{speed:.9g}" data-radius="{length:.6f}" data-magnitude-radius="{magnitude_length:.6f}"><title>{labels[i]}: {speed:.4f} px/frame; {100*mass:.1f}% of valid flow{capped}</title>'
            )
            parts.append(
                f'<line x1="120" y1="120" x2="{tip[0]:.6f}" y2="{tip[1]:.6f}" stroke="#374151" stroke-width="3" stroke-linecap="round"/>'
            )
            parts.append(
                f'<polygon points="{tip[0]:.6f},{tip[1]:.6f} {left[0]:.6f},{left[1]:.6f} {right[0]:.6f},{right[1]:.6f}" fill="#374151"/>'
            )
            if speed > scale:
                # Hollow marker explicitly flags a clipped value at the rim.
                parts.append(
                    f'<circle cx="{tip[0]:.6f}" cy="{tip[1]:.6f}" r="3.2" fill="white" stroke="#374151" stroke-width="1.2"/>'
                )
            parts.append("</g>")
    if drawn:
        parts.append('<circle cx="120" cy="120" r="1.7" fill="#374151"/>')
    else:
        label = "No reliable flow" if not data["valid"] else "Mostly static"
        parts.append(
            f'<text x="120" y="120" text-anchor="middle" dominant-baseline="central" font-family="system-ui,sans-serif" font-size="12" fill="#67778d">{label}</text>'
        )
    parts.append(
        f'<text x="120" y="246" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" fill="#5c6c81">Rim = {scale:.3f} px/frame</text>'
    )
    parts.append(
        f'<text x="120" y="261" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" fill="#7b899b">Valid flow: {100*data["valid_fraction"]:.0f}%</text>'
    )
    parts.append(
        f'<text x="120" y="279" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" fill="#7b899b">Min visible arrow = {100*min_arrow_fraction:.0f}% of radius</text></svg>'
    )
    return "".join(parts).encode()


def static_bar_svg(data):
    """Vertical static-mass graph: 0% at bottom, 100% at top."""
    available = bool(data["valid"])
    fraction = float(np.clip(data["static_fraction"], 0, 1))
    label = f"{100*fraction:.1f}%" if available else "N/A"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 76 286" role="img" aria-label="Vertical static flow fraction" preserveAspectRatio="xMidYMid meet">',
        '<rect width="76" height="286" fill="white"/>',
        "<title>Static mass: fraction of valid pixels below the motion threshold. Unreliable flow is excluded.</title>",
        '<text x="30" y="17" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" font-weight="600" fill="#34465f">Static</text>',
        '<rect x="17" y="40" width="20" height="160" rx="3" fill="#edf1f6" stroke="#c9d3df" stroke-width=".8"/>',
    ]
    if available:
        height = 160 * fraction
        parts.append(
            f'<rect data-static-fraction="{fraction:.9g}" x="17" y="{200-height:.6f}" width="20" height="{height:.6f}" rx="2" fill="#475569"/>'
        )
    for y, text in ((40, "100%"), (120, "50%"), (200, "0%")):
        parts.append(
            f'<line x1="39" y1="{y}" x2="43" y2="{y}" stroke="#9aa9bc" stroke-width=".8"/><text x="46" y="{y}" dominant-baseline="central" font-family="system-ui,sans-serif" font-size="8" fill="#728197">{text}</text>'
        )
    parts.append(
        f'<text x="30" y="222" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" font-weight="600" fill="#34465f">{label}</text>'
    )
    if not available:
        parts.append(
            '<text x="30" y="239" text-anchor="middle" font-family="system-ui,sans-serif" font-size="8" fill="#728197">Unavailable</text>'
        )
    parts.append("</svg>")
    return "".join(parts).encode()


def local_flow_svg(velocity, valid, threshold, scale, grid=4, min_valid=0.2):
    """Smooth local arrows drawn directly in display-space SVG coordinates.

    Each of 4x4 spatial cells summarizes the same selected-gap residual flow
    and valid pixels as the mean-arrow view. Arrow direction is its valid
    moving-vector mean; color is mean speed over all valid local pixels.
    Fixed display lengths show direction clearly. Static/unknown/mixed cells
    have neutral symbols, not enlarged pixel masks or invented flow arrows.
    """
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240" role="img" aria-label="Local optical flow arrows" preserveAspectRatio="xMidYMid meet">',
        '<rect width="240" height="240" fill="white"/>',
        '<text x="120" y="22" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" font-weight="600" letter-spacing="1.5" fill="#7b899b">LOCAL FLOW</text>',
    ]
    h, w = valid.shape
    for row in range(grid):
        for col in range(grid):
            sl = np.s_[
                row * h // grid : (row + 1) * h // grid,
                col * w // grid : (col + 1) * w // grid,
            ]
            cell_valid = valid[sl]
            cx = 22 + (col + 0.5) * 196 / grid
            cy = 38 + (row + 0.5) * 174 / grid
            if (
                not cell_valid.size
                or not cell_valid.any()
                or cell_valid.mean() < min_valid
            ):
                parts.append(
                    f'<g data-cell="{row},{col}" data-state="invalid"><title>Insufficient valid flow</title><path d="M {cx-3:.3f} {cy-3:.3f} L {cx+3:.3f} {cy+3:.3f} M {cx-3:.3f} {cy+3:.3f} L {cx+3:.3f} {cy-3:.3f}" stroke="#c1cad6" stroke-width="1.3" stroke-linecap="round"/></g>'
                )
                continue
            vectors = velocity[sl][cell_valid]
            speeds = np.linalg.norm(vectors, axis=-1)
            moving = speeds > threshold
            if not moving.any():
                parts.append(
                    f'<g data-cell="{row},{col}" data-state="static"><title>Static flow</title><circle cx="{cx:.3f}" cy="{cy:.3f}" r="2.2" fill="#c1cad6"/></g>'
                )
                continue
            selected = vectors[moving].astype(np.float64)
            mean = selected.mean(axis=0)
            norm = float(np.linalg.norm(mean))
            coherence = float(
                np.linalg.norm(selected.sum(axis=0))
                / max(np.linalg.norm(selected, axis=-1).sum(), 1e-12)
            )
            if coherence < 0.35 or norm <= 1e-12:
                parts.append(
                    f'<g data-cell="{row},{col}" data-state="mixed"><title>Mixed local directions</title><circle cx="{cx:.3f}" cy="{cy:.3f}" r="5" fill="none" stroke="#a7b4c4" stroke-width="1.4"/></g>'
                )
                continue
            speed = float(speeds.mean())
            color = "#%02x%02x%02x" % tuple(
                int(c)
                for c in magnitude_colors(np.array([[speed]], np.float32), scale)[0, 0]
            )
            angle = float(np.arctan2(mean[1], mean[0]))
            degrees = np.degrees(angle)
            length = min(35.0, 196 / grid * 0.76)
            # Vector coordinates are in screen space, independent of the source
            # patch's pixel resolution. Browser scaling preserves smooth edges.
            unit = np.array([np.cos(angle), np.sin(angle)])
            parts.append(
                f'<g data-cell="{row},{col}" data-state="moving" data-dx="{unit[0]:.8f}" data-dy="{unit[1]:.8f}" data-speed="{speed:.8f}" transform="translate({cx:.3f} {cy:.3f}) rotate({degrees:.4f})"><title>Local mean: {speed:.3f} px/frame; valid {100*cell_valid.mean():.0f}%</title>'
            )
            parts.append(
                f'<path d="M {-length/2:.3f} -3 L {length/2-10:.3f} -3 L {length/2-10:.3f} -8 L {length/2:.3f} 0 L {length/2-10:.3f} 8 L {length/2-10:.3f} 3 L {-length/2:.3f} 3 Z" fill="{color}" stroke="#24344b" stroke-width=".8" stroke-linejoin="round"/></g>'
            )
    parts.append(
        '<text x="120" y="231" text-anchor="middle" font-family="system-ui,sans-serif" font-size="8.5" fill="#7b899b">dot: static · cross: invalid · ring: mixed</text></svg>'
    )
    return "".join(parts).encode()


class TemporalMotionStore:
    """Flow-only motion for temporal-graph patches and anchors (read-only caches).

    Descriptors: optical_flow_training_inputs_v1 window cache (all indexed
    windows, no flow work). Raw dense flow (displayed patches only): reused from
    recorded raw-flow caches, else estimated with the RECORDED estimator for
    that exact RGB pair and saved under the report directory. Pair hashes are
    checked against the window cache's raw_pair_key when it exists.
    """

    def __init__(self, fc, vt, window_cache, bank_dir=None, flow_scale=None,
                 workdir=None, gpu=None, raft_weights=None, image_roots=(),
                 raw_flow_dirs=(), cpu_display_fallback=False):
        from types import SimpleNamespace
        self.fc, self.vt = fc, vt
        self.source = fc.WindowDescriptorSource(window_cache, allow_partial=True)
        contract = self.source.contract
        self.contract, self.desc = contract, contract["descriptor"]
        self.canvas = tuple(int(v) for v in contract["canvas_hw"])
        self.patch_size = tuple(int(v) for v in contract["patch_size"])
        self.grid = tuple(int(v) for v in contract["grid_hw"])
        self.gaps = [int(g) for g in contract["flow_frame_gaps"]]
        self.default_gap = 6 if 6 in self.gaps else self.gaps[0]
        self.flow_config = contract["flow_config"]
        self.namespace = fc.digest_json(self.flow_config)
        self.bank_dir = Path(bank_dir).expanduser().resolve() if bank_dir else None
        self.bank_manifest = {}
        if self.bank_dir and (self.bank_dir / "manifest.json").is_file():
            self.bank_manifest = json.loads((self.bank_dir / "manifest.json").read_text())
            recorded = self.bank_manifest.get("flow_cache_namespace")
            if recorded and recorded != self.namespace:
                raise ValueError(f"Temporal bank {self.bank_dir} was built from another flow namespace "
                                 f"({recorded[:12]}… vs window cache {self.namespace[:12]}…).")
        normalization = self.bank_manifest.get("normalization") or contract.get("normalization") or {}
        scale = normalization.get("flow_magnitude_scale")
        if scale is None and flow_scale is None:
            raise ValueError("Need the training flow-speed scale: pass --temporal-bank-dir (manifest "
                             "normalization.flow_magnitude_scale) or --flow-scale.")
        self.speed_scale = float(scale if scale is not None else flow_scale)
        self.display_scale = float(flow_scale if flow_scale is not None else self.speed_scale)
        self.magnitude_transform = normalization.get("magnitude_transform", "log")
        weights = self.bank_manifest.get("weights") or contract.get("weights") or {}
        self.weights = {k: float(weights.get(k, d)) for k, d in
                        (("flow", 1.), ("flow_magnitude", 1.), ("cross_gap_variation", 0.), ("global_motion", 0.))}
        self.metric = self.desc.get("histogram_metric", "circular-emd")
        self.threshold = float(self.desc["flow_static_threshold"])
        self.min_valid = float(self.desc.get("min_flow_valid_fraction", .2))
        self.static_fraction = float(self.desc.get("static_patch_fraction", .9))
        self.min_valid_gaps = float(self.desc.get("min_valid_gap_fraction", .5))
        self.summary_args = SimpleNamespace(
            patch_size=list(self.patch_size), flow_static_threshold=self.threshold,
            min_flow_valid_fraction=self.min_valid, min_valid_gap_fraction=self.min_valid_gaps)
        self.gpu, self.raft_weights = gpu, raft_weights
        self.clip_frames, self.clip_fps = TEMPORAL_CLIP_FRAMES, TEMPORAL_CLIP_FPS
        self.clip_max_side = TEMPORAL_CLIP_MAX_SIDE
        self.cpu_display_fallback = bool(cpu_display_fallback)
        self.approximate = False  # True once any displayed pair used the CPU fallback
        self.image_roots = [(Path(o).expanduser(), Path(n).expanduser()) for o, n in image_roots]
        self.index = sqlite3.connect(self.source.index.as_uri() + "?mode=ro", uri=True)
        self.index.row_factory = sqlite3.Row
        self._windows, self._rows, self._frames, self._fields = {}, {}, {}, {}
        self.estimator = None
        self.stats = {"descriptor_windows_loaded": 0, "raw_pairs_reused": 0, "raw_pairs_estimated": 0,
                      "raw_pairs_cpu_fallback": 0, "missing_descriptors": 0}
        schema = fc.FLOW_CACHE_SCHEMA
        candidates = []
        for extra in raw_flow_dirs:
            # Accept the namespace directory itself, or a root holding <schema>/<namespace>.
            extra = Path(extra).expanduser()
            candidates += [extra, extra / schema / self.namespace, extra / self.namespace]
        candidates.append(self.source.directory.parent.parent / "raw_pairs" / schema / self.namespace)
        candidates += [Path(p) for p in self.source.manifest.get("raw_cache_sources", [])]
        if self.source.manifest.get("raw_cache_directory"):
            candidates.append(Path(self.source.manifest["raw_cache_directory"]))
        if self.bank_dir:
            candidates.append(self.bank_dir / "viewer_flow" / schema / self.namespace)
            recorded = self.bank_manifest.get("flow_cache_directory")
            if recorded:
                recorded = Path(recorded)
                candidates.append(recorded if recorded.is_absolute() else self.bank_dir / recorded)
        self.local_dir = None
        if workdir is not None:
            self.local_dir = Path(workdir).resolve() / "flow_cache" / schema / self.namespace
            candidates.append(self.local_dir)
        self.raw_dirs = []
        for path in candidates:
            path = Path(path).expanduser().resolve()
            manifest = path / "manifest.json"
            if path not in self.raw_dirs and manifest.is_file() and json.loads(manifest.read_text()) == self.flow_config:
                self.raw_dirs.append(path)

    def close(self):
        self.index.close()

    def settings(self):
        return {"window_cache_index": str(self.source.index), "flow_namespace": self.namespace,
                "canvas_hw": list(self.canvas), "patch_size": list(self.patch_size), "grid_hw": list(self.grid),
                "flow_frame_gaps": self.gaps, "default_gap": self.default_gap,
                "speed_scale_px_per_frame": self.speed_scale, "display_scale_px_per_frame": self.display_scale,
                "magnitude_transform": self.magnitude_transform, "distance_metric": self.metric,
                "distance_weights": {"flow_histogram": self.weights["flow"],
                                     "flow_magnitude": self.weights["flow_magnitude"]},
                "distance": ("bank temporal_distance restricted to direction histogram (+static mass) and "
                             "normalized speed; cross-gap variation and camera terms excluded"),
                "static_threshold_px_per_frame": self.threshold, "temporal_bank": str(self.bank_dir) if self.bank_dir else None,
                "raw_flow_sources": [str(p) for p in self.raw_dirs],
                "display_flow_cpu_fallback_used": self.approximate}

    # ----- cached descriptors -------------------------------------------------
    def window_row(self, video, target_index, split=None):
        key = (str(video), int(target_index), split)
        if key not in self._rows:
            self._rows[key] = self.index.execute(
                "SELECT video,window_start,target_index,path,cache_key,split FROM windows "
                "WHERE video=? AND target_index=? AND augmentation='original' "
                "ORDER BY (split=?) DESC, window_start LIMIT 1",
                (str(video), int(target_index), split)).fetchone()
        return self._rows[key]

    def window(self, video, target_index, split=None):
        row = self.window_row(video, target_index, split)
        if row is None:
            return None
        if row["cache_key"] not in self._windows:
            # Field checks need split='train'; other splits use the same layout.
            values, meta = self._load_window(row)
            self._windows[row["cache_key"]] = (values, meta)
            self.stats["descriptor_windows_loaded"] += 1
        return self._windows[row["cache_key"]]

    def _load_window(self, row):
        if row["split"] == "train":
            return self.source.load(row)
        path = (self.source.directory / row["path"]).resolve()
        if not path.is_relative_to(self.source.directory):
            raise ValueError("Window cache index contains a path outside its namespace.")
        with np.load(path, allow_pickle=False) as payload:
            meta = json.loads(str(payload["metadata"]))
            if (meta.get("cache_key") != row["cache_key"] or meta.get("video") != row["video"]
                    or meta.get("target_index") != row["target_index"]
                    or meta.get("grid_hw") != self.contract["grid_hw"]
                    or meta.get("flow_frame_gaps") != self.contract["flow_frame_gaps"]):
                raise ValueError(f"Window cache identity/geometry mismatch: {path}")
            values = {name: payload[name] for name in self.source.FIELDS}
        return values, meta

    def descriptor(self, node, split=None):
        """Cached descriptor for a patch node (dataset/video/target_index/row/col/grid)."""
        loaded = self.window(node["video"], node["target_index"], split if split is not None else node.get("dataset"))
        if loaded is None:
            self.stats["missing_descriptors"] += 1
            return None
        values, meta = loaded
        gh, gw = self.grid
        row, col = map_cell(node["row"], node["col"], node["grid_h"], node["grid_w"], gh, gw)
        i = row * gw + col
        result = {name: np.asarray(value[i]) for name, value in values.items()}
        result.update(window_cache_key=meta.get("cache_key"), flow_cell=[row, col],
                      raw_pair_keys={int(p["gap"]): p.get("raw_pair_key") for p in meta.get("pairs", [])})
        return result

    def _transform(self, values):
        values = np.maximum(np.asarray(values, dtype=np.float64), 0)
        if self.magnitude_transform == "clip":
            return np.clip(values / self.speed_scale, 0, 1)
        return np.clip(np.log1p(values) / np.log1p(self.speed_scale), 0, 1)

    def _distance_inputs(self, descriptors):
        hist = np.stack([np.asarray(d["flow_hist"], np.float64) for d in descriptors])
        speed = np.array([float(d["flow_magnitude"]) for d in descriptors])
        mean = np.stack([np.asarray(d["flow_mean"], np.float64) for d in descriptors])
        spread = np.array([float(d["flow_spread"]) for d in descriptors])
        magnitude = np.zeros((len(descriptors), 2))
        magnitude[:, 0] = self._transform(speed)
        compact = np.zeros((len(descriptors), 3))
        compact[:, :2] = np.clip(mean / self.speed_scale, -1, 1)
        compact[:, 2] = self._transform(spread)
        valid = np.array([bool(d["flow_valid"]) for d in descriptors])
        return hist, magnitude, compact, np.zeros((len(descriptors), 2)), valid

    def distances(self, anchor, descriptors):
        if not descriptors:
            return np.zeros(0)
        weights = (self.weights["flow"], 0., self.weights["flow_magnitude"], 0.)
        return np.asarray(self.fc.temporal_distance(
            self._distance_inputs([anchor]), self._distance_inputs(descriptors), weights, self.metric))[0]

    # ----- raw flow -----------------------------------------------------------
    def _remap(self, path):
        path = Path(path).expanduser()
        for old, new in self.image_roots:
            try:
                mapped = new / path.relative_to(old)
            except ValueError:
                continue
            if mapped.exists():
                return mapped
        return path

    def frame_paths(self, source_path, target_index, target_name):
        target = self._remap(source_path)
        directory = target.parent
        if directory not in self._frames:
            self._frames[directory] = sorted(
                (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in self.fc.IMAGE_SUFFIXES),
                key=lambda p: self.fc.natural_key(p.name))
        paths = self._frames[directory]
        if not 0 <= int(target_index) < len(paths) or paths[int(target_index)].name != target_name:
            raise ValueError(f"Frame order for {directory} no longer matches the recorded target {target_name}.")
        return paths

    def _canvas(self, path):
        key = ("canvas", str(path))
        if key not in self._fields:
            self._fields[key] = self.fc.read_canvas(path, self.canvas)
            if len([k for k in self._fields if k[0] == "canvas"]) > 64:
                for old in [k for k in self._fields if k[0] == "canvas"][:32]:
                    self._fields.pop(old, None)
        return self._fields[key]

    def _estimator(self):
        if self.estimator is None:
            from types import SimpleNamespace
            recorded = self.flow_config["estimator"]
            kind = recorded["estimator"]
            if kind == "farneback-cuda":
                self.estimator = self.fc.CudaFarnebackEstimator(recorded, self.gpu or 0)
            else:
                ns = SimpleNamespace(flow_estimator=kind, raft_updates=recorded.get("iterations", 12),
                                     resize_to=list(self.canvas), raft_weights=self.raft_weights,
                                     flow_device=None, device=None, gpu=self.gpu)
                self.estimator = self.fc.FlowEstimator(ns)
                if self.estimator.config != recorded:
                    raise ValueError("Installed flow estimator/version/settings differ from the cache provenance "
                                     f"(recorded {recorded}); cannot reproduce display flow faithfully.")
        return self.estimator

    def _cpu_fallback(self):
        """CPU Farneback with the recorded parameters, for display graphics only."""
        if getattr(self, "_fallback", None) is None:
            from types import SimpleNamespace
            recorded = self.flow_config["estimator"]
            if recorded["estimator"] not in ("farneback", "farneback-cuda"):
                raise RuntimeError(f"--cpu-display-flow only approximates Farneback caches, not {recorded['estimator']}.")
            ns = SimpleNamespace(flow_estimator="farneback", raft_updates=12, resize_to=list(self.canvas),
                                 raft_weights=None, flow_device=None, device=None, gpu=None)
            estimator = self.fc.FlowEstimator(ns)
            wanted = {k: v for k, v in recorded.get("parameters", {}).items() if k != "fast_pyramids"}
            if wanted and wanted != estimator.config["parameters"]:
                raise RuntimeError(f"Recorded Farneback parameters {wanted} differ from the CPU estimator's.")
            print("NOTE: displayed flow uses CPU Farneback as an approximation of the cached CUDA flow; "
                  "matching still uses cached descriptors.", flush=True)
            self._fallback = estimator
        return self._fallback

    def raw_pair(self, previous_path, current_path, expected_key=None):
        previous, current = self._canvas(previous_path), self._canvas(current_path)
        digest = hashlib.sha256(str(previous.shape).encode())
        digest.update(np.ascontiguousarray(previous).tobytes())
        digest.update(np.ascontiguousarray(current).tobytes())
        key = digest.hexdigest()
        if expected_key and key != expected_key:
            raise ValueError(f"RGB pair {previous_path.name}->{current_path.name} differs from the cached flow key. "
                             "Check the dataset root, frame order and preprocessing.")
        relative = Path("entries") / key[:2] / f"{key}.npz"
        for directory in self.raw_dirs:
            path = directory / relative
            if path.is_file():
                with np.load(path, allow_pickle=False) as payload:
                    if str(payload["namespace"]) != self.namespace or str(payload["pair_sha256"]) != key:
                        raise ValueError(f"Raw-flow identity mismatch: {path}")
                    self.stats["raw_pairs_reused"] += 1
                    return payload["forward"].astype(np.float32), payload["backward"].astype(np.float32), key
        dtype = np.dtype(self.flow_config.get("storage_dtype", "float32"))
        try:
            estimator, fallback = self._estimator(), False
        except (RuntimeError, ValueError) as error:
            if not self.cpu_display_fallback:
                raise RuntimeError(f"{error} — Raw flow for displayed patches is not cached. Run in the environment "
                                   "that built the flow cache, pass --raw-flow-dir with the saved raw pairs, or "
                                   "drop --exact-display-flow to compute it from the frames on CPU.") from None
            estimator, fallback = self._cpu_fallback(), True
        forward, backward = (np.asarray(v).astype(dtype) for v in estimator.estimate(previous, current))
        if fallback:
            # Display-only approximation: never written into the recorded namespace.
            self.stats["raw_pairs_cpu_fallback"] += 1
            self.approximate = True
            return forward.astype(np.float32), backward.astype(np.float32), key
        self.stats["raw_pairs_estimated"] += 1
        if self.local_dir is not None:
            self.local_dir.mkdir(parents=True, exist_ok=True)
            manifest = self.local_dir / "manifest.json"
            if not manifest.is_file():
                dump_json(manifest, self.flow_config)
            if self.local_dir not in self.raw_dirs:
                self.raw_dirs.append(self.local_dir)
            path = self.local_dir / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, forward=forward, backward=backward,
                                namespace=np.array(self.namespace), pair_sha256=np.array(key))
        return forward.astype(np.float32), backward.astype(np.float32), key

    def frame_fields(self, source_path, target_index, target_name, gap, expected_key=None):
        """Camera-relative residual velocity [H,W,2] (px/frame) and validity for one gap."""
        key = ("field", str(source_path), int(target_index), int(gap))
        if key not in self._fields:
            paths = self.frame_paths(source_path, target_index, target_name)
            if int(target_index) - int(gap) < 0:
                raise ValueError(f"Gap {gap} precedes the first frame of {Path(source_path).parent}.")
            forward, backward, _ = self.raw_pair(paths[int(target_index) - int(gap)], paths[int(target_index)], expected_key)
            valid = self.fc.target_flow_validity(forward, backward, float(self.desc["forward_backward_absolute"]),
                                                 float(self.desc["forward_backward_relative"]))
            residual, global_flow, camera = self.fc.compensate_camera(
                -backward, valid, self.desc["camera_motion"], self.source.camera_seed,
                float(self.desc["camera_ransac_threshold"]))
            self._fields[key] = (residual / gap, global_flow / gap, valid, camera)
        return self._fields[key]

    def patch_flow(self, node, expected_keys=None):
        """Per-gap patch samples plus a descriptor recomputed from raw flow."""
        gh, gw = self.grid
        row, col = map_cell(node["row"], node["col"], node["grid_h"], node["grid_w"], gh, gw)
        ph, pw = self.patch_size
        sl = np.s_[row * ph:(row + 1) * ph, col * pw:(col + 1) * pw]
        samples, summaries = {}, []
        for gap in self.gaps:
            residual, global_flow, valid, _ = self.frame_fields(
                node["source_path"], node["target_index"], node["target_name"], gap,
                (expected_keys or {}).get(gap))
            samples[gap] = (residual[sl], valid[sl])
            summaries.append(self.fc.selected_patch_summary(
                residual, global_flow, valid, [{"row": row, "col": col}], self.summary_args))
        merged = self.fc.merge_selected_summaries(summaries, self.summary_args)
        descriptor = {name: np.asarray(value[0]) for name, value in merged.items()}
        hist = descriptor["flow_hist"]
        descriptor["role"] = np.int8(0 if not bool(descriptor["flow_valid"]) else
                                     1 if float(hist[-1]) >= self.static_fraction else 2)
        descriptor["flow_cell"] = [row, col]
        return samples, descriptor

    def render_clip(self, node, outdir, stem):
        """Sprite strip of the patch cell over the frames leading up to the target.

        Frames come from the same ordered original-RGB directory as the flow
        (honouring --image-root). Clips that start near the beginning of a video
        are shorter; the viewer aligns all clips on their last (target) frame.
        Returns None (static crop is shown instead) if frames cannot be read."""
        try:
            paths = self.frame_paths(node["source_path"], node["target_index"], node["target_name"])
            end = int(node["target_index"])
            start = max(0, end - int(self.clip_frames) + 1)
            tiles = []
            for path in paths[start:end + 1]:
                with Image.open(path) as source:
                    frame = source.convert("RGB")
                tiles.append(frame.crop(crop_box(node, frame.size)))
            width, height = tiles[-1].size
            scale = self.clip_max_side / float(max(width, height))
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.LANCZOS)
            tiles = [tile.resize(size, resample) for tile in tiles]
            sprite = Image.new("RGB", (size[0] * len(tiles), size[1]))
            for i, tile in enumerate(tiles):
                sprite.paste(tile, (i * size[0], 0))
            relative = Path("clips") / f"{stem}.jpg"
            (Path(outdir) / relative).parent.mkdir(parents=True, exist_ok=True)
            sprite.save(Path(outdir) / relative, quality=88)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Clip for {stem} unavailable ({error}); showing the static patch.", flush=True)
            return None
        return {"file": relative.as_posix(), "frames": len(tiles), "frame_w": size[0], "frame_h": size[1],
                "fps": float(self.clip_fps), "start_index": start, "end_index": end,
                "source": "original RGB frames, patch cell crop (uniform grid), target frame last"}

    def render(self, samples, outdir, stem):
        """Write local/mean arrows per gap, pooled compass and static bar (viewer graphics)."""
        directory = Path(outdir) / "flow"
        directory.mkdir(parents=True, exist_ok=True)
        result = {"gaps": list(self.gaps), "default_gap": self.default_gap, "local": {}, "mean": {}, "per_gap": {}}
        for gap, (residual, valid) in samples.items():
            local = directory / f"{stem}_local_g{gap}.svg"
            local.write_bytes(local_flow_svg(residual, valid, self.threshold, self.display_scale,
                                                min_valid=self.min_valid))
            summary = summarize_patch_motion(residual, valid, self.threshold, self.min_valid, self.static_fraction)
            mean = directory / f"{stem}_mean_g{gap}.svg"
            mean.write_bytes(centered_arrow_svg(summary, self.display_scale))
            result["local"][str(gap)] = local.relative_to(outdir).as_posix()
            result["mean"][str(gap)] = mean.relative_to(outdir).as_posix()
            result["per_gap"][str(gap)] = {k: (float(v) if isinstance(v, (float, np.floating)) else v)
                                           for k, v in summary.items()}
        stats = compass_flow_stats([samples[g] for g in self.gaps], self.threshold, self.min_valid, self.min_valid_gaps)
        compass = directory / f"{stem}_compass.svg"
        compass.write_bytes(compass_svg(stats, self.display_scale, .25))
        static = directory / f"{stem}_static.svg"
        static.write_bytes(static_bar_svg(stats))
        result.update(compass=compass.relative_to(outdir).as_posix(), static=static.relative_to(outdir).as_posix(),
                      approximate=self.approximate,
                      pooled={"valid": bool(stats["valid"]), "static_fraction": float(stats["static_fraction"]),
                              "valid_fraction": float(stats["valid_fraction"]),
                              "usable_gaps": int(stats["usable_gaps"]), "total_gaps": int(stats["total_gaps"])})
        return result


def json_ready(value):
    """Convert NumPy containers/scalars to plain JSON values."""
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def find_model_output(result, spec):
    """Locate a tensor in the detailed model output by key name or key path."""
    if isinstance(spec, (list, tuple)):
        value = result
        try:
            for part in spec:
                value = value[part]
        except (KeyError, IndexError, TypeError):
            return None, None
        return tuple(spec), value
    found = []

    def walk(value, path, depth):
        if not isinstance(value, dict) or depth > 4:
            return
        for key, child in value.items():
            if key == spec and hasattr(child, "shape"):
                found.append((path + (key,), child))
            walk(child, path + (key,), depth + 1)

    walk(result, (), 0)
    if not found:
        return None, None
    found.sort(key=lambda item: len(item[0]))
    return found[0]


def output_key_candidates(result, words=("weight", "score", "unary", "context", "gate", "prior", "source")):
    names = []

    def walk(value, path, depth):
        if not isinstance(value, dict) or depth > 4:
            return
        for key, child in value.items():
            if hasattr(child, "shape") and any(w in str(key).lower() for w in words):
                names.append(f"{'/'.join(map(str, path + (key,)))} {tuple(child.shape)}")
            walk(child, path + (key,), depth + 1)

    walk(result, (), 0)
    return names[:80]


def cell_vector(array, h, w, row, col):
    """Values of one stage4 cell from a per-patch output of unknown layout."""
    a = np.asarray(array, dtype=np.float64)
    if a.ndim > 1 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 0:
        return [float(a)]

    def finish(sub):
        sub = np.asarray(sub)
        while sub.ndim > 1:  # leading time axis: last step, as for concepts
            sub = sub[-1]
        return np.atleast_1d(sub).astype(float).tolist()

    for exact in (True, False):
        for i in range(a.ndim - 1):
            gh, gw = a.shape[i], a.shape[i + 1]
            if exact and (gh, gw) != (h, w):
                continue
            if not exact and not (gh >= 2 and gw >= 2 and abs(gh / gw - h / w) < .02):
                continue
            r, c = map_cell(row, col, h, w, gh, gw)
            return finish(np.take(np.take(a, r, axis=i), c, axis=i))
    for i in range(a.ndim):
        size = a.shape[i]
        if size >= h * w and size % (h * w) == 0:
            return finish(np.take(a, size - h * w + row * w + col, axis=i))
    if a.ndim == 1:
        return a.astype(float).tolist()  # non-spatial vector
    return None


def _output_array(result, path):
    found_path, value = find_model_output(result, path)
    if value is None:
        return {"path": list(map(str, path)), "available": False,
                "reason": f"{'/'.join(map(str, path))} not in the model output"
                          + ("" if REPLAY_DECODER_DIAGNOSTICS else " (decoder diagnostics are off)") + "."}
    array = value.detach().float().cpu().numpy() if hasattr(value, "detach") else np.asarray(value, dtype=np.float64)
    return {"path": list(map(str, found_path)), "shape": list(array.shape), "available": True, "array": array}


def collect_signals(result):
    """Arrays needed for the explanation inputs (kept in memory, not saved)."""
    return {"slot_outputs": {name: _output_array(result, path) for name, path in CONCEPT_SLOT_OUTPUTS.items()},
            "slot_ids": {source: _output_array(result, path) for source, path in CONCEPT_SLOT_LAYOUT},
            "source_weights": _output_array(result, SOURCE_WEIGHT_OUTPUT) if SOURCE_WEIGHT_OUTPUT else None,
            "source_contributions": (_output_array(result, SOURCE_CONTRIBUTION_OUTPUT)
                                     if SOURCE_CONTRIBUTION_OUTPUT else None),
            "position_prior": _output_array(result, POSITION_PRIOR_OUTPUT) if POSITION_PRIOR_OUTPUT else None,
            "stage_gates": ({stage: _output_array(result, (*GATE_OUTPUT, stage)) for stage in GATE_STAGES}
                            if GATE_OUTPUT else {})}


def anchor_signal_values(signals, anchor, visual_pid, temporal_pid, visual_m=None, temporal_m=None):
    """Matched-concept unary/contextual scores and contribution weights at the anchor cell."""
    if not signals or "slot_outputs" not in signals:
        return {}
    h, w, row, col = anchor["grid_h"], anchor["grid_w"], anchor["row"], anchor["col"]
    values, problems = {}, []
    for name, item in signals["slot_outputs"].items():
        if item.get("available"):
            values[name] = cell_vector(item["array"], h, w, row, col)
            if values[name] is None:
                problems.append(f"cannot locate the anchor cell in {name} {item['shape']}")
        else:
            problems.append(item["reason"])
    slots, offset, layout_ok = [], 0, True
    for source, _ in CONCEPT_SLOT_LAYOUT:
        item = signals["slot_ids"][source]
        ids = cell_vector(item["array"], h, w, row, col) if item.get("available") else None
        if ids is None:
            layout_ok = False
            problems.append(item.get("reason") or f"cannot read {source} slot prototype IDs")
            continue
        for rank, pid in enumerate(ids):
            slot = {"source": source, "slot": offset + rank, "rank": rank + 1, "prototype_id": int(round(pid))}
            for name in CONCEPT_SLOT_OUTPUTS:
                vector = values.get(name)
                slot[name] = float(vector[offset + rank]) if vector is not None and offset + rank < len(vector) else None
            validity = slot.get("validity")
            slot["valid"] = True if validity is None else bool(validity > .5)
            slots.append(slot)
        offset += len(ids)
    width = len(values["unary"]) if values.get("unary") is not None else None
    if width is not None and width != offset:
        layout_ok = False
        problems.append(f"decoder outputs have {width} concept slots but CONCEPT_SLOT_LAYOUT gives {offset}")
    out = {"concept_slots": slots if layout_ok else [],
           "slot_layout": [source for source, _ in CONCEPT_SLOT_LAYOUT], "slot_layout_ok": layout_ok}
    for source, pid in (("visual", visual_pid), ("temporal", temporal_pid)):
        match = next((s for s in slots if s["source"] == source and s["prototype_id"] == pid), None) if layout_ok else None
        active = [s["prototype_id"] for s in slots if s["source"] == source]
        for score in ("unary", "contextual"):
            key = f"{source}_{score}"
            path = "/".join(CONCEPT_SLOT_OUTPUTS[score])
            if not layout_ok or not signals["slot_outputs"][score].get("available"):
                out[key] = {"available": False, "path": path, "reason": "; ".join(problems) or "unavailable"}
            elif pid is None:
                out[key] = {"available": False, "path": path, "reason": f"No matched {source} prototype."}
            elif match is None:
                out[key] = {"available": False, "path": path,
                            "reason": f"Matched {source} prototype {pid} is not among this patch's active slots {active}."}
            else:
                out[key] = {"available": True, "path": path, "value": match[score], "slot": match["slot"],
                            "slot_valid": match["valid"],
                            "scope": f"{source} slot {match['rank']} of the anchor patch (prototype {pid})"}
    def per_source(item):
        """(values dict, problem) for a per-patch x per-source output."""
        if item is None:
            return None, None
        if not item.get("available"):
            return None, item["reason"]
        vector = cell_vector(item["array"], h, w, row, col)
        if vector is None or len(vector) != len(SOURCE_NAMES):
            return None, (f"{'/'.join(item['path'])} shape {item['shape']} is not "
                          f"{len(SOURCE_NAMES)} values per patch ({', '.join(SOURCE_NAMES)})")
        return dict(zip(SOURCE_NAMES, vector)), None

    weights, weight_problem = per_source(signals.get("source_weights"))
    contributions, contribution_problem = per_source(signals.get("source_contributions"))
    if contributions is not None:
        out["source_contributions"] = {"available": True, "values": contributions,
                                       "path": signals["source_contributions"]["path"]}
    elif contribution_problem:
        out["source_contributions"] = {"available": False, "reason": contribution_problem}
    if weights is not None:
        out["contribution_weights"] = {"available": True, "kind": "explicit", "values": weights,
                                       "path": signals["source_weights"]["path"],
                                       "contributions": contributions}
    elif not layout_ok or values.get("priority") is None:
        out["contribution_weights"] = {"available": False,
                                       "reason": "; ".join(filter(None, [weight_problem, *problems])) or "no source weights"}
    else:
        valid = [s for s in slots if s["valid"] and s["priority"] is not None]
        sums = {source: float(sum(s["priority"] for s in valid if s["source"] == source)) for source, _ in CONCEPT_SLOT_LAYOUT}
        if not valid or any(s["priority"] < 0 for s in valid) or sum(sums.values()) <= 0:
            out["contribution_weights"] = {"available": False, "raw_priority_sums": sums,
                                           "reason": f"{weight_problem or 'No source weights'}; concept priorities are "
                                                     "not all nonnegative, so a priority share is undefined."}
        else:
            total = sum(sums.values())
            out["contribution_weights"] = {
                "available": True, "kind": "derived_priority_share",
                "values": {k: v / total for k, v in sums.items()}, "raw_priority_sums": sums,
                "fallback_reason": weight_problem,
                "definition": (f"share of the {stage_dash()} decoder concept priorities over the anchor patch's valid "
                               "concept slots (source weights unavailable: " + str(weight_problem) + ")")}
    return json_ready(out)


# ---------------------------------------------------------------------------
# Explanation inputs: score percentiles, speed percentiles, position, contributions
# ---------------------------------------------------------------------------

SPEED_REFERENCE_FRAMES = 200   # random temporal-graph frames; every valid cell is a reference patch
SPEED_REFERENCE_SEED = 0


def midrank_percentile(reference, value):
    """Percentile (0-100) of value within reference: ties count half; reference includes peers only."""
    ref = np.sort(np.asarray(reference, dtype=np.float64))
    if not len(ref) or value is None or not math.isfinite(value):
        return None
    below = np.searchsorted(ref, value, side="left")
    equal = np.searchsorted(ref, value, side="right") - below
    return float(100.0 * (below + 0.5 * equal) / len(ref))


def cell_slots(signals, h, w, row, col):
    """All concept slots at one decoder cell: source, prototype ID, per-slot scores, validity."""
    values = {name: (cell_vector(item["array"], h, w, row, col) if item.get("available") else None)
              for name, item in signals["slot_outputs"].items()}
    slots, offset = [], 0
    for source, _ in CONCEPT_SLOT_LAYOUT:
        item = signals["slot_ids"][source]
        ids = cell_vector(item["array"], h, w, row, col) if item.get("available") else None
        if ids is None:
            return None
        for rank, pid in enumerate(ids):
            slot = {"source": source, "rank": rank + 1, "prototype_id": int(round(pid))}
            for name in CONCEPT_SLOT_OUTPUTS:
                vector = values.get(name)
                slot[name] = float(vector[offset + rank]) if vector is not None and offset + rank < len(vector) else None
            slot["valid"] = True if slot.get("validity") is None else bool(slot["validity"] > .5)
            slots.append(slot)
        offset += len(ids)
    width = len(values["unary"]) if values.get("unary") is not None else None
    if width is not None and width != offset:
        return None  # CONCEPT_SLOT_LAYOUT does not describe the decoder's slot axis
    return slots


def frame_score_table(signals, h, w):
    """{(row, col): slots} for every stage-4 cell of one frame (None where unreadable)."""
    return {(r, c): cell_slots(signals, h, w, r, c) for r in range(h) for c in range(w)}


def score_percentile(table, source, prototype_id, row, col, score):
    """Percentile of one prototype's score at one cell among the frame's same-source concept slots.

    Reference = the `score` of every VALID `source` slot at every cell of the
    same frame (the target slot is included even if it is invalid)."""
    base = {"source": source, "prototype_id": prototype_id, "score": score}
    if prototype_id is None:
        return {**base, "available": False, "reason": f"no matched {source} prototype"}
    slots = table.get((row, col))
    if slots is None:
        return {**base, "available": False, "reason": "decoder slot outputs unreadable (check CONCEPT_SLOT_LAYOUT)"}
    match = next((s for s in slots if s["source"] == source and s["prototype_id"] == int(prototype_id)), None)
    if match is None:
        active = [s["prototype_id"] for s in slots if s["source"] == source]
        # The other active prototypes are kept for audit only; the text never names them.
        return {**base, "available": False, "active_prototype_ids": active,
                "reason": f"the prototype is not among this patch's active {source} concepts"}
    if match.get(score) is None:
        return {**base, "available": False, "reason": f"{score} score not in the model output"}
    reference = [s[score] for cell in table.values() if cell for s in cell
                 if s["source"] == source and s["valid"] and s.get(score) is not None]
    if not match["valid"]:
        reference.append(match[score])
    return {**base, "available": True, "value": match[score], "slot_valid": match["valid"],
            "percentile": midrank_percentile(reference, match[score]), "reference_size": len(reference),
            "reference": f"{score} scores of all valid {source} concept slots at all patches of the same frame"}


def summarize_percentiles(results):
    values = [r["percentile"] for r in results if r.get("available") and r.get("percentile") is not None]
    return {"available": bool(values), "count": len(values), "total": len(results),
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values, ddof=0)) if values else None,
            "missing_reasons": sorted({r.get("reason") for r in results if not r.get("available") and r.get("reason")})}


def temporal_speed_reference(tgraph, motion, cache_dir, frames=SPEED_REFERENCE_FRAMES, seed=SPEED_REFERENCE_SEED):
    """Mean residual speeds of every reliable-flow cell in random temporal-graph frames (cached)."""
    cache_dir = Path(cache_dir)
    path = cache_dir / f"temporal_speed_{tgraph.manifest_sha256[:16]}_{motion.namespace[:12]}_{frames}_s{seed}.json"
    if path.is_file():
        return json.loads(path.read_text())
    rows = tgraph.con.execute("SELECT dataset, video, target_index FROM frames ORDER BY id").fetchall()
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(len(rows), min(frames, len(rows)), replace=False).tolist())
    print(f"Building the temporal speed reference from {len(chosen)} random temporal-graph frames (cached)…", flush=True)
    speeds, used = [], 0
    for i in chosen:
        row = motion.window_row(rows[i]["video"], rows[i]["target_index"], rows[i]["dataset"])
        if row is None:
            continue
        values, _ = motion._load_window(row)   # not kept in the window cache
        magnitude = np.asarray(values["flow_magnitude"], dtype=np.float64).reshape(-1)
        valid = np.asarray(values["flow_valid"]).reshape(-1).astype(bool)
        speeds += magnitude[valid & np.isfinite(magnitude)].tolist()
        used += 1
    if len(speeds) < 100:
        raise ValueError(f"Only {len(speeds)} reliable reference speeds from {used} frames.")
    result = {"speeds": sorted(round(v, 6) for v in speeds), "frames": used, "seed": seed,
              "definition": ("mean camera-relative residual speed (canvas px/frame, pooled over the cached gaps) "
                             "of every reliable-flow patch in random temporal-graph frames")}
    cache_dir.mkdir(parents=True, exist_ok=True)
    dump_json(path, result)
    return result


def temporal_speed_summary(temporal, reference):
    """Speed percentiles of the anchor and of the selected temporal concept's members."""
    if not temporal.get("available") or reference is None:
        return {"available": False, "reason": "temporal evidence or speed reference unavailable"}
    speeds = reference["speeds"]
    anchor = (temporal.get("anchor_motion") or {})
    member = [midrank_percentile(speeds, v) for v in temporal["selection"].get("member_speeds") or []]
    member = [p for p in member if p is not None]
    return {"available": True,
            "anchor_percentile": midrank_percentile(speeds, anchor.get("speed")) if anchor.get("flow_valid") else None,
            "member_percentile_mean": float(np.mean(member)) if member else None,
            "member_percentile_std": float(np.std(member)) if member else None,
            "member_count": len(member), "reference_size": len(speeds),
            "reference": reference["definition"]}


class MatchScorer:
    """Runs the prediction model on matched patches' own windows to read their decoder scores.

    The model is loaded once; each distinct (dataset, video, target) frame runs
    once. Windows are located by their exact full-history start in a stride-1
    loader, so graph extraction stride does not matter."""
    def __init__(self, args, helper, manifest):
        import torch
        self.torch, self.args, self.helper, self.manifest = torch, args, helper, manifest
        checkpoint = Path(args.checkpoint or manifest["checkpoint"]).resolve()
        self.ev = helper.load_evaluation()   # replay_frame already verified and configured the sources
        self.device = torch.device(args.device)
        self.model, _, _, self.temporal_cache = helper.load_graph_model(self.ev, self.device, str(checkpoint),
                                                                        manifest=manifest)
        self.length = int(manifest["window_len"])
        self.temporal_on = bool((manifest.get("model_behavior") or {}).get("temporal_concepts_on"))
        self._loaders, self._tables = {}, {}

    def close(self):
        del self.model
        self.temporal_cache = None
        gc.collect()
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()

    def _root(self, node):
        roots = self.manifest.get("dataset_roots") or {}
        recorded = roots.get(node.get("dataset"))
        if recorded and Path(recorded).is_dir():
            return str(Path(recorded).resolve())
        if getattr(self.args, "dataset_dir", None) is not None:
            return str(Path(self.args.dataset_dir).expanduser().resolve())
        raise ValueError(f"no dataset root for {node.get('dataset')!r}")

    def _loader(self, root):
        if root not in self._loaders:
            dataset = deterministic_dataset(self.ev, root, self.length, stride=1, metadata=self.temporal_on)
            index = {(str(video), int(start)): i for i, (video, start) in enumerate(dataset.windows)}
            self._loaders[root] = (dataset, index)
        return self._loaders[root]

    def table(self, node):
        key = (str(node["dataset"]), str(node["video"]), int(node["target_index"]))
        if key in self._tables:
            return self._tables[key]
        result, h, w = self._forward(node)
        table = frame_score_table(collect_signals(result), h, w)
        del result
        self._tables[key] = (table, h, w)
        return self._tables[key]

    def frame_outputs(self, node):
        """Signals (gates, source contributions, …) and the per-cell final saliency of one frame.

        Not cached: used by gate_agreement_survey.py, which visits each frame once."""
        import torch.nn.functional as F
        result, h, w = self._forward(node)
        prediction = result["saliency_map"].detach().float().cpu()
        scores = F.adaptive_avg_pool2d(prediction, (h, w))[0, 0].numpy()
        signals = collect_signals(result)
        del result
        return {"signals": signals, "scores": scores, "grid": (h, w)}

    def _forward(self, node):
        from torch.utils.data import DataLoader, Subset
        root = self._root(node)
        dataset, index = self._loader(root)
        start = int(node["target_index"]) - self.length + 1
        position = index.get((str(node["video"]), start))
        if position is None:
            raise ValueError("loader has no full window ending at this frame")
        names = self.helper.frame_names_for_video(dataset, root, str(node["video"]))
        if names[int(node["target_index"])] != node["target_name"]:
            raise ValueError("loader frame order differs from the graph")
        batch = next(iter(DataLoader(Subset(dataset, [position]), batch_size=1, shuffle=False,
                                     num_workers=0, collate_fn=self.ev.video_saliency_collate_fn)))
        _, rgb, _, lengths, _, metadata = self.helper.unpack_batch(batch)
        flow = self.ev.train_cfg._cached_temporal_view(self.temporal_cache, metadata, rgb, lengths,
                                                       split=str(node["dataset"]))
        amp = getattr(self.torch, str(self.manifest.get("amp_dtype") or "torch.float16").split(".")[-1])
        with self.torch.inference_mode(), self.torch.autocast(self.device.type, dtype=amp,
                                                              enabled=bool(self.manifest.get("amp_enabled"))):
            result = self.model(rgb.to(self.device), return_details=True, return_concept_losses=False,
                                return_decoder_diagnostics=True, cached_optical_flow=flow)
        info = self.helper.extract_stage(result["concept_out"][EXPLAIN_STAGE], 1, EXPLAIN_STAGE)
        return result, int(info["h"]), int(info["w"])

    def percentile(self, node, source, prototype_id, score="unary"):
        try:
            table, h, w = self.table(node)
        except (OSError, ValueError, KeyError, IndexError, RuntimeError) as error:
            return {"available": False, "node_id": node.get("id"), "reason": f"frame not scored: {error}"}
        row, col = map_cell(node["row"], node["col"], node["grid_h"], node["grid_w"], h, w)
        return {"node_id": node.get("id"), **score_percentile(table, source, prototype_id, row, col, score)}




def graph_member_saliency(retriever, prototype_id, exclude_ids=(), fallback=None):
    """Within-frame saliency percentiles (0-100) of EVERY graph member of one prototype.

    Members are the prototype's generated graph group (the same N patches the
    graph viewer shows; retriever.members). Values are the graph's cached
    pred_percentile: mean saliency_map per cell, ascending midrank within the
    member's own frame. `fallback(node)` supplies a value when a member has none
    (e.g. temporal-graph patches looked up on the visual graph's stage-4 grid)."""
    if prototype_id is None:
        return {"available": False, "count": 0, "total": 0, "reason": "no selected prototype"}
    ids = [int(row["node_id"]) for row in retriever.members(prototype_id) if int(row["node_id"]) not in set(exclude_ids)]
    values, sources = [], Counter()
    for chunk in range(0, len(ids), 500):
        part = ids[chunk:chunk + 500]
        rows = retriever.con.execute(f"SELECT * FROM nodes WHERE id IN ({','.join('?' * len(part))})", part).fetchall()
        for row in rows:
            node = dict(row)
            value = node.get("pred_percentile")
            if value is not None and math.isfinite(float(value)):
                values.append(100 * float(value)); sources["graph cache"] += 1
            elif fallback is not None and (found := fallback(node)) is not None:
                values.append(100 * float(found)); sources["visual-graph cell of the same frame"] += 1
    return {"available": bool(values), "count": len(values), "total": len(ids), "prototype_id": prototype_id,
            "mean": float(np.mean(values)) if values else None, "std": float(np.std(values)) if values else None,
            "sources": dict(sources),
            "definition": ("predicted-saliency percentile of every graph member of the prototype, each within its "
                           f"own frame (mean saliency_map per {stage_dash()} cell, ascending midrank); mean ± std")}


class VisualGridSaliency:
    """pred_percentile of the visual graph's cell (explained stage) covering a (dataset, video, target) cell.

    Fallback for temporal-graph members whose own nodes carry no saliency."""
    def __init__(self, con):
        self.con, self._frames = con, {}

    def __call__(self, node):
        key = (node.get("dataset"), node.get("video"), node.get("target_index"))
        if key not in self._frames:
            frame = self.con.execute("SELECT id FROM frames WHERE dataset=? AND video=? AND target_index=?", key).fetchone()
            cells = {}
            if frame is not None:
                for r in self.con.execute("SELECT row, col, grid_h, grid_w, pred_percentile FROM nodes "
                                          "WHERE frame_id=? AND stage=?", (frame[0], EXPLAIN_STAGE)):
                    cells[(r["row"], r["col"])] = (r["grid_h"], r["grid_w"], r["pred_percentile"])
            self._frames[key] = cells
        cells = self._frames[key]
        if not cells or node.get("row") is None:
            return None
        h, w, _ = next(iter(cells.values()))
        row, col = map_cell(node["row"], node["col"], node["grid_h"], node["grid_w"], h, w)
        value = cells.get((row, col), (None, None, None))[2]
        return None if value is None or not math.isfinite(float(value)) else float(value)


def rank_within(values, anchor_value):
    """1-based rank of anchor_value among values (1 = highest; ties share the better rank)."""
    return 1 + sum(v > anchor_value for v in values)


def compare_with_group(values, anchor_position):
    """This patch's value, rank and the other patches' mean ± std for one measure (None = unreadable)."""
    readable = [(i, v) for i, v in enumerate(values) if v is not None and math.isfinite(v)]
    anchor_value = values[anchor_position] if anchor_position is not None else None
    if anchor_value is None or not math.isfinite(anchor_value) or len(readable) < 1:
        return {"available": False, "readable": len(readable)}
    others = [v for i, v in readable if i != anchor_position]
    return {"available": True, "value": float(anchor_value), "rank": rank_within([v for _, v in readable], anchor_value),
            "out_of": len(readable), "others_mean": float(np.mean(others)) if others else None,
            "others_std": float(np.std(others)) if others else None}


def group_competition(cells, anchor_cell, prototype_id, source, activations, score_table, score_hw, position_table):
    """Compare this patch with the frame's other patches that have the prototype in their top 3.

    cells: (row, col, grid_h, grid_w) of each qualifying patch on its own grid.
    activation  = the prototype's native activation at the patch (the a in log a);
    contextual  = the prototype's contextual score at the patch (decoder slot);
    position    = mean within-frame saliency percentile of the patch's 5x5 block (graph-wide)."""
    anchor_position = cells.index(anchor_cell) if anchor_cell in cells else None
    h, w = score_hw
    contextual = []
    for row, col, gh, gw in cells:
        r, c = map_cell(row, col, gh, gw, h, w)
        slot = next((s for s in (score_table.get((r, c)) or []) if s["source"] == source
                     and s["prototype_id"] == int(prototype_id)), None)
        contextual.append(None if slot is None or slot.get("contextual") is None else float(slot["contextual"]))
    blocks = (position_table or {}).get("blocks") or {}
    position = []
    for row, col, gh, gw in cells:
        br, bc, _ = position_block(row, col, gh, gw)
        stats = blocks.get(f"{br},{bc}")
        position.append(None if stats is None else float(stats["mean"]))
    return {"patches": len(cells), "anchor_in_group": anchor_position is not None,
            "activation": compare_with_group([float(a) for a in activations], anchor_position),
            "contextual": compare_with_group(contextual, anchor_position),
            "position": compare_with_group(position, anchor_position),
            "definition": ("rank of this patch among the frame's patches with the prototype in their top 3 (1 = highest): "
                           "activation = native activation of the prototype; contextual = its decoder contextual "
                           "score; position = mean saliency percentile of the patch's 5x5 block")}


def position_prior_at(signals, row, col, grid_h, grid_w):
    """Learned position prior M_pos at a cell: value, value relative to a uniform map, and rank."""
    item = (signals or {}).get("position_prior") or {}
    if not item.get("available"):
        return {"available": False, "reason": item.get("reason") or "position prior not in the model output"}
    prior = np.asarray(item["array"], dtype=np.float64)
    while prior.ndim > 2:
        prior = prior[0]
    r, c = map_cell(row, col, grid_h, grid_w, *prior.shape)
    value = float(prior[r, c])
    return {"available": True, "value": value, "relative": value * prior.size,
            "rank": int(1 + (prior > value).sum()), "out_of": int(prior.size),
            "percentile": midrank_percentile(prior.ravel(), value),
            "definition": (f"M_pos: softmax of the learned position_prior over the {stage_dash()} grid (input independent); "
                           "relative = value x number of cells (1 = average location)")}


def cell_category_contributions(signals, row, col, grid_h, grid_w):
    """Visual / temporal / position contribution (w_c * M_c) at any cell, as shares (%)."""
    item = (signals or {}).get("source_contributions") or {}
    if not item.get("available"):
        return {"available": False}
    vector = cell_vector(item["array"], grid_h, grid_w, row, col)
    if vector is None or len(vector) != len(SOURCE_NAMES):
        return {"available": False}
    raw = dict(zip(SOURCE_NAMES, map(float, vector)))
    total = sum(raw.values())
    if total <= 0 or any(v < 0 for v in raw.values()):
        return {"available": True, "raw": raw, "shares": None}
    return {"available": True, "raw": raw, "gate": total, "shares": {k: 100 * v / total for k, v in raw.items()}}


def frame_context(signals, outdir, grid=None):
    """Per-frame model readings shared by every anchor: signals, saliency percentiles and raw values.

    grid: the explained stage's (grid_h, grid_w); needed for the absolute gate maps."""
    outdir = Path(outdir)
    load = lambda name: np.load(outdir / name) if (outdir / name).is_file() else None
    ctx = {"signals": signals, "saliency": load("patch_percentiles.npy"), "scores": load("patch_scores.npy"),
           "grid": None if grid is None else tuple(map(int, grid))}
    ctx["gates"] = frame_gate_maps(ctx) if ctx["grid"] else {"available": False, "reason": f"{stage_dash()} grid unknown"}
    return ctx


def _spatial_2d(array):
    """Reduce a model map (B, C, T, H, W or similar) to its last-step H x W slice."""
    a = np.asarray(array, dtype=np.float64)
    while a.ndim > 2:
        a = a[0] if a.shape[0] == 1 else a[-1]
    return a


def pool_to_grid(values, gh, gw):
    """Mean of a finer (or equal) map over each cell of a gh x gw grid."""
    H, W = values.shape
    out = np.empty((gh, gw), dtype=np.float64)
    for r in range(gh):
        r0, r1 = (r * H) // gh, max((r * H) // gh + 1, -(-(r + 1) * H // gh))
        for c in range(gw):
            c0, c1 = (c * W) // gw, max((c * W) // gw + 1, -(-(c + 1) * W // gw))
            out[r, c] = float(values[r0:r1, c0:c1].mean())
    return out


def rank_correlation(a, b):
    """Spearman correlation of two equally shaped maps (finite cells only)."""
    a, b = np.ravel(a), np.ravel(b)
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < 3:
        return None
    if np.ptp(a[keep]) == 0 or np.ptp(b[keep]) == 0:
        return None
    from scipy.stats import spearmanr
    rho = spearmanr(a[keep], b[keep]).correlation
    return None if rho is None or not math.isfinite(rho) else float(rho)


GATE_OFFSETS = tuple((dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1))
GATE_TOP_FRACTION = 0.10   # top-k agreement: the top 10% of cells
GATE_FLAT_STD = 0.02       # a gate whose std over the frame is below this does not gate spatially


def offset_pairs(gate, saliency, dr, dc):
    """Overlapping cells when saliency at (r, c) is compared with the gate at (r + dr, c + dc)."""
    H, W = saliency.shape
    rs, cs = slice(max(0, -dr), min(H, H - dr)), slice(max(0, -dc), min(W, W - dc))
    rg, cg = slice(rs.start + dr, rs.stop + dr), slice(cs.start + dc, cs.stop + dc)
    return gate[rg, cg], saliency[rs, cs]


def top_overlap(a, b, fraction=GATE_TOP_FRACTION):
    """Share of b's top cells that are also among a's top cells (same k for both)."""
    a, b = np.ravel(a), np.ravel(b)
    k = max(1, int(round(fraction * a.size)))
    return len(set(np.argsort(-a, kind="stable")[:k]) & set(np.argsort(-b, kind="stable")[:k])) / k


def offset_word(dr, dc):
    if (dr, dc) == (0, 0):
        return "aligned"
    parts = ([f"{abs(dr)} row {'below' if dr > 0 else 'above'}"] if dr else []) + \
            ([f"{abs(dc)} column to the {'right' if dc > 0 else 'left'} of"] if dc else [])
    return "gate " + " and ".join(parts) + " the saliency"


def gate_saliency_agreement(gate, saliency):
    """How well one gate map ranks the frame's cells like the final saliency.

    spearman / top_overlap / peak_rank at offset (0, 0), the same at every one-cell
    offset (saliency at (r, c) vs gate at (r + dr, c + dc), overlapping cells only),
    and the offset with the highest Spearman. peak_rank: rank, in the gate, of the
    cell where the final saliency peaks (1 = the gate's own peak)."""
    gate, saliency = np.asarray(gate, float), np.asarray(saliency, float)
    out = {"flat": bool(np.nanstd(gate) < GATE_FLAT_STD), "gate_std": float(np.nanstd(gate)), "offsets": {}}
    for dr, dc in GATE_OFFSETS:
        g, sal = offset_pairs(gate, saliency, dr, dc)
        if g.size < 3:
            continue
        peak = np.unravel_index(int(np.nanargmax(sal)), sal.shape)
        out["offsets"][f"{dr},{dc}"] = {"spearman": rank_correlation(g, sal), "top_overlap": top_overlap(g, sal),
                                         "peak_rank": int(1 + (g > g[peak]).sum()), "cells": int(g.size)}
    zero = out["offsets"].get("0,0") or {}
    out.update(spearman=zero.get("spearman"), top_overlap=zero.get("top_overlap"), peak_rank=zero.get("peak_rank"))
    scored = [(v["spearman"], k) for k, v in out["offsets"].items() if v.get("spearman") is not None]
    if scored and not out["flat"]:
        rho, key = max(scored)
        dr, dc = map(int, key.split(","))
        out.update(best_offset=[dr, dc], best_offset_text=offset_word(dr, dc), best_spearman=rho,
                   best_top_overlap=out["offsets"][key]["top_overlap"], best_peak_rank=out["offsets"][key]["peak_rank"])
    return out


def frame_gate_maps(frame_ctx):
    """Absolute gate maps on the stage-4 grid: stage-4 total and its three source terms
    (stage_source_contributions, gate units: they add up to the gate), every stage's
    gate averaged over the stage-4 cells, the final saliency on the same grid, and the
    rank agreement (Spearman) of each stage's gate with the final saliency."""
    gh, gw = frame_ctx["grid"]
    signals = frame_ctx.get("signals") or {}
    out = {"available": False, "grid": [gh, gw], "sources": {}, "stages": {}, "agreement": {}}
    item = signals.get("source_contributions") or {}
    if item.get("available"):
        cells = [[cell_vector(item["array"], gh, gw, r, c) for c in range(gw)] for r in range(gh)]
        if all(v is not None and len(v) == len(SOURCE_NAMES) for row in cells for v in row):
            stack = np.asarray(cells, dtype=np.float64)  # gh x gw x sources
            out["sources"] = {name: stack[..., i] for i, name in enumerate(SOURCE_NAMES)}
            out["total"] = stack.sum(axis=-1)
            out["available"] = True
    for stage, gate in (signals.get("stage_gates") or {}).items():
        if not gate.get("available"):
            out["stages"][stage] = {"available": False, "reason": gate.get("reason")}
            continue
        values = _spatial_2d(gate["array"])
        if values.shape[0] < gh or values.shape[1] < gw:  # coarser than stage 4: sample instead of pooling
            values = np.asarray([[values[map_cell(r, c, gh, gw, *values.shape)] for c in range(gw)]
                                 for r in range(gh)])
        out["stages"][stage] = {"available": True, "map": pool_to_grid(values, gh, gw),
                                "native_grid": list(_spatial_2d(gate["array"]).shape)}
    if "total" not in out and (out["stages"].get(EXPLAIN_STAGE) or {}).get("available"):
        out["total"], out["available"] = out["stages"][EXPLAIN_STAGE]["map"], True
    scores = frame_ctx.get("scores")
    if scores is not None:
        scores = np.asarray(scores, dtype=np.float64)
        saliency = np.asarray([[scores[map_cell(r, c, gh, gw, *scores.shape)] for c in range(gw)] for r in range(gh)])
        out["saliency"] = saliency
        if "total" in out:
            out["agreement"]["stage4_gate"] = gate_saliency_agreement(out["total"], saliency)
        for stage, item in out["stages"].items():
            if item.get("available"):
                out["agreement"][stage] = gate_saliency_agreement(item["map"], saliency)
    return out


def gate_profile(frame_ctx, row, col, grid_h, grid_w):
    """Absolute gate values at one cell: stage-4 gate (rank in frame), its source terms,
    and every stage's gate averaged over the cell (all in gate units, frame mean = 1)."""
    gates = (frame_ctx or {}).get("gates") or {}
    if not gates.get("available") and not gates.get("stages"):
        return {"available": False, "reason": gates.get("reason") or "gates not in the model output"}
    gh, gw = gates["grid"]
    r, c = map_cell(row, col, grid_h, grid_w, gh, gw)
    result = {"available": "total" in gates, "cell": [r, c], "stages": {}}
    if "total" in gates:
        total = gates["total"]
        value = float(total[r, c])
        result.update(value=value, rank=int(1 + (total > value).sum()), out_of=int(total.size),
                      sources={k: float(v[r, c]) for k, v in gates.get("sources", {}).items()})
    for stage, item in gates.get("stages", {}).items():
        if item.get("available"):
            m = item["map"]
            v = float(m[r, c])
            result["stages"][stage] = {"value": v, "rank": int(1 + (m > v).sum()), "out_of": int(m.size)}
    return result


def gate_agreement(frame_ctx):
    """Frame-level rank agreement between each stage's gate and the final saliency."""
    gates = (frame_ctx or {}).get("gates") or {}
    agreement = gates.get("agreement") or {}
    if not agreement:
        return {"available": False, "reason": gates.get("reason") or "gates or saliency map unavailable"}
    return {"available": True, "stages": agreement, "cells": int(np.prod(gates["grid"])),
            "top_fraction": GATE_TOP_FRACTION,
            "definition": ("Spearman rank correlation and top-10% overlap between each stage's gate and the final "
                           "per-cell saliency; offsets compare saliency at (r, c) with the gate at (r + dr, c + dc)")}


def sharing_patch_details(cells, anchor_cell, weights, source, k, score_table, score_hw, frame_ctx,
                          position_table=None):
    """Every patch with the prototype in its top k: its saliency and its own top-k prototypes' scores.

    cells: (row, col, grid_h, grid_w, weight_row_index) per patch. Saliency is the within-frame
    percentile (0-100) of the stage-4 cell; unary/contextual are percentiles among this frame's
    same-source concept slots (score_percentile). Sorted by saliency, highest first."""
    h, w = score_hw
    patches = []
    for row, col, gh, gw, index in cells:
        r, c = map_cell(row, col, gh, gw, h, w)
        frame_ctx = frame_ctx if isinstance(frame_ctx, dict) else {"saliency": frame_ctx}
        saliency = raw_saliency = None
        if frame_ctx.get("saliency") is not None:
            sr, sc = map_cell(row, col, gh, gw, *frame_ctx["saliency"].shape)
            saliency = float(100 * frame_ctx["saliency"][sr, sc])
        if frame_ctx.get("scores") is not None:
            sr, sc = map_cell(row, col, gh, gw, *frame_ctx["scores"].shape)
            raw_saliency = float(frame_ctx["scores"][sr, sc])
        top = []
        for pid in top_prototypes(weights[index], k):
            scores = {score: score_percentile(score_table, source, pid, r, c, score) for score in ("unary", "contextual")}
            top.append({"prototype_id": pid, "activation": float(weights[index][pid]),
                        **{score: (item["percentile"] if item.get("available") else None) for score, item in scores.items()}})
        br, bc, block_name = position_block(row, col, gh, gw)
        block = ((position_table or {}).get("blocks") or {}).get(f"{br},{bc}")
        patches.append({"cell": [int(row), int(col)], "is_anchor": (row, col, gh, gw) == anchor_cell,
                        "saliency_percentile": saliency, "saliency_value": raw_saliency, "top": top,
                        "position_block": block_name,
                        "position_saliency": None if block is None else {"mean": block["mean"], "std": block["std"]},
                        "position_prior": position_prior_at(frame_ctx.get("signals"), row, col, gh, gw),
                        "contributions": cell_category_contributions(frame_ctx.get("signals"), row, col, gh, gw),
                        "gate": gate_profile(frame_ctx, row, col, gh, gw)})
    patches.sort(key=lambda p: (-(p["saliency_percentile"] if p["saliency_percentile"] is not None else -1), p["cell"]))
    return patches


def chosen_prototype_spread(graph, frame, anchor, temporal, visual_pids, temporal_pid,
                            score_table=None, score_hw=None, position_table=None, frame_ctx=None):
    """Patches of this frame with the chosen visual / temporal prototype in their top 3,
    and how this patch compares with them (activation, contextual score, position prior)."""
    result = {"visual": []}
    if visual_pids is not None and not isinstance(visual_pids, (list, tuple)):
        visual_pids = [visual_pids]
    try:
        ids, values = graph.frame_activation_matrix(frame["id"])
        for visual_pid in visual_pids or []:
            item = prototype_in_top_k(values, visual_pid, ids.index(int(anchor["id"])), ANCHOR_PROTOTYPE_COUNT)
            if item.get("available") and score_table is not None:
                nodes = [graph.node(ids[i]) for i in item["cell_indices"]]
                cells = [(n["row"], n["col"], n["grid_h"], n["grid_w"]) for n in nodes]
                item["competition"] = group_competition(
                    cells, (anchor["row"], anchor["col"], anchor["grid_h"], anchor["grid_w"]), visual_pid, "visual",
                    [values[i, int(visual_pid)] for i in item["cell_indices"]], score_table, score_hw, position_table)
                item["patches"] = sharing_patch_details(
                    [(*cell, i) for cell, i in zip(cells, item["cell_indices"])],
                    (anchor["row"], anchor["col"], anchor["grid_h"], anchor["grid_w"]), values, "visual",
                    ANCHOR_PROTOTYPE_COUNT, score_table, score_hw, frame_ctx, position_table)
            result["visual"].append(item)
    except (ValueError, KeyError) as error:
        result["visual"] = [{"available": False, "reason": str(error)}]
    if temporal is None:
        result["temporal"] = {"available": False, "reason": "no temporal concept bank"}
    else:
        h, w = int(temporal["h"]), int(temporal["w"])
        row, col = map_cell(anchor["row"], anchor["col"], anchor["grid_h"], anchor["grid_w"], h, w)
        weights = np.asarray(temporal["weights"]).reshape(h * w, -1)
        item = prototype_in_top_k(weights, temporal_pid, row * w + col, TEMPORAL_PROTOTYPE_COUNT)
        item["grid"] = [h, w]
        if item.get("available") and score_table is not None:
            cells = [(i // w, i % w, h, w) for i in item["cell_indices"]]
            item["competition"] = group_competition(
                cells, (row, col, h, w), temporal_pid, "temporal",
                [weights[i, int(temporal_pid)] for i in item["cell_indices"]], score_table, score_hw, position_table)
            item["patches"] = sharing_patch_details(
                [(*cell, i) for cell, i in zip(cells, item["cell_indices"])], (row, col, h, w), weights, "temporal",
                TEMPORAL_PROTOTYPE_COUNT, score_table, score_hw, frame_ctx, position_table)
        result["temporal"] = item
    return result


def top3_candidates(selection):
    """[(prototype_id, activation)] of the anchor's top-3 prototypes in activation order (as the chips)."""
    scores = {int(c["prototype_id"]): c.get("anchor_activation") for c in (selection or {}).get("candidate_scores", [])}
    return [(int(p), scores.get(int(p))) for p in (selection or {}).get("top_activated_prototype_ids", [])]


def top3_records(anchor, selection, source, retriever, score_table, row, col, exclude_ids=(), fallback=None):
    """One record per top-3 prototype of one source: activation, this patch's unary/contextual
    percentiles in this frame, and the saliency of all the prototype's graph members."""
    selection = selection or {}
    # Per-prototype visual retrieval describes every top-3 prototype; temporal matches one.
    matched = selection["selected_prototype_id"] if "selected_prototype_id" in selection else selection.get("top_activated_prototype_ids")
    records = []
    for pid, activation in top3_candidates(selection):
        record = {"prototype_id": pid, "matched": is_matched(pid, matched), "activation": activation,
                  "this_patch": {score: score_percentile(score_table, source, pid, row, col, score)
                                 for score in ("unary", "contextual")}}
        if retriever is None:
            record["members_saliency"] = {"available": False, "reason": "no prototype graph"}
        else:
            try:
                record["members_saliency"] = graph_member_saliency(retriever, pid, exclude_ids, fallback)
            except ValueError as error:   # e.g. incomplete graph group
                record["members_saliency"] = {"available": False, "reason": str(error)}
        records.append(record)
    return records


MEMBER_NODE_KEYS = ("id", "dataset", "video", "target_index", "target_name", "row", "col", "grid_h", "grid_w")


def prototype_member_nodes(retriever, prototype_id, exclude_ids=(), limit=0):
    """Location fields of a prototype's graph members, in graph rank order (anchor excluded).

    limit > 0 keeps only the top-ranked members (by activation rank in the graph)."""
    if retriever is None or prototype_id is None:
        return []
    rows = [row for row in retriever.members(prototype_id) if int(row["node_id"]) not in set(exclude_ids)]
    if limit:
        rows = rows[:limit]
    return [{key: retriever.node(row["node_id"]).get(key) for key in MEMBER_NODE_KEYS} for row in rows]


def score_matched_patches(args, helper, manifest, report, members):
    """Unary and contextual percentiles of every top-3 prototype at ALL of its graph members.

    members[i] = {"visual": {pid: nodes}, "temporal": {pid: nodes}} for report["anchors"][i]
    (prototype_member_nodes, gathered while the graphs were open). The model runs once per
    distinct member frame; both scores come from the same run, and frames are reused."""
    frames = {(n["dataset"], n["video"], n["target_index"])
              for m in members for groups in m.values() for nodes in groups.values() for n in nodes}
    print(f"Scoring top-3 prototype members with the prediction model: {len(frames)} distinct frames "
          "(unary and contextual percentiles; use --member-score-limit or --no-match-scores to shorten)…", flush=True)
    scorer = MatchScorer(args, helper, manifest)
    scope = ("all graph members of the prototype (anchor excluded)"
             + (f"; top {args.member_score_limit} by graph rank" if args.member_score_limit else ""))
    try:
        for number, (entry, groups) in enumerate(zip(report["anchors"], members), 1):
            top3 = (entry.get("explanation_inputs") or {}).get("top3") or {}
            for source in ("visual", "temporal"):
                for record in top3.get(source) or []:
                    nodes = groups.get(source, {}).get(record["prototype_id"], [])
                    for score in ("unary", "contextual"):
                        results = [scorer.percentile(node, source, record["prototype_id"], score) for node in nodes]
                        record[f"members_{score}"] = {**summarize_percentiles(results), "scope": scope,
                            "definition": (f"each member's {score} score for the prototype, as a percentile among "
                                           "the same-source concept slots of that member's own frame")}
            counts = ", ".join(f"{source[0].upper()}{r['prototype_id']} {r.get('members_unary', {}).get('count', 0)}/"
                               f"{r.get('members_unary', {}).get('total', 0)}"
                               for source in ("visual", "temporal") for r in top3.get(source) or [])
            print(f"Anchor {entry['anchor']['id']} ({number}/{len(report['anchors'])}): members scored {counts}.", flush=True)
    finally:
        scorer.close()


SHARING_PATCHES_SHOWN = 10   # patches listed per prototype in the panel (report.json keeps all)
POSITION_GRID = 5   # the frame is divided into POSITION_GRID x POSITION_GRID named blocks
POSITION_ROW_NAMES = ("top boundary", "top", "center", "bottom", "bottom boundary")
POSITION_COL_NAMES = ("left boundary", "left", "center", "right", "right boundary")
# How a category's concept priorities become shares. In model.py the priority
# softmax of (u + lambda*c)/tau + log a runs over EVERY slot of EVERY patch of the
# frame (one spatial distribution), and stage_concept_priorities is that mass
# times the source weight. A slot's share at a patch is therefore linear: its
# priority over the patch total ("linear"). A softmax over the three tiny values
# at one patch is ~uniform (the old 33/33/33).
CONCEPT_SHARE_MODE = "linear"


def position_block(row, col, grid_h, grid_w, n=POSITION_GRID):
    """5x5 block containing a cell's centre: (block_row, block_col, name such as 'top boundary-center')."""
    block_row = min(n - 1, int((row + .5) * n / grid_h))
    block_col = min(n - 1, int((col + .5) * n / grid_w))
    return block_row, block_col, f"{POSITION_ROW_NAMES[block_row]}-{POSITION_COL_NAMES[block_col]}"


def position_saliency_table(con, n=POSITION_GRID):
    """Mean ± std within-frame saliency percentile (0-100) of all stage-4 graph patches, per 5x5 block.

    Every patch is assigned to the block holding its cell centre, exactly as
    position_block does; pred_percentile is the cached within-frame midrank."""
    rows = con.execute(f"""
        SELECT MIN({n - 1}, CAST((row + 0.5) * {n} / grid_h AS INTEGER)) AS br,
               MIN({n - 1}, CAST((col + 0.5) * {n} / grid_w AS INTEGER)) AS bc,
               COUNT(*) AS n, AVG(pred_percentile) AS mean, AVG(pred_percentile * pred_percentile) AS mean_sq
        FROM nodes WHERE stage = ? AND pred_percentile IS NOT NULL GROUP BY br, bc""", (EXPLAIN_STAGE,)).fetchall()
    frames = con.execute("SELECT COUNT(DISTINCT frame_id) FROM nodes WHERE stage = ?", (EXPLAIN_STAGE,)).fetchone()[0]
    table = {}
    for r in rows:
        variance = max(0., float(r["mean_sq"]) - float(r["mean"]) ** 2)
        table[f"{int(r['br'])},{int(r['bc'])}"] = {"count": int(r["n"]), "mean": 100 * float(r["mean"]),
                                                     "std": 100 * math.sqrt(variance)}
    return {"blocks": table, "grid": n, "frames": int(frames),
            "definition": ("predicted-saliency percentile within each patch's own frame (graph cache), pooled over "
                           f"all {stage_dash()} patches of the visual prototype graph whose cell centre lies in the block")}


def position_inputs(anchor, table):
    """The anchor's 5x5 block and the saliency typical of that block."""
    block_row, block_col, name = position_block(anchor["row"], anchor["col"], anchor["grid_h"], anchor["grid_w"])
    stats = ((table or {}).get("blocks") or {}).get(f"{block_row},{block_col}")
    return {"block_row": block_row, "block_col": block_col, "block_name": name, "grid": POSITION_GRID,
            "cell": [anchor["row"], anchor["col"]], "stage4_grid": [anchor["grid_h"], anchor["grid_w"]],
            "block_saliency": stats, "graph_frames": (table or {}).get("frames")}


def is_matched(prototype_id, matched):
    """matched is one prototype ID or a collection of them (visual: all described top-3 prototypes)."""
    if isinstance(matched, (list, tuple, set, frozenset)):
        return int(prototype_id) in {int(m) for m in matched}
    return matched is not None and int(prototype_id) == int(matched)


def concept_shares(table, row, col, matched, mode=CONCEPT_SHARE_MODE, patch_gate_share=None):
    """Each top-k concept's share (%) of its category's priority at one cell.

    Covers every activated slot of each source (visual, temporal). Invalid slots
    get 0% and are flagged; matched marks the prototypes used to find matches."""
    slots = table.get((row, col))
    if slots is None:
        return {"available": False, "reason": "decoder slot outputs unreadable (check CONCEPT_SLOT_LAYOUT)"}
    result = {"available": True, "mode": mode,
              "definition": ("share of each concept slot in its category's decoder priority at this patch: "
                             + ("softmax over the valid slots' priorities"
                                if mode == "softmax" else "the slot's decoder priority (frame-wide softmax of "
                                "(u + lambda*c)/tau + log a, times the source weight) over the category's total "
                                "at the patch; of_patch = share of the patch's whole saliency gate"))}
    for source, _ in CONCEPT_SLOT_LAYOUT:
        group = [s for s in slots if s["source"] == source]
        valid = [s for s in group if s["valid"] and s.get("priority") is not None]
        priorities = np.array([s["priority"] for s in valid], dtype=np.float64)
        if not len(valid):
            shares = []
        elif mode == "softmax":
            weights = np.exp(priorities - priorities.max())
            shares = weights / weights.sum()
        else:
            if (priorities < 0).any() or priorities.sum() <= 0:
                result[source] = {"available": False, "reason": "negative priorities; linear shares undefined"}
                continue
            shares = priorities / priorities.sum()
        share_of = {id(s): float(100 * v) for s, v in zip(valid, shares)}
        # Share of the patch's WHOLE gate (all three sources): priority / the patch's
        # total share (sum of source contributions in the same units).
        of_patch = {id(s): (float(100 * s["priority"] / patch_gate_share)
                            if patch_gate_share and s.get("priority") is not None else None) for s in group}
        result[source] = {"available": bool(valid), "concepts": [
            {"prototype_id": s["prototype_id"], "rank": s["rank"], "share": share_of.get(id(s), 0.0),
             "of_patch": of_patch[id(s)] if s["valid"] else 0.0,
             "valid": s["valid"], "matched": is_matched(s["prototype_id"], matched.get(source))} for s in group]}
    return result


def category_contributions(signals):
    """Visual / temporal / position contribution (w_c * M_c) at the patch, as shares (%).

    Uses the model's per-patch source contributions; falls back to the source
    weights (labelled) only when contributions are not in the model output."""
    signals = signals or {}
    item = signals.get("source_contributions") or {}
    kind = "contribution"
    if not item.get("available"):
        item, kind = signals.get("contribution_weights") or {}, "weight"
    if not item.get("available") or not item.get("values"):
        return {"available": False, "reason": item.get("reason") or "not exposed by the model output"}
    values = {k: float(v) for k, v in item["values"].items()}
    result = {"available": True, "kind": kind if item.get("kind") != "derived_priority_share" else "derived_priority_share",
              "raw": values}
    if any(v < 0 for v in values.values()) or sum(values.values()) <= 0:
        result.update(shares=None, note="some contributions are negative; shares undefined")
    else:
        total = sum(values.values())
        result["shares"] = {k: 100 * v / total for k, v in values.items()}
    return result


def _ordinal(value):
    n = int(round(value))
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def lead_visual_prototype(inputs):
    """The top-3 visual prototype that contributes most at this patch, and why it was chosen.

    Uses the concept shares when they separate the prototypes; otherwise (e.g. the
    flat 33/33/33 shares) the highest mean of unary and contextual percentile here."""
    records = (inputs.get("top3") or {}).get("visual") or []
    shares = ((inputs.get("concept_shares") or {}).get("visual") or {}).get("concepts") or []
    values = [c["share"] for c in shares if c.get("valid")]
    if values and max(values) - min(values) > 1.0:
        best = max(shares, key=lambda c: c["share"])
        return {"prototype_id": best["prototype_id"], "criterion": f"largest share of the visual priority ({best['share']:.0f}%)"}
    scored = []
    for record in records:
        u = (record["this_patch"].get("unary") or {}).get("percentile")
        c = (record["this_patch"].get("contextual") or {}).get("percentile")
        if u is not None and c is not None:
            scored.append(((u + c) / 2, record["prototype_id"]))
    if not scored:
        return None
    value, pid = max(scored)
    return {"prototype_id": pid, "criterion": (f"highest unary and contextual scores at this patch (mean {value:.0f}th "
                                               "percentile); concept shares do not separate the prototypes")}


def explanation_facts(entry):
    """The eight explanation inputs as short text sections (panel, Markdown and, later, the LLM prompt)."""
    inputs = entry.get("explanation_inputs") or {}
    temporal = entry.get("temporal") or {}
    t_pid = (temporal.get("selection") or {}).get("selected_prototype_id") if temporal.get("available") else None
    sections = []

    # One visual pattern per top-3 prototype (one LLM query each), in activation order.
    for group in visual_groups_of(entry):
        analysis = group.get("pattern_analysis") or {}
        lines = []
        if analysis.get("title"):
            lines.append(f"Title: {analysis['title']}.")
        if analysis.get("description"):
            lines.append(f"Description: {analysis['description']}")
        lines.append(f"Semantic similarity: {analysis.get('semantic_similarity') or 'none'}."
                     if analysis.get("available") else "Pattern not yet described by the LLM.")
        act = "" if group.get("activation") is None else f" · activation {group['activation']:.2f}"
        sections.append({"key": f"visual_pattern_P{group.get('prototype_id')}",
                         "title": f"Visual pattern · P{group.get('prototype_id', '—')}{act}", "lines": lines})

    group = (temporal.get("selection") or {}).get("group_motion") or {}
    speed = inputs.get("temporal_speed") or {}
    if not temporal.get("available") or not group.get("available"):
        lines = [f"Unavailable: {temporal.get('reason') or 'no usable motion descriptors'}."]
    else:
        lines = [f"Direction: {group['direction'].lower() if group.get('direction') else 'mixed (no dominant direction)'}."]
        if speed.get("member_percentile_mean") is not None:
            lines.append(f"Magnitude: the concept's patches move at the {_ordinal(speed['member_percentile_mean'])} "
                         f"percentile of patch speeds in the dataset (± {speed['member_percentile_std']:.0f}).")
        if speed.get("anchor_percentile") is not None:
            lines.append(f"This patch moves at the {_ordinal(speed['anchor_percentile'])} percentile.")
        elif speed and not speed.get("available"):
            lines.append("Magnitude percentile unavailable.")
    sections.append({"key": "temporal_pattern", "title": f"Temporal pattern · T{t_pid if t_pid is not None else '—'}",
                     "lines": lines})

    if inputs.get("anchor_saliency_percentile") is not None:
        value = inputs.get("anchor_saliency_value")
        raw = "" if value is None else f" (mean predicted saliency {value:.3f})"
        sections.append({"key": "anchor_saliency", "title": "Saliency of this patch", "lines": [
            f"{_ordinal(inputs['anchor_saliency_percentile'])} percentile of predicted saliency in its frame{raw}."]})

    def percent_summary(item, label):
        if not item or not item.get("available"):
            return None
        partial = "" if item["count"] == item["total"] else f" ({item['count']} of {item['total']} readable)"
        return f"{label} {item['mean']:.0f} ± {item['std']:.0f}{partial}"

    top3 = inputs.get("top3") or {}
    for source, letter, word in (("visual", "P", "Visual"), ("temporal", "T", "Temporal")):
        records = top3.get(source) or []
        if not records:
            if top3:
                sections.append({"key": f"top3_{source}", "title": f"Top-3 {source} concepts at this patch",
                                 "lines": [f"Unavailable ({temporal.get('reason') if source == 'temporal' else 'no candidates'})."]})
            continue
        lines = []
        for record in records:
            act = "" if record.get("activation") is None else f", activation {record['activation']:.2f}"
            tag = " (matched)" if record["matched"] and source == "temporal" else ""
            lines.append(f"{letter}{record['prototype_id']}{tag}{act}:")
            here = []
            for score in ("unary", "contextual"):
                item = record["this_patch"].get(score) or {}
                here.append(f"{score} {_ordinal(item['percentile'])}" if item.get("available") and item.get("percentile") is not None
                            else f"{score} unavailable")
            lines.append(f"– At this patch: {', '.join(here)} percentile among this frame's {source} concept scores.")
            members = [part for part in (percent_summary(record.get("members_saliency"), "saliency"),
                                         percent_summary(record.get("members_unary"), "unary"),
                                         percent_summary(record.get("members_contextual"), "contextual")) if part]
            total = max([(record.get(k) or {}).get("total", 0) for k in ("members_saliency", "members_unary")] or [0])
            if members:
                missing = [] if record.get("members_unary") else [" (unary/contextual not computed)"]
                lines.append(f"– Its {total} {'patch' if total == 1 else 'patches'} in the prototype graph: {', '.join(members)} percentile, "
                             f"each within its own frame{''.join(missing)}.")
            else:
                reason = (record.get("members_saliency") or {}).get("reason") or "not computed"
                lines.append(f"– Its patches in the prototype graph: unavailable ({reason}).")
        sections.append({"key": f"top3_{source}", "title": f"Top-3 {source} concepts at this patch (activation order)",
                         "lines": lines})

    shares = inputs.get("concept_shares") or {}
    if shares:
        lines = []
        for source, letter, word in (("visual", "P", "Visual"), ("temporal", "T", "Temporal")):
            item = shares.get(source) or {}
            if not shares.get("available") or not item.get("available"):
                lines.append(f"{word} priority: unavailable ({item.get('reason') or shares.get('reason') or 'no valid concepts'}).")
                continue
            parts = [f"{letter}{c['prototype_id']} {c['share']:.0f}%"
                     + (f" ({c['of_patch']:.0f}% of the patch)" if c.get("of_patch") is not None and c["valid"] else "")
                     + (" (matched)" if c["matched"] and source == "temporal" else "")
                     + ("" if c["valid"] else " (inactive)")
                     for c in sorted(item["concepts"], key=lambda c: -c["share"])]
            lines.append(f"{word} priority at this patch: {', '.join(parts)}.")
        sections.append({"key": "concept_shares", "title": "Concept shares of each category's priority", "lines": lines})

    spread = inputs.get("prototype_spread") or {}
    lead = lead_visual_prototype(inputs)
    if spread:
        lines = []
        lead_item = next((v for v in (spread.get("visual") if isinstance(spread.get("visual"), list) else [])
                          if lead and v.get("prototype_id") == lead["prototype_id"]), None)
        if lead and lead_item and lead_item.get("available"):
            others = [p for p in lead_item.get("patches") or [] if not p["is_anchor"] and p.get("position_saliency")]
            mine = next((p for p in lead_item.get("patches") or [] if p["is_anchor"]), None)
            lines.append(f"Most contributing visual prototype: P{lead['prototype_id']} ({lead['criterion']}).")
            if others:
                means = [p["position_saliency"]["mean"] for p in others]
                own = (f"; this patch's block ({mine['position_block']}) averages the "
                       f"{mine['position_saliency']['mean']:.0f}th" if mine and mine.get("position_saliency") else "")
                lines.append(f"The {len(others)} other {'patch' if len(others) == 1 else 'patches'} in this frame that "
                             f"activate P{lead['prototype_id']} sit in positions whose mean saliency is "
                             f"{np.mean(means):.0f} ± {np.std(means):.0f} percentile{own}.")
                priors = [p["position_prior"]["relative"] for p in others if (p.get("position_prior") or {}).get("available")]
                mine_prior = (mine or {}).get("position_prior") or {}
                if priors:
                    own = (f"; this patch's is {mine_prior['relative']:.2f}× (rank {mine_prior['rank']} of "
                           f"{mine_prior['out_of']})" if mine_prior.get("available") else "")
                    lines.append(f"Their learned position prior (M_pos) is {np.mean(priors):.2f} ± {np.std(priors):.2f}× the "
                                 f"average location{own}.")
            else:
                lines.append(f"No other patch in this frame activates P{lead['prototype_id']} in its top 3.")
        items = [("visual", "P", "visual", item) for item in (spread.get("visual") if isinstance(spread.get("visual"), list)
                                                                else [spread.get("visual") or {}])]
        items.append(("temporal", "T", "temporal", spread.get("temporal") or {}))
        for source, letter, word, item in items:
            if item.get("available"):
                same_grid = item.get("grid") in (None, [entry["anchor"]["grid_h"], entry["anchor"]["grid_w"]])
                grid = f"stage {stage_number()}" if source == "visual" or same_grid else "temporal-grid"
                note = "this patch included" if item["anchor_included"] else "this patch not among them"
                lines.append(f"{item['count']} out of {item['total']} {grid} patches in the given frame have {word} "
                             f"prototype {letter}{item['prototype_id']} in their top-{item['k']} activated prototypes "
                             f"({note}).")
                comp = item.get("competition") or {}
                if comp.get("anchor_in_group") and item["count"] > 1:
                    lines.append(f"Compared with those {item['count']} patches, this patch ranks (1 = highest):")
                    for key, label, fmt in (("activation", "Activation of the prototype", "{:.2f}"),
                                            ("contextual", "Contextual score of the prototype", "{:.3f}"),
                                            ("position", "Position prior (its 5×5 block's mean saliency percentile)", "{:.0f}")):
                        c = comp.get(key) or {}
                        if c.get("available") and c.get("others_mean") is not None:
                            lines.append(f"– {label}: {_ordinal(c['rank'])} of {c['out_of']} (this patch "
                                         f"{fmt.format(c['value'])}; the others {fmt.format(c['others_mean'])} ± "
                                         f"{fmt.format(c['others_std'])}).")
                        else:
                            lines.append(f"– {label}: unavailable.")
                patches = item.get("patches") or []
                if len(patches) > 1:
                    lines.append(f"Patches with {letter}{item['prototype_id']} in their top-{item['k']}, by saliency "
                                 "(each prototype: activation, then unary and contextual percentile in this frame):")
                    shown = patches[:SHARING_PATCHES_SHOWN]
                    if not any(p["is_anchor"] for p in shown):
                        shown += [p for p in patches if p["is_anchor"]]
                    for patch in shown:
                        who = "This patch" if patch["is_anchor"] else "Cell"
                        sal = ("saliency unavailable" if patch["saliency_percentile"] is None
                               else f"saliency {_ordinal(patch['saliency_percentile'])} percentile")
                        tops = "; ".join(
                            f"{letter}{t['prototype_id']} ({t['activation']:.2f}, unary "
                            f"{_ordinal(t['unary']) if t['unary'] is not None else 'n/a'}, contextual "
                            f"{_ordinal(t['contextual']) if t['contextual'] is not None else 'n/a'})" for t in patch["top"])
                        if patch.get("saliency_value") is not None:
                            sal += f" (value {patch['saliency_value']:.3f})"
                        pos = patch.get("position_saliency")
                        where = (f" · {patch['position_block']} block ({pos['mean']:.0f} ± {pos['std']:.0f})"
                                 if pos else (f" · {patch['position_block']} block" if patch.get("position_block") else ""))
                        prior = patch.get("position_prior") or {}
                        if prior.get("available"):
                            where += f" · M_pos {prior['relative']:.2f}× (rank {prior['rank']}/{prior['out_of']})"
                        contrib = (patch.get("contributions") or {}).get("shares")
                        mix = ("" if not contrib else " · contributions " + ", ".join(
                            f"{k} {v:.0f}%" for k, v in sorted(contrib.items(), key=lambda kv: -kv[1])))
                        lines.append(f"– {who} ({patch['cell'][0]}, {patch['cell'][1]}){where} · {sal}{mix}.")
                        gate_text = _gate_text(patch.get("gate"))
                        if gate_text:
                            lines.append(f"   {gate_text}")
                        lines.append(f"   Its top-{item['k']}: {tops}.")
                    hidden = len(patches) - len(shown)
                    if hidden > 0:
                        lines.append(f"– … and {hidden} more patches (all listed in report.json).")
                    lines.extend(_gate_remarks(patches, f"{letter}{item['prototype_id']}"))
            else:
                lines.append(f"Spread of the chosen {word} prototype: unavailable ({item.get('reason') or 'no activations'}).")
        sections.append({"key": "prototype_spread", "title": "Patches activating the chosen prototypes", "lines": lines})

    position = inputs.get("position") or position_inputs(entry["anchor"], None)
    name = position["block_name"]
    lines = [f"{name[0].upper() + name[1:]} block of a {position['grid']}×{position['grid']} division of the frame "
             f"(block row {position['block_row']}, column {position['block_col']})."]
    stats = position.get("block_saliency")
    if stats:
        lines.append(f"Patches in this block are at the {stats['mean']:.0f} ± {stats['std']:.0f} percentile of "
                     f"predicted saliency within their frames ({stats['count']:,} patches from "
                     f"{position.get('graph_frames') or 'the graph'} frames).")
    else:
        lines.append("Typical saliency of this block: unavailable.")
    prior = position.get("learned_prior") or {}
    if prior.get("available"):
        lines.append(f"Learned position prior (M_pos) at this cell: {prior['relative']:.2f}× the average location "
                     f"(rank {prior['rank']} of {prior['out_of']} locations).")
    sections.append({"key": "position", "title": "Position", "lines": lines})

    contribution = inputs.get("category_contributions") or category_contributions(entry.get("signals"))
    if contribution.get("available") and contribution.get("shares"):
        parts = ", ".join(f"{k} {v:.0f}%" for k, v in sorted(contribution["shares"].items(), key=lambda kv: -kv[1]))
        note = {"contribution": "", "weight": " (category weights only: contributions are not in the model output)",
                "derived_priority_share": " (derived from concept priorities)"}[contribution["kind"]]
        lines = [f"Contribution to this patch's saliency: {parts}{note}."]
    elif contribution.get("available"):
        raw = ", ".join(f"{k} {v:+.3f}" for k, v in contribution["raw"].items())
        lines = [f"Contribution to this patch's saliency (raw, {contribution.get('note')}): {raw}."]
    else:
        lines = [f"Unavailable ({contribution.get('reason')})."]
    sections.append({"key": "contributions", "title": "Category contributions at this patch", "lines": lines})

    gate = inputs.get("gate") or {}
    if gate:
        lines = []
        if gate.get("available"):
            terms = " + ".join(f"{k} {v:.2f}" for k, v in (gate.get("sources") or {}).items())
            lines.append(f"{stage_dash().capitalize()} gate: {gate['value']:.2f}× the frame average (rank {gate['rank']} of "
                         f"{gate['out_of']} patches){' = ' + terms if terms else ''}.")
        else:
            lines.append(f"{stage_dash().capitalize()} gate unavailable ({gate.get('reason') or 'not in the model output'}).")
        stages = _stage_gate_list(gate)
        if stages:
            lines.append(f"Gate of every decoder stage at this cell (finer stages averaged over it): {stages}.")
        lines.extend(_agreement_lines(inputs.get("gate_agreement") or {}))
        lines.append(f"Gate units: 1.0 is the frame average; the three {stage_dash()} source terms add up to the gate, "
                     "so they can be compared across patches (unlike the percentages above).")
        sections.append({"key": "gate", "title": "Absolute gate at this patch", "lines": lines})
    return sections


def frame_source_grids(signals, gh, gw):
    """Per-cell source weights {visual, temporal, position} (w_c) on the stage-4 grid."""
    item = (signals or {}).get("source_weights") or {}
    if not item.get("available"):
        return None
    cells = [[cell_vector(item["array"], gh, gw, r, c) for c in range(gw)] for r in range(gh)]
    if not all(v is not None and len(v) == len(SOURCE_NAMES) for row in cells for v in row):
        return None
    stack = np.asarray(cells, dtype=np.float64)
    return {name: stack[..., i] for i, name in enumerate(SOURCE_NAMES)}


def anchor_grid_cell(entry, maps):
    """The anchor's (row, col) on the explanation maps' stage-4 grid."""
    gate = (entry.get("explanation_inputs") or {}).get("gate") or {}
    if gate.get("cell"):
        return tuple(int(v) for v in gate["cell"])
    anchor = entry["anchor"]
    grid = (maps or {}).get("grid") or (anchor["grid_h"], anchor["grid_w"])
    return tuple(map_cell(anchor["row"], anchor["col"], anchor["grid_h"], anchor["grid_w"], *grid))


EXAMPLES_SHOWN = 3   # "looks like" examples per visual card of the level-1 figure
CATEGORY_STOPWORDS = frozenset("""a an and are as at by for from in into is it its of on or the their they this that these those to
    with all both each most many more than half some several majority patch patches image images rectangle rectangles inside shown
    show shows showing contain contains containing depict depicts depicting feature features part parts object objects common
    shared share same similar category type kind scene other various different such like surface surfaces area areas region
    regions visible piece section""".split())


def category_words(text):
    """Content words of a short LLM phrase, with simple plurals folded ("faces" -> "face")."""
    words = re.findall(r"[a-z]+", re.sub(r"['’]s\b", "", str(text or "").lower()))
    fold = lambda w: w[:-3] + "y" if w.endswith("ies") and len(w) > 4 else w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w
    return {fold(w) for w in words if w not in CATEGORY_STOPWORDS and len(w) > 2} - CATEGORY_STOPWORDS


def example_order(analysis, count, shown=EXAMPLES_SHOWN):
    """Indices of the matches to show as examples of a visual pattern.

    Order: matches that support the pattern and whose object (LLM) belongs to the shared semantic
    category, other supporting matches, matches of unknown support, then non-supporting ones. Ties
    keep the retrieval order (visual similarity). An object belongs to the category when the two LLM
    phrases share a content word; without a shared category only support counts."""
    semantic = str((analysis or {}).get("semantic_similarity") or "")
    category = set() if re.match(r"\s*(none|no|n/a)\b", semantic, re.I) else category_words(semantic)
    patches = {p["index"]: p for p in (analysis or {}).get("patches") or []}

    def key(i):
        patch = patches.get(i + 1) or {}   # index 0 is the anchor
        support = {"supporting": 0, "non-supporting": 2}.get(patch.get("support"), 1)
        return support, not (category & category_words(patch.get("semantic_object_or_part"))), i
    return sorted(range(count), key=key)[:shown]


def flow_chart_info(entry, report):
    """The structured input of explanation_flow_chart.explain_patch for one anchor,
    gathered from entry["explanation_inputs"], the visual pattern analyses, the
    temporal selection and the frame's score maps."""
    inputs = entry.get("explanation_inputs") or {}
    anchor = entry["anchor"]
    gate = inputs.get("gate") or {}
    shares = inputs.get("concept_shares") or {}
    contribution = inputs.get("category_contributions") or {}
    temporal = entry.get("temporal") or {}
    selection = temporal.get("selection") or {} if temporal.get("available") else {}
    motion = selection.get("group_motion") or {}
    speed = inputs.get("temporal_speed") or {}
    patterns = {int(g["prototype_id"]): g.get("pattern_analysis") or {}
                for g in visual_groups_of(entry) if g.get("prototype_id") is not None}
    groups = {int(g["prototype_id"]): g for g in visual_groups_of(entry) if g.get("prototype_id") is not None}

    def stats(item):
        item = item or {}
        return ((item["mean"], item["std"], item.get("count")) if item.get("available") and item.get("mean") is not None
                else None)

    concepts = {}
    for source in ("visual", "temporal"):
        share_of = {int(c["prototype_id"]): c for c in ((shares.get(source) or {}).get("concepts") or [])}
        records = []
        for record in (inputs.get("top3") or {}).get(source) or []:
            pid = int(record["prototype_id"])
            share = share_of.get(pid) or {}
            bank_share = share.get("share") / 100 if share.get("share") is not None else None
            if share.get("of_patch") is not None:
                patch_share = share["of_patch"] / 100
            elif bank_share is not None and (contribution.get("shares") or {}).get(source) is not None:
                patch_share = bank_share * contribution["shares"][source] / 100
            else:
                patch_share = None
            here = record.get("this_patch") or {}
            pattern = patterns.get(pid, {}) if source == "visual" else {}
            matched = source == "temporal" and pid == selection.get("selected_prototype_id")
            records.append({
                "id": pid, "activation": record.get("activation"), "bank_share": bank_share,
                "patch_share": patch_share, "matched": matched,
                "unary_pct": (here.get("unary") or {}).get("percentile"),
                "context_pct": (here.get("contextual") or {}).get("percentile"),
                "typical_unary": stats(record.get("members_unary")),
                "typical_saliency": stats(record.get("members_saliency")),
                "typical_context": stats(record.get("members_contextual")),
                "title": pattern.get("title"), "description": pattern.get("description"),
                "semantic": pattern.get("semantic_similarity"),
                # Still waiting for the LLM, as opposed to described without finding a pattern.
                "pending": source == "visual" and ((groups.get(pid) or {}).get("query") or {}).get("status") in ("pending", "failed"),
                "examples": example_order(pattern, len(groups[pid]["matches"])) if source == "visual" and pid in groups else None,
                # False only when the LLM listed this patch as an exception to the pattern it named.
                "anchor_supports": ("Anchor" not in (pattern.get("nonsupporting_patches") or [])) if source == "visual" else None,
                "motion_bin": motion.get("dominant_bin") if matched and motion.get("available") else None,
                "static_fraction": motion.get("static_fraction_mean") if matched and motion.get("available") else None,
                "direction": motion.get("direction") if matched else None,
                "speed_pct": speed.get("member_percentile_mean") if matched else None})
        concepts[source] = records

    spread = inputs.get("prototype_spread") or {}
    visual_items = spread.get("visual") if isinstance(spread.get("visual"), list) else [spread.get("visual") or {}]
    peers = {"visual": {}, "temporal": {}}
    for source, items in (("visual", visual_items), ("temporal", [spread.get("temporal") or {}])):
        for item in items:
            if item.get("available") and item.get("prototype_id") is not None:
                peers[source][int(item["prototype_id"])] = [
                    {"cell": p["cell"], "saliency_pct": p.get("saliency_percentile"),
                     "saliency_value": p.get("saliency_value"), "gate": p.get("gate") or {}}
                    for p in item.get("patches") or [] if not p.get("is_anchor")]

    position = inputs.get("position") or {}
    prior = position.get("learned_prior") or {}
    block = position.get("block_saliency") or {}
    cell = (gate.get("cell") or
            list(map_cell(anchor["row"], anchor["col"], anchor["grid_h"], anchor["grid_w"],
                          *((report.get("explanation_maps") or {}).get("grid") or (anchor["grid_h"], anchor["grid_w"])))))
    return {
        "anchor_id": anchor["id"], "cell": cell,
        "saliency_pct": inputs.get("anchor_saliency_percentile")
                        or 100 * float(anchor.get("replayed_pred_percentile", anchor.get("pred_percentile", 0))),
        "saliency_value": inputs.get("anchor_saliency_value"),
        "gate": ({"value": gate["value"], "rank": gate["rank"], "out_of": gate["out_of"],
                  "sources": gate.get("sources") or {}, "stages": gate.get("stages") or {}}
                 if gate.get("available") else {}),
        "category_shares": ({k: v / 100 for k, v in contribution["shares"].items()}
                            if contribution.get("shares") else None),
        "concepts": concepts,
        "position": {"m_pos": prior.get("relative"), "m_pos_rank": prior.get("rank"), "out_of": prior.get("out_of"),
                     "block": position.get("block_name"),
                     "block_pct": (block["mean"], block["std"]) if block.get("mean") is not None else None},
        "peers": peers,
        "maps": report.get("explanation_maps"),
        "map_images": (report.get("explanation_maps") or {}).get("images"),
        "activation_images": (report.get("explanation_maps") or {}).get("activation_images") or {},
        # Evidence cards the scoring sheet links to: visual tab index per prototype, temporal card.
        "cards": {"visual": {str(g.get("prototype_id")): i for i, g in enumerate(visual_groups_of(entry))
                             if g.get("prototype_id") is not None},
                  "temporal": ({str(selection["selected_prototype_id"]): 0}
                               if selection.get("selected_prototype_id") is not None else {})},
        # Size of the salient set: the coverage line asks whether stage 4 ranks the patch within it.
        "salient_count": len(report.get("anchors") or []),
        "frame_file": "frame.png",
    }


def _agreement_lines(agreement):
    """Frame-level gate vs final-saliency agreement, including the one-cell offset check."""
    if not agreement.get("available"):
        return []
    stages = agreement.get("stages") or agreement.get("spearman") or {}
    # "stage4_gate" is the stored key of the explained stage's gate (kept for older reports).
    names = [("stage4_gate", f"{stage_dash()} gate")] + [(s, s) for s in GATE_STAGES if s != EXPLAIN_STAGE]
    lines, flat = [], []
    top = f"{agreement.get('top_fraction', GATE_TOP_FRACTION):.0%}"
    for key, label in names:
        item = stages.get(key)
        if item is None:
            continue
        if not isinstance(item, dict):   # reports prepared before the offset check
            lines.append(f"– {label}: Spearman {item:+.2f}.")
            continue
        if item.get("flat"):
            flat.append(label)
            continue
        text = (f"– {label}: Spearman {item['spearman']:+.2f}, top-{top} overlap {item['top_overlap']:.0%}, "
                f"final saliency peak is the gate's #{item['peak_rank']}")
        if item.get("best_offset") and item["best_offset"] != [0, 0]:
            text += (f"; best one-cell offset: {item['best_offset_text']} (Spearman {item['best_spearman']:+.2f}, "
                     f"top-{top} overlap {item['best_top_overlap']:.0%}, peak #{item['best_peak_rank']})")
        else:
            text += "; no one-cell offset agrees better"
        lines.append(text + ".")
    if not lines and not flat:
        return []
    head = [f"Agreement of each gate with the final saliency over the frame's {agreement['cells']} {stage_dash()} cells:"]
    tail = [f"Flat gates (no spatial gating, std < {GATE_FLAT_STD}): {', '.join(flat)}."] if flat else []
    return head + lines + tail


def _stage_gate_list(gate):
    stages = (gate or {}).get("stages") or {}
    return ", ".join(f"{stage} {stages[stage]['value']:.2f} (rank {stages[stage]['rank']})"
                     for stage in GATE_STAGES if stage in stages)


def _gate_text(gate):
    """One line with a sharing patch's absolute stage-4 gate and its per-stage gates."""
    if not gate:
        return None
    parts = []
    if gate.get("available"):
        terms = " + ".join(f"{k} {v:.2f}" for k, v in (gate.get("sources") or {}).items())
        parts.append(f"{stage_dash().capitalize()} gate {gate['value']:.2f} (rank {gate['rank']}/{gate['out_of']})"
                     + (f" = {terms}" if terms else ""))
    stages = (gate.get("stages") or {})
    if stages:
        parts.append("gates by stage " + ", ".join(f"{s.replace('stage', 's')} {stages[s]['value']:.2f}"
                                                   for s in GATE_STAGES if s in stages))
    return "; ".join(parts) + "." if parts else None


def _gate_remarks(patches, label):
    """Flag sharing patches whose stage-4 gate orders them opposite to their final saliency
    relative to this patch, and name the stages that do favour the higher-saliency patch."""
    anchor = next((p for p in patches if p["is_anchor"]), None)
    a_gate = (anchor or {}).get("gate") or {}
    if anchor is None or not a_gate.get("available") or anchor.get("saliency_value") is None:
        return []
    remarks, explained, compared = [], 0, 0
    for patch in patches:
        gate = patch.get("gate") or {}
        if patch["is_anchor"] or not gate.get("available") or patch.get("saliency_value") is None:
            continue
        compared += 1
        higher_saliency = patch["saliency_value"] > anchor["saliency_value"]
        diff = gate["value"] - a_gate["value"]
        margin = GATE_REMARK_MARGIN * max(abs(gate["value"]), abs(a_gate["value"]), 1e-9)
        if abs(diff) <= margin or (diff > 0) == higher_saliency:
            explained += 1
            continue
        winner, loser = (patch, anchor) if higher_saliency else (anchor, patch)
        w_name = "this patch" if winner["is_anchor"] else f"cell ({winner['cell'][0]}, {winner['cell'][1]})"
        l_name = "this patch" if loser["is_anchor"] else f"cell ({loser['cell'][0]}, {loser['cell'][1]})"
        w_st, l_st = (winner["gate"].get("stages") or {}), (loser["gate"].get("stages") or {})
        ahead = [s for s in GATE_STAGES if s != EXPLAIN_STAGE and s in w_st and s in l_st
                 and w_st[s]["value"] > l_st[s]["value"] * (1 + GATE_REMARK_MARGIN)]
        where = (f"; {w_name} leads in the {', '.join(ahead)} gate{'s' if len(ahead) > 1 else ''}, whose concepts "
                 "are not interpreted" if ahead else
                 "; no decoder stage's gate favours it either, so the difference arises after gating "
                 "(feature and ungated decoder paths)")
        remarks.append(f"– Not explained by stage {stage_number()}: {w_name} has higher saliency than {l_name}, but its {stage_dash()} "
                       f"gate is lower ({winner['gate']['value']:.2f} vs {loser['gate']['value']:.2f}){where}.")
    if len(remarks) > SHARING_PATCHES_SHOWN:
        extra = len(remarks) - SHARING_PATCHES_SHOWN
        remarks = remarks[:SHARING_PATCHES_SHOWN] + [f"– … and {extra} more such patches."]
    if compared:
        remarks.insert(0, f"{stage_dash().capitalize()} gate agrees with the saliency order for {explained} of the {compared} other "
                          f"patches with {label} (ties within {GATE_REMARK_MARGIN:.0%} count as agreeing).")
    return remarks


def crop_box(node, size):
    w, h = size
    return (round(node["col"] * w / node["grid_w"]), round(node["row"] * h / node["grid_h"]),
            round((node["col"]+1) * w / node["grid_w"]), round((node["row"]+1) * h / node["grid_h"]))


def save_api_context_crop(node, outdir, max_side=API_IMAGE_MAX_SIDE):
    """Create API-only padded/boxed RGB from the saved full model-input frame.

    Original tight crops, graph assets and saliency measurements stay intact.
    Coordinates use Pillow's half-open crop convention; rectangle endpoints
    are converted to inclusive pixels after resizing.
    """
    outdir = Path(outdir)
    relative = node.get("frame_file")
    if not relative or not (outdir / relative).is_file():
        raise FileNotFoundError(f"Node {node.get('id')}: saved full-frame RGB is missing; "
                                "restore frames/ and frame.png or prepare a new report. A tight crop cannot supply context.")
    with Image.open(outdir / relative) as source:
        frame = source.convert("RGB")
    left, top, right, bottom = crop_box(node, frame.size)
    if not (0 <= left < right <= frame.width and 0 <= top < bottom <= frame.height):
        raise ValueError(f"Node {node.get('id')}: invalid original patch boundary.")
    px, py = API_CONTEXT_PADDING * (right-left), API_CONTEXT_PADDING * (bottom-top)
    context_box = (max(0, math.floor(left-px)), max(0, math.floor(top-py)),
                   min(frame.width, math.ceil(right+px)), min(frame.height, math.ceil(bottom+py)))
    crop = frame.crop(context_box)
    context_size = crop.size
    target_box = (left-context_box[0], top-context_box[1],
                  right-context_box[0], bottom-context_box[1])
    if max(crop.size) > max_side:
        scale = max_side / float(max(crop.size))
        size = tuple(max(1, round(value*scale)) for value in crop.size)
        crop = crop.resize(size, Image.Resampling.LANCZOS)
    sx, sy = crop.width/context_size[0], crop.height/context_size[1]
    x0, y0, x1, y1 = target_box
    # Use actual post-rounding scale, including independently rounded dimensions.
    x0 = min(crop.width-1, max(0, round(x0*sx)))
    y0 = min(crop.height-1, max(0, round(y0*sy)))
    x1 = min(crop.width-1, max(x0, round(x1*sx)-1))
    y1 = min(crop.height-1, max(y0, round(y1*sy)-1))
    box_width = max(1, min(API_CONTEXT_BOX_WIDTH, (x1-x0+1)//2, (y1-y0+1)//2))
    ImageDraw.Draw(crop).rectangle((x0, y0, x1, y1), outline="red", width=box_width)
    filename = Path("api_crops") / Path(node["crop_file"]).name
    (outdir / filename).parent.mkdir(parents=True, exist_ok=True)
    crop.save(outdir / filename)
    node["api_context"] = {"mode": API_CONTEXT_MODE, "file": filename.as_posix(),
        "padding_fraction_per_side": API_CONTEXT_PADDING, "frame_size": list(frame.size),
        "original_patch_box": [left, top, right, bottom], "context_crop_box": list(context_box),
        "context_size": list(context_size), "transmitted_size": list(crop.size),
        "red_box_inclusive": [x0, y0, x1, y1], "box_width": box_width}
    return outdir / filename


def save_match_assets(node, source_dir, outdir, prefix=""):
    """Copy a graph frame thumbnail and save the patch crop.

    prefix keeps visual and temporal graph IDs apart (their node and frame IDs
    are independent databases): '' for visual, 't_' for temporal.
    """
    relative = node.get("thumb_path")
    if not relative or not (source_dir / relative).is_file():
        raise FileNotFoundError(f"Node {node['id']}: cached model-input frame thumbnail is missing. Restore {source_dir}/frames; original RGB files will not be substituted silently.")
    frame_path = Path("frames") / f"{prefix}frame_{node['frame_id']:09d}.jpg"
    if not (outdir / frame_path).exists():
        shutil.copyfile(source_dir / relative, outdir / frame_path)
    with Image.open(outdir / frame_path) as source:
        image = source.convert("RGB")
    crop_path = Path("crops") / f"{prefix}node_{node['id']}.png"
    image.crop(crop_box(node, image.size)).save(outdir / crop_path)
    node.update(crop_file=crop_path.as_posix(), frame_file=frame_path.as_posix(),
                crop_source=f"cached model-input RGB thumbnail; uniform {EXPLAIN_STAGE} cell, not a receptive-field boundary")
    return node


def configure_model_sources(args, helper, manifest):
    """Verify checkpoint / evaluation.py against the graph and point the helper at them
    (the same checks replay_frame makes). Returns the loaded evaluation module."""
    evaluation = Path(args.evaluation or manifest["evaluation_file"]).resolve()
    checkpoint = Path(args.checkpoint or manifest["checkpoint"]).resolve()
    if helper.sha256_file(checkpoint) != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the graph's prototype bank.")
    if helper.sha256_file(evaluation) != manifest["evaluation_sha256"]:
        raise ValueError("evaluation.py differs from the graph's extraction version.")
    helper.SRC_DIR, helper.EVALUATION_FILE = evaluation.parent, evaluation
    ev = helper.load_evaluation()
    ev.train_cfg.set_seed(int(manifest["seed"]))
    return ev


def replay_frame(args, helper, graph, frame, manifest, outdir):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset

    evaluation = Path(args.evaluation or manifest["evaluation_file"]).resolve()
    checkpoint = Path(args.checkpoint or manifest["checkpoint"]).resolve()
    if helper.sha256_file(checkpoint) != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the graph's prototype bank. Use the graph's checkpoint or regenerate its prototype activations for this checkpoint; frozen appearance features alone do not establish prototype identity.")
    if helper.sha256_file(evaluation) != manifest["evaluation_sha256"]:
        raise ValueError("evaluation.py differs from the graph's extraction version. Restore it, or regenerate graphs with the current code.")
    helper.SRC_DIR, helper.EVALUATION_FILE = evaluation.parent, evaluation
    ev = helper.load_evaluation()
    ev.train_cfg.set_seed(int(manifest["seed"]))
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select an available GPU or pass --device cpu.")
    length = int(manifest["window_len"])
    on_demand = frame.get("query_mode") == "on_demand"
    temporal_on = bool((manifest.get("model_behavior") or {}).get("temporal_concepts_on"))
    if on_demand:
        query, dataset, index = resolve_query_window(args, helper, ev, manifest, metadata=temporal_on)
        frame.update(query)
        root = frame["dataset_root"]
    else:
        root = resolve_load_root(args, frame, manifest)
        if getattr(args, "dataset_dir", None) is not None:
            print(f"Using --dataset-dir {root} "
                  f"(graph recorded {(manifest.get('dataset_roots') or {}).get(frame['dataset'])}).",
                  flush=True)
        dataset = deterministic_dataset(ev, root, length, stride=int(manifest["stride"]), metadata=temporal_on)
        index = int(frame["dataset_index"])
        if index < 0 or index >= len(dataset.windows):
            raise ValueError(
                f"dataset_index {index} is outside the loader built from {root} "
                f"({len(dataset.windows)} windows). Check --dataset-dir coverage/stride."
            )
    video, start = dataset.windows[index]
    names = helper.frame_names_for_video(dataset, root, str(video))
    expected = json.loads(frame["window_names"])
    if str(video) != frame["video"] or int(start) != frame["window_start"] or names[int(start):int(start)+length] != expected:
        raise ValueError(
            "Dataset window ordering differs from graph extraction; refusing a different temporal context. "
            f"Loader root={root}; graph video/window={frame['video']}/{frame['window_start']}."
        )
    batch = next(iter(DataLoader(Subset(dataset, [index]), batch_size=1, shuffle=False,
                                 num_workers=0, collate_fn=ev.video_saliency_collate_fn)))
    labels, rgb, sal, lengths, valid, sample_metadata = helper.unpack_batch(batch)
    if labels != [frame["video"]] or int(lengths[0]) != length or not bool(valid.all()):
        raise ValueError("Replay did not return the exact full target window.")
    # Same construction as graph extraction: recorded model_config, checkpoint
    # behavior checks and (when enabled) the temporal flow cache.
    model, _checkpoint, _provenance, temporal_cache = helper.load_graph_model(
        ev, device, str(checkpoint), manifest=manifest)
    cached_optical_flow = ev.train_cfg._cached_temporal_view(
        temporal_cache, sample_metadata, rgb, lengths, split=str(frame["dataset"]))
    # The prediction checkpoint supplies activations and saliency. Appearance
    # features independently follow the source persisted in the graph manifest.
    descriptor_provenance, reference_backbone = helper.build_descriptor_feature_provenance(
        model, device, str(checkpoint), manifest=manifest,
    )
    descriptor_source = helper.DESCRIPTOR_FEATURE_SOURCE
    print(f"Replay appearance descriptors: {descriptor_source}; "
          f"backbone={descriptor_provenance.get('backbone_fingerprint', 'unverified')[:16]}…", flush=True)
    capture = helper.Stage4Capture(model)
    capture.reset()
    try:
        amp_dtype = getattr(torch, str(manifest.get("amp_dtype") or "torch.float16").split(".")[-1])
        with torch.inference_mode(), torch.autocast(device.type, dtype=amp_dtype, enabled=bool(manifest.get("amp_enabled"))):
            result = model(rgb.to(device), return_details=True, return_concept_losses=False,
                           return_decoder_diagnostics=REPLAY_DECODER_DIAGNOSTICS,
                           cached_optical_flow=cached_optical_flow)
        if not isinstance(result, dict) or "saliency_map" not in result:
            raise ValueError("Model must expose saliency_map in return_details=True mode.")
        prediction = result["saliency_map"].detach().float().cpu()
        if prediction.ndim != 4 or tuple(prediction.shape[:2]) != (1, 1) or not bool(torch.isfinite(prediction).all()):
            raise ValueError("Expected a finite predicted saliency_map [1,1,H,W].")
        detail = result.get("concept_out", {}).get(EXPLAIN_STAGE)
        if detail is None:
            raise ValueError(f"Replay must expose native concept_out[{EXPLAIN_STAGE!r}].")
        info = helper.extract_stage(detail, 1, EXPLAIN_STAGE)
        h, w = info["h"], info["w"]
        if info["m"] != graph.prototype_count or info["weights"] is None:
            raise ValueError("Replay must expose native activations for the same full prototype bank.")
        extras = {"temporal": None, "signals": collect_signals(result),
                  "signal_candidates": output_key_candidates(result)}
        if temporal_on:
            temporal_path, temporal_out = helper.find_temporal_output(result)
            tinfo = helper.extract_temporal(temporal_out, 1)
            extras["temporal"] = {"weights": np.asarray(tinfo["weights"][0], dtype=np.float32),
                                  "h": int(tinfo["h"]), "w": int(tinfo["w"]), "m": int(tinfo["m"]),
                                  "topk_source": tinfo["topk_source"], "path": list(map(str, temporal_path))}
        missing = [n for n, item in {**extras["signals"]["slot_outputs"], **extras["signals"]["slot_ids"]}.items()
                   if not item["available"]]
        if missing:
            print(f"Explanation outputs not found: {missing}. Candidate output keys: "
                  f"{extras['signal_candidates'] or 'none'}", flush=True)
        live_features = helper.stage4_features_bhwc(
            rgb, info, 1, capture=capture, reference_backbone=reference_backbone,
        )[0].reshape(h*w, -1)
        live = live_features
        live_activations = info["weights"][0].reshape(h*w, info["m"])
        scores = F.adaptive_avg_pool2d(prediction, (h, w))[0, 0].numpy()
        percentiles = helper.midrank_percentiles(scores).reshape(h, w)
        if rgb.shape[2] == 3:
            last_rgb = rgb[0, -1].detach().float().cpu()
        elif rgb.shape[-1] == 3:
            last_rgb = rgb[0, -1].detach().float().cpu().permute(2, 0, 1)
        else:
            raise ValueError("Unsupported RGB layout.")
        if last_rgb.max() > 2:
            last_rgb = last_rgb / 255
        if not bool(torch.isfinite(last_rgb).all()) or last_rgb.min() < -.01 or last_rgb.max() > 1.01:
            raise ValueError("Expected unnormalized RGB in [0,1] or [0,255].")
        if on_demand:
            frame['input_h'], frame['input_w'] = map(int, last_rgb.shape[-2:])
        if tuple(last_rgb.shape[-2:]) != (frame["input_h"], frame["input_w"]):
            raise ValueError("Replay RGB dimensions differ from the graph.")
        rgb_hwc = last_rgb.permute(1, 2, 0).numpy()
        live_rgb = np.stack([helper.rgb_descriptor(rgb_hwc, r, c, h, w)
                             for r in range(h) for c in range(w)])
        if on_demand:
            records = graph.register_query_frame(frame, info, live_features, live_rgb, scores, percentiles)
        else:
            records = graph.con.execute("SELECT id,row,col,grid_h,grid_w,pred_score FROM nodes WHERE frame_id=? AND stage=? ORDER BY row,col", (frame["id"], EXPLAIN_STAGE)).fetchall()
            if len(records) != h*w or any((r["grid_h"], r["grid_w"], r["row"], r["col"]) != (h, w, i//w, i%w) for i, r in enumerate(records)):
                raise ValueError(f"Replay {EXPLAIN_STAGE} grid differs from the graph (is --prototype-graph-dir a {EXPLAIN_STAGE} graph?).")
            node_ids = [int(row["id"]) for row in records]
            descriptors = graph.descriptors(node_ids)
            cached = np.stack([descriptors[nid][0] for nid in node_ids])
            cached_rgb = np.stack([descriptors[nid][1] for nid in node_ids])
            if live.shape != cached.shape or not np.allclose(live, cached, atol=args.replay_atol, rtol=.005):
                difference = (float(np.max(np.abs(live-cached))) if live.shape == cached.shape else None)
                raise ValueError(f"Replay descriptors differ using recorded source {descriptor_source!r} "
                                 f"(replay shape={live.shape}, cached shape={cached.shape}, max abs error={difference}). "
                                 "Check recorded reference weights/preprocessing and graph provenance.")
            cached_activations = graph.frame_activations(frame["id"], node_ids)
            if not np.allclose(live_activations, cached_activations, atol=args.replay_atol, rtol=.005):
                raise ValueError("Replay prototype activations differ from the graph cache. Regenerate the prototype graph or restore the original model configuration.")
            for i, nid in enumerate(node_ids):
                row, col = divmod(i, w)
                node = graph.node(nid)
                top = list(map(int, info["top"][0, row, col]))
                active = sorted(set(map(int, info["active"][0, row, col][info["mask"][0, row, col]])))
                if top != node["topk_ids"] or active != node["active_ids"]:
                    raise ValueError(f"Replay assignments differ for patch {nid}; refusing mixed prototype-overlap metadata.")
            cached_scores = np.array([r["pred_score"] for r in records]).reshape(h, w)
            if not np.allclose(scores, cached_scores, atol=args.replay_score_atol, rtol=.005):
                diff = np.abs(scores - cached_scores)
                bad = diff > args.replay_score_atol + .005 * np.abs(cached_scores)
                cached_pct = helper.midrank_percentiles(cached_scores).reshape(h, w)
                salient_now = percentiles >= args.saliency_percentile
                salient_then = cached_pct >= args.saliency_percentile
                raise ValueError(
                    "Replayed saliency differs from cached saliency: "
                    f"{int(bad.sum())} of {bad.size} cells outside atol={args.replay_score_atol:g} + rtol=0.005; "
                    f"max abs difference {float(diff.max()):.3g} (score range {float(np.ptp(cached_scores)):.3g}); "
                    f"max within-frame percentile change {float(np.max(np.abs(percentiles - cached_pct))):.3g}; "
                    f"salient cells {'unchanged' if np.array_equal(salient_now, salient_then) else 'CHANGED'}. "
                    "A tiny difference with unchanged salient cells is GPU/AMP nondeterminism (cuDNN benchmark "
                    "algorithm choice); rerun with a larger --replay-score-atol (e.g. 1e-3). A large difference "
                    "means the model, checkpoint or configuration differs from the graph's.")
            if not np.allclose(live_rgb, cached_rgb, atol=1e-5, rtol=1e-5):
                raise ValueError("Replay RGB descriptors differ from prototype graph extraction preprocessing.")
        image = Image.fromarray((last_rgb.permute(1, 2, 0).numpy().clip(0, 1)*255).astype(np.uint8))
        image.save(outdir / "frame.png")
        np.save(outdir / "prediction.npy", prediction[0, 0].numpy(), allow_pickle=False)
        np.save(outdir / "patch_scores.npy", scores, allow_pickle=False)
        np.save(outdir / "patch_percentiles.npy", percentiles, allow_pickle=False)
        anchors = []
        for r in records:
            row, col = r["row"], r["col"]
            if percentiles[row, col] < args.saliency_percentile:
                continue
            node = graph.node(r["id"])
            node.update(replayed_pred_score=float(scores[row, col]), replayed_pred_percentile=float(percentiles[row, col]))
            crop = Path("crops") / f"anchor_{node['id']}.png"
            image.crop(crop_box(node, image.size)).save(outdir / crop)
            node.update(crop_file=crop.as_posix(), frame_file="frame.png", crop_source="replayed model-input RGB")
            anchors.append(node)
        anchors.sort(key=lambda n: (-n["replayed_pred_percentile"], -n["replayed_pred_score"], n["id"]))
        overview = image.copy(); draw = ImageDraw.Draw(overview)
        for node in anchors:
            box = crop_box(node, overview.size)
            draw.rectangle(box, outline="red", width=2)
            draw.text((box[0]+2, box[1]+2), str(node["id"]), fill="red", stroke_width=1, stroke_fill="white")
        overview.save(outdir / "salient_anchors.png")
        return anchors, extras, {"checkpoint": str(checkpoint), "checkpoint_sha256": manifest["checkpoint_sha256"],
            "anchor_source": "on_demand_dataset_window" if on_demand else "verified_graph_frame",
            "anchor_frame_in_graph": not on_demand,
            "query_window_stride": 1 if on_demand else int(manifest['stride']),
            "anchor_id_scope": "negative report-local IDs; never written to graph" if on_demand else "graph node IDs",
            "descriptor_feature_source": descriptor_source,
            "reference_feature_provenance": descriptor_provenance,
            "evaluation_file": str(evaluation), "evaluation_sha256": manifest["evaluation_sha256"],
            "window_names": expected, "window_len": length, "grid": [h, w], "device": str(device),
            "max_feature_difference": None if on_demand else float(np.max(np.abs(live-cached))),
            "max_score_difference": None if on_demand else float(np.max(np.abs(scores-cached_scores))),
            "max_rgb_descriptor_difference": None if on_demand else float(np.max(np.abs(live_rgb-cached_rgb))),
            "max_activation_difference": None if on_demand else float(np.max(np.abs(live_activations-cached_activations))),
            "temporal_concepts_on": temporal_on, "cached_optical_flow_used": cached_optical_flow is not None}
    finally:
        capture.close()
        # No returned object retains GPU tensors. Release saliency before API requests.
        del model
        del reference_backbone
        temporal_cache = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def prompt_for(count, lowlevel_statements=None):
    """One request: semantics per patch, semantic similarity, then the pattern.

    lowlevel_statements: measured similarities from lowlevel_similarity.py
    (list, possibly empty), or None when measurements were not computed."""
    labels = ["Anchor", *[f"Match {i}" for i in range(1, count + 1)]]
    schema = {
        "Description of each patch": [
            {label: {"Semantic object or part (inside patch)": "...",
                     "Nearby objects (outside patch)": "..."}} for label in labels],
        "Semantic similarity": "What the objects or parts inside the rectangles have in common, or None.",
        "Measured similarities used": ["Copy the measured statements you relied on, or leave empty."],
        "Visual pattern title": "A short title, or None if there is no majority pattern.",
        "Description of the common visual pattern": "A concise 1-3 sentence description.",
        "Supporting patches": [],
        "Non-supporting patches": [],
    }
    if lowlevel_statements is None:
        measured = ("Low-level measurements were not computed for this request. Describe colour, contrast, "
                    "structure or texture only where they are clearly visible inside the rectangles.")
    elif lowlevel_statements:
        measured = ("These similarities were MEASURED from the pixels with image-processing methods (colour, "
                    "contrast, edge structure and texture statistics) and each one was checked against random "
                    "groups of patches. Treat them as facts:\n" + "\n".join(f"- {line}" for line in lowlevel_statements))
    else:
        measured = ("Colour, contrast, edge structure and texture were MEASURED from the pixels and compared with "
                    "random groups of patches: NO low-level attribute is shared by more than half of these patches "
                    "beyond chance. Do not claim a shared colour, contrast, edge or texture property.")
    return CONTEXT_INSTRUCTIONS + f"""You are given {count + 1} images. In each image, the target patch is ONLY the content inside the red rectangle; the content outside the rectangle is context that helps you recognise what the patch shows. The first image is the Anchor; the others are Match 1 to Match {count}. Use these labels in your answer.

## Measured low-level similarities
{measured}

## Tasks
1. For every image, name the semantic object or part inside the red rectangle (use the surrounding context to recognise it), and the nearby objects outside the rectangle.
2. Semantic similarity: state what the objects or parts inside the rectangles have in common, such as object category, object part, material or surface, or scene role (for example background foliage, sky, food). Report it only if it holds for STRICTLY MORE THAN HALF of the {count + 1} images; otherwise write None.
3. Visual pattern: give a short title and a 1-3 sentence description of the pattern shared by STRICTLY MORE THAN HALF of the images. Combine the measured low-level similarities with the semantic similarity from task 2.

## Rules
- Do not contradict the measured similarities, and do not add colour, contrast, edge or texture claims that are not among them.
- If a measured statement gives the light/dark boundary's orientation, bright side or shape and your pattern involves that boundary, state them concretely in the description (for example "a straight, roughly horizontal boundary with the bright side above"), not just that the direction is consistent.
- If neither a measured nor a semantic similarity holds for a majority of the images, set the title to None.
- Supporting patches are the images that show the pattern; Non-supporting patches are the rest. Every label must appear in exactly one of these two arrays, using the exact labels (for example ["Anchor", "Match 2"]).

Return ONLY one valid JSON object with this schema (replace the placeholders):
{json.dumps(schema, ensure_ascii=False, indent=2)}"""


def lowlevel_statements_of(entry):
    """Measured statements saved for an anchor entry, or None if not computed."""
    lowlevel = entry.get("lowlevel") or {}
    if not lowlevel.get("available"):
        return None
    statements = list(lowlevel.get("statements") or [])
    if lowlevel.get("paragraph"):
        statements.append(lowlevel["paragraph"])
    return statements


LEGACY_GROUP_KEYS = ("matches", "query", "groups", "lowlevel", "matched_video_count", "pattern_analysis",
                     "prototype_overlap")


def visual_groups_of(entry):
    """The anchor's visual groups (one per top-3 prototype), converting old single-group entries in place."""
    if "visual_groups" not in entry:
        selection = entry.get("prototype_selection") or {}
        pid = selection.get("selected_prototype_id")
        score = next((c for c in selection.get("candidate_scores", []) if c.get("prototype_id") == pid), {})
        group = {"prototype_id": pid, "activation_rank": score.get("anchor_activation_rank"),
                 "activation": score.get("anchor_activation"),
                 "mean_visual_similarity": selection.get("selected_mean_visual_similarity"), "legacy_single_group": True}
        for key in LEGACY_GROUP_KEYS:
            if key in entry:
                group[key] = entry.pop(key)
        group.setdefault("matches", [])
        entry["visual_groups"] = [group] if group["matches"] or group.get("query") else []
    return entry["visual_groups"]


def all_queries(report):
    """(anchor_index, entry, group, query) for every visual group query of the report."""
    for anchor_index, entry in enumerate(report["anchors"], 1):
        for group in visual_groups_of(entry):
            yield anchor_index, entry, group, group.get("query")


def new_anchor_query(anchor, matches, minimum, lowlevel_statements=None):
    count = len(matches)
    return {"status": "skipped_empty" if not count else "skipped_small_group" if count < minimum else "pending",
            "anchor_id": anchor["id"], "node_ids": [n["id"] for n in matches],
            "includes_anchor": True, "matched_patch_count": count,
            "image_context_mode": API_CONTEXT_MODE, "prompt_version": PROMPT_VERSION,
            "image_order": [{"role": "anchor", "node_id": anchor["id"]}] +
                           [{"role": "match", "node_id": n["id"]} for n in matches],
            "prompt": prompt_for(count, lowlevel_statements) if count >= minimum else None}


# ---------------------------------------------------------------------------
# Low-level similarity (lowlevel_similarity.py)
# ---------------------------------------------------------------------------

def _rgb_array(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _thumbnail_like_graph(image, width):
    """Downscale like graph extraction (PIL thumbnail to `width`), so anchor and
    graph patches are measured at the same resolution."""
    copy = Image.fromarray(image)
    copy.thumbnail((int(width), int(width)))
    return np.asarray(copy)


def lowlevel_patch_inputs(node, frame_rgb, original_path=None):
    """(model-input crop, original-resolution crop or None, context frame, box, texture note)."""
    height, width = frame_rgb.shape[:2]
    box = crop_box(node, (width, height))
    left, top, right, bottom = box
    model_crop = frame_rgb[top:bottom, left:right]
    original_crop, note = None, "original frame unavailable; texture measured on the model-input crop"
    if original_path and Path(original_path).is_file():
        original = _rgb_array(original_path)
        oh, ow = original.shape[:2]
        o_left, o_top, o_right, o_bottom = crop_box(node, (ow, oh))
        original_crop = original[o_top:o_bottom, o_left:o_right]
        note = "texture measured on the original-resolution frame"
    return model_crop, original_crop, frame_rgb, box, note


def open_lowlevel(args, helper, graph, source_dir):
    """Load lowlevel_similarity.py and the cached background pool (built on first use)."""
    if args.no_lowlevel:
        return None, "Low-level similarity disabled with --no-lowlevel."
    try:
        ll = load_module(args.lowlevel_script, "_report_lowlevel_similarity")
    except (FileNotFoundError, ImportError) as error:
        return None, f"lowlevel_similarity.py unavailable: {error}"
    width = int(getattr(helper, "FRAME_THUMB_WIDTH", 384))
    module_sha = helper.sha256_file(args.lowlevel_script)[:12]
    cache_dir = Path(args.lowlevel_cache_dir or SCRIPT_DIR / "lowlevel_cache").expanduser().resolve()
    stem = f"pool_{graph.manifest_sha256[:16]}_{args.lowlevel_pool_size}_s{LOWLEVEL_POOL_SEED}_{module_sha}"
    features_path, matrices_path = cache_dir / f"{stem}.json", cache_dir / f"{stem}.npz"
    pool = None
    if features_path.is_file():
        pool = json.loads(features_path.read_text())
    if pool is None:
        ids = [int(r[0]) for r in graph.con.execute("SELECT id FROM nodes WHERE stage=? ORDER BY id", (EXPLAIN_STAGE,))]
        rng = np.random.default_rng(LOWLEVEL_POOL_SEED)
        chosen = sorted(rng.choice(ids, min(args.lowlevel_pool_size, len(ids)), replace=False).tolist())
        features, used, frames = [], [], {}
        print(f"Building the low-level background pool from {len(chosen)} random graph patches (cached)…", flush=True)
        for node_id in chosen:
            node = graph.node(node_id)
            thumb = node.get("thumb_path")
            if not thumb or not (source_dir / thumb).is_file():
                continue
            if thumb not in frames:
                frames = {thumb: _rgb_array(source_dir / thumb)}
            model_crop, original_crop, context, box, _ = lowlevel_patch_inputs(
                node, frames[thumb], node.get("source_path"))
            try:
                features.append(ll.extract_patch_features(model_crop, original_crop, context, box))
                used.append(node_id)
            except ValueError:
                continue
        if len(features) < 20:
            return None, f"Only {len(features)} usable background patches; low-level baseline skipped."
        pool = {"node_ids": used, "features": features, "thumb_width": width,
                "graph_manifest_sha256": graph.manifest_sha256, "module_sha256_prefix": module_sha}
        cache_dir.mkdir(parents=True, exist_ok=True)
        dump_json(features_path, pool)
    pool_features = pool["features"]
    if matrices_path.is_file():
        with np.load(matrices_path, allow_pickle=False) as stored:
            matrices = {}
            for key in stored.files:
                family, component = key.split("__", 1)
                matrices.setdefault(family, {})[component] = stored[key]
    else:
        matrices = ll.pool_distance_matrices(pool_features)
        np.savez_compressed(matrices_path, **{f"{f}__{c}": m for f, comps in matrices.items() for c, m in comps.items()})
    return {"module": ll, "pool": pool_features, "pool_node_ids": pool["node_ids"], "matrices": matrices,
            "thresholds": ll.fit_label_thresholds(pool_features), "thumb_width": width,
            "cache": str(features_path)}, None


def lowlevel_for_anchor(state, anchor, matches, frame, outdir, args, manifest):
    """Measured low-level similarity of the Anchor and its matches (the LLM's images)."""
    ll = state["module"]
    labels = ["Anchor", *[f"Match {i}" for i in range(1, len(matches) + 1)]]
    anchor_frame = _thumbnail_like_graph(_rgb_array(outdir / "frame.png"), state["thumb_width"])
    try:
        anchor_original = resolve_anchor_source(args, frame, manifest)
    except (FileNotFoundError, ValueError, KeyError):
        anchor_original = None
    inputs = [lowlevel_patch_inputs(anchor, anchor_frame, anchor_original)]
    for node in matches:
        inputs.append(lowlevel_patch_inputs(node, _rgb_array(outdir / node["frame_file"]), node.get("source_path")))
    features = [ll.extract_patch_features(m, o, c, b) for m, o, c, b, _ in inputs]
    summary = ll.summarize_group_similarity(
        features, state["pool"], alpha=LOWLEVEL_ALPHA, n_groups=LOWLEVEL_NULL_GROUPS,
        thresholds=state["thresholds"], pool_matrices=state["matrices"])
    if hasattr(ll, "describe_group"):
        concise = ll.describe_group(summary, labels)
        statements, paragraph = concise["statements"], concise["paragraph"]
        detailed, geometry = concise["detailed_statements"], concise["boundary_geometry"]
    else:  # older lowlevel_similarity.py: full list, no condensation
        statements = detailed = ll.describe_shared_attributes(summary, labels)
        paragraph, geometry = None, None
    return json_ready({"available": True, "statements": statements, "paragraph": paragraph,
                       "detailed_statements": detailed, "boundary_geometry": geometry, "labels": labels,
                       "attributes": summary["attributes"], "dispersions": summary["dispersions"],
                       "patch_labels": summary["patch_labels"], "group_size": summary["group_size"],
                       "pool_size": summary["pool_size"], "alpha": summary["alpha"],
                       "texture_notes": [note for *_, note in inputs], "method": summary["method"],
                       "pool_cache": state["cache"]})


class QwenDescriber:
    """Local Qwen vision-language inference (Qwen3.5 by default): one independent conversation per anchor.

    Loaded once per run (lazily, after saliency replay has released the GPU).
    The anchor's context crop comes first, then every match's context crop,
    each preceded by its label, then the unchanged prompt. Decoding is greedy
    by default so reruns of a report give the same answer; pass
    --llm-temperature > 0 for the model card's sampling settings."""
    def __init__(self, args, outdir):
        self.args = args
        self.model_id = args.llm_model
        try:
            import torch
            import transformers
            from transformers import AutoProcessor
        except ImportError as error:
            raise RuntimeError(f"The local LLM needs PyTorch and transformers: {error}") from None
        # Qwen3.5 loads through AutoModelForMultimodalLM (model card); older releases
        # through AutoModelForImageTextToText or the Qwen3-VL class.
        model_class = next((getattr(transformers, name) for name in (
            "AutoModelForMultimodalLM", "AutoModelForImageTextToText", "Qwen3VLForConditionalGeneration")
            if hasattr(transformers, name)), None)
        if model_class is None:
            raise RuntimeError(f"transformers {transformers.__version__} cannot load {self.model_id}. Upgrade with "
                               "`pip install -U transformers accelerate`; Qwen3.5 needs a recent release. "
                               "Prepared matches are saved and can be resumed with --describe-only.")
        self.torch = torch
        dtype = {"auto": "auto", "bfloat16": torch.bfloat16, "float16": torch.float16,
                 "float32": torch.float32}[args.llm_dtype]
        kwargs = {"dtype": dtype, "device_map": args.llm_device}
        if args.attn_implementation:
            kwargs["attn_implementation"] = args.attn_implementation
        print(f"Loading {self.model_id} on {args.llm_device} ({args.llm_dtype}"
              f"{', ' + args.attn_implementation if args.attn_implementation else ''})…", flush=True)
        try:
            self.model = model_class.from_pretrained(self.model_id, **kwargs).eval()
        except TypeError:
            # Older transformers releases call the argument torch_dtype.
            kwargs["torch_dtype"] = kwargs.pop("dtype")
            self.model = model_class.from_pretrained(self.model_id, **kwargs).eval()
        except ValueError as error:
            raise RuntimeError(f"transformers {transformers.__version__} does not recognise {self.model_id} ({error}). "
                               "Upgrade with `pip install -U transformers accelerate`.") from None
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.thinking = bool(args.llm_thinking)
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        think_id = tokenizer.convert_tokens_to_ids("<think>") if hasattr(tokenizer, "convert_tokens_to_ids") else None
        unknown = getattr(tokenizer, "unk_token_id", None)
        # Only models with a dedicated <think> token have a thinking mode to switch off.
        self.think_token_id = think_id if isinstance(think_id, int) and think_id >= 0 and think_id != unknown else None
        close_id = tokenizer.convert_tokens_to_ids("</think>") if self.think_token_id is not None else None
        self.think_close_id = close_id if isinstance(close_id, int) and close_id >= 0 and close_id != unknown else None
        sampling = args.llm_temperature > 0
        self.generation = {"max_new_tokens": args.max_new_tokens, "do_sample": sampling}
        if not self.thinking and self.think_token_id is not None:
            # Guard 3: the model can never open a reasoning block during generation.
            self.generation["bad_words_ids"] = [[self.think_token_id]]
        if sampling:
            # Qwen model-card settings for non-thinking (instruct) use.
            self.generation.update(temperature=args.llm_temperature, top_p=0.8, top_k=20, repetition_penalty=1.0)
        self.metadata = {"provider": "qwen_local", "model_id": self.model_id, "backend": "transformers",
            "model_class": model_class.__name__, "thinking": self.thinking,
            "thinking_guards": ([] if self.thinking else
                                ["enable_thinking=False in the chat template",
                                 "assistant turn starts with an empty closed <think></think> block"]
                                + (["<think> token banned during generation"] if self.think_token_id is not None else [])),
            "transformers_version": transformers.__version__,
            "dtype": args.llm_dtype, "device_map": args.llm_device,
            "attn_implementation": args.attn_implementation or "default",
            "max_new_tokens": args.max_new_tokens,
            "decoding": "greedy" if not sampling else "sampling (top_p 0.8, top_k 20)",
            "temperature": args.llm_temperature if sampling else None,
            "anchor_in_prompt": True, "saliency_labels_in_prompt": False,
            "image_input": "anchor context crop first, followed by every retrieved match context crop; original patch boxed in red",
            "image_context_mode": API_CONTEXT_MODE,
            "context_padding_fraction_per_side": API_CONTEXT_PADDING,
            "context_box_color": "red", "context_box_width_pixels": API_CONTEXT_BOX_WIDTH,
            "api_image_max_side": int(args.api_image_max_side),
            "queries_per_anchor": 1, "independent_conversations": True}

    def _messages(self, paths, prompt):
        """One user turn: label + image per patch (anchor first), then the prompt."""
        content, image_stats = [], []
        for number, path in enumerate(paths):
            with Image.open(path) as source:
                image = source.convert("RGB")
            original = image.size
            if max(image.size) > self.args.api_image_max_side:
                scale = self.args.api_image_max_side / float(max(image.size))
                resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.LANCZOS)
                image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), resample)
            content += [{"type": "text", "text": "ANCHOR PATCH:" if number == 0 else f"Match {number}:"},
                        {"type": "image", "image": image}]
            image_stats.append({"path": str(path), "original_size": list(original),
                                "transmitted_size": list(image.size), "resized": image.size != original})
        content.append({"type": "text", "text": prompt})
        return [{"role": "user", "content": content}], image_stats

    def _render(self, messages):
        """Chat-template text with thinking switched off, and how it was switched off.

        Guard 1: enable_thinking=False for the Qwen3/Qwen3.5 templates (Qwen3.5 thinks by
        default). Guard 2: whatever the template did, the assistant turn must start with
        an EMPTY, closed <think></think> block, Qwen's own non-thinking format; it is
        closed or inserted here if the template left reasoning open or absent.
        Guard 3 (generation): the <think> token is banned (see __init__)."""
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=self.thinking)
        if self.thinking or self.think_token_id is None:
            return text, "thinking requested" if self.thinking else "model has no thinking mode"
        start = text.rfind("<|im_start|>assistant")
        turn = text[start:] if start >= 0 else text[-200:]
        if "<think>" in turn and "</think>" in turn:
            return text, "chat template (empty think block)"
        if "<think>" in turn:
            return text.rstrip() + "\n\n</think>\n\n", "forced: closed the template's open think block"
        return text + "<think>\n\n</think>\n\n", "forced: inserted an empty think block"

    def describe(self, paths, prompt):
        if len(paths)-1 < self.args.min_group_size:
            raise ValueError(f"At least {self.args.min_group_size} retrieved matches are required in addition to the anchor.")
        messages, image_stats = self._messages(paths, prompt)
        print(f"LLM input: {len(paths)} images (anchor first, then {len(paths)-1} matches); "
              f"longest side ≤ {self.args.api_image_max_side}px.", flush=True)
        text, thinking_control = self._render(messages)
        images = [item["image"] for item in messages[0]["content"] if item["type"] == "image"]
        inputs = self.processor(text=[text], images=images, return_tensors="pt").to(self.model.device)
        started = time.monotonic()
        try:
            with self.torch.inference_mode():
                output = self.model.generate(**inputs, **self.generation)
        except self.torch.cuda.OutOfMemoryError:
            self.torch.cuda.empty_cache()
            raise RuntimeError("The LLM ran out of GPU memory. Progress is saved; lower --api-image-max-side or "
                               "--query-patch-count, use --attn-implementation flash_attention_2, or pick a larger GPU "
                               "with --llm-device.") from None
        prompt_length = int(inputs["input_ids"].shape[1])
        generated = output[0, prompt_length:]
        # Split on token IDs, not text: some tokenizers drop <think>/</think> when decoding.
        ids = [int(t) for t in generated.tolist()] if hasattr(generated, "tolist") else [int(t) for t in generated]
        decode = lambda part: self.processor.decode(part, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        thought = None
        if self.think_close_id is not None and self.think_close_id in ids:
            cut = len(ids) - 1 - ids[::-1].index(self.think_close_id)
            thought, raw = decode(ids[:cut]).replace("<think>", "").strip(), decode(ids[cut + 1:])
        elif self.think_token_id is not None and self.think_token_id in ids:
            thought, raw = decode(ids).replace("<think>", "").strip(), ""   # reasoning never finished
        else:
            raw = decode(ids)
            if "</think>" in raw:   # tokenizer without dedicated think tokens
                thought, raw = raw.rsplit("</think>", 1)
                thought = thought.replace("<think>", "").strip()
        if thought and not self.thinking:
            print("WARNING: the model produced reasoning although thinking is off; it was removed from the answer "
                  "and saved as thinking_text.", flush=True)
        text = raw.strip()
        if not text:
            raise RuntimeError("The LLM returned no answer text" + (" (only reasoning; the token budget ran out)"
                               if thought else "") + ". Increase --max-new-tokens if needed and resume.")
        count = int(generated.shape[0])
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        truncated = count >= self.args.max_new_tokens and int(generated[-1]) not in eos
        return {"status": "complete", "text": text, "prompt_mode": "local_single_anchor_all_matches",
            "response_model": self.model_id, "input_tokens": prompt_length, "generated_tokens": count,
            "thinking_text": thought, "thinking_control": thinking_control,
            "thinking_detected": bool(thought) and not self.thinking,
            "finish_reason": "MAX_TOKENS" if truncated else "STOP", "possibly_truncated": truncated,
            "generation_seconds": round(time.monotonic() - started, 2),
            "image_payload": {"image_count": len(paths), "images": image_stats}}


def query_status_text(query, minimum):
    if query["status"] == "skipped_empty":
        return "No retrieved matches; anchor query skipped."
    if query["status"] == "skipped_small_group":
        return f"Only {len(query['node_ids'])} retrieved matches; at least {minimum} required in addition to the anchor. Query skipped."
    return query.get("text") or query.get("error") or "Pending LLM inference."


PATTERN_FIELDS = (
    "Description of each patch", "Description of the common visual pattern",
    "Semantic similarity", "Measured similarities used",
    "Visual pattern title", "Supporting patches", "Non-supporting patches",
)


def extract_pattern_analysis(text, match_count):
    """Normalize JSON or the legacy JSON-like answer without executing model text.

    Match indices always refer to the original request, even after UI filtering.
    The anchor has index 0 and its own explicit label. Missing membership is
    unknown, never silently inferred from predicted saliency or a missing list.
    """
    labels = ["Anchor", *[f"Match {i}" for i in range(1, match_count + 1)]]
    decoder = json.JSONDecoder()
    source = text.strip() if isinstance(text, str) else ""
    if source.startswith("```"):
        source = re.sub(r"^```(?:json)?\s*", "", source, flags=re.I)
        source = re.sub(r"\s*```$", "", source)
    fields, warnings = {}, []
    if isinstance(text, dict):
        fields = text
    else:
        try:
            value = json.loads(source)
            if isinstance(value, dict):
                fields = value
        except (ValueError, TypeError):
            pass
    if not fields:
        # Older answers omit outer braces/commas between top-level properties.
        # Decode each known property independently; no eval or code execution.
        keys = "|".join(map(re.escape, (*PATTERN_FIELDS, "Unsupporting patches")))
        headers = list(re.finditer(
            rf'''(?im)^\s*\**["']?({keys})["']?\**\s*:\s*''', source))
        for i, header in enumerate(headers):
            fragment = source[header.end():headers[i+1].start() if i+1 < len(headers) else len(source)].strip()
            try:
                fields[header[1]] = decoder.raw_decode(fragment)[0]
            except ValueError:
                # Plain prose remains readable; incomplete JSON stays explicit.
                if fragment and fragment[0] not in '[{"':
                    fields[header[1]] = fragment.rstrip(",\n ")
        if fields:
            warnings.append("Fields recovered from a legacy response format.")

    def label_of(value):
        if not isinstance(value, (str, int)) or isinstance(value, bool):
            return None
        value = str(value).strip()
        if value.lower() == "anchor":
            return "Anchor"
        match = re.fullmatch(r"(?:match\s*)?(\d+)", value, flags=re.I)
        if match and 1 <= int(match[1]) <= match_count:
            return f"Match {int(match[1])}"
        return None

    def membership(value):
        if value is None:
            return None
        if isinstance(value, str):
            # Reasons after ':' can mention other labels; do not count those.
            prefix = value.split(":", 1)[0].strip()
            if prefix.lower().strip(". ") in ("none", "no patches", "n/a", "[]", ""):
                return []
            values = re.findall(r"\bAnchor\b|\bMatch\s*\d+\b", prefix, flags=re.I)
            if not values:
                warnings.append("A support list could not be interpreted.")
                return None
        elif isinstance(value, list):
            values = value
        else:
            return None
        result = []
        for item in values:
            label = label_of(item)
            if label is None:
                warnings.append("An unrecognized patch label was ignored.")
            elif label not in result:
                result.append(label)
        return [label for label in labels if label in result]

    supporting = membership(fields.get("Supporting patches"))
    nonsupporting = membership(fields.get("Non-supporting patches", fields.get("Unsupporting patches")))
    conflicts = set(supporting or []) & set(nonsupporting or [])
    if conflicts:
        warnings.append("Conflicting support labels are shown as unknown and excluded from counts.")
        supporting = [label for label in supporting if label not in conflicts]
        nonsupporting = [label for label in nonsupporting if label not in conflicts]

    descriptions = {}
    raw = fields.get("Description of each patch")
    groups = raw if isinstance(raw, list) else [raw] if isinstance(raw, dict) else []
    for group in groups:
        if isinstance(group, dict):
            for label, details in group.items():
                canonical = label_of(label)
                if canonical and isinstance(details, dict):
                    descriptions[canonical] = details
    # Also recover complete individual descriptions if an old list was truncated
    # or used List(...) instead of valid JSON brackets.
    if not descriptions:
        for header in re.finditer(r'''["'](Anchor|Match\s*\d+)["']\s*:\s*''', source, re.I):
            try:
                details = decoder.raw_decode(source[header.end():])[0]
            except ValueError:
                continue
            label = label_of(header[1])
            if label and isinstance(details, dict):
                descriptions[label] = details

    def as_text(value):
        return value.strip() if isinstance(value, str) and value.strip() else None

    patches = []
    for index, label in enumerate(labels):
        details = descriptions.get(label, {})
        support = ("supporting" if label in (supporting or []) else
                   "non-supporting" if label in (nonsupporting or []) else "unknown")
        patches.append({"index": index, "label": label, "support": support,
            "semantic_object_or_part": as_text(
                details.get("Semantic object or part (inside patch)",
                            details.get("Semantic object or part"))),
            "nearby_objects_outside_patch": as_text(details.get("Nearby objects (outside patch)")),
            "color": as_text(details.get("Color")),
            "texture": as_text(details.get("Texture")),
            "structural_or_geometric_description": as_text(details.get("Structural or geometric description"))})
    unknown = [p["label"] for p in patches if p["support"] == "unknown"]
    if fields and unknown:
        warnings.append("Support status was not available for: " + ", ".join(unknown) + ".")
    used = fields.get("Measured similarities used")
    return {"schema_version": 2, "available": bool(fields or descriptions),
        "semantic_similarity": as_text(fields.get("Semantic similarity")),
        "measured_similarities_used": [str(x) for x in used] if isinstance(used, list) else [],
        "title": as_text(fields.get("Visual pattern title")),
        "description": as_text(fields.get("Description of the common visual pattern")),
        "supporting_patches": supporting, "supporting_count": None if supporting is None else len(supporting),
        "nonsupporting_patches": nonsupporting,
        "nonsupporting_count": None if nonsupporting is None else len(nonsupporting),
        "unknown_patches": unknown, "patches": patches, "warnings": list(dict.fromkeys(warnings))}


# Equations and symbols of the "How the stage-4 gate is computed" section, typeset with LaTeX (Computer Modern)
# and stored as outlines, so viewing needs neither LaTeX nor a network. zlib + base64 of
# {key: [width pt, height pt, svg, alt text]}. The LaTeX source of each equation is in explanation_flow_chart.EQUATIONS.
GATE_MATH = (
    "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"
)


# Outline of the subscript "3" (Computer Modern, same size and scale as the "4" of G_4 in
# GATE_MATH eq4), so the stage-3 report shows G_3 without re-typesetting the equation.
GATE_MATH_SUB4_GLYPH = "g1_0"
GATE_MATH_SUB3_PATH = 'M 1.79 -2.19 C 2.3 -2.19 2.67 -1.83 2.67 -1.13 C 2.67 -0.32 2.19 -0.07 1.82 -0.07 C 1.56 -0.07 0.97 -0.15 0.7 -0.54 C 1.01 -0.54 1.09 -0.76 1.09 -0.91 C 1.09 -1.12 0.92 -1.26 0.72 -1.26 C 0.54 -1.26 0.35 -1.14 0.35 -0.88 C 0.35 -0.26 1.03 0.13 1.82 0.13 C 2.73 0.13 3.36 -0.48 3.36 -1.13 C 3.36 -1.64 2.95 -2.16 2.23 -2.3 C 2.91 -2.55 3.16 -3.04 3.16 -3.45 C 3.16 -3.96 2.57 -4.34 1.83 -4.34 C 1.12 -4.34 0.56 -3.99 0.56 -3.46 C 0.56 -3.24 0.7 -3.13 0.9 -3.13 C 1.1 -3.13 1.23 -3.27 1.23 -3.45 C 1.23 -3.64 1.1 -3.79 0.9 -3.8 C 1.13 -4.08 1.57 -4.15 1.82 -4.15 C 2.11 -4.15 2.52 -4.01 2.52 -3.45 C 2.52 -3.17 2.44 -2.86 2.26 -2.67 C 2.05 -2.42 1.86 -2.41 1.54 -2.38 C 1.38 -2.36 1.36 -2.36 1.34 -2.36 C 1.32 -2.36 1.26 -2.35 1.26 -2.27 C 1.26 -2.19 1.32 -2.19 1.44 -2.19 Z M 1.79 -2.19'


def gate_math_json(stage=None):
    """GATE_MATH as JavaScript-safe JSON; for stage 3, eq4 reads G_3."""
    data = zlib.decompress(base64.b64decode(GATE_MATH)).decode()
    if stage_number(stage) == "3":
        math_ = json.loads(data)
        width, height, svg, alt = math_["eq4"]
        svg, swapped = re.subn(r'(<g id="' + GATE_MATH_SUB4_GLYPH + r'"><path d=")[^"]*(")',
                               lambda m: m.group(1) + GATE_MATH_SUB3_PATH + m.group(2), svg, count=1)
        if swapped:
            math_["eq4"] = [width, height, svg, alt.replace("G_4", "G_3")]
        data = json.dumps(math_)
    return data.replace("<", "\\u003c")


REPORT_HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Explanation Report</title>
<style>
:root{color-scheme:light;--ink:#172b3c;--muted:#657382;--line:#dce3e8;--paper:#fff;--bg:#f3f5f6;--well:#e9edf0;--accent:#1f5fa8;--accent-soft:#e8f0f9;--temporal:#b85a08;--temporal-soft:#fcefe2;--position:#2f7d3b;--warm:#e3a144;--shadow:0 8px 28px #172b3c0a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
button,select{font:inherit;color:inherit}button{cursor:pointer}button:disabled{cursor:default;opacity:.4}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #359eac;outline-offset:2px}[hidden]{display:none!important}
.page{max-width:1700px;margin:0 auto;padding:26px 30px 48px}.eyebrow{text-transform:uppercase;letter-spacing:.16em;font-size:10px;font-weight:750;color:var(--accent);margin:0}
header{display:flex;justify-content:space-between;gap:24px;align-items:center;margin-bottom:20px}h1{font-size:28px;letter-spacing:-.035em;line-height:1.2;margin:5px 0 6px;font-weight:650}h2{font-size:16px;letter-spacing:-.015em;margin:0}h3{font-size:13px;margin:0;font-weight:650}p{margin:0}.muted{color:var(--muted)}.subline{font-size:13px}
.status-badge{display:inline-flex;align-items:center;gap:7px;border:1px solid var(--line);border-radius:20px;background:white;padding:6px 11px;font-size:11px;white-space:nowrap}.status-dot{width:6px;height:6px;border-radius:50%;background:var(--accent)}.top-meta{display:flex;flex-direction:column;align-items:flex-end;gap:8px}.card-note{font-size:11px;color:var(--muted)}
.card{background:var(--paper);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow);overflow:hidden;min-width:0}.card-head{padding:12px 16px;display:flex;align-items:center;justify-content:space-between;gap:10px}.card-title{font-size:13px;font-weight:650}
.error-banner,.notice{padding:11px 15px;border:1px solid #edcfb2;border-radius:8px;color:#8d5329;background:#fff7ef;margin-bottom:16px;font-size:12px;overflow-wrap:anywhere}
/* top row */
.top-row{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr) minmax(220px,.55fr);gap:18px;align-items:stretch}
.paired{display:grid;grid-template-columns:1fr 1fr;gap:12px}.frame-card .card-head{padding:10px 12px}.viewport{position:relative;aspect-ratio:var(--frame-ratio,16/9);background:#111820;overflow:hidden}.viewport>img{display:block;width:100%;height:100%;object-fit:fill}
.card-foot{padding:8px 12px;display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:10px;color:var(--muted)}.legend-key{display:inline-block;width:9px;height:9px;border:1.5px solid var(--warm);vertical-align:-1px;margin-right:5px}.scale{display:flex;align-items:center;gap:6px}.scale-ramp{height:6px;width:70px;background:linear-gradient(90deg,#00007f,#0000ff,#00ffff,#00ff00,#ffff00,#ff0000,#7f0000);border-radius:2px}
.patch-box{position:absolute;border:1.5px solid #ffbf58;background:#ffc5670b;padding:0;min-width:0;transition:background .15s,border .15s;z-index:1}.patch-box>span{position:absolute;top:0;left:0;background:#ffbf58;color:#202d35;font-size:9px;font-weight:800;line-height:1.4;padding:1px 4px;pointer-events:none}.patch-box:hover,.patch-box.is-hover{background:#ffd27335;border-color:white;z-index:3}.patch-box.is-active{border:2px solid #5bfff0;background:#5bfff027;z-index:2;box-shadow:0 0 0 1px #103e3b}.patch-box.is-active>span{background:#5bfff0}.map-empty{height:100%;display:grid;place-items:center;padding:20px;color:#b3bfcc;text-align:center;font-size:12px}
.panel-well{background:var(--well);border-radius:12px;padding:14px 16px;min-width:0}.panel-well>.head{display:flex;justify-content:space-between;align-items:baseline;gap:10px;margin-bottom:10px}.panel-well>.head p{font-size:11px;color:var(--muted)}
.anchor-strip{display:flex;gap:10px;overflow-x:auto;padding:2px 2px 8px;scroll-snap-type:x proximity}.anchor-card{flex:0 0 128px;scroll-snap-align:start;background:white;border:1px solid var(--line);padding:8px;border-radius:10px;text-align:left;transition:background .15s,border .15s}.anchor-card:hover,.anchor-card.is-hover{border-color:#7da4a1;background:#f6fbfa}.anchor-card.is-active{border:2px solid var(--accent);padding:7px;background:#f0f8f6}.anchor-card img{display:block;width:100%;height:72px;object-fit:cover;background:#edf0f2;border-radius:5px;margin-bottom:7px}.anchor-title{display:flex;justify-content:space-between;gap:5px;align-items:center;font-size:12px;font-weight:700}.anchor-score{font-size:10px;color:var(--accent);font-weight:650}.anchor-card small{display:block;margin-top:2px;font-size:10px;color:var(--muted)}
.topk{padding:14px 16px}.topk h2{font-size:17px;margin-bottom:12px}.topk-group{margin-bottom:14px}.topk-group h3{font-size:10px;text-transform:uppercase;letter-spacing:.1em;color:var(--muted);margin-bottom:7px;font-weight:700}.pill-row{display:flex;flex-wrap:wrap;gap:8px}
.proto-chip{display:inline-flex;flex-direction:column;align-items:center;min-width:56px;padding:7px 10px 5px;border-radius:8px;border:1.5px solid #c6d6e8;background:#f4f8fc;color:#1f5fa8;font-size:19px;font-weight:700;line-height:1.1;font-variant-numeric:tabular-nums}.proto-chip small{font-size:9px;font-weight:550;color:var(--muted);margin-top:3px}.proto-chip.temporal{border-color:#efd0b3;background:#fef8f2;color:#a04e07}.proto-chip.selected{background:var(--accent);border-color:var(--accent);color:white}.proto-chip.temporal.selected{background:var(--temporal);border-color:var(--temporal)}.proto-chip.selected small{color:#ffffffc8}.topk-note{font-size:10px;color:var(--muted);line-height:1.5}
.selection-prompt{margin-top:16px;border:1px dashed #bdccd2;border-radius:10px;padding:22px;text-align:center;color:var(--muted);background:#ffffff66;font-size:13px}
/* detail */
.detail{margin-top:18px;display:grid;grid-template-columns:minmax(0,2fr) minmax(0,1fr);grid-template-areas:"head head" "explain explain" "vevidence vpattern" "tevidence tpattern" "weights weights";gap:16px;scroll-margin-top:16px}
.visual-evidence{grid-area:vevidence}.temporal-evidence{grid-area:tevidence}#visual-pattern{grid-area:vpattern}#temporal-pattern{grid-area:tpattern}
.detail-header{grid-area:head;display:flex;align-items:center;justify-content:space-between;gap:18px;padding:12px 16px}.detail-ident{display:flex;align-items:center;gap:12px;min-width:0}.detail-ident img{width:46px;height:46px;object-fit:cover;background:#eef1f3;border-radius:6px}.detail-ident p{font-size:11px;color:var(--muted);margin-top:2px}.controls{display:flex;align-items:center;gap:7px}.btn{border:1px solid var(--line);background:white;border-radius:7px;min-height:30px;padding:4px 10px;font-size:12px}.btn:hover:not(:disabled){background:#f3f7f7;border-color:#a5bcbb}

.evidence-head{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:12px 14px 4px}.evidence-head p{font-size:10px;color:var(--muted)}.evidence-head select{font-size:11px;padding:4px 7px;border:1px solid var(--line);background:white;border-radius:6px}
.badge{display:inline-flex;align-items:center;gap:5px;font-size:10px;font-weight:700;border-radius:5px;padding:2px 7px;background:var(--accent-soft);color:var(--accent)}.badge.temporal{background:var(--temporal-soft);color:var(--temporal)}
.card-row{display:grid;grid-auto-flow:column;grid-auto-columns:minmax(118px,150px);justify-content:start;gap:9px;overflow-x:auto;padding:10px 14px 14px}
.mcard{border:1px solid var(--line);border-radius:8px;background:white;min-width:0;overflow:hidden;display:flex;flex-direction:column}.mcard.anchor{border-color:#86a9d0;box-shadow:inset 0 3px 0 var(--accent)}.temporal-evidence .mcard.anchor{border-color:#e0a878;box-shadow:inset 0 3px 0 var(--temporal)}
.mhead{display:flex;justify-content:space-between;gap:4px;padding:6px 7px;font-size:10px;font-weight:650;align-items:center}.tag{font-size:8px;font-weight:600;color:#687583;background:#eef1f4;border-radius:4px;padding:1px 4px}.tag.salient{color:#146b67;background:#e2f1ed}
.mcrop{display:block;width:100%;aspect-ratio:1;object-fit:cover;background:#edf0f2}.context{position:relative;margin:5px 5px 0;background:#111820;border-radius:3px;overflow:hidden}.context>img{display:block;width:100%;height:auto}.context-box{position:absolute;border:1.5px solid #ffc264}
.clip{display:block;width:100%;background-color:#edf0f2;background-repeat:no-repeat;background-position:100% 0}
.vtabs{display:flex;gap:4px;padding:3px;background:var(--well);border-radius:9px;flex-wrap:wrap}.vtab{border:0;background:transparent;border-radius:7px;padding:5px 11px;font-size:12px;font-weight:650;color:var(--muted);display:flex;flex-direction:column;align-items:center;line-height:1.15;min-width:64px}.vtab small{font-size:9.5px;font-weight:550;opacity:.85}.vtab:hover:not(.is-active){background:#ffffffa6;color:var(--ink)}.vtab.is-active{background:white;color:var(--accent);box-shadow:0 1px 3px #172b3c24}
.proto-chip.clickable{cursor:pointer}.proto-chip.clickable:hover:not(.selected){border-color:var(--accent)}
.play-btn{font-weight:650;color:var(--temporal);border-color:#efd0b3;white-space:nowrap}.play-btn:hover:not(:disabled){background:var(--temporal-soft);border-color:#e0a878}
.speedbar{position:relative;margin:4px 0 4px}.sb-ramp{height:8px;border-radius:2px;border:1px solid #d3d9df}.sb-marker{position:absolute;top:9px;width:0;height:0;border-left:5px solid transparent;border-right:5px solid transparent;border-bottom:7px solid #172b3c;transform:translateX(-50%)}.sb-ends{display:flex;justify-content:space-between;font-size:8.5px;color:#8a97a5;margin-top:9px}.sb-label{font-size:9px;text-transform:uppercase;letter-spacing:.07em;font-weight:650;color:var(--muted)}
.motion-pair{display:grid;grid-template-columns:1fr 1fr;gap:2px;padding:2px 4px;background:white}.motion-pair img{display:block;width:100%;aspect-ratio:1;object-fit:contain;min-width:0}
.mcap{padding:6px 7px 7px;font-size:10px;line-height:1.55;color:var(--muted);overflow-wrap:anywhere}.mcap strong{display:block;color:#2d4556;font-weight:650;font-size:11px}
.support{display:inline-block;margin-top:4px;font-size:9px;font-weight:650;border-radius:4px;padding:1px 5px;background:#f2f4f6;color:#52616d}.support.supporting{color:#1c6656;background:#e9f6ef}.support.non-supporting{color:#85552f;background:#fff3e8}
details.more{border-top:1px solid var(--line);font-size:10px;margin-top:auto}details.more summary{cursor:pointer;padding:5px 7px;color:var(--muted)}details.more dl{margin:0;padding:0 7px 7px}details.more dt{font-weight:650;color:var(--muted);margin-top:6px}details.more dd{margin:1px 0 0;line-height:1.5;color:var(--ink)}.charts{display:grid;grid-template-columns:3fr 1fr;gap:3px;padding:0 5px 6px}.charts img{width:100%;display:block}
.empty{padding:18px 14px;color:var(--muted);font-size:12px}.card-row:has(>.empty){display:block}
/* patterns */

.pattern-box{background:white;border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow);padding:14px 16px;min-width:0;align-self:stretch}.pattern-box h3{font-size:12px;letter-spacing:.02em;margin-bottom:10px;display:flex;justify-content:space-between;align-items:center;gap:8px}
.pattern-title{font-size:18px;font-weight:680;line-height:1.35;color:#174942;margin:8px 0 6px}.pattern-desc{font-size:13px;line-height:1.7;color:#2d4253;white-space:pre-wrap}.measured{margin-top:12px;border-top:1px solid #edf0f2;padding-top:10px}.measured h4{margin:0 0 6px;font-size:10px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}.measured ul{margin:0;padding-left:16px;font-size:12px;line-height:1.6;color:#2d4253}.measured li{margin-bottom:3px}.support-line{display:flex;flex-wrap:wrap;gap:4px;align-items:center;margin-top:12px;font-size:11px;color:var(--muted)}.chip{font-size:10px;padding:1px 6px;border-radius:4px;background:#eef3f2;border:1px solid #d6e2df;color:#2a5149}
.metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:8px}.metric{border:1px solid #e3e8ec;border-radius:8px;padding:9px 10px;background:#fbfcfd}.metric .label{font-size:10px;text-transform:uppercase;letter-spacing:.07em;color:var(--muted);font-weight:650}.metric .value{font-size:20px;font-weight:700;font-variant-numeric:tabular-nums;line-height:1.25;margin-top:3px;display:flex;align-items:center;gap:6px}.metric .value small{font-size:11px;font-weight:500;color:var(--muted)}.metric .sub{font-size:10px;color:var(--muted)}
.meter{height:6px;background:#e7ecef;border-radius:3px;overflow:hidden;margin-top:6px}.meter>span{display:block;height:100%;background:#64748b}
.mini-rose{display:flex;justify-content:center;margin-top:6px}.mini-rose svg{width:84px;height:84px}
.weights{grid-area:weights;padding:14px 16px;display:flex;align-items:center;gap:14px;flex-wrap:wrap}.weights h3{font-size:12px}.wbar{flex:1 1 300px;display:flex;height:26px;border-radius:6px;overflow:hidden;background:#dfe5e9}.wbar span{display:flex;align-items:center;justify-content:center;color:white;font-size:11px;font-weight:650;white-space:nowrap;overflow:hidden;min-width:0}.wlegend{display:flex;gap:12px;font-size:11px;color:var(--muted)}.wlegend .gate-note{color:var(--ink,#1f2a33);font-weight:600}.wlegend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:4px;vertical-align:-1px}
/* level-1 figure */
.explain-body:has(>.fx){display:block;padding:20px 22px}.fx{--fx-visual:#1f5fa8;--fx-temporal:#b85a08;--fx-position:#2f7d3b;font-size:14px;line-height:1.45;color:#1b1e24}
.fx-headline{font-size:24px;line-height:1.3;font-weight:650;letter-spacing:-.015em;max-width:980px;margin:0 0 16px;text-wrap:pretty}.fx-caution{background:#fdf0d5;color:#6f4700;border-radius:8px;padding:9px 12px;margin:0 0 16px;max-width:980px}
.fx-main{position:relative;display:grid;grid-template-columns:minmax(0,1.62fr) minmax(330px,1fr);gap:20px 64px;align-items:start}.fx-links{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:visible;z-index:2}
.fx-frame{position:relative;line-height:0}.fx-frame img{display:block;width:100%;aspect-ratio:var(--fx-ratio);object-fit:fill;border-radius:6px}.fx-frame svg{position:absolute;inset:0;width:100%;height:100%;border-radius:6px}
.fx-key{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px 20px;margin-top:14px}.fx-key span{display:flex;gap:9px;align-items:center;min-width:0}.fx-key svg{flex:none}.fx-muted{color:#535a66;font-size:13px}.fx-key+.fx-muted{margin-top:12px;max-width:600px}
.fx-cards{display:flex;flex-direction:column;gap:12px}.fx-card{border:2px solid var(--shade);border-radius:8px;background:white;padding:11px 14px;display:flex;flex-direction:column;gap:9px}.fx-card-head{display:flex;justify-content:space-between;gap:12px;align-items:baseline}.fx-card-head h3{font-size:16px;line-height:1.3;font-weight:650}.fx-card-head small{font-size:12.5px;font-weight:650;color:var(--src);white-space:nowrap}
.fx-row{display:flex;align-items:center;gap:6px;min-width:0}.fx-row>.fx-tile{flex:1 1 0;max-width:92px}.fx-row:has(>p)>.fx-tile{flex:0 0 72px}.fx-row>p{flex:1;margin-left:6px}.fx-like{flex:0 0 54px;text-align:center;font-size:13px;line-height:1.2;font-weight:650;color:var(--src)}.fx-like svg{display:block;margin:2px auto 0}
.fx-tile{position:relative;overflow:hidden;border-radius:4px;background:#e9edf0;min-width:0}.fx-tile>img{position:absolute;max-width:none}.fx-tile>i{position:absolute;border:2px solid #fff;outline:1.5px solid var(--src);box-sizing:border-box}.fx-tile>.fx-arrow{position:absolute;inset:0;width:100%;height:100%}.fx-tile.fx-clip{background-repeat:no-repeat}
.fx-bar{display:flex;align-items:center;gap:12px}.fx-bar>div{flex:1;height:13px;border-radius:3px;background:#e6e8ec;overflow:hidden}.fx-bar>div>span{display:block;height:100%;background:var(--shade)}.fx-bar>b{width:38px;text-align:right;font-size:15px;font-weight:650;font-variant-numeric:tabular-nums}.fx-rest{padding:0 16px}
.fx-link{align-self:flex-start;border:0;background:none;padding:0;font-size:12.5px;text-decoration:underline;text-underline-offset:2px;color:var(--src)}.fx-prior{display:flex;gap:12px;align-items:center}.fx-prior>.fx-frame{flex:0 0 130px}
.fx-lower{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(0,1fr);gap:22px 48px;border-top:1px solid #cfd3da;margin-top:22px;padding-top:18px}.fx-lower h3{font-size:17px;line-height:1.35;margin-bottom:10px}.fx-pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}.fx-pair figure{margin:0;min-width:0;display:flex;flex-direction:column;justify-content:flex-end}.fx-pair figcaption{font-weight:650;margin-bottom:5px}.fx-lower p{margin-top:9px}
.fx-scale{display:flex;align-items:center;gap:9px;margin-top:9px}.fx-scale i{width:140px;height:9px;border-radius:2px;background:linear-gradient(90deg,#f5f1fa,#c9b3e2,#8a5fc0,#4a2186)}.fx-where{display:flex;gap:14px;align-items:center;margin-top:11px}.fx-where>.fx-frame{flex:0 0 42%}.fx-where p{margin:0}
.fx-note{margin-top:16px}.fx-details{border-top:1px solid #cfd3da;margin-top:18px;padding-top:12px}.fx-details>summary{cursor:pointer;font-size:14px;font-weight:650;padding:4px 0}.fx-details>summary small{font-weight:400;color:#535a66;font-size:13px;margin-left:6px}.fx-details[open]>summary{margin-bottom:14px}
@media screen and (max-width:1100px){.fx-main{gap:20px 36px}}@media screen and (max-width:900px){.fx-main,.fx-lower{grid-template-columns:minmax(0,1fr)}.fx-links{display:none}.fx-headline{font-size:20px}}@media screen and (max-width:520px){.fx-key{grid-template-columns:1fr}}
/* how the gate is computed (level 2) */
.gx{--v:#1f5fa8;--t:#b85a08;--p:#2f7d3b;font-size:14px;line-height:1.4;color:#1b1e24}.gx-next{font-size:20px;line-height:1.3;font-weight:650;color:#1b1e24;border-top:1px solid #cfd3da;margin:22px 0 12px;padding-top:16px}.gx h3{font-size:20px;line-height:1.3;margin:0 0 3px}.gx h4{margin:0;font-size:16px;line-height:1.3;font-weight:650;color:#1b1e24;text-transform:none;letter-spacing:0}.gx p{margin:0}.gx .gx-mut{color:#535a66;font-size:13px}
.gx-steps,.gx-sum{display:grid;gap:14px;margin-top:14px}.gx-steps{grid-template-columns:repeat(3,minmax(0,1fr))}.gx-sum{grid-template-columns:minmax(0,2fr) minmax(0,1fr)}.gx-card{background:white;border:1px solid #cfd3da;border-radius:8px;padding:13px 15px;display:flex;flex-direction:column;gap:10px;min-width:0}.gx-eq{margin-top:auto;border-top:1px solid #e3e6ea;padding-top:11px;min-height:58px;display:flex;align-items:center;justify-content:center}.gx-eq img{max-width:100%;object-fit:contain}
.gx-m{display:inline-block;vertical-align:middle;margin:0 1px}.gx-ing{display:flex;align-items:center;gap:10px;background:#f3f5f7;border-radius:6px;padding:11px 10px}.gx-ing>span:first-child{width:32px;text-align:center;flex:none}.gx-ing>span:nth-child(2){flex:1}.gx-ing svg{flex:none}
.gx-maps{display:flex;justify-content:space-between;gap:8px}.gx-maps>div:first-child{flex:1;display:flex;flex-direction:column;gap:7px;min-width:0}.gx-map{display:flex;align-items:center;gap:8px}.gx-map .fx-frame{flex:0 0 96px}.gx-map>div:last-child{min-width:0}.gx-map b{display:block;font-weight:650;line-height:1.2;color:var(--c)}.gx-soft{flex:0 0 88px;display:flex;flex-direction:column;gap:7px}.gx-soft b{display:block;font-size:12px;line-height:16px;font-weight:650;white-space:nowrap}.gx-bars{display:flex;justify-content:center;align-items:flex-end;gap:7px;height:34px;border-bottom:2px solid #9aa2ad}.gx-bars i{width:11px;background:#9aa2ad;border-radius:2px 2px 0 0}.gx-bars i:first-child{background:#16181d}.gx-abc{display:flex;justify-content:center;gap:7px;font-size:11.5px;line-height:14px;text-align:center}.gx-abc span{width:11px}
.gx-wbar,.gx-gbar{display:flex;border-radius:5px;overflow:hidden;color:white;font-weight:650}.gx-wbar{height:38px;background:#e6e8ec}.gx-wbar span,.gx-gbar span{display:flex;align-items:center;justify-content:center;min-width:0;overflow:hidden;background:var(--c)}.gx-w{display:flex;align-items:center;gap:9px}.gx-w i{width:11px;height:11px;border-radius:2px;background:var(--c);flex:none}.gx-w>span:nth-child(2){width:46px;flex:none}.gx-w>span:nth-child(3){flex:1}.gx-w b{font-weight:650;font-variant-numeric:tabular-nums}
.gx-head{display:flex;justify-content:space-between;align-items:center;gap:8px 18px;flex-wrap:wrap}.gx-head img{max-width:100%;object-fit:contain}.gx-terms{display:flex;gap:7px;align-items:stretch}.gx-terms>i{align-self:center;font-style:normal;font-size:19px;font-weight:650}.gx-term{flex:1 1 0;min-width:0;background:#f3f5f7;border-radius:6px;padding:10px}.gx-term>b{display:block;color:var(--c);font-weight:650;margin-bottom:6px;white-space:nowrap}.gx-prod{display:flex;justify-content:space-between;gap:3px;font-size:15px;line-height:20px;font-variant-numeric:tabular-nums}.gx-prod>span{text-align:center}.gx-prod small{display:block;height:18px;line-height:18px}.gx-prod strong{color:var(--c);font-weight:650}
.gx-total{flex:0 0 124px;background:#1b1e24;color:white;border-radius:6px;padding:10px 12px}.gx-total b{display:block;font-weight:650}.gx-total strong{display:block;font-size:27px;line-height:34px;font-weight:650}.gx-total span{display:block;font-size:13px;line-height:17px}.gx-axis{position:relative;height:54px;margin-top:4px}.gx-axis.is-tight{height:72px}.gx-gbar{height:28px;border-radius:4px}.gx-axis>i{position:absolute;top:-4px;height:37px;width:3px;margin-left:-1.5px;background:#1b1e24;box-shadow:0 0 0 1px white}.gx-axis>span{position:absolute;top:35px;font-weight:650;white-space:nowrap}.gx-axis.is-tight>span.gx-this{top:53px}
.gx-ex{display:grid;grid-template-columns:auto auto auto auto auto 1fr;gap:9px 8px;align-items:center}.gx-ex>b{font-weight:650;color:var(--c)}.gx-dots{display:flex;gap:3px}.gx-dots i{width:11px;height:15px;border-radius:2px;background:#e3e6ea}.gx-dots i.on{background:var(--c)}
@media screen and (max-width:1220px){.gx-steps{grid-template-columns:repeat(auto-fit,minmax(310px,1fr))}.gx-sum{grid-template-columns:minmax(0,1fr)}}@media screen and (max-width:860px){.gx-terms{flex-wrap:wrap}.gx-term{flex:1 1 100%}.gx-prod{justify-content:flex-start;gap:12px}.gx-terms>i{display:none}.gx-total{flex:1 1 100%}.gx-gbar{font-size:11px}}
/* printed pages (printReport): laid out off screen at a fixed width, then scaled to fit Letter and A4 */
.print-root{position:absolute;left:-30000px;top:0;background:white;-webkit-print-color-adjust:exact;print-color-adjust:exact}.pp{position:relative;width:7.4in;height:10.1in;overflow:hidden;contain:strict;background:white}.pp-inner{position:absolute;left:0;top:0;transform-origin:0 0}
.pp-head{display:flex;justify-content:space-between;gap:20px;align-items:baseline;border-bottom:1px solid #cfd3da;padding-bottom:8px;margin-bottom:16px;font-size:13px;color:#535a66}.pp-head b{font-size:15px;color:#1b1e24}
.print-root .fx-main{grid-template-columns:minmax(0,1.5fr) minmax(330px,1fr);gap:20px 48px}.print-root .fx-lower{grid-template-columns:minmax(0,1.45fr) minmax(0,1fr);gap:22px 36px}.print-root .fx-links{display:block}.print-root .fx-key{grid-template-columns:repeat(2,minmax(0,1fr))}.print-root .fx-headline{font-size:24px}.print-root .fx-link{display:none}
.print-root .xp-scroll{overflow:visible}.print-root .xp-left{gap:9px}.print-root .xp-t th,.print-root .xp-t td{padding:2.5px 6px}.print-root .xp-thumb{width:56px}.print-root .xp-chip{padding:1px 7px 1px 2px}.print-root .xp-chip-img{width:24px;height:24px}.print-root .xp-ofig{float:left;grid-template-columns:1fr;width:170px;margin:0 14px 6px 0}.print-root .xp-others{display:flow-root}.print-root .xp-others>.xp-scroll{display:flow-root}.print-root .xp-oleg{font-size:10px;gap:3px}.print-root .xp-t td.xp-reason{min-width:210px;font-size:11px;line-height:1.35}
.print-root .gx-steps{grid-template-columns:repeat(3,minmax(0,1fr))}.print-root .gx-sum{grid-template-columns:minmax(0,2fr) minmax(0,1fr)}.print-root .gx-terms{flex-wrap:nowrap}.print-root .gx-term{flex:1 1 0}.print-root .gx-prod{justify-content:space-between;gap:2px;font-size:14px}.print-root .gx-terms{gap:5px}.print-root .gx-map b,.print-root .gx-term>b,.print-root .gx-w{font-size:13px}.print-root .gx-map b{letter-spacing:-.01em}.print-root .gx-map .fx-frame{flex-basis:80px}.print-root .gx-maps{gap:4px}.print-root .gx-map{gap:6px}.print-root .gx-soft{flex-basis:84px}.print-root .gx-soft b{font-size:11px}.print-root .gx-w{gap:6px}.print-root .gx-terms>i{display:block}.print-root .gx-total{flex:0 0 124px}
@page{size:portrait;margin:.4in}
@media print{body.is-printing{background:white}body.is-printing>main{display:none}body.is-printing>.print-root{position:static}.pp{break-after:page;break-inside:avoid}.pp:last-child{break-after:auto}}
/* explanation */
.explain{grid-area:explain;background:var(--well);border-radius:12px;padding:16px;display:flex;flex-direction:column;gap:10px;align-self:stretch}.explain-head{display:flex;justify-content:space-between;align-items:center;gap:8px}.explain-head .controls{gap:12px}.explain-head h2{font-size:15px}.explain-head span{font-size:12px;font-weight:650;color:#2d4556}
.explain-body{background:white;border-radius:10px;border:1px solid var(--line);padding:14px 15px;flex:1;display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:13px 28px;align-items:start}.explain-body>.placeholder{grid-column:1/-1}.ex-section h4{margin:0 0 5px;font-size:10px;text-transform:uppercase;letter-spacing:.09em;color:var(--muted)}.ex-section p{font-size:12px;line-height:1.6}.ex-section .strong{font-weight:650;color:#174942;font-size:13px}
.ex-head,.ex-wide,.ex-path,.ex-inputs{grid-column:1/-1}.ex-head{display:flex;flex-direction:column;gap:6px;align-items:flex-start}.ex-summary{font-size:13.5px;line-height:1.55;color:#1d2b36}
.ex-verdict{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11px;font-weight:700;letter-spacing:.02em}.ex-explained{background:#dff3e8;color:#17603a}.ex-partial{background:#fdf0d5;color:#8a5a00}.ex-earlier,.ex-none{background:#f9e0e0;color:#8a1f1f}
.ex-prose p{font-size:13px;line-height:1.6;margin-bottom:7px;max-width:980px}.ex-maps{display:flex;flex-wrap:wrap;gap:10px;margin-top:6px}.ex-row{grid-column:1/-1;display:grid;gap:18px 30px;align-items:start}.ex-row-top{grid-template-columns:minmax(0,1.3fr) minmax(0,1fr)}.ex-row-why{grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);margin-top:6px}@media (max-width:980px){.ex-row-top,.ex-row-why{grid-template-columns:1fr}}.cmp{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:18px 26px;align-items:start;margin-top:6px}@media (max-width:980px){.cmp{grid-template-columns:1fr}}.cmp-left{display:flex;flex-direction:column;gap:16px}.cmp-table{margin:0;border-top:3px solid var(--src);padding-top:6px}.cmp-table-title{font-size:12.5px;font-weight:700;color:var(--src);margin-bottom:6px}.cmp-intro{background:#f3f7f6;border-radius:7px;padding:8px 11px;margin:2px 0 10px}.cmp-intro h6{margin:0 0 4px;font-size:10.5px;letter-spacing:.06em;text-transform:uppercase;color:#4a5a66}.cmp-intro p{font-size:12.5px;line-height:1.55;color:#1d2b36;margin:3px 0 0}.cmp-scroll{overflow-x:auto}.cmp-table table{width:100%;border-collapse:collapse;font-size:12px}.cmp-table th,.cmp-table td{padding:5px 6px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}.cmp-table thead th{font-size:10.5px;color:var(--muted);font-weight:650}.cmp-table tbody th{text-align:left;font-weight:500;color:#2d4556;white-space:normal;cursor:help;min-width:118px}.cmp-table td.is-this{font-weight:700;color:#1d2b36;background:#f3f7f6}.cmp-table tr.is-total th,.cmp-table tr.is-total td{font-weight:700;border-top:2px solid var(--line)}.cmp-table td.is-lines{text-align:left;font-size:11px;line-height:1.5;vertical-align:top}.cmp-factor{margin:0}.cmp-fgrid{position:absolute;inset:0;display:grid}.cmp-fcell{opacity:.62;box-sizing:border-box;border:.5px solid rgba(255,255,255,.25)}.cmp-fcell.is-self{opacity:1;border:2px solid white;box-shadow:0 0 0 1px #000,inset 0 0 0 1px #000}.cmp-fbody{display:flex;flex-direction:column;gap:10px}.cmp-flegend{display:flex;flex-direction:column;gap:8px;font-size:11.5px;color:#2d4556}.cmp-fitem{display:flex;gap:7px;align-items:flex-start;line-height:1.4}.cmp-fitem b{display:block;font-weight:650;color:#1d2b36}.cmp-fitem span{color:#4a5a66}.cmp-fitem i{flex:none;width:11px;height:11px;border-radius:2px;margin-top:3px}.cmp-right{display:flex;flex-direction:column;gap:6px}.cmp-row{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.cmp-map{margin:0;border:1px solid var(--line);border-top:3px solid var(--src,#174942);border-radius:7px;padding:5px;background:white}.cmp-map.is-explained{box-shadow:0 0 0 2px var(--src)}.cmp-map-title{font-size:11px;font-weight:700;color:var(--src,#174942);margin-bottom:4px}.cmp-formula{font-weight:500;color:var(--muted);margin-left:6px}.cmp-img{position:relative;line-height:0}.cmp-img img{width:100%;border-radius:4px}.cmp-mark{position:absolute;box-sizing:border-box}.cmp-this{border:2px solid white;box-shadow:0 0 0 1px #000,inset 0 0 0 1px #000}.cmp-ref{border:1.5px dashed #111}.cmp-ref b{position:absolute;top:-1px;left:-1px;font-size:9px;line-height:1;padding:1px 3px;background:#111;color:white;border-radius:0 0 3px 0}.cmp-value{font-size:11px;color:#2d4556;margin-top:4px;font-weight:650}.cmp-note{font-size:11px;line-height:1.45;color:#4a5a66;margin-top:3px}.cmp-legend{font-size:11.5px;color:var(--muted);line-height:1.5;margin-top:6px}.cmp-sum{text-align:center;font-size:11.5px;color:var(--muted);padding:2px 0}.cmp-big .cmp-map-title{font-size:12px}.cmp-big .cmp-note{font-size:12px}.ex-maps img{max-width:100%;border:1px solid var(--line);border-radius:6px;background:white}
.act-tile .act-map{margin:0}.act-box{border:2px solid white!important;box-shadow:0 0 0 1px #000}
.explain-body:has(>.xp){display:block}.xp sub{font-size:.75em;line-height:0}
.xp-left{display:flex;flex-direction:column;gap:14px;min-width:0}
.xp h4{margin:0 0 6px;font-size:10.5px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}.xp h5{margin:10px 0 6px;font-size:12px;color:#2d4556}
.xp-path{display:flex;flex-wrap:wrap;align-items:center;gap:6px}.xp-step{display:inline-flex;flex-direction:column;background:#f3f7f6;border:1px solid #d6e2df;border-radius:7px;padding:4px 9px}.xp-step small{font-size:9.5px;color:var(--muted)}.xp-step b{font-size:12.5px;color:#174942}.xp-arrow{color:var(--muted)}
.xp-cov{font-size:12px;color:#2d4556}.xp-cov.is-flag{color:#8a1f1f;background:#fcecec;border-radius:6px;padding:6px 9px}.xp-small{font-size:11.5px;color:#4a5a66;line-height:1.5}
.xp-sec{border-top:3px solid var(--src,#cfd6dc);padding-top:8px}.xp-src{color:var(--src)!important;font-size:11.5px!important}
.xp-scroll{overflow-x:auto}table.xp-t{width:100%;border-collapse:collapse;font-size:12px}.xp-t th,.xp-t td{padding:5px 7px;border-bottom:1px solid var(--line);text-align:left;vertical-align:middle}.xp-t thead th{font-size:10.5px;color:var(--muted);font-weight:650;white-space:normal}.xp-t tbody th{font-weight:550;color:#2d4556;cursor:help}.xp-t td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}.xp-t tr.is-total td,.xp-t tr.is-total th{font-weight:700;border-top:2px solid var(--line)}.xp-t tr.is-this td{font-weight:650;background:#f3f7f6}.xp-t tr.xp-other td{color:var(--muted)}.xp-t td.xp-reason{min-width:260px;font-size:11.5px;line-height:1.45}
.xp-thumb{width:96px;border-radius:4px;display:block}.xp-chip{display:inline-flex;align-items:center;gap:6px;border:1.5px solid var(--src);background:white;border-radius:7px;padding:3px 8px 3px 3px;font-weight:700;color:var(--src)}.xp-chip:disabled{opacity:.7;padding-left:8px}.xp-chip-img{width:34px;height:34px;object-fit:cover;border-radius:4px}
.xp-ofig{display:grid;grid-template-columns:minmax(0,320px) 1fr;gap:12px;align-items:start;margin-bottom:8px}.cmp-fcell{transition:background .12s,opacity .12s,box-shadow .12s}.cmp-fgrid.is-hovering .cmp-fcell:not(.is-hot){opacity:.35}.cmp-fcell.is-hot{opacity:1!important;filter:brightness(1.35) saturate(1.3);box-shadow:inset 0 0 0 2.5px #fff,0 0 0 2px #1f6f8b,0 0 10px 3px rgba(255,255,255,.9);z-index:2;position:relative}.xp-otable tbody tr{cursor:default}.xp-otable tbody tr.is-hot td{background:#fff4dd}
.xp-oleg{display:flex;flex-direction:column;gap:6px;font-size:11.5px;color:#2d4556}.xp-oleg i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.xp-more summary{cursor:pointer;font-size:11.5px;color:#2d4556;margin-top:6px}
.ex-path{font-size:11px;color:var(--muted)}.ex-inputs{border-top:1px solid var(--line);padding-top:8px}.ex-inputs summary{cursor:pointer;font-size:12px;font-weight:650;color:#2d4556}.ex-inputs-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:13px 28px;margin-top:10px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:3px 12px;font-size:12px}.kv span:nth-child(odd){color:var(--muted)}.kv b{font-weight:650;font-variant-numeric:tabular-nums}
table.scores{width:100%;border-collapse:collapse;font-size:12px}table.scores th,table.scores td{padding:5px 6px;border-bottom:1px solid #edf0f2;text-align:left}table.scores th{font-size:10px;color:var(--muted);font-weight:650}table.scores td.num{text-align:right;font-variant-numeric:tabular-nums}
.na{color:#9aa6b1;font-style:italic;font-weight:400}tr.matched td{background:#f0f8f6;font-weight:650}tr.invalid td{color:#a3adb7}td .src{display:inline-block;width:7px;height:7px;border-radius:2px;margin-right:5px}.placeholder{border:1.5px dashed #c3ced6;border-radius:8px;padding:14px;color:var(--muted);font-size:12px;line-height:1.6;background:#fafbfc}
.footer-note{font-size:10px;line-height:1.6;color:var(--muted);margin-top:22px}.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}
@media(max-width:1280px){.top-row{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.topk{grid-column:1/-1}}
@media(max-width:900px){.page{padding:18px 14px 30px}.top-row,.paired{grid-template-columns:1fr}.detail{grid-template-columns:minmax(0,1fr);grid-template-areas:"head" "explain" "vevidence" "vpattern" "tevidence" "tpattern" "weights"}.metrics{grid-template-columns:1fr 1fr}header{align-items:flex-start}.detail-header{flex-wrap:wrap}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important;transition:none!important}}
</style>
</head>
<body><main class="page">
<header><div><p class="eyebrow">Explainable video saliency</p><h1>Explanation report</h1><p class="subline muted" id="frame-meta"></p></div><div class="top-meta"><span class="status-badge"><span class="status-dot"></span><span id="report-status"></span></span><span class="card-note" id="model-name"></span></div></header>
<p id="error-banner" class="error-banner" hidden></p><p id="temporal-banner" class="notice" hidden></p>
<section class="top-row" aria-label="Frame, salient patches and activated prototypes">
 <div class="paired">
  <article class="card frame-card"><div class="card-head"><span class="card-title">Selected frame</span><span class="card-note" id="frame-caption"></span></div><div class="viewport" id="frame-view"><img id="selected-frame" alt="Selected input frame with clickable salient patch boxes"></div><div class="card-foot"><span><i class="legend-key"></i>Salient patches</span><span>Click a box</span></div></article>
  <article class="card frame-card"><div class="card-head"><span class="card-title">Predicted saliency</span><span class="card-note" id="map-caption"></span></div><div class="viewport" id="map-view"><img id="saliency-map" alt="Predicted saliency heatmap over the frame"><div id="map-empty" class="map-empty" hidden></div></div><div class="card-foot"><span>Normalized within frame</span><span class="scale">Low<span class="scale-ramp"></span>High</span></div></article>
 </div>
 <section class="panel-well" aria-labelledby="anchors-heading"><div class="head"><h2 id="anchors-heading">Salient patches</h2><p id="anchor-count"></p></div><p class="card-note" style="margin:-4px 0 9px">Choose a patch to see its visual and temporal evidence.</p><div class="anchor-strip" id="anchor-strip" aria-label="Select a salient anchor patch"></div></section>
 <section class="card topk" aria-labelledby="topk-heading"><h2 id="topk-heading">Top-k activated prototypes</h2><div id="topk-body"><p class="topk-note">Select a salient patch.</p></div></section>
</section>
<div class="selection-prompt" id="selection-prompt">Select a salient patch above to open its evidence.</div>
<section class="detail" id="detail-panel" aria-labelledby="detail-title" hidden>
 <div class="card detail-header"><div class="detail-ident"><img id="detail-crop" alt="Selected salient anchor"><div><h2 id="detail-title" tabindex="-1"></h2><p id="detail-meta"></p></div></div><div class="controls"><button class="btn" id="previous" aria-label="Previous salient patch">← Previous</button><button class="btn" id="next" aria-label="Next salient patch">Next →</button><button class="btn" id="close-panel" aria-label="Close patch detail">Close ×</button></div></div>
 <aside class="explain" aria-label="Explanation"><div class="explain-head"><h2>Explanation</h2><div class="controls"><span id="llm-name"></span><button class="btn" id="print-report" type="button" title="Page 1: the figure. Page 2: how the gate is computed, then the tables (on a third page if they need the room). Choose &quot;Save as PDF&quot; in the print dialog.">Print PDF</button></div></div><div class="explain-body" id="explain-body"></div></aside>
  <article class="card visual-evidence"><div class="evidence-head"><div><h3>Anchor and visually similar patches <span class="badge" id="visual-badge"></span></h3><p id="visual-summary"></p></div><div class="vtabs" id="visual-tabs" role="tablist" aria-label="Top-3 visual prototypes"></div></div><div class="card-row" id="visual-row" role="tabpanel" aria-labelledby="visual-tabs"></div></article>
  <article class="card temporal-evidence"><div class="evidence-head"><div><h3>Anchor and temporally similar patches <span class="badge temporal" id="temporal-badge"></span></h3><p id="temporal-summary"></p></div><div class="controls"><button class="btn play-btn" id="play-clips" type="button" aria-label="Play all patch clips once">▶ Play clips</button></div></div><div class="card-row" id="temporal-row"></div></article>
  <article class="pattern-box" id="visual-pattern" aria-label="Common visual pattern"></article>
  <article class="pattern-box" id="temporal-pattern" aria-label="Common temporal pattern"></article>
 <section class="panel-well weights" aria-label="Category contributions at this patch"><h3>Category contributions at this patch</h3><div class="wbar" id="weight-bar"></div><div class="wlegend" id="weight-legend"></div></section>
</section>
<p class="footer-note">Patch boxes locate cells of the <span class="stage-name">stage-4</span> grid; their tokens can encode wider spatial and temporal context. Flow graphics are camera-relative residual motion in canvas pixels per frame, from cached optical flow (the arrow, compass and static-mass views of the temporal-cluster viewer). Arrow colours and the flow-magnitude bars share one white→red log-speed scale; the bar marker is the patch's mean speed for the default frame gap. Patch clips end on the target frame and play slowed down. The saliency overlay is normalized only for display.</p>
<p id="selection-announcement" class="sr-only" aria-live="polite"></p>
<noscript><p>Enable JavaScript to explore the saved evidence. The Markdown report contains the same results.</p></noscript>
</main>
<script id="report-data" type="application/json">__REPORT_DATA__</script>
<script>
'use strict';
const REPORT=JSON.parse(document.getElementById('report-data').textContent);
// The decoder stage this report explains: 'stage4' (default) or 'stage3'.
const STAGE=REPORT.stage||'stage4',SN=STAGE.replace('stage',''),SL=`stage-${SN}`,SLC=`Stage-${SN}`;
document.querySelectorAll('.stage-name').forEach(e=>{e.textContent=SL;});
const $=id=>document.getElementById(id),anchors=REPORT.anchors;
let selected=-1,returnFocus=null,gap=null,vtab=0;
/* The selected top-3 visual prototype tab of the current patch. */
const currentTab=entry=>(entry.visual_tabs||[])[vtab]||null;
const make=(tag,className,text)=>{const e=document.createElement(tag);if(className)e.className=className;if(text!=null)e.textContent=text;return e;};
const image=(src,alt,className)=>{const e=make('img',className);e.src=src;e.alt=alt;e.loading='lazy';return e;};
const percent=v=>`${(100*v).toFixed(1)}%`;
const num=(v,d=3)=>v==null||!Number.isFinite(Number(v))?null:Number(v).toFixed(d);
const COMPASS=['E','SE','S','SW','W','NW','N','NE'];
function na(text='Unavailable'){return make('span','na',text);}
function geometry(e,node){e.style.left=`${100*node.col/node.grid_w}%`;e.style.top=`${100*node.row/node.grid_h}%`;e.style.width=`${100/node.grid_w}%`;e.style.height=`${100/node.grid_h}%`;}
function statusName(s){return({complete:'Ready',prepared:'Prepared',describing:'In progress',incomplete:'Incomplete',pending:'Pending',failed:'Request failed',skipped_empty:'No matches',skipped_small_group:'Skipped'})[s]||s;}
function frameIdentity(n){return `Video ${n.video} · Frame ${n.frame_number==null?n.target_name:n.frame_number}`;}
$('frame-meta').textContent=`Video ${REPORT.video} · ${REPORT.frame_name} · frame ${REPORT.frame_number}`;
$('frame-caption').textContent=`Video ${REPORT.video} · Frame ${REPORT.frame_number}`;
$('report-status').textContent=statusName(REPORT.status);
$('model-name').textContent=`LLM: ${REPORT.model}`;$('llm-name').textContent=`LLM: ${REPORT.model}`;
$('selected-frame').src=REPORT.frame_file;
for(const id of ['frame-view','map-view'])$(id).style.setProperty('--frame-ratio',`${REPORT.width}/${REPORT.height}`);
if(REPORT.map.available){$('saliency-map').src=REPORT.map.image;$('map-caption').textContent=`Video ${REPORT.video} · Frame ${REPORT.frame_number}`;$('saliency-map').title=`Display range ${REPORT.map.minimum} to ${REPORT.map.maximum}; prediction.npy unchanged.`;}
else{$('saliency-map').hidden=true;$('map-empty').hidden=false;$('map-empty').textContent=REPORT.map.reason||'Predicted saliency overlay unavailable.';$('map-caption').textContent='Unavailable';}
if(REPORT.error){$('error-banner').hidden=false;$('error-banner').textContent=REPORT.error;}
if(!REPORT.temporal_enabled){$('temporal-banner').hidden=false;$('temporal-banner').textContent='Temporal evidence unavailable: '+(REPORT.temporal_reason||'not prepared for this report.');}
$('anchor-count').textContent=`${anchors.length} ${anchors.length===1?'patch':'patches'} · ≥ ${percent(REPORT.cutoff)}`;
function hoverAnchor(i,on){document.querySelectorAll(`[data-anchor-index="${i}"]`).forEach(e=>e.classList.toggle('is-hover',on));}
anchors.forEach((entry,index)=>{
 const a=entry.anchor,number=String(index+1).padStart(2,'0');
 const box=make('button','patch-box');box.type='button';box.dataset.anchorIndex=index;box.setAttribute('aria-label',`Select patch ${index+1}, predicted percentile ${percent(a.percentile)}`);box.setAttribute('aria-pressed','false');box.append(make('span','',number));geometry(box,a);$('frame-view').append(box);
 const card=make('button','anchor-card');card.type='button';card.dataset.anchorIndex=index;card.setAttribute('aria-pressed','false');card.append(image(a.crop_file,`Salient patch ${index+1}`));const t=make('span','anchor-title');t.append(make('span','',`Patch ${number}`),make('span','anchor-score',percent(a.percentile)));card.append(t,make('small','',`Video ${a.video} · Frame ${a.frame_number}`),make('small','',`Cell ${a.row}, ${a.col} · ${(entry.visual_tabs||[]).length} visual concepts`));$('anchor-strip').append(card);
 for(const e of [box,card]){e.onclick=()=>{returnFocus=e;selectAnchor(index,true);};e.onmouseenter=()=>hoverAnchor(index,true);e.onmouseleave=()=>hoverAnchor(index,false);}
});
if(!anchors.length)$('selection-prompt').textContent='No patches meet the saliency cutoff for this frame.';
/* ---------- top-k ---------- */
function renderTopK(entry){
 const body=$('topk-body');body.replaceChildren();
 for(const [title,list,chosen,kind,scoreName,prefix] of [['Visual',entry.visual_candidates,currentTab(entry)?.prototype_id,'','mean similarity','P'],['Temporal',entry.temporal.available?entry.temporal.candidates:[],entry.temporal.prototype_id,'temporal','mean motion distance','T']]){
  const g=make('div','topk-group');g.append(make('h3','',`${title} concepts`));const row=make('div','pill-row');
  if(!list||!list.length)row.append(na(kind?'Temporal evidence unavailable':'None'));
  for(const c of list||[]){const tabIndex=kind?-1:(entry.visual_tabs||[]).findIndex(t=>t.prototype_id===c.id);
   const chip=make(tabIndex>=0?'button':'span',`proto-chip ${kind} ${c.id===chosen?'selected':''} ${tabIndex>=0?'clickable':''}`,`${c.id}`);
   if(tabIndex>=0){chip.type='button';chip.onclick=()=>selectVisualTab(tabIndex);}chip.append(make('small','',`act ${num(c.activation,2)??'—'}`));chip.title=`${prefix}${c.id} · activation ${num(c.activation,4)} · ${scoreName} ${num(c.score,4)??'unavailable'}${c.id===chosen?' · selected':''}`;row.append(chip);}
  g.append(row);body.append(g);
 }
 body.append(make('p','topk-note','Ordered by activation at the anchor cell. Each visual concept has its own tab of similar patches; the filled visual chip is the open tab. The filled temporal chip is the concept chosen by closest motion.'));
}
/* ---------- evidence rows ---------- */
function contextFrame(src,node,label){const f=make('div','context');const img=image(src,`Full frame for ${label}`);const m=make('span','context-box');geometry(m,node);f.append(img,m);return f;}
function measuredText(labels){if(!labels)return null;const order=['dominant_colour','colourfulness','lightness','contrast_level','surround_contrast','split','bright_side','boundary_orientation','orientedness','edge_orientation','edge_density','texture_strength','texture_scale','texture_directionality','texture_scale_concentration'];const words=order.map(k=>k==='bright_side'&&labels[k]?`bright ${labels[k]}`:k==='boundary_orientation'&&labels[k]?`${labels[k]} boundary`:k==='edge_orientation'&&labels[k]?`${labels[k]} fine edges`:labels[k]).filter(Boolean);return words.length?words.join(' · '):null;}
function llmNotes(card,d,measured){if(!d&&!measured)return;const det=make('details','more');det.append(make('summary','','Patch notes'));const dl=make('dl');
 const rows=[['Object or part (LLM)',d?.semantic_object_or_part],['Nearby objects (LLM)',d?.nearby_objects_outside_patch],['Measured',measuredText(measured)]];
 for(const [t,v] of [['Color',d?.color],['Texture',d?.texture],['Structure',d?.structural_or_geometric_description]])if(v)rows.push([`${t} (LLM)`,v]);
 for(const [t,v] of rows){dl.append(make('dt','',t),make('dd','',v||'—'));}det.append(dl);card.append(det);}
function renderVisualTabs(entry){
 const bar=$('visual-tabs');bar.replaceChildren();
 (entry.visual_tabs||[]).forEach((tab,index)=>{const b=make('button',`vtab ${index===vtab?'is-active':''}`);b.type='button';b.id=`vtab-${index}`;
  b.setAttribute('role','tab');b.setAttribute('aria-selected',String(index===vtab));b.tabIndex=index===vtab?0:-1;
  b.append(document.createTextNode(`P${tab.prototype_id}`),make('small','',`act ${num(tab.activation,2)??'—'}`));
  b.title=`Visual prototype P${tab.prototype_id} · activation ${num(tab.activation,4)} · ${tab.matches.length} matches`;
  b.onclick=()=>selectVisualTab(index);
  b.onkeydown=e=>{const n=(entry.visual_tabs||[]).length;if(!n)return;let k=null;
   if(e.key==='ArrowRight')k=(index+1)%n;else if(e.key==='ArrowLeft')k=(index-1+n)%n;else if(e.key==='Home')k=0;else if(e.key==='End')k=n-1;
   if(k!=null){e.preventDefault();selectVisualTab(k);$(`vtab-${k}`)?.focus();}};
  bar.append(b);});
 bar.hidden=!(entry.visual_tabs||[]).length;
}
function selectVisualTab(index){const entry=anchors[selected];if(!entry)return;vtab=index;renderVisualTabs(entry);renderTopK(entry);renderVisual();renderVisualPattern(entry);}
function renderVisual(){
 const entry=anchors[selected];if(!entry)return;const row=$('visual-row'),tab=currentTab(entry);row.replaceChildren();
 if(!tab){$('visual-badge').textContent='no prototype';$('visual-summary').textContent='';row.append(make('p','empty','No visual concepts at this patch.'));return;}
 $('visual-row').setAttribute('aria-labelledby',`vtab-${vtab}`);
 $('visual-badge').textContent=`P${tab.prototype_id}`;
 $('visual-summary').textContent=`Anchor + ${tab.matches.length} matches · most similar members of visual concept P${tab.prototype_id}`;
 for(const {node,index} of [{node:entry.anchor,index:-1},...tab.matches.map((node,index)=>({node,index}))]){
  const isA=index<0,label=isA?'Anchor':`Match ${index+1}`,card=make('article',`mcard ${isA?'anchor':''}`),h=make('div','mhead');
  h.append(make('span','',label));if(isA)h.append(make('span','tag salient','anchor'));card.append(h,image(node.crop_file,`${label} patch`,'mcrop'));
  const src=isA?REPORT.frame_file:node.frame_file;if(src)card.append(contextFrame(src,node,label));
  const cap=make('div','mcap');cap.append(make('strong','',frameIdentity(node)));
  const d=tab.pattern_analysis.patches[index+1];if(d&&d.support!=='unknown')cap.append(make('span',`support ${d.support}`,d.support==='supporting'?'Supporting':'Non-supporting'));
  card.append(cap);llmNotes(card,d,tab.lowlevel?.patch_labels?.[index+1]);row.append(card);
  if(isA){const t=activationTile('visual',tab.prototype_id,entry.anchor);if(t)row.append(t);}
 }
 if(!tab.matches.length)row.append(make('p','empty','No visual matches passed the retrieval thresholds for this concept.'));
}
/* Where a concept fires in this frame: its activation a_ij over the frame, this patch boxed. */
function activationTile(source,pid,node){const file=(REPORT.activation_maps||{})[`${source}:${pid}`];if(!file)return null;
 const name=`${source==='visual'?'P':'T'}${pid}`,card=make('article','mcard act-tile'),h=make('div','mhead');h.append(make('span','',`Where ${name} fires`));card.append(h);
 const f=make('div','context act-map');const img=image(file,`Activation of ${name} over this frame`);const m=make('span','context-box act-box');geometry(m,node);f.append(img,m);card.append(f);
 const cap=make('div','mcap');cap.append(make('strong','',`Activation a of ${name}`),make('div','','in this frame; the white box is this patch'));card.append(cap);return card;}
function motionText(m){if(!m)return 'Motion unavailable';if(m.role==='invalid')return 'Unreliable flow';if(m.role==='static')return 'Mostly static';return m.direction||'Mixed directions';}
/* ---------- flow speed colour bar (same white->red stops as the arrows) ---------- */
const FLOW_STOPS=REPORT.flow_color_stops||[[0,'#ffffff'],[1,'#a50f15']];
const FLOW_GRADIENT=`linear-gradient(90deg,${FLOW_STOPS.map(([p,c])=>`${c} ${100*p}%`).join(',')})`;
function speedPosition(v){const s=Number(REPORT.flow_scale);if(v==null||!Number.isFinite(Number(v))||!(s>0))return null;return Math.min(1,Math.max(0,Math.log1p(Math.max(0,v))/Math.log1p(s)));}
function speedBar(v,title){
 const w=make('div','speedbar'),ramp=make('div','sb-ramp');ramp.style.background=FLOW_GRADIENT;w.append(ramp);
 const t=speedPosition(v);
 if(t==null){const ends=make('div','sb-ends');ends.append(na('Speed unavailable'));w.append(ends);return w;}
 const m=make('span','sb-marker');m.style.left=`${100*t}%`;w.append(m);
 const ends=make('div','sb-ends');ends.append(make('span','','slow'),make('span','','fast'));w.append(ends);
 w.title=`${title||'Mean flow speed'}: ${num(v,3)} px/frame (bar saturates at ${num(REPORT.flow_scale,2)} px/frame, log scale)`;
 w.setAttribute('role','img');w.setAttribute('aria-label',w.title);return w;}
/* Mean speed of the patch for the shown gap, so the marker matches the arrow colours;
   falls back to the descriptor speed pooled over all gaps. */
function cardSpeed(flow,motion){const g=String(gap??flow?.default_gap),pg=flow?.per_gap?.[g];if(pg&&pg.status!=='invalid')return pg.speed;if(motion&&motion.role!=='invalid')return motion.speed;return null;}
/* ---------- synchronized patch clips ---------- */
let clipAnimation=null;
function clipElement(clip,crop,label){
 if(!clip||!clip.file||!(clip.frames>1))return image(crop,`${label} patch`,'mcrop');
 const e=make('div','clip');e.dataset.frames=clip.frames;e.style.aspectRatio=`${clip.frame_w}/${clip.frame_h}`;
 e.style.backgroundImage=`url("${clip.file}")`;e.style.backgroundSize=`${100*clip.frames}% 100%`;
 e.setAttribute('role','img');e.setAttribute('aria-label',`${label} patch clip, ${clip.frames} frames ending at the target frame`);
 e._ready=new Promise(resolve=>{const img=new Image();img.onload=img.onerror=resolve;img.src=clip.file;});return e;}
function setClipFrame(e,i){const n=Number(e.dataset.frames);e.style.backgroundPosition=`${n>1?100*i/(n-1):0}% 0`;}
function stopClips(){if(clipAnimation!=null)cancelAnimationFrame(clipAnimation);clipAnimation=null;
 const b=$('play-clips');b.textContent='▶ Play clips';b.disabled=!document.querySelector('#temporal-row .clip');
 b.title=b.disabled?'This report has no patch clips (prepared before clips were added).':'Play every clip once, together';
 document.querySelectorAll('#temporal-row .clip').forEach(e=>setClipFrame(e,Number(e.dataset.frames)-1));}
function playClips(){
 const clips=[...document.querySelectorAll('#temporal-row .clip')];if(!clips.length||clipAnimation!=null)return;
 const total=Math.max(...clips.map(e=>Number(e.dataset.frames))),fps=Number(REPORT.clip_fps)||8,b=$('play-clips');
 b.disabled=true;b.textContent='Playing…';clipAnimation=-1;
 Promise.all(clips.map(e=>e._ready)).then(()=>{
  if(clipAnimation!==-1)return; // stopped while loading
  let t0=null;
  const step=now=>{if(t0==null)t0=now;const f=Math.min(total-1,Math.floor((now-t0)*fps/1000));
   // All clips end together on their target frame; shorter clips hold their first frame.
   for(const e of clips){const n=Number(e.dataset.frames);setClipFrame(e,Math.max(0,f-(total-n)));}
   if(f<total-1)clipAnimation=requestAnimationFrame(step);else{clipAnimation=null;stopClips();}};
  clipAnimation=requestAnimationFrame(step);});}
function flowCard(label,isA,crop,flow,motion,extra,node,frameSrc,clip){
 const card=make('article',`mcard ${isA?'anchor':''}`),h=make('div','mhead');h.append(make('span','',label));if(isA)h.append(make('span','tag salient','anchor'));card.append(h);
 if(flow){const pair=make('div','motion-pair');const g=String(gap??flow.default_gap);pair.append(image(flow.local[g]||flow.local[String(flow.default_gap)],`${label} local flow arrows`),image(flow.mean[g]||flow.mean[String(flow.default_gap)],`${label} mean flow direction`));card.append(pair);}
 card.append(clipElement(clip,crop,label));if(frameSrc)card.append(contextFrame(frameSrc,node,label));
 const cap=make('div','mcap');cap.append(make('div','sb-label','Flow magnitude'),speedBar(cardSpeed(flow,motion),`${label} mean flow speed`),make('strong','',motionText(motion)));for(const t of extra)cap.append(make('div','',t));card.append(cap);
 if(flow){const det=make('details','more');det.append(make('summary','','Details'));const c=make('div','charts');c.append(image(flow.compass,`${label} pooled compass`),image(flow.static,`${label} static mass`));det.append(c);card.append(det);}
 return card;
}
function renderTemporal(){
 const entry=anchors[selected];if(!entry)return;const t=entry.temporal,row=$('temporal-row');row.replaceChildren();
 if(clipAnimation!=null){cancelAnimationFrame(clipAnimation);clipAnimation=null;}
 if(!t.available){$('temporal-badge').textContent='unavailable';$('temporal-summary').textContent='';row.append(make('p','empty',t.reason));$('play-clips').hidden=true;return;}
 $('play-clips').hidden=false;$('temporal-badge').textContent=`T${t.prototype_id}`;
 // Only a caveat remains here: shown when the arrows come from the CPU Farneback fallback.
 $('temporal-summary').textContent=[t.anchor.flow,...t.matches.map(m=>m.flow)].some(f=>f&&f.approximate)?'Arrows from CPU Farneback (approximate)':'';
 row.append(flowCard('Anchor',true,entry.anchor.crop_file,t.anchor.flow,t.anchor.motion,[frameIdentity(entry.anchor),`static ${percent(t.anchor.motion?.static_fraction??0)}`],entry.anchor,REPORT.frame_file,t.anchor.clip));
 {const tile=activationTile('temporal',t.prototype_id,entry.anchor);if(tile)row.append(tile);}
 t.matches.forEach((m,i)=>row.append(flowCard(`Match ${i+1}`,false,m.crop_file,m.flow,m.motion,[frameIdentity(m)],m,m.frame_file,m.clip)));
 if(!t.matches.length)row.append(make('p','empty','No temporal matches from other videos.'));
 stopClips();
}
/* The gap selector was removed: flow graphics always use the report's default gap. */
function fillGaps(entry){const t=entry.temporal;if(t.available)gap=t.default_gap;}
/* ---------- patterns ---------- */
function rose(hist,color){
 const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 120 120');svg.setAttribute('role','img');svg.setAttribute('aria-label','Direction distribution');
 const el=(n,a)=>{const e=document.createElementNS(ns,n);for(const k in a)e.setAttribute(k,a[k]);svg.append(e);return e;};
 el('circle',{cx:60,cy:60,r:44,fill:'none',stroke:'#dfe5ea'});el('circle',{cx:60,cy:60,r:22,fill:'none',stroke:'#edf1f4','stroke-dasharray':'3 3'});
 const max=Math.max(...hist,1e-9);
 hist.forEach((v,i)=>{const a=i*Math.PI/4,w=Math.PI/9,r=8+36*(v/max),x0=60+8*Math.cos(a-w),y0=60+8*Math.sin(a-w),x1=60+r*Math.cos(a-w),y1=60+r*Math.sin(a-w),x2=60+r*Math.cos(a+w),y2=60+r*Math.sin(a+w),x3=60+8*Math.cos(a+w),y3=60+8*Math.sin(a+w);
  el('path',{d:`M${x0} ${y0}L${x1} ${y1}A${r} ${r} 0 0 1 ${x2} ${y2}L${x3} ${y3}Z`,fill:color,'fill-opacity':(.25+.75*v/max).toFixed(3)});
  const t=el('text',{x:60+54*Math.cos(a),y:60+54*Math.sin(a)+3,'text-anchor':'middle','font-size':8,'font-weight':600,fill:'#5b6b7c'});t.textContent=COMPASS[i];});
 return svg;
}
function arrowGlyph(bin){const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('width','20');svg.setAttribute('height','20');const p=document.createElementNS(ns,'path');p.setAttribute('d','M4 10.5h11V6l6 6-6 6v-4.5H4z');p.setAttribute('fill','#b85a08');p.setAttribute('transform',`rotate(${bin*45} 12 12)`);svg.append(p);return svg;}
function metric(label,value,sub,extra){const m=make('div','metric');m.append(make('div','label',label));const v=make('div','value');if(value instanceof Node)v.append(value);else v.textContent=value;m.append(v);if(sub)m.append(make('div','sub',sub));if(extra)m.append(extra);return m;}
function renderVisualPattern(entry){
 const vp=$('visual-pattern'),tab=currentTab(entry)||{matches:[],pattern_analysis:{patches:[]},lowlevel:{}},a=tab.pattern_analysis;vp.replaceChildren();
 const vh=make('h3','','Common visual pattern');vh.append(make('span','badge',tab.prototype_id==null?'—':`Prototype P${tab.prototype_id}`));vp.append(vh);
 {const n=make('div','card-note',`Mean anchor-to-member visual similarity ${num(tab.mean_similarity)??'unavailable'} (scale 0–3)`);n.title=`Sum of three similarities to the anchor, averaged over the concept's members: ${SL} feature cosine + (1 − RGB mean absolute error) + RGB structure cosine. 3 = identical.`;vp.append(n);vp.append(make('div','card-note',`= ${SL} feature cosine + (1 − RGB mean abs. error) + RGB structure cosine; 3 = identical`));}
 const title=make('div','pattern-title');title.append(a.title?document.createTextNode(a.title):na(String(tab.query_status||'').startsWith('skipped')?'Not described: too few matches for an LLM query':'Visual pattern title pending (LLM)'));vp.append(title);
 const desc=make('p','pattern-desc');desc.append(a.description?document.createTextNode(a.description):na(tab.analysis_text&&!a.available?tab.analysis_text.slice(0,240):'Description pending'));vp.append(desc);
 if(a.semantic_similarity){const sem=make('p','pattern-desc');sem.style.marginTop='8px';const none=/^\s*(none|no|n\/a)\b/i.test(a.semantic_similarity);const b=make('b','','Semantic similarity: ');sem.append(b,none?na('No shared semantic category'):document.createTextNode(a.semantic_similarity));vp.append(sem);}
 const ll=tab.lowlevel||{};const mh=make('div','measured');mh.append(make('h4','','Measured low-level similarities'));
 if(!ll.available)mh.append(na(ll.reason||'Not computed for this report'));
 else if((!ll.statements||!ll.statements.length)&&!ll.paragraph)mh.append(make('p','card-note','None beyond chance: no colour, contrast, structure or texture attribute is shared by most of these patches.'));
 else{if(ll.statements&&ll.statements.length){const ul=make('ul');for(const t of ll.statements)ul.append(make('li','',t));mh.append(ul);}
  if(ll.paragraph){const p=make('p','card-note',ll.paragraph);p.style.marginTop='6px';p.style.lineHeight='1.6';mh.append(p);}}
 vp.append(mh);
 if(a.supporting_count!=null){const s=make('div','support-line');s.append(make('span','',`Supported by ${a.supporting_count} of ${tab.matches.length+1} patches:`));for(const l of a.supporting_patches)s.append(make('span','chip',l));vp.append(s);}
 if(tab.truncated)vp.append(make('p','card-note','The LLM response reached its token limit; some fields may be missing.'));
}
function renderPatterns(entry){
 renderVisualPattern(entry);
 const tp=$('temporal-pattern'),t=entry.temporal;tp.replaceChildren();
 const th=make('h3','','Common temporal pattern');th.append(make('span','badge temporal',t.available?`Prototype T${t.prototype_id}`:'—'));tp.append(th);
 if(!t.available||!t.group||!t.group.available){tp.append(make('p','pattern-desc',t.available?'No usable motion descriptors for this prototype.':t.reason));return;}
 const g=t.group;
 const grid=make('div','metrics');
 {const m=metric('Temporal magnitude','','mean over the concept\'s members');m.querySelector('.value').replaceWith(speedBar(g.speed_mean,`Concept T${t.prototype_id} mean speed (± ${num(g.speed_std,2)}, median ${num(g.speed_median,2)})`));grid.append(m);}
 const dir=document.createDocumentFragment();if(g.dominant_bin!=null){dir.append(arrowGlyph(g.dominant_bin));dir.append(document.createTextNode(g.direction));}else dir.append(na('Mixed'));
 const miniRose=make('div','mini-rose');miniRose.append(rose(g.direction_histogram,'#b85a08'));
 grid.append(metric('Direction change',dir,'',miniRose));
 const meter=make('div','meter'),bar=make('span');bar.style.width=`${100*g.static_fraction_mean}%`;meter.append(bar);
 grid.append(metric('Static mass',percent(g.static_fraction_mean),'valid pixels below motion threshold',meter));tp.append(grid);
}
const SOURCE_COLORS={visual:'#1f5fa8',temporal:'#b85a08',position:'#2f7d3b'};
/* Category contributions (w_c·M_c) at the patch, from the same data as the Explanation panel. */
function contributionInfo(entry){const c=entry.category_contributions;return c&&c.available&&c.shares?c:null;}
function weightValues(entry){const c=contributionInfo(entry);return c?c.shares:null;}
function renderWeights(entry){
 const bar=$('weight-bar'),legend=$('weight-legend');bar.replaceChildren();legend.replaceChildren();const w=entry.category_contributions||{},v=weightValues(entry);
 if(!v){bar.append(make('span','',''));bar.style.background='#e3e8ec';legend.append(na((w&&w.reason)||'Not exposed by the model output'));return;}
 bar.style.background='';const names=(REPORT.source_names&&REPORT.source_names.length?REPORT.source_names:['visual','temporal','position']);
 const order=['temporal','visual','position'].filter(k=>names.includes(k)||k in v).concat(Object.keys(v).filter(k=>!['temporal','visual','position'].includes(k)));
 const total=order.reduce((s,k)=>s+Math.max(0,v[k]??0),0)||1;
 for(const k of order){const label=k[0].toUpperCase()+k.slice(1),has=k in v,share=has?Math.max(0,v[k])/total:0;
  if(has&&share>0){const s=make('span','',share>.08?`${label} ${percent(share)}`:'');s.style.width=`${100*share}%`;s.style.background=SOURCE_COLORS[k]||'#64748b';s.title=`${label}: ${percent(share)} of this patch's saliency`;bar.append(s);}
  const l=make('span');const i=make('i');i.style.background=has?(SOURCE_COLORS[k]||'#64748b'):'#cfd6dc';
  l.append(i,document.createTextNode(has?`${label} ${percent(share)}`:`${label} n/a`));if(!has)l.title='Not in the model output';legend.append(l);}
 const g=entry.gate;if(g&&g.available&&g.value!=null){const t=make('span','gate-note',`${SLC} gate ${g.value.toFixed(2)}× frame average (rank ${g.rank}/${g.out_of})`);t.title='Absolute gate: the source terms add up to it; 1.0 = frame average';legend.append(t);}
 if(w.kind&&w.kind!=='contribution'){const n=make('span','na',w.kind==='weight'?'category weights only (contributions not in the model output)':'derived from concept priorities');legend.append(n);}
}
/* ---------- explanation: level-1 figure, then the fixed template under a collapsible ---------- */
let numbersOpen=false,linkObserver=null;
const SVGNS='http://www.w3.org/2000/svg';
/* Shades (and dashes) tell several concepts of one source apart. */
const FX_SHADES={visual:['#1f5fa8','#0a2a52','#4f93da'],temporal:['#c8620a','#6f3503','#ee9a45'],position:['#2f7d3b']};
const FX_DASH=['','9 5','2 5'];
const FX_KIND={visual:'What it looks like',temporal:'How it moves',position:'Where it is'};
const svgEl=(tag,attrs)=>{const e=document.createElementNS(SVGNS,tag);for(const k in attrs)if(attrs[k]!=='')e.setAttribute(k,attrs[k]);return e;};
const fxShade=t=>(FX_SHADES[t.source]||['#5d6470'])[Math.min(t.shade||0,(FX_SHADES[t.source]||[0]).length-1)];
const clipSafe=url=>`url("${String(url).replace(/["\\]/g,encodeURIComponent)}")`;
/* The frame with an SVG overlay in stage-4 cell units; `draw` adds the marks. */
function fxFrame(grid,alt,draw,withImage=true){const [gh,gw]=grid,box=make('div','fx-frame');box.style.setProperty('--fx-ratio',`${REPORT.width}/${REPORT.height}`);
 if(withImage){const im=image(REPORT.frame_file,alt);im.loading='eager';box.append(im);}else{box.style.aspectRatio=`${REPORT.width}/${REPORT.height}`;}
 const svg=svgEl('svg',{viewBox:`0 0 ${gw} ${gh}`,preserveAspectRatio:'none'});if(withImage)svg.setAttribute('aria-hidden','true');else{svg.setAttribute('role','img');svg.setAttribute('aria-label',alt);}
 draw(svg);box.append(svg);return box;}
function fxStroke(svg,tag,attrs,colour,width,dash=''){svg.append(svgEl(tag,{...attrs,fill:'none',stroke:'#fff',...{'stroke-width':width+3,'vector-effect':'non-scaling-stroke','stroke-opacity':.9}}),
 svgEl(tag,{...attrs,fill:'none',stroke:colour,'stroke-width':width,'stroke-dasharray':dash,'vector-effect':'non-scaling-stroke'}));}
const fxBox=(svg,cell,width=3,dash='')=>fxStroke(svg,'rect',{x:cell[1],y:cell[0],width:1,height:1},'#16181d',width,dash);
/* Cell colours: a linear ramp through `stops`. */
function fxColour(stops,t){t=Math.min(1,Math.max(0,t))*(stops.length-1);const i=Math.min(stops.length-2,Math.floor(t)),f=t-i,h=(s,k)=>parseInt(s.slice(1+2*k,3+2*k),16);
 return `rgb(${[0,1,2].map(k=>Math.round(h(stops[i],k)*(1-f)+h(stops[i+1],k)*f)).join(',')})`;}
function fxCells(svg,values,low,high,stops,opacity){values.forEach((row,r)=>row.forEach((v,c)=>{if(v==null)return;svg.append(svgEl('rect',{x:c,y:r,width:1.01,height:1.01,fill:fxColour(stops,high>low?(v-low)/(high-low):0),'fill-opacity':opacity}));}));}
/* A patch with its surroundings (3 x 3 cells), the patch itself boxed. */
function fxTile(src,node,alt,arrow){if(!src){const t=make('div','fx-tile'),im=image(node.crop_file,alt);t.style.aspectRatio='1';im.style.cssText='width:100%;height:100%;object-fit:cover';t.append(im);if(arrow)t.append(arrow);return t;}
 const span=n=>Math.min(3,n),sw=span(node.grid_w),sh=span(node.grid_h),c0=Math.min(Math.max(0,node.col-1),node.grid_w-sw),r0=Math.min(Math.max(0,node.row-1),node.grid_h-sh);
 const t=make('div','fx-tile');t.style.aspectRatio=`${REPORT.width*sw/node.grid_w}/${REPORT.height*sh/node.grid_h}`;const im=image(src,alt);
 im.style.cssText=`width:${100*node.grid_w/sw}%;height:${100*node.grid_h/sh}%;left:${-100*c0/sw}%;top:${-100*r0/sh}%`;
 const b=make('i');b.style.cssText=`left:${100*(node.col-c0)/sw}%;top:${100*(node.row-r0)/sh}%;width:${100/sw}%;height:${100/sh}%`;t.append(im,b);if(arrow)t.append(arrow);return t;}
/* Mean camera-relative motion of a patch, drawn over it (same data as the temporal evidence cards). */
function fxArrow(flow){const s=flow?.per_gap?.[String(gap??flow.default_gap)]??flow?.per_gap?.[String(flow?.default_gap)];if(!s||s.status==='invalid')return null;
 const svg=svgEl('svg',{viewBox:'0 0 100 100',role:'img','aria-label':`Motion: ${s.label||s.status}`});svg.classList.add('fx-arrow');
 const add=d=>{for(const [c,w] of [['#fff',13],['#c8620a',7]])svg.append(svgEl('path',{d,fill:'none',stroke:c,'stroke-width':w,'stroke-linecap':'round','stroke-linejoin':'round',transform:s.status==='moving'?`rotate(${s.angle*180/Math.PI} 50 50)`:''}));};
 if(s.status==='moving')add('M22 50H76M60 35L76 50L60 65');else if(s.status==='mixed')add('M30 40H70M59 30L70 40L59 50M70 66H30M41 56L30 66L41 76');
 else svg.append(svgEl('circle',{cx:50,cy:50,r:9,fill:'#c8620a',stroke:'#fff','stroke-width':4}));return svg;}
/* First, middle and last frame of one matched patch's clip. */
function fxClip(match){const c=match.clip,out=[];if(!c||!c.file||!(c.frames>1))return [fxTile(match.frame_file,match,'Example patch',fxArrow(match.flow))];
 const picks=[...new Set([0,Math.round((c.frames-1)/2),c.frames-1])];
 picks.forEach((f,k)=>{const t=make('div','fx-tile fx-clip');t.style.aspectRatio=`${c.frame_w}/${c.frame_h}`;t.style.backgroundImage=clipSafe(c.file);t.style.backgroundSize=`${100*c.frames}% 100%`;t.style.backgroundPosition=`${100*f/(c.frames-1)}% 0`;
  t.setAttribute('role','img');t.setAttribute('aria-label',`Example clip, frame ${f+1} of ${c.frames}`);if(k===picks.length-1){const a=fxArrow(match.flow);if(a)t.append(a);}out.push(t);});return out;}
function fxLike(words){const e=make('div','fx-like',words),s=svgEl('svg',{width:38,height:12,viewBox:'0 0 38 12','aria-hidden':'true'});s.append(svgEl('path',{d:'M2 6h31M27 1l7 5-7 5',fill:'none',stroke:'currentColor','stroke-width':2}));e.append(s);return e;}
function fxBar(percent,label){const b=make('div','fx-bar'),t=make('div'),f=make('span');f.style.width=`${percent}%`;t.append(f);b.append(t,make('b','',`${percent}%`));b.setAttribute('role','img');b.setAttribute('aria-label',`${label}: ${percent}% of this patch's score`);return b;}
function fxCard(entry,ex,t){const card=make('section','fx-card');card.style.setProperty('--src',`var(--fx-${t.source})`);card.style.setProperty('--shade',fxShade(t));
 const head=make('div','fx-card-head'),h=make('h3','',t.name);if(t.code)h.title=`Concept ${t.code}`;head.append(h,make('small','',FX_KIND[t.source]));card.append(head);
 const row=make('div','fx-row');let more=null;
 if(t.source==='visual'){const tab=t.card==null?null:(entry.visual_tabs||[])[t.card],examples=(t.examples||[0,1,2]).map(i=>tab?.matches?.[i]).filter(Boolean);
  row.append(fxTile(REPORT.frame_file,entry.anchor,'This patch'));
  if(examples.length){row.append(fxLike('looks like'));examples.forEach((m,i)=>row.append(fxTile(m.frame_file,m,`Example ${i+1}, video ${m.video}`)));more=()=>{selectVisualTab(t.card);document.querySelector('.visual-evidence').scrollIntoView({behavior:'smooth',block:'start'});};}
  else row.append(make('p','fx-muted','No similar patches from other videos were found for this pattern.'));}
 else if(t.source==='temporal'){const tm=entry.temporal,mine=tm.available?tm.anchor.flow:null,match=t.card==null||!tm.available?null:tm.matches[0];
  row.append(fxTile(REPORT.frame_file,entry.anchor,'This patch',fxArrow(mine)));
  if(match){row.append(fxLike('moves like'),...fxClip(match));more=()=>document.querySelector('.temporal-evidence').scrollIntoView({behavior:'smooth',block:'start'});}
  else row.append(make('p','fx-muted','No example clips were retrieved for this motion pattern.'));}
 else{row.className='fx-prior';if(t.map){const all=t.map.flat().filter(v=>v!=null),lo=Math.min(...all),hi=Math.max(...all);row.append(fxFrame(ex.grid,'Places the model favours in every video; this patch is boxed',svg=>{fxCells(svg,t.map,lo,hi,['#eef5ee','#a9cfab','#2f7d3b'],1);fxBox(svg,ex.cell,2);},false));}
  row.append(make('p','','Darker areas are places the model favours in every video.'));}
 card.append(row,fxBar(t.percent,t.name));if(more){const b=make('button','fx-link','See more examples');b.type='button';b.onclick=more;card.append(b);}return card;}
/* Lines from each outline to its card, redrawn whenever the layout changes. */
function fxConnect(main,frame,cards,terms,grid){const svg=svgEl('svg',{'aria-hidden':'true'});svg.classList.add('fx-links');main.append(svg);
 const draw=()=>{const m=main.getBoundingClientRect();if(!m.width)return;const f=frame.getBoundingClientRect();svg.replaceChildren();
  terms.forEach((t,i)=>{const c=cards[i].getBoundingClientRect(),x0=f.left-m.left+f.width*t.link[0]/grid[1],y0=f.top-m.top+f.height*t.link[1]/grid[0],x1=c.left-m.left,y1=c.top-m.top+c.height/2,xe=f.right-m.left,ye=Math.min(Math.max(y1,f.top-m.top+14),f.bottom-m.top-14),k=(xe-x0)*.5,g=(x1-xe)*.5,d=`M${x0} ${y0}C${x0+k} ${y0} ${xe-k} ${ye} ${xe} ${ye}C${xe+g} ${ye} ${x1-g} ${y1} ${x1} ${y1}`; // leave through the frame's side, clear of the key
   
   svg.append(svgEl('path',{d,fill:'none',stroke:'#fff','stroke-width':6}),svgEl('path',{d,fill:'none',stroke:fxShade(t),'stroke-width':2.5}),svgEl('circle',{cx:x0,cy:y0,r:5,fill:fxShade(t),stroke:'#fff','stroke-width':2}));});};
 return draw;}
function renderFigure(entry,ex){const fig=ex.figure,wrap=make('div','fx'),H=fig.headline;
 const h=make('p','fx-headline');const name=make('span','',H.name);name.style.color=`var(--fx-${H.source})`;h.append(document.createTextNode(H.before),name,document.createTextNode(H.after));wrap.append(h);
 if(fig.caution)wrap.append(make('p','fx-caution',fig.caution));
 const main=make('div','fx-main'),left=make('div'),right=make('div','fx-cards');
 const frame=fxFrame(ex.grid,`Frame with this patch boxed and outlines of: ${fig.terms.map(t=>t.name).join('; ')}`,svg=>{[...fig.terms].reverse().forEach(t=>{if(!t.outline)return;svg.append(svgEl('path',{d:t.outline,fill:fxShade(t),'fill-opacity':.1,'fill-rule':'evenodd'}));fxStroke(svg,'path',{d:t.outline},fxShade(t),3.5,FX_DASH[Math.min(t.shade||0,2)]);});fxBox(svg,ex.cell,3.5);});
 const key=make('div','fx-key'),item=(el,text)=>{const s=make('span'),g=svgEl('svg',{width:26,height:18,viewBox:'0 0 26 18','aria-hidden':'true'});g.append(el);s.append(g,make('span','',text));key.append(s);};
 item(svgEl('rect',{x:4,y:2,width:18,height:14,fill:'none',stroke:'#16181d','stroke-width':3}),'Patch being explained');
 for(const t of fig.terms)if(!t.outline)item(svgEl('rect',{x:2,y:2,width:22,height:14,rx:2,fill:fxShade(t),'fill-opacity':.35}),t.source==='position'?'No preferred place in the frame':`No distinct area (similar across the frame): ${t.name}`);else item(svgEl('ellipse',{cx:13,cy:9,rx:11,ry:7,fill:'none',stroke:fxShade(t),'stroke-width':3,'stroke-dasharray':FX_DASH[Math.min(t.shade||0,2)]}),t.source==='position'?'Where the model tends to look in any video':`Where it appears: ${t.name}`);
 left.append(frame,key,make('p','fx-muted',`Each bar shows how much of the patch's score comes from that concept. Together, the bars make up the whole score.`));
 const cards=fig.terms.map(t=>fxCard(entry,ex,t));right.append(...cards);
 const rest=make('div','fx-rest');rest.style.setProperty('--shade','#5d6470');rest.append(make('div','','Everything else'),fxBar(fig.rest.percent,'Everything else'));if(fig.rest.text)rest.append(make('p','fx-muted',fig.rest.text));right.append(rest);
 main.append(left,right);wrap.drawLinks=fxConnect(main,frame,cards,fig.terms,ex.grid);wrap.append(main);
 const lower=make('div','fx-lower'),a=make('section'),b=make('section'),F=fig.focus,C=fig.context,S=fig.similar;
 a.append(make('h3','',`How much does the rest of the scene matter?`));
 if(C.available){const pair=make('div','fx-pair');for(const [title,values,alt] of [['Ignoring the rest of the scene',C.alone,'without comparing it with the rest of the scene'],['Considering the rest of the scene',C.scene,'compared with the rest of the scene']]){const f=make('figure');f.append(make('figcaption','',title),fxFrame(ex.grid,`How much “${F.name}” stands out ${alt}`,svg=>{svg.append(svgEl('rect',{x:0,y:0,width:ex.grid[1],height:ex.grid[0],fill:'#fff','fill-opacity':.45}));fxCells(svg,values,0,C.max,['#f5f1fa','#c9b3e2','#8a5fc0','#4a2186'],.72);fxBox(svg,ex.cell,2.5);}));pair.append(f);}
  pair.title=C.definition;const s=make('div','fx-scale fx-muted');s.append(make('span','','Stands out less'),make('i'),make('span','','Stands out more'));a.append(pair,s,make('p','',`Both maps show “${F.name}”. ${C.text}`));}
 else a.append(make('p','fx-muted',`These maps can't be drawn for this patch: ${C.reason}.`));
 b.append(make('h3','','A similar patch that ranks lower'));
 if(S.available){const node={...entry.anchor,row:S.cell[0],col:S.cell[1],grid_h:ex.grid[0],grid_w:ex.grid[1]},mine={...node,row:ex.cell[0],col:ex.cell[1]},pair=make('div','fx-pair');b.style.setProperty('--src',`var(--fx-${F.source})`);
  for(const [title,n] of [['This patch',mine],['Similar patch',node]]){const f=make('figure');f.append(make('figcaption','',title),fxTile(REPORT.frame_file,n,title));pair.append(f);}
  const w=make('div','fx-where');w.append(fxFrame(ex.grid,'Where the two patches are: solid box, this patch; dashed box, the similar patch',svg=>{fxBox(svg,ex.cell,2);fxBox(svg,S.cell,2,'4 3');}),make('p','',S.text));b.append(pair,w);}
 else b.append(make('p','fx-muted',S.reason.replace(/\.?$/,'.')));
 lower.append(a,b);wrap.append(lower,make('p','fx-muted fx-note',fig.note));return wrap;}
function renderExplanation(entry){
 const body=$('explain-body');body.replaceChildren();$('print-report').disabled=!entry.explanation?.available;if(linkObserver){linkObserver.disconnect();linkObserver=null;}const ex=entry.explanation||{};
 if(!ex.available||ex.template!=='gate_scoring_sheet_v1'){renderNumbers(entry,body);return;}
 const fig=ex.figure||{available:false,reason:'rebuild the report with --view-only'};
 if(fig.available){const w=renderFigure(entry,ex);body.append(w);linkObserver=new ResizeObserver(w.drawLinks);linkObserver.observe(w.querySelector('.fx-main'));}else{const w=make('div','fx');w.append(make('p','placeholder',`Figure unavailable (${fig.reason}).`));body.append(w);}
 const d=make('details','fx-details'),s=make('summary','','Show the numbers behind this figure');s.append(make('small','','gate equations, source table, concept scoring sheets and compared patches'));
 const inner=make('div');renderNumbers(entry,inner);d.open=numbersOpen;d.ontoggle=()=>{numbersOpen=d.open;};d.append(s,inner);body.append(d);}
/* ---------- level 2: how the gate is computed ---------- */
/* Equations and symbols, typeset with LaTeX and stored as vector graphics: {key: [width pt, height pt, svg, alt text]}. */
const GATE_MATH=__GATE_MATH__;
function mathImg(key,scale=1.7,className='gx-m'){const [w,h,svg,alt]=GATE_MATH[key],im=make('img',className);im.src='data:image/svg+xml,'+encodeURIComponent(svg);im.alt=alt;im.style.width=`${(w*scale).toFixed(1)}px`;im.style.height=`${(h*scale).toFixed(1)}px`;if(className!=='gx-m')im.style.height='auto';return im;}
/* Text with symbols: strings, nodes, and {m:key} for a typeset symbol. */
function mixed(tag,className,...parts){const e=make(tag,className);for(const p of parts)e.append(p&&p.m?mathImg(p.m,p.s||1.4):p);return e;}
const strong=t=>make('strong','',t);
/* M_vis, w_tmp, ... in table text as real subscripts. */
function subscripts(root){const walk=document.createTreeWalker(root,NodeFilter.SHOW_TEXT),hits=[];while(walk.nextNode())if(/\b[Mw]_(vis|tmp|pos)\b/.test(walk.currentNode.data))hits.push(walk.currentNode);
 for(const n of hits){const f=document.createDocumentFragment();n.data.split(/\b([Mw]_(?:vis|tmp|pos))\b/).forEach((p,i)=>{if(i%2){f.append(make('i','',p[0]),make('sub','',p.slice(2)));}else if(p)f.append(p);});n.replaceWith(f);}}
// Names in the gate section: name = step 2 (maps), weight = step 3, term = step 4.
const GX={visual:{c:'var(--v)',M:'Mv',w:'wv',name:'Visual Concept Derived Saliency',weight:'Visual Concept contribution',term:'Visual Concept'},temporal:{c:'var(--t)',M:'Mt',w:'wt',name:'Temporal Concept Derived Saliency',weight:'Temporal Concept contribution',term:'Temporal Concept'},position:{c:'var(--p)',M:'Mp',w:'wp',name:'Position Derived Saliency',weight:'Position contribution',term:'Position'}};
const GX_RAMP={visual:['#eef4fb','#1f5fa8'],temporal:['#fdf2e8','#b85a08'],position:['#eef5ee','#2f7d3b']};
function renderGate(ex){const box=make('section','gx'),f=(v,d=2)=>v==null||!Number.isFinite(Number(v))?'—':Number(v).toFixed(d),rows=ex.sources.rows.filter(r=>GX[r.source]),tint=(e,s)=>{e.style.setProperty('--c',GX[s].c);return e;};
 box.append(make('h3','',`How the ${SL} gate is computed`),make('p','',"The gate says how much the model's concepts make this patch stand out from the rest of the frame."));
 const card=(title,eq,...children)=>{const c=make('section','gx-card');c.append(make('h4','',title),...children);if(eq){const e=make('div','gx-eq');e.append(mathImg(eq,1.75,''));c.append(e);}return c;};
 const steps=make('div','gx-steps');
 // 1. score
 const ing=(m,...t)=>{const d=make('div','gx-ing'),a=svgEl('svg',{width:15,height:17,viewBox:'0 0 16 18','aria-hidden':'true'});a.append(svgEl('path',{d:'M8 16V3M2.5 8.5L8 3l5.500 5.500',fill:'none',stroke:'#1b1e24','stroke-width':2.2}));d.append(mixed('span','',{m,s:1.8}),mixed('span','',...t),a);return d;};
 steps.append(card('1. Score each concept','eq1',mixed('p','','How strongly does a concept call for attention at this patch? Three things raise its score ',{m:'z'},':'),
  ing('u','It stands out ',strong('on its own')),ing('c','It stands out ',strong('in this scene')),ing('a','The patch ',strong('matches it'),' closely'),
  mixed('p','gx-mut',{m:'i'},' is a patch and ',{m:'j'},' is a concept. ',{m:'lam'},' and ',{m:'tau'},' are the same for every patch.')));
 // 2. share out over the frame
 const maps=make('div','gx-maps'),list=make('div');
 for(const r of rows){const d=tint(make('div','gx-map'),r.source),grid=(REPORT.priority_maps||{})[r.source],l=make('div');
  if(grid){const all=grid.flat().filter(v=>v!=null),lo=Math.min(...all),hi=Math.max(...all);d.append(fxFrame(ex.grid,`${GX[r.source].name} over the frame, this patch boxed`,svg=>{fxCells(svg,grid.map(row=>row.map(v=>v==null?null:Math.pow(hi>lo?(v-lo)/(hi-lo):0,.75))),0,1,GX_RAMP[r.source],1);fxBox(svg,ex.cell,2);},false));}
  l.append(make('b','',GX[r.source].name),mathImg(GX[r.source].M,1.6));d.append(l);list.append(d);}
 const soft=make('div','gx-soft'),z=[3,2,1.5],ez=z.map(Math.exp),share=ez.map(v=>v/ez.reduce((a,b)=>a+b));soft.title='Illustration: three example scores and their softmax';soft.setAttribute('role','img');soft.setAttribute('aria-label','Illustration: scores of patches A, B and C before softmax and their shares after softmax. A takes most of the total.');
 for(const [t,v] of [['Before softmax',z],['After softmax',share]]){const d=make('div'),b=make('div','gx-bars'),n=make('div','gx-abc');v.forEach((x,i)=>{const e=make('i');e.style.height=`${32*x/v[0]}px`;b.append(e);n.append(make('span','','ABC'[i]));});d.append(make('b','',t),b,n);soft.append(d);}
 maps.append(list,soft);
 steps.append(card('2. Compare across the frame','eq2',mixed('p','','Each source shares out a fixed total over all patches. ',strong('If one patch gains, the others lose.')),maps,
  mixed('p','gx-mut','The equation gives the first two maps (',make('em','','s'),' is vis or tmp). ',{m:'Mp'},' is a learned map, the same for every video.')));
 // 3. weights
 const wbar=make('div','gx-wbar'),wl=[];for(const r of rows){const s=tint(make('span','',(r.w||0)>.1?f(r.w):''),r.source);s.style.width=`${100*(r.w||0)}%`;wbar.append(s);const d=tint(make('div','gx-w'),r.source);d.append(make('i'),mixed('span','',{m:GX[r.source].w,s:1.6}),make('span','',GX[r.source].weight),make('b','',f(r.w)));wl.push(d);}
 steps.append(card('3. Decide what to rely on','eq3',mixed('p','',"A small network reads this patch's concepts and decides ",strong('how much each source counts here'),'.'),wbar,...wl,
  mixed('p','gx-mut','The three weights always add up to 1. ',{m:'ri'}," stands for the patch's concepts and how well they match.")));
 // 4. multiply and add, with this patch's own values
 const sum=make('div','gx-sum'),four=make('section','gx-card'),head=make('div','gx-head'),terms=make('div','gx-terms'),gate=Number(ex.sources.gate)||0;
 head.append(make('h4','','4. Multiply and add up'),mathImg('eq4',1.75,''));
 rows.forEach((r,i)=>{if(i)terms.append(make('i','','+'));const t=tint(make('div','gx-term'),r.source),p=make('div','gx-prod'),val=(v,m)=>{const s=make('span','',f(v)),k=make('small');k.append(mathImg(m,1.35));s.append(k);return s;};p.append(val(r.w,GX[r.source].w),make('span','','×'),val(r.M,GX[r.source].M),make('span','','='),make('strong','',f(r.wM)));t.append(make('b','',GX[r.source].term),p);terms.append(t);});
 const total=make('div','gx-total');total.append(make('b','',`${SLC} gate`),make('strong','',f(gate)),make('span','','times the average patch'));terms.append(make('i','','='),total);
 const top=Math.max(1.3,gate*1.1),pos=v=>100*v/top,tight=Math.abs(gate-1)/top<.26,axis=make('div',`gx-axis${tight?' is-tight':''}`),bar=make('div','gx-gbar');bar.style.width=`${pos(gate)}%`;
 for(const r of rows){const s=tint(make('span','',(r.wM||0)/top>.06?f(r.wM):''),r.source);s.style.width=`${gate>0?100*(r.wM||0)/gate:0}%`;bar.append(s);}
 const tick=make('i'),avg=make('span','','1.0 = average'),mine=make('span','gx-this',`${f(gate)} = this patch`);tick.style.left=`${pos(1)}%`;
 const place=(e,p)=>{if(p<12)e.style.left='0';else if(p>88)e.style.right='0';else{e.style.left=`${p}%`;e.style.transform='translateX(-50%)';}};place(avg,pos(1));place(mine,pos(gate));axis.append(bar,tick,avg,mine);
 four.append(head,terms,axis,mixed('p','gx-mut',make('em','','HW'),' is the number of patches in the frame. The saliency values shown here already include it, so 1.0 is always the average patch. Values are rounded.'));
 const eg=make('div','gx-ex'),dots=(n,s)=>{const d=tint(make('div','gx-dots'),s);for(let i=0;i<5;i++)d.append(make('i',i<n?'on':''));d.setAttribute('role','img');d.setAttribute('aria-label',`${n} of 5`);return d;};
 eg.append(make('span'),make('span','gx-mut','Saliency'),make('span'),make('span','gx-mut','Weight'),make('span'),make('span','gx-mut','Result'));
 for(const [s,n,a,b] of [['visual','Visual',5,1],['temporal','Temporal',1,4]]){const low=make('strong','','Low');eg.append(tint(make('b','',n),s),dots(a,s),make('span','','×'),dots(b,s),make('span','','='),low);}
 sum.append(four,card('A strong pattern can still count for little',null,eg,mixed('p','',"Example: the visual pattern is strong, but the model doesn't rely on it. It relies on temporal change, but there is little temporal change. ",strong('The gate stays low.'))));
 box.append(steps,sum);return box;}
/* ---------- print: the figure on page 1, then how the gate is computed and the tables ---------- */
function printPage(title){const page=make('section','pp'),head=make('div','pp-head');
 head.append(make('b','',title),make('span','',`Video ${REPORT.video}, frame ${REPORT.frame_number}, patch ${selected+1} of ${anchors.length}`));page.append(head);return page;}
function printBlock(page,...children){const inner=make('div','pp-inner');inner.append(...children);page.append(inner);return inner;}
/* Try several layout widths and keep the one that prints largest in W x H; layouts whose tables spill over are skipped. */
function fitBlock(inner,widths,top,H){const W=inner.parentNode.clientWidth;let best=null;inner.style.transform='';
 for(const width of widths){const o={width};inner.style.width=`${width}px`;o.scale=Math.min(W/Math.max(width,inner.scrollWidth),H/inner.scrollHeight);
  o.spills=[...inner.querySelectorAll('.xp-scroll,.xp-left,.gx-card,.gx-term,.gx-prod,.gx-map')].some(e=>e.scrollWidth>e.clientWidth+1);
  if(!best||(best.spills&&!o.spills)||(best.spills===o.spills&&o.scale>best.scale))best=o;}
 inner.style.width=`${best.width}px`;inner.querySelector('.fx')?.drawLinks?.();best.height=inner.scrollHeight*best.scale;inner.style.top=`${top}px`;inner.style.transform=`scale(${best.scale})`;return best;}
/* The tables: compared patches listed per source are cut (and counted) if the text would otherwise print too small to read. */
const PRINT_ROWS=[8,6,5,4,3],PRINT_MIN_SCALE=.72,TABLE_WIDTHS=[720,780,840,920,1000,1100,1200];
function printRows(inner){const blocks=[...inner.querySelectorAll('.xp-others')].map(box=>{const more=box.querySelector('.xp-more'),rows=[...box.querySelectorAll('.xp-otable tbody tr:not(.is-this)')].filter(r=>!more?.contains(r)),extra=more?more.querySelectorAll('tbody tr').length:0,note=make('p','xp-small');more?.remove();box.append(note);return {rows,extra,note};});
 return shown=>{for(const b of blocks){b.rows.forEach((r,i)=>{r.hidden=i>=shown;});const left=b.extra+Math.max(0,b.rows.length-shown);b.note.hidden=!left;b.note.textContent=`${left} more ${left===1?'patch is':'patches are'} listed in the on-screen report; all are marked on the grid.`;}
  return blocks.some(b=>b.rows.length>PRINT_ROWS.at(-1));};}
async function printReport(){const entry=anchors[selected],ex=entry?.explanation;if(!ex?.available)return;
 const button=$('print-report'),title=document.title;button.disabled=true;document.querySelector('.print-root')?.remove();
 const root=make('div','print-root'),one=printPage('What makes this patch stand out'),two=printPage('The numbers behind the figure');
 const figure=printBlock(one,ex.figure?.available?renderFigure(entry,ex):make('p','placeholder',`Figure unavailable (${ex.figure?.reason||'rebuild the report with --view-only'}).`));
 const gate=printBlock(two,renderGate(ex)),tables=printBlock(two);renderTables(entry,tables);const showRows=printRows(tables);
 root.append(one,two);document.body.append(root);
 let cleaned=false;const clean=()=>{if(cleaned)return;cleaned=true;root.remove();document.body.classList.remove('is-printing');document.title=title;button.disabled=false;};
 try{
  const clips=[...root.querySelectorAll('.fx-clip')].map(e=>{const im=new Image();im.src=e.style.backgroundImage.slice(5,-2);return im;});
  root.querySelectorAll('img').forEach(im=>{im.loading='eager';});
  await Promise.all([...root.querySelectorAll('img'),...clips].map(im=>im.decode().catch(()=>{})));
  const start=one.querySelector('.pp-head').offsetHeight+12,room=one.clientHeight-start;
  fitBlock(figure,[880,940,1000,1060,1120],start,room);
  // Level 2 starts with the gate; the tables follow on the same page if they stay readable, otherwise on the next one.
  const g=fitBlock(gate,[1000,1040,1080,1120,1160],start,room),next=start+g.height+16;
  showRows(PRINT_ROWS[0]);
  if(fitBlock(tables,TABLE_WIDTHS,next,two.clientHeight-next).scale<PRINT_MIN_SCALE){
   const three=printPage('The numbers behind the figure, continued');three.append(tables);root.append(three);
   for(const n of PRINT_ROWS){const more=showRows(n);if(fitBlock(tables,TABLE_WIDTHS,start,room).scale>=PRINT_MIN_SCALE||!more)break;}}
  document.body.classList.add('is-printing');document.title=`explanation_video${REPORT.video}_frame${REPORT.frame_number}_patch${selected+1}`.replace(/[^\w.-]+/g,'_');
  window.addEventListener('afterprint',clean,{once:true});window.print();
 }catch(error){clean();throw error;}}
/* ---------- the numbers: fixed template ---------- */
function renderNumbers(entry,body){const ex=entry.explanation||{};if(ex.available&&ex.template==='gate_scoring_sheet_v1')body.append(renderGate(ex),make('h3','gx-next','This patch in detail'));renderTables(entry,body);}
function renderTables(entry,body){
 // Fixed template (explanation_flow_chart.explain_patch): breadcrumb, coverage, the source table, and per
 // significant source its scoring sheet and the patches it outranks despite a higher source-derived saliency.
 // renderGate, above the tables, shows how the gate is computed.
 const ex=entry.explanation||{};
 if(!ex.available){body.append(make('div','placeholder',`Explanation unavailable (${ex.reason||'not generated'}).`));return;}
 if(ex.template!=='gate_scoring_sheet_v1'){body.append(make('div','placeholder','This report was built with an older explanation; rebuild it with --view-only to show the scoring sheet.'));return;}
 const f=(v,d=2)=>v==null||!Number.isFinite(Number(v))?'—':Number(v).toFixed(d);
 const sh=v=>v==null?'—':`${(100*v).toFixed(0)}%`;
 const pc=v=>v==null?'—':`${Math.round(v)}th pct`;
 const wrap=make('div','xp'),left=make('div','xp-left');
 // breadcrumb through the computation
 const path=make('div','xp-path');ex.path.forEach((s,i)=>{if(i)path.append(make('span','xp-arrow','→'));const b=make('span','xp-step');b.append(make('small','',s.label),make('b','',s.value));path.append(b);});left.append(path);
 // coverage: stage-4 gate rank next to the final saliency rank
 const c=ex.coverage||{};left.append(make('p',`xp-cov${c.in_gate_top?'':' is-flag'}`,
  `${SLC} gate rank ${c.gate_rank} of ${c.out_of} · final saliency rank ${c.saliency_rank} of ${c.out_of}`+
  (c.in_gate_top?'':` · Stage ${SN} does not rank this patch among its top ${c.salient_count} (the number of salient patches); its final rank is set after stage ${SN}${SN==='4'&&c.stage3_rank?` (stage-3 gate rank ${c.stage3_rank})`:''}.`)));
 // source table
 const st=ex.sources,rows=st.rows,t=make('table','xp-t xp-sources'),thead=make('thead'),hr=make('tr');hr.append(make('th',''));
 for(const r of rows){const th=make('th','',r.label);th.style.color=SOURCE_COLORS[r.source];hr.append(th);}thead.append(hr);const tb=make('tbody');
 const line=(label,title,cell)=>{const tr=make('tr'),th=make('th','',label);th.title=title||'';tr.append(th);for(const r of rows){const td=make('td');const v=cell(r);if(v instanceof Node)td.append(v);else td.textContent=v;tr.append(td);}tb.append(tr);};
 line('Source-derived saliency M','Visual / temporal concept priority, position prior; gate units (1.0 = frame average) and percentile within this frame',r=>`${f(r.M)} · ${pc(r.M_pct)}`);
 line('Contribution weight w','Visual / temporal concept contribution, position contribution (the three add up to 1)',r=>f(r.w));
 line('Significant (w > 1/3)',st.threshold_note,r=>{const b=make('input');b.type='checkbox';b.checked=!!r.significant;b.disabled=true;b.setAttribute('aria-label',`${r.label} significant`);return b;});
 line('w·M','Activated visual / temporal concept saliency, position-derived saliency (gate units)',r=>f(r.wM));
 line('Share of the gate','',r=>sh(r.share));
 const tot=make('tr','is-total');tot.append(make('th','',`${SLC} gate = Σ w·M`));const gtd=make('td','',`${f(st.gate)}× frame average (rank ${st.gate_rank} of ${st.out_of})`);gtd.colSpan=rows.length;tot.append(gtd);tb.append(tot);
 t.append(thead,tb);const ts=make('section','xp-sec');ts.append(make('h4','','Sources at this patch'),t,make('p','xp-small',st.threshold_note));left.append(ts);
 // per significant source
 for(const sec of ex.sections||[]){const s=make('section','xp-sec');s.style.setProperty('--src',SOURCE_COLORS[sec.source]);const sheet=sec.sheet||{};
  s.append(make('h4','xp-src',sheet.title||sec.source));
  if(sec.source==='position'){const kv=make('div','kv');const add=(k,v)=>kv.append(make('span','',k),make('b','',v));
   add('Position prior M_pos',`${f(sheet.M)} · ${pc(sheet.M_pct)} · rank ${sheet.M_rank??'—'}`);add('Position contribution w_pos',f(sheet.w));add('Position-derived saliency w·M',f(sheet.wM));
   add(`Dataset saliency in this block${sheet.block?` (${sheet.block})`:''}`,sheet.dataset_saliency?`${pc(sheet.dataset_saliency.mean)} ± ${f(sheet.dataset_saliency.std,0)}`:'—');s.append(kv);}
  else if(!sheet.available)s.append(make('p','xp-small',sheet.reason||'Unavailable'));
  else{const cols=sheet.columns,table=make('table','xp-t xp-sheet'),h=make('tr');
   for(const [k,label] of [['concept','Concept'],['map','Where it fires'],['activation',cols.activation],['unary_pct',cols.unary_pct],['unary_dataset',cols.unary_dataset],['context_pct',cols.context_pct],['share_of_M',cols.share_of_M],['gate_part',cols.gate_part]])h.append(make('th','',label));
   const th=make('thead');th.append(h);const body2=make('tbody');
   for(const r of sheet.rows){const tr=make('tr');const td0=make('td','xp-concept');td0.append(conceptChip(entry,sec.source,r));tr.append(td0);
    const tdm=make('td');if(r.activation_map){const im=image(r.activation_map,`Activation of ${r.name} over the frame`,'xp-thumb');tdm.append(im);}else tdm.append(na('—'));tr.append(tdm);
    for(const v of [f(r.activation),pc(r.unary_pct),r.unary_dataset?`${pc(r.unary_dataset.mean)} ± ${f(r.unary_dataset.std,0)}`:'—',pc(r.context_pct),sh(r.share_of_M),f(r.gate_part,3)])tr.append(make('td','num',v));body2.append(tr);}
   if(sheet.other){const tr=make('tr','xp-other');const td=make('td','',`${sheet.other.count} other slot${sheet.other.count>1?'s':''}`);td.colSpan=6;tr.append(td,make('td','num',sh(sheet.other.share_of_M)),make('td','num',f(sheet.other.gate_part,3)));body2.append(tr);}
   const T=sheet.total,tt=make('tr','is-total'),td=make('td','',`Total: M ${f(T.M)} (${pc(T.M_pct)}) × w ${f(T.w)} = w·M`);td.colSpan=7;tt.append(td,make('td','num',f(T.wM,3)));body2.append(tt);
   table.append(th,body2);const scroll=make('div','xp-scroll');scroll.append(table);s.append(scroll);
   if(sheet.lift){const L=sheet.lift.all,words={unary:'unary',contextual:'contextual',match:'activation',weight:'weight'};
    s.append(make('p','xp-small',`Above the frame average mostly through its ${sheet.lift.words} (+${f(sheet.lift.bits,2)} bits). All factors, bits above the frame average: `+Object.entries(L).map(([k,v])=>`${words[k]} ${v>=0?'+':''}${f(v,2)}`).join(' · ')+'.'));}}
  s.append(othersBlock(ex,sec));left.append(s);}
 if(ex.size)left.append(make('p','xp-small',`Explanation size: ${ex.size.terms} of ${ex.size.of} gate terms (concept slots and position) cover ${Math.round(100*ex.size.coverage)}% of this patch's gate.`));
 subscripts(left);wrap.append(left);body.append(wrap);
}
/* A concept row's link to its evidence card (thumbnail = its first match). */
function conceptChip(entry,source,r){const b=make('button','xp-chip');b.type='button';b.style.setProperty('--src',SOURCE_COLORS[source]);
 let thumb=null;
 if(source==='visual'&&r.card!=null){thumb=(entry.visual_tabs||[])[r.card]?.matches?.[0]?.crop_file;b.onclick=()=>{selectVisualTab(r.card);document.querySelector('.visual-evidence').scrollIntoView({behavior:'smooth',block:'start'});};b.title='Show this concept\'s evidence cards';}
 else if(source==='temporal'&&r.card!=null){thumb=entry.temporal?.matches?.[0]?.crop_file;b.onclick=()=>document.querySelector('.temporal-evidence').scrollIntoView({behavior:'smooth',block:'start'});b.title='Show this concept\'s evidence cards';}
 else{b.disabled=true;b.title='No evidence cards for this concept in the report';}
 if(thumb)b.append(image(thumb,`${r.name} example`,'xp-chip-img'));b.append(make('span','',r.name));return b;}
/* Patches with a higher source-derived saliency that the model still ranks below this patch. */
function othersBlock(ex,sec){const o=sec.others,box=make('div','xp-others');if(!o){box.append(make('p','xp-small','Not computable (final saliency map unavailable).'));return box;}
 const sym={visual:'vis',temporal:'tmp',position:'pos'}[sec.source];box.append(make('h5','',o.title));
 if(!o.rows.length){box.append(make('p','xp-small',`None: every patch with a higher M_${sym} is also ranked above this patch.`));return box;}
 const f=(v,d=2)=>v==null?'—':Number(v).toFixed(d);
 const fig=make('div','xp-ofig'),grid=make('div','cmp-img');const img=make('img');img.src=ex.frame;img.alt='Frame';grid.append(img);
 const cells=make('div','cmp-fgrid');const [gh,gw]=ex.grid;cells.style.gridTemplateColumns=`repeat(${gw},1fr)`;cells.style.gridTemplateRows=`repeat(${gh},1fr)`;
 const kind={},spans={};for(const r of o.rows)kind[r.cell.join(',')]=r.kind;
 for(let rr=0;rr<gh;rr++)for(let cc=0;cc<gw;cc++){const k=`${rr},${cc}`,c=make('span','cmp-fcell'+(k===ex.cell.join(',')?' is-self':''));if(kind[k])c.style.background=kind[k]==='later'?'#6b8e23':'#e3a144';spans[k]=c;cells.append(c);}
 const hover=(tr,k)=>{tr.addEventListener('mouseenter',()=>{const c=spans[k];if(!c)return;tr.classList.add('is-hot');c.classList.add('is-hot');cells.classList.add('is-hovering');});tr.addEventListener('mouseleave',()=>{tr.classList.remove('is-hot');const c=spans[k];if(c)c.classList.remove('is-hot');cells.classList.remove('is-hovering');});};
 grid.append(cells);const leg=make('div','xp-oleg');for(const [k,colour] of [['gate','#e3a144'],['later','#6b8e23']]){const s=make('span');const i=make('i');i.style.background=colour;s.append(i,document.createTextNode(o.legend[k]));leg.append(s);}
 fig.append(grid,leg);box.append(fig);
 const keys=['w_vis','w_tmp','w_pos','M_vis','M_tmp','M_pos','gate'],t=make('table','xp-t xp-otable'),h=make('tr');
 for(const l of ['Patch cell','Visual concept contribution','Temporal concept contribution','Position contribution','Visual concept priority','Temporal concept priority','Position prior',`${SLC} gate`,'Reason the model ranks it lower'])h.append(make('th','',l));
 const th=make('thead');th.append(h);const tb=make('tbody');
 const me=make('tr','is-this');me.append(make('td','','This patch'));for(const k of keys)me.append(make('td','num',f(o.this[k])));me.append(make('td',''));hover(me,ex.cell.join(','));tb.append(me);
 const SHOWN=8,rowOf=r=>{const tr=make('tr');tr.append(make('td','',`(${r.cell[0]}, ${r.cell[1]})`));for(const k of keys)tr.append(make('td','num',f(r[k])));tr.append(make('td','xp-reason',r.reason));hover(tr,r.cell.join(','));return tr;};
 for(const r of o.rows.slice(0,SHOWN))tb.append(rowOf(r));
 t.append(th,tb);const sc=make('div','xp-scroll');sc.append(t);box.append(sc);
 if(o.rows.length>SHOWN){const d=make('details','xp-more');d.append(make('summary','',`Show all ${o.rows.length} patches (${o.rows.length-SHOWN} more; all are marked on the grid)`));
  const t2=make('table','xp-t xp-otable'),tb2=make('tbody');for(const r of o.rows.slice(SHOWN))tb2.append(rowOf(r));t2.append(tb2);const sc2=make('div','xp-scroll');sc2.append(t2);d.append(sc2);box.append(d);}
 return box;}
/* ---------- selection ---------- */
function selectAnchor(index,scroll){
 if(index<0||index>=anchors.length)return;selected=index;const entry=anchors[index],a=entry.anchor;
 document.querySelectorAll('[data-anchor-index]').forEach(e=>{const on=Number(e.dataset.anchorIndex)===index;e.classList.toggle('is-active',on);e.setAttribute('aria-pressed',String(on));});
 $('selection-prompt').hidden=true;$('detail-panel').hidden=false;$('detail-crop').src=a.crop_file;
 $('detail-title').textContent=`Patch ${String(index+1).padStart(2,'0')}`;
 $('detail-meta').textContent=`${frameIdentity(a)} (${a.target_name}) · cell ${a.row}, ${a.col} · saliency percentile ${percent(a.percentile)} · LLM: ${(entry.visual_tabs||[]).map(t=>`P${t.prototype_id} ${statusName(t.query_status)}`).join(', ')||'—'}`;
 $('previous').disabled=index===0;$('next').disabled=index===anchors.length-1;
 // Open the evidence tab of the figure's leading visual concept, so both show the same pattern first.
 vtab=entry.explanation?.figure?.terms?.find(t=>t.source==='visual'&&t.card!=null)?.card??0;fillGaps(entry);renderVisualTabs(entry);renderTopK(entry);renderVisual();renderTemporal();renderPatterns(entry);renderWeights(entry);renderExplanation(entry);
 $('selection-announcement').textContent=`Patch ${index+1} selected.`;
 if(scroll){const reduced=window.matchMedia('(prefers-reduced-motion: reduce)').matches;$('detail-panel').scrollIntoView({behavior:reduced?'auto':'smooth',block:'start'});}
}
function closePanel(){selected=-1;$('detail-panel').hidden=true;$('selection-prompt').hidden=false;$('topk-body').replaceChildren(make('p','topk-note','Select a salient patch.'));document.querySelectorAll('[data-anchor-index]').forEach(e=>{e.classList.remove('is-active');e.setAttribute('aria-pressed','false');});if(returnFocus?.isConnected)returnFocus.focus({preventScroll:true});}
$('previous').onclick=()=>selectAnchor(selected-1,false);$('next').onclick=()=>selectAnchor(selected+1,false);$('close-panel').onclick=closePanel;$('play-clips').onclick=playClips;$('print-report').onclick=printReport;
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('detail-panel').hidden){e.preventDefault();closePanel();}});
if(anchors.length)selectAnchor(0,false);
</script></body></html>
'''


def saliency_display(report, outdir, alpha=HEATMAP_ALPHA):
    """Write a JET heatmap overlay PNG without changing predictions or selection."""
    source = outdir / "prediction.npy"
    frame_path = outdir / "frame.png"
    output = outdir / "predicted_saliency.png"
    previous = report.get("prediction_display", {})
    alpha = float(alpha)
    if not source.is_file():
        if (previous.get("available") and previous.get("format") == HEATMAP_DISPLAY_FORMAT
                and previous.get("alpha") == alpha and output.is_file()):
            return previous
        return {"available": False, "reason": "No saved prediction.npy was found for this run."}
    if not frame_path.is_file():
        return {"available": False, "reason": "No saved frame.png was found for overlay display."}
    modified = source.stat().st_mtime_ns
    frame_modified = frame_path.stat().st_mtime_ns
    if (previous.get("available") and previous.get("source_mtime_ns") == modified
            and previous.get("frame_mtime_ns") == frame_modified
            and previous.get("format") == HEATMAP_DISPLAY_FORMAT
            and previous.get("alpha") == alpha and output.is_file()):
        return previous
    try:
        values = np.asarray(np.load(source, allow_pickle=False), dtype=np.float64)
        if values.ndim != 2 or not values.size:
            return {"available": False, "reason": "The saved prediction must be a non-empty two-dimensional map."}
        if not np.isfinite(values).any():
            return {"available": False, "reason": "The saved prediction contains no finite values."}
        frame_rgb = np.asarray(Image.open(frame_path).convert("RGB"))
        overlay, meta = saliency_heatmap_overlay(frame_rgb, values, alpha=alpha)
        Image.fromarray(overlay, mode="RGB").save(output)
    except (OSError, ValueError) as error:
        return {"available": False, "reason": f"Could not build saliency overlay: {error}"}
    return {"available": True, "image": output.name, "minimum": meta["minimum"], "maximum": meta["maximum"],
            "constant": meta["constant"], "alpha": meta["alpha"], "colormap": meta["colormap"],
            "format": meta["format"], "source_mtime_ns": modified, "frame_mtime_ns": frame_modified,
            "prediction_shape": meta["prediction_shape"], "frame_shape": meta["frame_shape"],
            "scaling": meta["scaling"]}


def prototype_overlap_data(anchor, matches):
    """Use the same top-k candidate IDs as prototype-overlap graph metadata."""
    def ids(node):
        value = node.get("topk_ids")
        return None if value is None else sorted(set(map(int, value)))
    anchor_ids = ids(anchor)
    match_ids = [ids(node) for node in matches]
    counts = Counter(p for group in match_ids if group is not None for p in group)
    known = sum(group is not None for group in match_ids)
    common = (sorted(p for p, count in counts.items() if count == len(matches))
              if known == len(matches) else None)
    per_match = []
    for node, group in zip(matches, match_ids):
        overlap = None if group is None or anchor_ids is None else sorted(set(group) & set(anchor_ids))
        recurring = None if group is None else [{"id": p, "count": counts[p]} for p in group if counts[p] >= 2]
        per_match.append({"node_id": node["id"], "topk_ids": group,
                          "with_anchor": overlap, "across_matches": recurring})
    return {"definition": f"{EXPLAIN_STAGE} top-k prototype candidate IDs; not forward-valid participation",
            "anchor_ids": anchor_ids, "match_count": len(matches), "matches_with_metadata": known,
            "common_to_all": common,
            "recurring": [{"id": p, "count": count} for p, count in sorted(counts.items()) if count >= 2],
            "per_match": per_match}


def temporal_view_payload(temporal, cutoff):
    """Compact temporal evidence for the HTML viewer."""
    if not temporal or not temporal.get("available"):
        return {"available": False, "reason": (temporal or {}).get("reason") or "Temporal evidence was not prepared for this report."}
    selection = temporal["selection"]
    matches = []
    for node in temporal["matches"]:
        matches.append({key: node.get(key) for key in (
            "id", "row", "col", "grid_h", "grid_w", "crop_file", "frame_file", "video", "target_name",
            "motion_distance", "motion", "flow", "clip", "prototype_graph_rank", "prototype_activation")})
        matches[-1].update(frame_number=node["target_index"] + 1 if node.get("target_index") is not None else None,
                           percentile=node.get("pred_percentile"),
                           label="salient" if (node.get("pred_percentile") or 0) >= cutoff else "non-salient")
    flow = temporal["anchor_flow"]
    return {"available": True, "prototype_id": selection["selected_prototype_id"],
            "mean_distance": selection["selected_mean_motion_distance"],
            "candidates": [{"id": c["prototype_id"], "activation": c["anchor_activation"],
                            "score": c["mean_motion_distance"], "members": c["descriptor_count"]}
                           for c in selection["candidate_scores"]],
            "top_activations": temporal.get("top_activations", []),
            "anchor": {"motion": temporal["anchor_motion"], "flow": flow, "clip": temporal.get("anchor_clip"),
                       "descriptor_source": temporal.get("anchor_descriptor_source")},
            "group": selection.get("group_motion"), "matches": matches,
            "gaps": flow.get("gaps", []), "default_gap": flow.get("default_gap")}


def report_view_payload(report):
    meta, frame = report["protocol"], report["frame"]
    cutoff = meta["saliency_percentile"]
    entries = []
    min_group = meta.get("min_group_size", MIN_GROUP_SIZE)
    for entry in report["anchors"]:
        anchor = entry["anchor"]
        anchor_data = {key: anchor[key] for key in ("id", "row", "col", "grid_h", "grid_w", "crop_file")}
        anchor_data["percentile"] = anchor.get("replayed_pred_percentile", anchor.get("pred_percentile", 0.))
        anchor_data.update(video=frame["video"], frame_number=frame["target_index"]+1,
                           target_name=frame["target_name"])
        tabs = []
        for group in visual_groups_of(entry):
            query = group.get("query") or {"status": "skipped_empty", "node_ids": []}
            matches = []
            for node in group["matches"]:
                item = {key: node[key] for key in ("id", "row", "col", "grid_h", "grid_w", "crop_file", "video", "target_name")}
                item.update(frame_file=node.get("frame_file"),
                            frame_number=node["target_index"]+1 if node.get("target_index") is not None else None)
                matches.append(item)
            tabs.append({"prototype_id": group.get("prototype_id"), "activation": group.get("activation"),
                         "activation_rank": group.get("activation_rank"),
                         "mean_similarity": group.get("mean_visual_similarity"), "matches": matches,
                         "query_status": query["status"], "truncated": bool(query.get("possibly_truncated")),
                         "pattern_analysis": extract_pattern_analysis(query.get("text", ""), len(matches)),
                         "analysis_text": query_status_text(query, min_group),
                         "lowlevel": {key: (group.get("lowlevel") or {}).get(key) for key in
                                      ("available", "statements", "paragraph", "patch_labels", "labels", "reason")}})
        selection = entry.get("prototype_selection") or {}
        candidates = [{"id": c["prototype_id"], "activation": c.get("anchor_activation"),
                       "score": c.get("mean_visual_similarity"), "members": c.get("graph_patch_count")}
                      for c in selection.get("candidate_scores", [])]
        entries.append({"anchor": anchor_data, "visual_tabs": tabs, "visual_candidates": candidates,
            "temporal": temporal_view_payload(entry.get("temporal"), cutoff),
            "signals": entry.get("signals") or {},
            "explanation_facts": entry.get("explanation_facts") or [],
            "explanation": entry.get("explanation") or {"available": False, "reason": "not generated"},
            "category_contributions": (entry.get("explanation_inputs") or {}).get("category_contributions")
                                      or category_contributions(entry.get("signals")),
            "gate": (entry.get("explanation_inputs") or {}).get("gate")})
    temporal_protocol = report.get("temporal_protocol") or {}
    return {"stage": (report.get("protocol") or {}).get("stage") or "stage4",
            "video": frame["video"], "frame_name": frame["target_name"], "frame_number": frame["target_index"]+1,
            "width": frame.get("input_w", 640), "height": frame.get("input_h", 360),
            "frame_file": "frame.png", "cutoff": cutoff, "top_k": meta["top_k"],
            "status": report["status"], "error": report.get("error"), "map": report["prediction_display"],
            "model": report.get("llm", {}).get("model_id") or meta.get("llm_model") or LLM_MODEL,
            "patch_grid_cols": int(meta.get("patch_grid_cols") or (meta["top_k"] + 1)),
            "temporal_enabled": bool(temporal_protocol.get("enabled")),
            "temporal_reason": temporal_protocol.get("reason"),
            "flow_scale": (temporal_protocol.get("flow") or {}).get("display_scale_px_per_frame"),
            "flow_color_stops": temporal_protocol.get("flow_color_stops")
                                or [[stop, "#%02x%02x%02x" % color] for stop, color in FLOW_COLOR_STOPS],
            "clip_fps": (temporal_protocol.get("clips") or {}).get("fps", TEMPORAL_CLIP_FPS),
            "source_names": list((report.get("signal_settings") or {}).get("source_names") or SOURCE_NAMES),
            # {"visual:7": "explanation/activation_visual_7.png", ...}: where each concept fires in this frame.
            "activation_maps": {key: value["file"] for key, value in
                                ((report.get("explanation_maps") or {}).get("activation_images") or {}).items()},
            "priority_maps": priority_maps(report.get("explanation_maps")),   # M of each source over the frame
            "activation_grid": (report.get("explanation_maps") or {}).get("grid"),
            "anchors": entries}


def figure_markdown(fig):
    """The level-1 figure's content as text (the pictures are only in report.html)."""
    if not fig.get("available"):
        return []
    md = [f"**{fig['headline']['text']}**", ""] + ([fig["caution"], ""] if fig.get("caution") else [])
    md += ["| What the concept gate responds to | Share of the patch's score |", "| --- | --- |"]
    for term in fig["terms"]:
        code = f" ({term['code']})" if term.get("code") and term["named"] else ""
        md.append(f"| {term['name']}{code}".replace("\n", " ") + f" | {term['percent']}% |")
    note = fig["rest"].get("text")
    md += [f"| Everything else{f' ({note[0].lower() + note[1:]})' if note else ''} | {fig['rest']['percent']}% |", ""]
    if fig["context"].get("available"):
        md += [fig["context"]["text"], ""]
    similar = fig["similar"]
    if similar.get("available"):
        md += [f"Similar patch that ranks lower, cell ({similar['cell'][0]}, {similar['cell'][1]}): {similar['text']}", ""]
    return md + [fig["note"], ""]


def explanation_markdown(ex):
    """The fixed explanation template as Markdown (same content as the Explanation panel)."""
    if not ex.get("available") or ex.get("template") != "gate_scoring_sheet_v1":
        return ["### Explanation", "", f"Unavailable: {ex.get('reason') or 'rebuild the report'}", ""]
    fmt = lambda v, d=2: "—" if v is None else f"{v:.{d}f}"
    pct = lambda v: "—" if v is None else f"{round(v)}th pct"
    md = ["### Explanation", "", *figure_markdown(ex.get("figure") or {}), "#### Numbers behind the figure", "",
          f"**How the {stage_dash()} gate is computed**", "",
          *(line for e in ex["equations"] for line in (f"{e['label']}: {e['text']}", "", f"$${e['tex']}$$", "")),
          "**This patch in detail**", "",
          " → ".join(f"{s['label']}: {s['value']}" for s in ex["path"]), ""]
    c = ex["coverage"]
    md += [f"{stage_dash().capitalize()} gate rank {c['gate_rank']} of {c['out_of']}; final saliency rank {c['saliency_rank']} of "
           f"{c['out_of']}" + ("" if c["in_gate_top"] else f"; not among the {stage_dash()} top {c['salient_count']} "
                               f"(final rank set after stage {stage_number()})") + ".", ""]
    rows = ex["sources"]["rows"]
    md += ["| | " + " | ".join(r["label"] for r in rows) + " |", "| --- |" + " --- |" * len(rows),
           "| Source-derived saliency M | " + " | ".join(f"{fmt(r['M'])} ({pct(r['M_pct'])})" for r in rows) + " |",
           "| Contribution weight w | " + " | ".join(fmt(r["w"]) for r in rows) + " |",
           "| Significant (w > 1/3) | " + " | ".join("☑" if r["significant"] else "☐" for r in rows) + " |",
           "| w·M | " + " | ".join(fmt(r["wM"]) for r in rows) + " |",
           "| Share of the gate | " + " | ".join("—" if r["share"] is None else f"{100 * r['share']:.0f}%" for r in rows) + " |",
           "", f"{stage_dash().capitalize()} gate = Σ w·M = {fmt(ex['sources']['gate'])}× frame average.", ""]
    for sec in ex["sections"]:
        sheet = sec["sheet"]
        md += [f"#### {sheet.get('title', sec['source'])}", ""]
        if sec["source"] == "position":
            ds = sheet.get("dataset_saliency")
            md += [f"- Position prior M_pos {fmt(sheet['M'])} ({pct(sheet['M_pct'])}, rank {sheet['M_rank']}); "
                   f"w_pos {fmt(sheet['w'])}; w·M {fmt(sheet['wM'])}; dataset saliency in this block "
                   + (f"{pct(ds['mean'])} ± {fmt(ds['std'], 0)}" if ds else "—") + ".", ""]
        elif sheet.get("available"):
            cols = sheet["columns"]
            md += ["| Concept | " + " | ".join(cols[k] for k in ("activation", "unary_pct", "unary_dataset",
                                                                  "context_pct", "share_of_M", "gate_part")) + " |",
                   "| --- |" + " --- |" * 6]
            for row in sheet["rows"]:
                ud = row["unary_dataset"]
                md.append(f"| {row['name']} | {fmt(row['activation'])} | {pct(row['unary_pct'])} | "
                          + (f"{pct(ud['mean'])} ± {fmt(ud['std'], 0)}" if ud else "—")
                          + f" | {pct(row['context_pct'])} | {100 * (row['share_of_M'] or 0):.0f}% | {fmt(row['gate_part'], 3)} |")
            if sheet.get("other"):
                md.append(f"| {sheet['other']['count']} other slots | | | | | "
                          f"{100 * (sheet['other']['share_of_M'] or 0):.0f}% | {fmt(sheet['other']['gate_part'], 3)} |")
            t = sheet["total"]
            md += [f"| **Total w·M** | | | | | M {fmt(t['M'])} × w {fmt(t['w'])} | **{fmt(t['wM'], 3)}** |", ""]
        others = sec.get("others")
        if others and others["rows"]:
            md += [f"*{others['title']}*", "", "| Cell | w_vis | w_tmp | w_pos | M_vis | M_tmp | M_pos | Gate | Reason |",
                   "| --- |" + " --- |" * 8]
            for row in others["rows"]:
                md.append(f"| ({row['cell'][0]}, {row['cell'][1]}) | " + " | ".join(
                    fmt(row.get(k)) for k in ("w_vis", "w_tmp", "w_pos", "M_vis", "M_tmp", "M_pos", "gate"))
                    + f" | {row['reason']} |")
            md.append("")
    if ex.get("size"):
        md += [f"Explanation size: {ex['size']['terms']} of {ex['size']['of']} gate terms cover "
               f"{round(100 * ex['size']['coverage'])}% of this patch's gate.", ""]
    return md


def write_reports(report, outdir, heatmap_alpha=None):
    outdir = Path(outdir)
    if heatmap_alpha is None:
        heatmap_alpha = report.get("protocol", {}).get("heatmap_alpha", HEATMAP_ALPHA)
    heatmap_alpha = float(heatmap_alpha)
    report.setdefault("protocol", {})["heatmap_alpha"] = heatmap_alpha
    report["prediction_display"] = saliency_display(report, outdir, alpha=heatmap_alpha)
    maps = report.get("explanation_maps") or {}
    if maps.get("available") and (outdir / "frame.png").is_file():
        images = maps.get("images") or {}
        if not images or not all((outdir / v["file"]).is_file() for v in images.values()):
            try:   # frame-level contribution and gate heatmaps, rendered once
                maps["images"] = render_frame_maps(maps, outdir / "frame.png", outdir, heatmap_alpha)
            except (OSError, ValueError) as error:
                maps["images"] = {}
                print(f"Pipeline maps not rendered: {error}", flush=True)
        # Where each concept fires in this frame (activation a_ij heatmaps): every decoder slot at
        # each anchor, every described visual prototype and the matched temporal prototype.
        wanted = set()
        table = slot_table(maps)
        for entry in report["anchors"]:
            cell = anchor_grid_cell(entry, maps)
            wanted |= {(s["source"], int(s["prototype_id"])) for s in table.get(cell) or [] if s.get("valid")}
            wanted |= {("visual", int(g["prototype_id"])) for g in visual_groups_of(entry)
                       if g.get("prototype_id") is not None}
            selection = ((entry.get("temporal") or {}).get("selection") or {})
            if selection.get("selected_prototype_id") is not None:
                wanted.add(("temporal", int(selection["selected_prototype_id"])))
        images = maps.get("activation_images") or {}
        if any(f"{s}:{p}" not in images or not (outdir / images[f"{s}:{p}"]["file"]).is_file() for s, p in wanted):
            try:
                maps["activation_images"] = render_activation_maps(maps, outdir / "frame.png", outdir, wanted,
                                                                   heatmap_alpha)
            except (OSError, ValueError) as error:
                maps["activation_images"] = {}
                print(f"Concept activation maps not rendered: {error}", flush=True)
    for entry in report["anchors"]:
        for group in visual_groups_of(entry):
            group["prototype_overlap"] = prototype_overlap_data(entry["anchor"], group["matches"])
            group["pattern_analysis"] = extract_pattern_analysis(
                (group.get("query") or {}).get("text", ""), len(group["matches"]))
        entry["explanation_facts"] = explanation_facts(entry)
        try:
            entry["explanation"] = explain_patch(
                flow_chart_info(entry, report), outdir, alpha=heatmap_alpha)
        except (KeyError, TypeError, ValueError, OSError) as error:   # never block the report
            entry["explanation"] = {"available": False, "reason": f"flow chart failed: {error}"}
    dump_json(outdir / "report.json", report)
    payload = json.dumps(report_view_payload(report), allow_nan=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    stage = (report.get("protocol") or {}).get("stage") or "stage4"
    (outdir / "report.html").write_text(REPORT_HTML.replace("__GATE_MATH__", gate_math_json(stage)).replace("__REPORT_DATA__", payload), encoding="utf-8")
    frame, meta = report["frame"], report["protocol"]
    md = ['# Visual pattern report', '',
          f"Video {frame['video']} · {frame['target_name']} · frame position {frame['target_index']+1} · {report['status']}", '',
          '![Selected frame and salient anchors](salient_anchors.png)', '']
    if report["prediction_display"].get("available"):
        md += ['![Predicted saliency overlay on the original frame](predicted_saliency.png)', '',
               'Blue = lower predicted saliency; red = higher predicted saliency. Colors are normalized within each frame.', '']
    if report.get("error"):
        md += [report["error"], '']
    for entry in report["anchors"]:
        anchor = entry["anchor"]
        md += [f"## Anchor {anchor['id']}: cell ({anchor['row']}, {anchor['col']})", '',
               f"Video {frame['video']} · frame {frame['target_index']+1} ({frame['target_name']})", '',
               f"![Anchor]({anchor['crop_file']})", '']
        for group in visual_groups_of(entry):
            query = group.get("query") or {"status": "skipped_empty", "node_ids": []}
            act = "" if group.get("activation") is None else f" · activation {group['activation']:.2f}"
            md += [f"### Visual prototype P{group.get('prototype_id')}{act}", '',
                   query_status_text(query, meta.get("min_group_size", MIN_GROUP_SIZE)), '',
                   '| Match number | Node | Video / frame | Similarity |', '| --- | --- | --- | --- |']
            for number, node in enumerate(group["matches"], 1):
                identity = (str(node["video"])+" / "+str(node["target_name"])).replace('|', '\\|')
                md.append(f"| {number} | {node['id']} | {identity} | {node.get('visual_score', float('nan')):.3f} |")
            md.append('')
            lowlevel = group.get("lowlevel") or {}
            md += ['#### Measured low-level similarities', '']
            if not lowlevel.get("available"):
                md += [f"Not computed: {lowlevel.get('reason', 'unavailable')}", '']
            elif not lowlevel.get("statements") and not lowlevel.get("paragraph"):
                md += ['None beyond chance.', '']
            else:
                md += [f"- {line}" for line in lowlevel.get("statements") or []] + ['']
                if lowlevel.get("paragraph"):
                    md += [lowlevel["paragraph"], '']
            analysis = group.get("pattern_analysis") or {}
            if analysis.get("title"):
                md += [f"Pattern (LLM): **{analysis['title']}** — {analysis.get('description') or ''}", '']
            if analysis.get("semantic_similarity"):
                md += [f"Semantic similarity (LLM): {analysis['semantic_similarity']}", '']
        temporal = entry.get("temporal") or {}
        md += ['### Temporal evidence', '']
        if not temporal.get("available"):
            md += [f"Unavailable: {temporal.get('reason', 'not prepared')}", '']
        else:
            selection, group = temporal["selection"], temporal["selection"].get("group_motion") or {}
            md += [f"Selected temporal prototype {selection['selected_prototype_id']} "
                   f"(candidates {selection['top_activated_prototype_ids']}; mean motion distance "
                   f"{selection['selected_mean_motion_distance']}).", '']
            if group.get("available"):
                share = "" if group["dominant_share"] is None else f" ({100*group['dominant_share']:.1f}% of moving mass)"
                md += [f"Prototype motion: {group['speed_mean']:.3f} ± {group['speed_std']:.3f} px/frame; "
                       f"direction {group['direction'] or 'mixed'}{share}; "
                       f"static mass {100*group['static_fraction_mean']:.1f}%.", '']
            md += ['| Match | Node | Video / frame | Motion distance | Speed (px/frame) | Direction |',
                   '| --- | --- | --- | --- | --- | --- |']
            for number, node in enumerate(temporal["matches"], 1):
                motion = node.get("motion") or {}
                identity = (str(node["video"])+" / "+str(node["target_name"])).replace('|', '\\|')
                md.append(f"| {number} | {node['id']} | {identity} | {node['motion_distance']:.4f} | "
                          f"{motion.get('speed', float('nan')):.3f} | {motion.get('direction') or motion.get('role', '')} |")
            md.append('')
        md += explanation_markdown(entry.get("explanation") or {})
    (outdir / "report.md").write_text('\n'.join(md), encoding="utf-8")


def resolve_anchor_source(args, frame, manifest):
    """Original RGB path of the target frame (for flow), honoring --dataset-dir."""
    recorded = frame.get("source_path")
    if recorded and Path(recorded).is_file():
        return str(Path(recorded).resolve())
    root = resolve_load_root(args, frame, manifest)
    candidate = Path(root) / str(frame["video"]) / "images" / str(frame["target_name"])
    if not candidate.is_file():
        raise FileNotFoundError(f"Target RGB frame not found for flow: {recorded} or {candidate}.")
    return str(candidate.resolve())


def open_temporal_sources(args, helper, manifest, frame, extras, outdir, replay_atol=.005):
    """Open the temporal graph and flow store; (None, None, dir, reason) when unavailable."""
    if extras.get("temporal") is None:
        return None, None, None, "The checkpoint has no temporal concept bank."
    if args.no_temporal:
        return None, None, None, "Temporal evidence disabled with --no-temporal."
    value = args.temporal_graph_dir or getattr(helper, "TEMPORAL_OUTPUT_DIR", None)
    if not value:
        return None, None, None, "No temporal graph directory (set --temporal-graph-dir)."
    directory = Path(value).expanduser().resolve()
    if not (directory / "graph.sqlite").is_file():
        return None, None, directory, f"Temporal graph not found: {directory / 'graph.sqlite'}."
    stage = getattr(helper, "TEMPORAL_STAGE", "temporal")
    tgraph = PrototypeGroupRetriever(helper, directory, stage=stage)
    try:
        if tgraph.manifest.get("checkpoint_sha256") != manifest.get("checkpoint_sha256"):
            raise ValueError("Temporal graph was extracted with a different checkpoint than the visual graph.")
        t = extras["temporal"]
        if tgraph.prototype_count != t["m"]:
            raise ValueError(f"Temporal graph bank has {tgraph.prototype_count} prototypes; replay has {t['m']}.")
        if frame.get("query_mode") != "on_demand":
            row = tgraph.con.execute("SELECT id FROM frames WHERE dataset=? AND video=? AND target_index=?",
                                     (frame["dataset"], frame["video"], frame["target_index"])).fetchone()
            if row is not None:
                ids = [int(r[0]) for r in tgraph.con.execute(
                    "SELECT id FROM nodes WHERE frame_id=? AND stage=? ORDER BY row,col", (row[0], stage))]
                cached = tgraph.frame_activations(row[0], ids)
                live = t["weights"].reshape(-1, t["m"])
                if cached.shape != live.shape or not np.allclose(live, cached, atol=replay_atol, rtol=.005):
                    raise ValueError("Replayed temporal activations differ from the temporal graph cache.")
        fc = load_module(args.temporal_cluster_script, "_report_form_temporal_clusters")
        vt = None  # flow graphics are built in; --temporal-viewer-script is no longer needed
        cache = args.temporal_flow_cache or (manifest.get("model_config") or {}).get("temporal_cache_dir")
        if not cache:
            raise ValueError("No optical-flow window cache: pass --temporal-flow-cache.")
        roots = []
        for mapping in args.image_root:
            old, sep, new = mapping.partition("=")
            if not sep:
                raise ValueError("--image-root must be OLD_ROOT=NEW_ROOT.")
            roots.append((old, new))
        motion = TemporalMotionStore(fc, vt, cache, bank_dir=args.temporal_bank_dir, flow_scale=args.flow_scale,
                                     workdir=outdir, gpu=args.flow_gpu, raft_weights=args.raft_weights,
                                     image_roots=roots, raw_flow_dirs=args.raw_flow_dir,
                                     cpu_display_fallback=not args.exact_display_flow)
        motion.clip_frames, motion.clip_fps = int(args.clip_frames), float(args.clip_fps)
        frame["source_path"] = resolve_anchor_source(args, frame, manifest)
        print(f"Temporal graph: {directory}; N={tgraph.group_size}; flow cache {motion.source.index}; "
              f"gaps {motion.gaps}; display scale {motion.display_scale:.3f} px/frame.", flush=True)
        return tgraph, motion, directory, None
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as error:
        tgraph.close()
        print(f"Temporal evidence unavailable: {error}", flush=True)
        return None, None, directory, str(error)


def temporal_evidence(anchor, frame, t, tgraph, motion, temporal_dir, outdir, query_patch_count):
    """Temporal prototype retrieval and flow graphics for one salient anchor."""
    row, col = map_cell(anchor["row"], anchor["col"], anchor["grid_h"], anchor["grid_w"], t["h"], t["w"])
    weights = np.asarray(t["weights"][row, col], dtype=np.float64)
    node = {"id": anchor["id"], "dataset": frame["dataset"], "video": frame["video"],
            "target_index": frame["target_index"], "target_name": frame["target_name"],
            "source_path": frame["source_path"], "row": row, "col": col, "grid_h": t["h"], "grid_w": t["w"]}
    cached = motion.descriptor(node)
    samples, recomputed = motion.patch_flow(node, cached["raw_pair_keys"] if cached else None)
    check = None
    if cached is not None:
        check = {"max_histogram_difference": float(np.max(np.abs(np.asarray(cached["flow_hist"]) - recomputed["flow_hist"]))),
                 "speed_difference": float(abs(float(cached["flow_magnitude"]) - float(recomputed["flow_magnitude"])))}
    descriptor = cached if cached is not None else recomputed
    anchor_flow = motion.render(samples, outdir, f"anchor_{anchor['id']}")
    # Clip of the anchor's displayed (stage4) cell, matching its static crop.
    anchor_clip = motion.render_clip(dict(anchor, source_path=frame["source_path"],
                                          target_index=frame["target_index"], target_name=frame["target_name"]),
                                     outdir, f"anchor_{anchor['id']}")
    hits, trace = select_temporal(tgraph, motion, node, descriptor, weights, query_patch_count)
    matches = []
    for hit in hits:
        match = tgraph.node(hit["node_id"])
        match.update(motion_distance=hit["motion_distance"], query_motion_rank=hit["query_motion_rank"],
                     prototype_graph_rank=hit["prototype_graph_rank"],
                     prototype_activation=hit["prototype_activation"], motion=hit["motion"],
                     selected_temporal_prototype_id=trace["selected_prototype_id"])
        save_match_assets(match, temporal_dir, outdir, prefix="t_")
        cached_match = motion.descriptor(match)
        match_samples, _ = motion.patch_flow(match, cached_match["raw_pair_keys"] if cached_match else None)
        match["flow"] = motion.render(match_samples, outdir, f"t_node_{match['id']}")
        match["clip"] = motion.render_clip(match, outdir, f"t_node_{match['id']}")
        matches.append(match)
    order = np.lexsort((np.arange(len(weights)), -weights))[:TEMPORAL_PROTOTYPE_COUNT]
    return {"available": True, "anchor_cell": [row, col], "grid": [t["h"], t["w"]],
            "top_activations": [{"prototype_id": int(p), "activation": float(weights[p])} for p in order],
            "anchor_motion": motion_summary(descriptor),
            "anchor_descriptor_source": "window_cache" if cached is not None else "recomputed_from_raw_flow",
            "anchor_descriptor_check": check, "anchor_flow": anchor_flow, "anchor_clip": anchor_clip,
            "selection": trace, "matches": matches}


def check_graph_stage(source_dir):
    """Fail early, with the fix, when the prototype graph was built for another stage
    (before the graph reader looks for this stage's activation cache)."""
    path = Path(source_dir) / "manifest.json"
    try:
        graph_stage = json.loads(path.read_text()).get("graph_stage") or "stage4"
    except (OSError, ValueError):
        return   # the graph reader reports a missing or broken manifest itself
    if graph_stage != EXPLAIN_STAGE:
        hint = (f"Add --stage {graph_stage} to explain this graph, or pass a {EXPLAIN_STAGE} graph "
                f"(generate_prot_graph.py --stage {EXPLAIN_STAGE}) with --prototype-graph-dir.")
        raise ValueError(f"{source_dir} is a {graph_stage} prototype graph, but the report is explaining "
                         f"{EXPLAIN_STAGE}{'' if EXPLAIN_STAGE != 'stage4' else ' (the default)'}. {hint}")


def prepare(args):
    helper = load_module(args.prototype_script, "_pattern_prototype_graph")
    set_explain_stage(args.stage or "stage4", helper)
    source_dir = Path(args.prototype_graph_dir or helper.OUTPUT_DIR).resolve()
    frame_label = args.frame_name or f"frame_{args.frame_no}"
    stage_suffix = "" if EXPLAIN_STAGE == "stage4" else f"_{EXPLAIN_STAGE}"
    outdir = Path(args.output or SCRIPT_DIR / "pattern_report_outputs" /
        (args.video_id + '_' + frame_label + stage_suffix)).resolve()
    if outdir.exists():
        raise FileExistsError(f"Output already exists: {outdir}. Use --describe-only to finish an existing report, or choose a new --output.")
    check_graph_stage(source_dir)
    with PrototypeGroupRetriever(helper, source_dir, stage=EXPLAIN_STAGE) as graph:
        manifest = graph.manifest
        frame = select_frame(graph.con, args.video_id, args.dataset, args.frame_name, args.frame_no,
                             required=False) or {"query_mode": "on_demand"}
        provider, llm_model = llm_selection(args)
        minimum = getattr(args, "min_group_size", MIN_GROUP_SIZE)
        query_patch_count = getattr(args, "query_patch_count", QUERY_PATCH_COUNT)
        query_limit = min(query_patch_count or graph.group_size, graph.group_size)
        threshold_args = {name: getattr(args, name) for name in (
            "min_stage4_cosine", "stage4_cosine_relaxation", "max_rgb_mae", "min_rgb_structure_cosine")}
        thresholds = resolve_match_thresholds(**threshold_args)
        print(f"Prototype graph: {source_dir}; N={graph.group_size} connected patches per prototype. "
              f"Each anchor compares its top-{min(ANCHOR_PROTOTYPE_COUNT, graph.prototype_count)} activated prototype groups.", flush=True)
        if getattr(args, "visual_graph_dir", None) is not None:
            print("Prototype-group retrieval does not use a separate visual graph.", flush=True)
        print(f"All match thresholds required: stage4 cosine >= {thresholds['min_stage4_cosine']:.4f}; "
              f"RGB MAE <= {thresholds['max_rgb_mae']:.4f}; "
              f"RGB structure cosine >= {thresholds['min_rgb_structure_cosine']:.4f}.", flush=True)
        if args.top_k != TOP_K:
            print("--top-k is a legacy option. Use --query-patch-count for matches and --patch-grid-cols for row size.", flush=True)
        print(f"Within the winning graph group: retain up to {query_limit} non-anchor patches "
              "by visual similarity; fewer available matches are not padded.", flush=True)
        outdir.mkdir(parents=True)
        (outdir / "crops").mkdir(); (outdir / "frames").mkdir()
        if frame.get('query_mode') == 'on_demand':
            print(f'Inferring {args.video_id}/{frame_label} from its exact full-history dataset window (not stored in graph)…', flush=True)
        else:
            print(f'Replaying {frame["video"]}/{frame["target_name"]} with the original temporal context…', flush=True)
        anchors, extras, replay = replay_frame(args, helper, graph, frame, manifest, outdir)
        # GPU references from replay_frame have now left scope.
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        report = {"schema_version": 2, "status": "prepared", "created_at": datetime.now(timezone.utc).isoformat(),
            "frame": frame, "replay": replay, "protocol": {"stage": EXPLAIN_STAGE, "saliency_percentile": args.saliency_percentile,
            "percentile_definition": f"ascending midrank of mean raw predicted saliency_map per {EXPLAIN_STAGE} grid cell within its own frame; ties preserved",
            "retrieval_mode": PROTOTYPE_RETRIEVAL_MODE,
            "anchor_prototype_count": ANCHOR_PROTOTYPE_COUNT,
            "prototype_selection": f"highest mean anchor-to-member visual similarity among top-{ANCHOR_PROTOTYPE_COUNT} activated prototype groups",
            "visual_similarity_formula": helper.SIMILARITY_FORMULA,
            "graph_group_size": graph.group_size, "graph_group_size_source": graph.group_size_source,
            "top_k": query_limit, "legacy_requested_top_k": args.top_k,
            "query_patch_count": query_patch_count,
            "query_patch_count_excludes_anchor": True,
            "top_k_before_saliency_split": True, "thresholds": thresholds,
            "cached_graph_thresholds": None, "min_group_size": minimum,
            "heatmap_alpha": float(getattr(args, "heatmap_alpha", HEATMAP_ALPHA)),
            "patch_grid_cols": int(getattr(args, "patch_grid_cols", PATCH_GRID_COLS) or (query_limit + 1)),
            "heatmap_display": HEATMAP_DISPLAY_FORMAT,
            "llm_provider": provider, "llm_model": llm_model,
            "other_videos_only": True, "max_matches_per_video": 1,
            "video_identity": "(dataset, video)", "top_k_after_video_deduplication": True,
            "ranking": "select prototype by full-group mean visual similarity; filter its non-anchor patches by ALL metric thresholds; rank survivors by visual_score descending, node ID ascending; keep one patch per (dataset, video) excluding the anchor video; retain query_patch_count (0 means all distinct-video survivors)",
            "source_graph": str(source_dir), "prototype_graph": str(source_dir),
            "source_manifest_sha256": graph.manifest_sha256, "edge_source": graph.source,
            "anchor_in_llm_inputs": True, "queries_per_anchor": 1, "query_scope": "anchor_plus_all_matches",
            "anchor_self_membership": "included in group mean; omitted from matches to avoid duplicate input",
            "empty_group_policy": "skip without refilling", "small_group_policy": "skip anchors below minimum retrieved matches"}, "anchors": []}
        tgraph, motion, temporal_dir, temporal_reason = open_temporal_sources(
            args, helper, manifest, frame, extras, outdir, replay_atol=args.replay_atol)
        report["temporal_protocol"] = {
            "enabled": tgraph is not None, "reason": temporal_reason,
            "retrieval_mode": TEMPORAL_RETRIEVAL_MODE, "anchor_prototype_count": TEMPORAL_PROTOTYPE_COUNT,
            "query_patch_count": args.temporal_patch_count, "temporal_graph": str(temporal_dir) if temporal_dir else None,
            "temporal_output_path": (extras.get("temporal") or {}).get("path"),
            "flow": motion.settings() if motion is not None else None,
            "clips": {"frames": args.clip_frames, "fps": args.clip_fps, "max_side": TEMPORAL_CLIP_MAX_SIDE,
                      "alignment": "all clips end on their target frame; played once together"},
            "flow_color_stops": [[stop, "#%02x%02x%02x" % color] for stop, color in FLOW_COLOR_STOPS],
            "flow_color_mapping": "log1p(speed) / log1p(display scale), clipped to [0, 1]"}
        lowlevel_state, lowlevel_reason = open_lowlevel(args, helper, graph, source_dir)
        if lowlevel_state is None:
            print(f"Low-level similarity unavailable: {lowlevel_reason}", flush=True)
        report["lowlevel_protocol"] = {
            "enabled": lowlevel_state is not None, "reason": lowlevel_reason,
            "group": "anchor plus its visual matches (the images sent to the LLM)",
            "pool_size": len(lowlevel_state["pool"]) if lowlevel_state else None,
            "pool_source": f"random {EXPLAIN_STAGE} patches of the visual graph", "alpha": LOWLEVEL_ALPHA,
            "null_groups": LOWLEVEL_NULL_GROUPS, "thresholds": lowlevel_state["thresholds"] if lowlevel_state else None,
            "prompt_version": PROMPT_VERSION}
        report["signal_settings"] = {"slot_outputs": {k: list(v) for k, v in CONCEPT_SLOT_OUTPUTS.items()},
                                     "slot_layout": [[src, list(path)] for src, path in CONCEPT_SLOT_LAYOUT],
                                     "source_weight_output": list(SOURCE_WEIGHT_OUTPUT) if SOURCE_WEIGHT_OUTPUT else None,
                                     "source_contribution_output": list(SOURCE_CONTRIBUTION_OUTPUT) if SOURCE_CONTRIBUTION_OUTPUT else None,
                                     "decoder_diagnostics": REPLAY_DECODER_DIAGNOSTICS,
                                     "source_names": list(SOURCE_NAMES),
                                     "candidate_output_keys": extras.get("signal_candidates", [])}
        # Explanation inputs computed once per frame: decoder scores of every patch in
        # this frame, and the dataset-wide speed reference for temporal percentiles.
        grid_h, grid_w = replay["grid"]
        anchor_table = frame_score_table(extras["signals"], grid_h, grid_w)
        position_table = position_saliency_table(graph.con)
        frame_ctx = frame_context(extras["signals"], outdir, grid=(grid_h, grid_w))
        # Unary / contextual score maps of the frame for the flow-chart explanation
        # (saved in report.json so --view-only can rebuild the images without the model).
        weight_grids = frame_source_grids(extras["signals"], grid_h, grid_w)
        report["explanation_maps"] = frame_score_maps(anchor_table, frame_ctx.get("gates"), (grid_h, grid_w),
                                                     lam=PRIORITY_LAMBDA, tau=PRIORITY_TAU,
                                                     weights=weight_grids)
        if isinstance(report["explanation_maps"], dict):
            report["explanation_maps"]["stage"] = EXPLAIN_STAGE
        speed_reference, speed_reason = None, None
        if tgraph is not None:
            try:
                speed_reference = temporal_speed_reference(
                    tgraph, motion, args.lowlevel_cache_dir or SCRIPT_DIR / "lowlevel_cache")
            except (OSError, ValueError, KeyError) as error:
                speed_reason = str(error)
                print(f"Temporal speed reference unavailable: {error}", flush=True)
        report["explanation_protocol"] = {
            "anchor_score_reference": "same-source valid concept slots at every patch of the target frame",
            "match_score_reference": "same-source valid concept slots at every patch of each match's own frame",
            "speed_reference": (speed_reference or {}).get("definition"), "speed_reference_reason": speed_reason,
            "speed_reference_frames": (speed_reference or {}).get("frames"),
            "speed_reference_patches": len((speed_reference or {}).get("speeds") or []),
            "match_scores": "skipped (--no-match-scores)" if args.no_match_scores else "computed",
            "position_saliency": position_table, "concept_share_mode": CONCEPT_SHARE_MODE}
        member_nodes = []   # per anchor: graph members of the selected prototypes, for unary scoring
        try:
            for anchor in anchors:
              print(f'Finding visual matches for each top-3 prototype of salient node {anchor["id"]}…', flush=True)
              found, selection = graph.select_groups(anchor, query_patch_count=query_patch_count, **threshold_args)
              visual_groups = []
              for found_group in found:
                  pid = found_group["prototype_id"]
                  matches = []
                  for hit in found_group["hits"]:
                      node = graph.node(hit["node_id"])
                      node.update({key: float(hit[key]) for key in (*METRICS, "visual_score")})
                      node.update(selected_prototype_id=pid,
                                  query_visual_similarity_rank=hit["query_visual_similarity_rank"],
                                  prototype_graph_rank=hit["prototype_graph_rank"],
                                  prototype_activation=hit["prototype_activation"])
                      matches.append(save_match_assets(node, source_dir, outdir))
                  validate_retrieved_matches(anchor, matches, report)
                  split = split_matches(matches, args.saliency_percentile)
                  group = {"prototype_id": pid, "activation_rank": found_group["activation_rank"],
                           "activation": found_group["activation"],
                           "mean_visual_similarity": found_group["mean_visual_similarity"],
                           "graph_patch_count": found_group["graph_patch_count"], "ranking": found_group["ranking"],
                           "matches": matches, "matched_video_count": len({(n["dataset"], n["video"]) for n in matches}),
                           "groups": {name: [n["id"] for n in members] for name, members in split.items()}}
                  if lowlevel_state is None:
                      group["lowlevel"] = {"available": False, "reason": lowlevel_reason}
                  else:
                      try:
                          group["lowlevel"] = lowlevel_for_anchor(lowlevel_state, anchor, matches, frame, outdir, args, manifest)
                      except (OSError, ValueError) as error:
                          print(f'Anchor {anchor["id"]} P{pid}: low-level similarity failed: {error}', flush=True)
                          group["lowlevel"] = {"available": False, "reason": str(error)}
                  group["query"] = new_anchor_query(anchor, matches, minimum, lowlevel_statements_of(group))
                  ranking = found_group["ranking"]
                  print(f'Anchor {anchor["id"]} · P{pid} (activation {found_group["activation"]:.2f}): '
                        f'{ranking["threshold_pass_count"]}/{ranking["available_before_thresholds"]} pass all thresholds → '
                        f'{len(matches)} distinct-video matches; '
                        f'{len((group["lowlevel"] or {}).get("statements") or [])} measured low-level similarities.', flush=True)
                  visual_groups.append(group)
              entry = {"anchor": anchor, "prototype_selection": selection, "visual_groups": visual_groups}
              visual_pids = [g["prototype_id"] for g in visual_groups]
              primary_pid = visual_pids[0] if visual_pids else None
              if tgraph is None:
                  entry["temporal"] = {"available": False, "reason": temporal_reason}
              else:
                  try:
                      entry["temporal"] = json_ready(temporal_evidence(
                          anchor, frame, extras["temporal"], tgraph, motion, temporal_dir, outdir,
                          args.temporal_patch_count))
                      t = entry["temporal"]["selection"]
                      print(f'Anchor {anchor["id"]}: temporal prototype {t["selected_prototype_id"]}, '
                            f'mean motion distance {t["selected_mean_motion_distance"]}, '
                            f'{len(entry["temporal"]["matches"])} distinct-video matches.', flush=True)
                  except (OSError, ValueError, RuntimeError, KeyError) as error:
                      print(f'Anchor {anchor["id"]}: temporal evidence unavailable: {error}', flush=True)
                      entry["temporal"] = {"available": False, "reason": str(error)}
              temporal_pid = (entry["temporal"].get("selection") or {}).get("selected_prototype_id")
              entry["signals"] = anchor_signal_values(
                  extras["signals"], anchor, primary_pid, temporal_pid,
                  graph.prototype_count, (extras.get("temporal") or {}).get("m"))
              row, col = map_cell(anchor["row"], anchor["col"], anchor["grid_h"], anchor["grid_w"], grid_h, grid_w)
              anchor_gate = cell_category_contributions(extras["signals"], anchor["row"], anchor["col"],
                                                        anchor["grid_h"], anchor["grid_w"]).get("gate")
              temporal_selection = entry["temporal"].get("selection") if entry["temporal"].get("available") else None
              live_tgraph = tgraph if temporal_selection else None
              entry["explanation_inputs"] = json_ready({
                  "anchor_saliency_percentile": (None if anchor.get("replayed_pred_percentile") is None
                                                 else 100 * float(anchor["replayed_pred_percentile"])),
                  "top3": {"visual": top3_records(anchor, selection, "visual", graph, anchor_table, row, col,
                                                  exclude_ids=(anchor["id"],)),
                           "temporal": top3_records(anchor, temporal_selection, "temporal", live_tgraph, anchor_table,
                                                    row, col, fallback=VisualGridSaliency(graph.con))},
                  "temporal_speed": temporal_speed_summary(entry["temporal"], speed_reference),
                  "prototype_spread": chosen_prototype_spread(graph, frame, anchor, extras.get("temporal"),
                                                              visual_pids, temporal_pid,
                                                              anchor_table, (grid_h, grid_w), position_table,
                                                              frame_ctx),
                  "concept_shares": concept_shares(anchor_table, row, col, {
                      "visual": visual_pids, "temporal": temporal_pid},
                      patch_gate_share=(anchor_gate / (grid_h * grid_w)) if anchor_gate else None),
                  "position": {**position_inputs(anchor, position_table),
                               "learned_prior": position_prior_at(extras["signals"], anchor["row"], anchor["col"],
                                                                  anchor["grid_h"], anchor["grid_w"])},
                  "anchor_saliency_value": (None if frame_ctx["scores"] is None else
                                            float(frame_ctx["scores"][map_cell(anchor["row"], anchor["col"],
                                                  anchor["grid_h"], anchor["grid_w"], *frame_ctx["scores"].shape)])),
                  "category_contributions": category_contributions(entry["signals"]),
                  "gate": gate_profile(frame_ctx, anchor["row"], anchor["col"], anchor["grid_h"], anchor["grid_w"]),
                  "gate_agreement": gate_agreement(frame_ctx)})
              if not args.no_match_scores:
                  member_nodes.append({
                      "visual": {pid: prototype_member_nodes(graph, pid, (anchor["id"],), args.member_score_limit)
                                 for pid, _ in top3_candidates(selection)},
                      "temporal": {pid: prototype_member_nodes(live_tgraph, pid, (), args.member_score_limit)
                                   for pid, _ in top3_candidates(temporal_selection)}})
              report["anchors"].append(entry)
              write_reports(report, outdir)
        finally:
            if tgraph is not None:
                if motion is not None:
                    report["temporal_protocol"]["flow_stats"] = dict(motion.stats)
                    motion.close()
                tgraph.close()
        write_reports(report, outdir)
        if report["anchors"] and not args.no_match_scores:
            score_matched_patches(args, helper, manifest, report, member_nodes)
            for entry in report["anchors"]:
                entry["explanation_inputs"] = json_ready(entry["explanation_inputs"])
        write_reports(report, outdir)
    return report, outdir


def archive_descriptions(report, reason):
    snapshot = {"reason": reason, "archived_at": datetime.now(timezone.utc).isoformat(),
                "llm": report.get("llm") or report.get("gemma"), "anchors": []}
    for entry in report["anchors"]:
        old = entry.get("queries") if "queries" in entry else None
        responses = ({"legacy": old} if old is not None else
                     {f"P{g.get('prototype_id')}": g.get("query") for g in visual_groups_of(entry) if g.get("query")})
        if responses:
            snapshot["anchors"].append({"anchor_id": entry["anchor"]["id"],
                                        "responses": json.loads(json.dumps(responses))})
    report.setdefault("previous_llm_runs", []).append(snapshot)


def normalize_anchor_queries(report, minimum, reset=False):
    """One LLM query per visual group (top-3 prototype) of every anchor."""
    legacy = any("queries" in entry for entry in report["anchors"])
    if legacy or reset:
        archive_descriptions(report, "migrated_from_three_group_queries" if legacy else "requested_regeneration")
        report.pop("gemma", None); report.pop("llm", None)
    for entry in report["anchors"]:
        entry.pop("queries", None)
        for group in visual_groups_of(entry):
            matches = group["matches"]
            ids = [n["id"] for n in matches]
            if len(ids) != len(set(ids)) or entry["anchor"]["id"] in ids:
                raise ValueError("Retrieved matches must be unique nodes distinct from the anchor.")
            if legacy or reset or not group.get("query"):
                group["query"] = new_anchor_query(entry["anchor"], matches, minimum, lowlevel_statements_of(group))
            query = group["query"]
            if query["node_ids"] != ids or query.get("anchor_id") != entry["anchor"]["id"] or not query.get("includes_anchor"):
                raise ValueError("Saved query does not match this group's retrieved patches. Use --reset-descriptions to regenerate it.")
            query["prototype_id"] = group.get("prototype_id")
            if not matches:
                query["status"] = "skipped_empty"
            elif len(matches) < minimum:
                query["status"] = "skipped_small_group"
            else:
                if query["status"] in ("skipped_empty", "skipped_small_group"):
                    query["status"] = "pending"
                if not query.get("prompt") or (query["status"] != "complete"
                                               and query.get("prompt_version") != PROMPT_VERSION):
                    query["prompt"] = prompt_for(len(matches), lowlevel_statements_of(group))
                    query["prompt_version"] = PROMPT_VERSION
            if "groups" not in group:
                split = split_matches(matches, report["protocol"]["saliency_percentile"])
                group["groups"] = {name: [n["id"] for n in members] for name, members in split.items()}
    report["schema_version"] = 3
    report["protocol"].update(min_group_size=minimum, queries_per_anchor=ANCHOR_PROTOTYPE_COUNT,
        anchor_in_llm_inputs=True, query_scope="anchor_plus_matches_of_one_top3_prototype")
    report["protocol"].pop("anchor_in_gemma_inputs", None)
    report["protocol"].pop("gemma_model", None)


def query_execution_summary(report):
    minimum = report["protocol"].get("min_group_size", MIN_GROUP_SIZE)
    queries = [query for _, _, _, query in all_queries(report) if query]
    return {"mode": "sequential_one_query_per_visual_group", "queries_per_anchor": ANCHOR_PROTOTYPE_COUNT,
            "conversation_scope": "fresh_per_query", "anchor_in_prompt": True,
            "min_retrieved_matches": minimum, "salient_anchors": len(report["anchors"]),
            "visual_groups": len(queries),
            "eligible_queries": sum(len(q["node_ids"]) >= minimum for q in queries),
            "completed_model_queries": sum(len(q["node_ids"]) >= minimum and q["status"] == "complete" for q in queries),
            "skipped_empty_groups": sum(not q["node_ids"] for q in queries),
            "skipped_small_groups": sum(0 < len(q["node_ids"]) < minimum for q in queries)}


def describe_report(args, report, outdir):
    # Check the entire saved retrieval before starting any external requests.
    for _, entry, group, _ in list(all_queries(report)):
        validate_retrieved_matches(entry["anchor"], group["matches"], report)
    minimum = args.min_group_size
    normalize_anchor_queries(report, minimum, reset=getattr(args, "reset_descriptions", False))
    report["query_execution"] = summary = query_execution_summary(report)
    prior = report.get("llm")
    model_id = args.llm_model
    if prior and summary["completed_model_queries"]:
        if (prior.get("provider") != "qwen_local" or prior.get("model_id") != model_id
                or prior.get("max_new_tokens") != args.max_new_tokens):
            raise ValueError(f"Saved answers come from {prior.get('model_id')} ({prior.get('provider')}) or another output "
                             "budget. Use --describe-only --reset-descriptions to archive them and regenerate with "
                             f"{model_id}.")
    if any(query and query["status"] == "complete" and query.get("image_context_mode") != API_CONTEXT_MODE
           for _, _, _, query in all_queries(report)):
        raise ValueError("Saved answers used the previous image input format. Use --describe-only --reset-descriptions "
                         "to archive and regenerate them with padded, boxed context crops.")
    report["protocol"].update(llm_provider="qwen_local", llm_model=model_id,
        video_identity="(dataset, video)",
        image_context_mode=API_CONTEXT_MODE, context_padding_fraction_per_side=API_CONTEXT_PADDING,
        context_target="original patch inside red box; surrounding pixels provide context only")
    pending_count = summary["eligible_queries"]-summary["completed_model_queries"]
    if not pending_count:
        report["status"] = "complete"; report.pop("error", None); write_reports(report, outdir)
        return
    print(f'{summary["salient_anchors"]} salient anchors × up to {ANCHOR_PROTOTYPE_COUNT} visual prototypes; '
          f'{pending_count} LLM queries pending. Each query contains the anchor plus the matches of one prototype. '
          f'{summary["skipped_small_groups"]+summary["skipped_empty_groups"]} groups have fewer than {minimum} matches '
          'and are skipped.', flush=True)
    try:
        report["status"] = "describing"; report.pop("error", None); write_reports(report, outdir)
        describer = QwenDescriber(args, outdir)
        report["llm"] = describer.metadata
        write_reports(report, outdir)
        index = 0
        for anchor_index, entry, group, query in list(all_queries(report)):
            anchor, matches = entry["anchor"], group["matches"]
            label = f'Anchor {anchor["id"]} · P{group.get("prototype_id")}'
            query["anchor_index"] = anchor_index
            if len(matches) < minimum:
                print(f'{label}: {len(matches)} matches; requires ≥{minimum}; skipped.', flush=True)
                continue
            if query["status"] == "complete":
                print(f'{label}: already complete.', flush=True)
                continue
            index += 1
            paths = [save_api_context_crop(node, outdir, max_side=args.api_image_max_side)
                     for node in [anchor, *matches]]
            if not query.get("prompt", "").startswith(CONTEXT_INSTRUCTIONS):
                query["prompt"] = CONTEXT_INSTRUCTIONS + (query.get("prompt") or prompt_for(len(matches), lowlevel_statements_of(group)))
            query.update(submitted_image_count=len(paths), submitted_match_count=len(matches),
                         image_context_mode=API_CONTEXT_MODE,
                         submitted_image_files=[path.relative_to(outdir).as_posix() for path in paths])
            write_reports(report, outdir)
            print(f'Query {index}/{pending_count} · salient anchor {anchor_index}/{summary["salient_anchors"]} '
                  f'· node {anchor["id"]} · prototype P{group.get("prototype_id")} · anchor + {len(matches)} matches…', flush=True)
            try:
                answer = describer.describe(paths, query["prompt"])
            except Exception as error:
                query.update(status="failed", error=str(error)); write_reports(report, outdir)
                raise
            query.update(answer); query.pop("error", None)
            report["query_execution"] = query_execution_summary(report)
            write_reports(report, outdir)
        report["status"] = "complete"; write_reports(report, outdir)
    except Exception as error:
        report.update(status="incomplete", error=str(error)); write_reports(report, outdir)
        raise


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--video-id')
    frame = parser.add_mutually_exclusive_group()
    frame.add_argument('--frame-no', type=int, help='One-based position in ordered loader frames, not a parsed filename number')
    frame.add_argument('--frame-name', help='Exact frame filename including extension')
    parser.add_argument('--dataset', help='Dataset label when ambiguous, or the label for --dataset-dir')
    parser.add_argument(
        '--dataset-dir',
        type=Path,
        help='Override the on-disk video root from the prototype-graph manifest '
             '(generate_prot_graph DATASET_ROOTS). Used for stored-frame replay and '
             'on-demand targets not present in the graph.',
    )
    parser.add_argument('--checkpoint', help='Defaults to graph checkpoint; must have the same SHA256')
    parser.add_argument('--evaluation', help='Defaults to evaluation.py path in graph manifest')
    parser.add_argument('--visual-script', type=Path, default=PROT_GRAPH_DIR/'generate_vis_sim_graph.py', help=argparse.SUPPRESS)
    parser.add_argument(
        '--prototype-script',
        type=Path,
        default=PROT_GRAPH_DIR / 'generate_prot_graph.py',
        help='Prototype graph generator module (default: ../prot_graphs/generate_prot_graph.py)',
    )
    parser.add_argument('--visual-graph-dir', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--prototype-graph-dir', type=Path, help='Prototype graph output directory (defaults to the prototype generator OUTPUT_DIR)')
    parser.add_argument('--top-k', type=int, default=TOP_K, help='Legacy compatibility option; use --query-patch-count for match count or --patch-grid-cols for layout.')
    parser.add_argument('--query-patch-count', type=int, default=QUERY_PATCH_COUNT,
                        help='Maximum most-similar matches from the winning prototype graph group, excluding anchor (default 8; 0 keeps all). Applied only to new retrieval runs; saved view/describe-only reports retain their matches.')
    parser.add_argument('--min-group-size', type=int, default=MIN_GROUP_SIZE, help=f'Minimum RETRIEVED matches per anchor (at least {MIN_GROUP_SIZE}); anchor not counted')
    parser.add_argument('--stage', choices=EXPLAIN_STAGE_CHOICES, default=None,
                        help='Decoder stage to explain: stage4 (default) or stage3. stage3 needs a stage-3 prototype graph '
                             '(generate_prot_graph.py --stage stage3) passed with --prototype-graph-dir. '
                             '--view-only/--describe-only reuse the stage recorded in report.json.')
    parser.add_argument('--stage4-cosine-relaxation', type=float, default=STAGE4_COSINE_RELAXATION,
                        help='Optional subtraction from SETTINGS MIN_STAGE4_COSINE; zero leaves that minimum unchanged. Overridden by --min-stage4-cosine.')
    parser.add_argument('--min-stage4-cosine', type=float,
                        help=f'Absolute cosine cutoff overriding SETTINGS and relaxation; otherwise SETTINGS minimum={MIN_STAGE4_COSINE:g} minus relaxation. Use -1 to disable the feature cutoff.')
    parser.add_argument('--max-rgb-mae', type=float, default=MAX_RGB_MAE,
                        help='Absolute RGB MAE cutoff (default MAX_RGB_MAE)')
    parser.add_argument('--min-rgb-structure-cosine', type=float, default=MIN_RGB_STRUCTURE_COSINE,
                        help='Absolute RGB structure cosine cutoff (default MIN_RGB_STRUCTURE_COSINE)')
    parser.add_argument('--saliency-percentile', type=float, default=SALIENCY_PERCENTILE)
    parser.add_argument('--patch-grid-cols', '--patch_grid_cols', dest='patch_grid_cols',
                        type=int, default=PATCH_GRID_COLS,
                        help='Patch cards per row, including the anchor (default top_k + 1; uses saved top_k in view/describe-only mode)')
    parser.add_argument('--heatmap-alpha', type=float, default=HEATMAP_ALPHA,
                        help='Opacity of the JET saliency heatmap blended onto the RGB frame (default 0.5)')
    parser.add_argument('--device', default='cuda:0', help='Saliency model device')
    parser.add_argument('--llm-model', default=LLM_MODEL,
                        help=f'Hugging Face ID or local directory of the vision-language model (default {LLM_MODEL})')
    parser.add_argument('--llm-device', default=LLM_DEVICE,
                        help=f'device_map for the LLM, e.g. cuda:1 or auto (default {LLM_DEVICE})')
    parser.add_argument('--llm-dtype', default=LLM_DTYPE, choices=('bfloat16', 'float16', 'float32', 'auto'))
    parser.add_argument('--attn-implementation', choices=('sdpa', 'flash_attention_2', 'eager'),
                        help='Attention kernel for the LLM (default: transformers default; flash_attention_2 saves memory with many images)')
    parser.add_argument('--llm-thinking', action='store_true',
                        help='Let the model reason before answering (Qwen3.5 thinking mode; slower, uses more tokens). Off by default.')
    parser.add_argument('--llm-temperature', type=float, default=0.0,
                        help='0 = greedy, reproducible answers (default); >0 samples with the model-card top_p 0.8 / top_k 20')
    parser.add_argument('--gemini-model', help=argparse.SUPPRESS)  # removed; kept so old commands give a clear error
    # Gemini REST options; accepted and ignored so older command lines still run.
    for legacy in ('--min-request-interval', '--max-retries', '--max-retry-wait', '--request-timeout', '--api-jpeg-quality'):
        parser.add_argument(legacy, help=argparse.SUPPRESS)
    parser.add_argument('--api-image-max-side', type=int, default=API_IMAGE_MAX_SIDE,
                        help='Longest side in pixels of each context crop given to the LLM; never upscales (default 256). '
                             'Larger images cost more visual tokens and GPU memory.')
    parser.add_argument('--max-new-tokens', type=int, default=2048)
    parser.add_argument('--replay-atol', type=float, default=.005)
    parser.add_argument('--replay-score-atol', type=float, default=1e-5)
    parser.add_argument('--edge-source', choices=('auto','implicit'), default='auto')
    parser.add_argument('--temporal-graph-dir', type=Path,
                        help='Temporal prototype graph directory (default: the generator TEMPORAL_OUTPUT_DIR)')
    parser.add_argument('--temporal-flow-cache', type=Path,
                        help='optical_flow_training_inputs_v1 window cache (index.sqlite or directory); default: checkpoint temporal_cache_dir')
    parser.add_argument('--temporal-bank-dir', type=Path, default=DEFAULT_TEMPORAL_BANK_DIR,
                        help='Temporal cluster bank; supplies the training speed scale and distance weights')
    parser.add_argument('--temporal-cluster-script', type=Path, default=companion_script('form_temporal_clusters.py'),
                        help='form_temporal_clusters.py (default: first found in report_builder/, prot_graphs/, file-root/)')
    parser.add_argument('--temporal-viewer-script', type=Path, default=None, help=argparse.SUPPRESS)  # unused; graphics are built in
    parser.add_argument('--temporal-patch-count', type=int, default=TEMPORAL_QUERY_PATCH_COUNT,
                        help='Temporal matches shown per anchor, excluding the anchor (0 keeps all)')
    parser.add_argument('--flow-scale', type=float, help='Override the shared arrow/compass saturation speed, px/frame')
    parser.add_argument('--clip-frames', type=int, default=TEMPORAL_CLIP_FRAMES,
                        help=f'Frames per temporal patch clip, ending at the target frame (default {TEMPORAL_CLIP_FRAMES})')
    parser.add_argument('--clip-fps', type=float, default=TEMPORAL_CLIP_FPS,
                        help=f'Playback rate of the temporal patch clips in the viewer (default {TEMPORAL_CLIP_FPS:g})')
    parser.add_argument('--flow-gpu', type=int, help='GPU for farneback-cuda / RAFT display flow (only when not cached)')
    parser.add_argument('--raft-weights', type=Path, help='Local RAFT weights, only if the cache used RAFT and pairs are missing')
    parser.add_argument('--image-root', action='append', default=[], metavar='OLD_ROOT=NEW_ROOT',
                        help='Remap moved RGB frame paths for flow')
    parser.add_argument('--raw-flow-dir', action='append', default=[], type=Path,
                        help='Extra directory with saved raw flow pairs (namespace dir or its root); repeatable')
    parser.add_argument('--exact-display-flow', action='store_true',
                        help='Only draw flow that is cached or re-estimated with the RECORDED estimator (e.g. CUDA '
                             'Farneback). By default, when that is unavailable, flow for the displayed patches is '
                             'computed from the RGB frames with CPU Farneback and labelled approximate.')
    parser.add_argument('--cpu-display-flow', action='store_true', help=argparse.SUPPRESS)  # now the default
    parser.add_argument('--no-temporal', action='store_true', help='Skip temporal evidence')
    parser.add_argument('--lowlevel-script', type=Path, default=companion_script('lowlevel_similarity.py'),
                        help='Low-level similarity functions (default: first found in report_builder/, prot_graphs/, file-root/)')
    parser.add_argument('--lowlevel-pool-size', type=int, default=LOWLEVEL_POOL_SIZE,
                        help='Random visual-graph patches used as the chance baseline (cached per graph)')
    parser.add_argument('--lowlevel-cache-dir', type=Path,
                        help='Where the baseline pool is cached (default: lowlevel_cache/ beside this script)')
    parser.add_argument('--no-lowlevel', action='store_true', help='Skip measured low-level similarity')
    parser.add_argument('--member-score-limit', type=int, default=0,
                        help="Unary percentiles use every graph member of each selected prototype (0, default); "
                             "a positive N uses only its top-N members by graph rank (faster)")
    parser.add_argument('--no-match-scores', action='store_true',
                        help="Skip running the model on matched patches' frames (their unary percentiles are then omitted)")
    parser.add_argument('--output', type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--prepare-only', action='store_true')
    action.add_argument('--describe-only', action='store_true')
    action.add_argument('--view-only', action='store_true', help='Rebuild and serve the saved report over local HTTP, then open the browser; Ctrl+C stops serving; no inference/API calls')
    parser.add_argument('--no-browser', action='store_true', help='Serve the report without automatically launching a browser in --view-only mode')
    parser.add_argument('--port', type=int, default=8765, help='Local report HTTP port for --view-only (default 8765; 0 selects a free port)')
    parser.add_argument('--reset-descriptions', action='store_true', help='Archive prior answers before intentionally regenerating them; requires --describe-only')
    args = parser.parse_args()
    if args.temporal_patch_count < 0:
        parser.error('--temporal-patch-count must be >= 0 (0 keeps all).')
    if args.member_score_limit < 0:
        parser.error('--member-score-limit must be >= 0 (0 = all graph members).')
    if args.clip_frames < 2:
        parser.error('--clip-frames must be at least 2.')
    if not math.isfinite(args.clip_fps) or args.clip_fps <= 0:
        parser.error('--clip-fps must be finite and positive.')
    if args.flow_scale is not None and (not math.isfinite(args.flow_scale) or args.flow_scale <= 0):
        parser.error('--flow-scale must be finite and positive.')
    if args.query_patch_count < 0:
        parser.error('--query-patch-count must be >= 0 (0 keeps all).')
    if args.patch_grid_cols is not None and args.patch_grid_cols < 1:
        parser.error('--patch-grid-cols must be a positive integer.')
    if not 0 <= args.port <= 65535:
        parser.error('--port must be in [0,65535].')
    if args.describe_only or args.view_only:
        if args.output is None:
            parser.error('--describe-only/--view-only requires --output RUN_DIR.')
    elif args.video_id is None or (args.frame_name is None and args.frame_no is None):
        parser.error('Pass --video-id and either --frame-no or --frame-name.')
    if args.gemini_model:
        parser.error('Gemini was replaced by a local LLM; use --llm-model (default Qwen/Qwen3.5-9B).')
    if args.min_group_size < MIN_GROUP_SIZE or args.top_k < 1 or args.max_new_tokens < 1:
        parser.error(f'Minimum group size is {MIN_GROUP_SIZE}; top-k/max-new-tokens must be positive.')
    if not math.isfinite(args.llm_temperature) or args.llm_temperature < 0:
        parser.error('--llm-temperature must be finite and nonnegative.')
    for name in ('stage4_cosine_relaxation','replay_atol','replay_score_atol'):
        value = getattr(args,name)
        if not math.isfinite(value) or value < 0:
            parser.error(f'--{name.replace("_","-")} must be finite and nonnegative.')
    if args.api_image_max_side < 1:
        parser.error('--api-image-max-side must be a positive integer.')
    for name,low,high in [('saliency_percentile',0,1),('min_stage4_cosine',-1,1),('max_rgb_mae',0,1),('min_rgb_structure_cosine',-1,1),('heatmap_alpha',0,1)]:
        value = getattr(args,name)
        if value is not None and not low <= value <= high:
            parser.error(f'--{name.replace("_","-")} must be in [{low},{high}].')
    if args.reset_descriptions and not args.describe_only:
        parser.error('--reset-descriptions requires --describe-only.')
    return args


def open_report_in_browser(url):
    """Request a browser tab for the HTTP report; leave manual access available."""
    try:
        opened = webbrowser.open(url, new=2)
    except (webbrowser.Error, OSError) as error:
        print(f"Could not open the default browser: {error}", flush=True)
        opened = False
    if opened:
        print(f"Requested browser tab: {url}", flush=True)
    else:
        print(f"Automatic browser opening was unavailable. Paste this address into your browser: {url}\n"
              "Browser opening runs on the machine executing Python. If using SSH, "
              "forward the report port to your computer first.", flush=True)
    return bool(opened)


class ReportRequestHandler(SimpleHTTPRequestHandler):
    """Serve saved report assets without stale browser caches or noisy logs."""
    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def log_message(self, format, *args):
        pass


def serve_report(outdir, port=8765, open_browser=True):
    outdir = Path(outdir).resolve()
    if not (outdir / 'report.html').is_file():
        raise FileNotFoundError(f"Report has not been generated: {outdir / 'report.html'}")
    handler = partial(ReportRequestHandler, directory=str(outdir))
    try:
        server = ThreadingHTTPServer(('127.0.0.1', port), handler)
    except OSError as error:
        raise RuntimeError(f"Could not start the local report server on port {port}: {error}. "
                           "Try --port 0 to select a free port.") from error
    with server:
        url = f"http://127.0.0.1:{server.server_address[1]}/report.html"
        print(f"Open report: {url}\nKeep this terminal running. Press Ctrl+C to stop.", flush=True)
        if os.environ.get('SSH_CONNECTION') or os.environ.get('SSH_TTY'):
            actual_port = server.server_address[1]
            print(f"Remote session detected. Forward port {actual_port} in your SSH client "
                  f"(ssh -N -L {actual_port}:127.0.0.1:{actual_port} user@remote-host), "
                  "then open the HTTP address on your computer.", flush=True)
        if open_browser:
            # Some browser controllers block until their window closes. Keep
            # serving on the main thread regardless of the controller behavior.
            Thread(target=open_report_in_browser, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print('\nReport server stopped.', flush=True)


def main():
    args = arguments()
    if args.describe_only or args.view_only:
        outdir = args.output.resolve()
        report = json.loads((outdir/'report.json').read_text())
        recorded = (report.get('protocol') or {}).get('stage') or 'stage4'
        if args.stage is not None and args.stage != recorded:
            raise ValueError(f"This report explains {recorded}; --stage {args.stage} needs a new report.")
        set_explain_stage(recorded)
    else:
        report, outdir = prepare(args)
    report.setdefault('protocol', {})['heatmap_alpha'] = float(args.heatmap_alpha)
    report['protocol']['heatmap_display'] = HEATMAP_DISPLAY_FORMAT
    report['protocol']['patch_grid_cols'] = (
        args.patch_grid_cols or (int(report['protocol'].get('top_k', args.top_k)) + 1))
    if args.view_only:
        legacy = any('queries' in entry for entry in report['anchors'])
        normalize_anchor_queries(report, report['protocol'].get('min_group_size', MIN_GROUP_SIZE))
        if legacy:
            report['status'] = 'prepared'
        report['query_execution'] = query_execution_summary(report)
        write_reports(report, outdir, heatmap_alpha=args.heatmap_alpha)
    elif not args.prepare_only:
        describe_report(args, report, outdir)
    print(f"Report: {outdir/'report.html'}\nData: {outdir/'report.json'}", flush=True)
    for _, entry, group, query in all_queries(report):
        if query:
            print(f"Anchor {entry['anchor']['id']} · P{group.get('prototype_id')}: "
                  f"{query_status_text(query, args.min_group_size)}")
    if args.view_only:
        serve_report(outdir, port=args.port, open_browser=not args.no_browser)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        sys.exit(f'{type(error).__name__}: {error}')

