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
* The explanation panel is a placeholder: LLM visual pattern title and
  description, matched temporal speed/direction, concept contribution weights
  and the unary/contextual scores of the matched concepts' decoder slots
  (CONCEPT_SLOT_OUTPUTS / CONCEPT_SLOT_LAYOUT).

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
    cell_top_prototypes, explain_patch, frame_score_maps, reference_cells, render_frame_maps)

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
# Per-stage gates (model.py: stage_gates[stage] = the decoder block's priority_mask).
# Gate units: mean 1 over the stage's grid, so a value of 2.0 means twice the frame
# average. Finer stages are averaged over each stage-4 cell's footprint.
GATE_OUTPUT = ("prediction_out", "stage_gates")
GATE_STAGES = ("stage1", "stage2", "stage3", "stage4")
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
                "definition": ("share of the stage-4 decoder concept priorities over the anchor patch's valid "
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
        info = self.helper.extract_stage(result["concept_out"]["stage4"], 1, "stage4")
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
                           "own frame (mean saliency_map per stage-4 cell, ascending midrank); mean ± std")}


class VisualGridSaliency:
    """pred_percentile of the visual graph's stage-4 cell covering a (dataset, video, target) cell.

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
                                          "WHERE frame_id=? AND stage='stage4'", (frame[0],)):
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
            "definition": ("M_pos: softmax of the learned position_prior over the stage-4 grid (input independent); "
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

    grid: the stage-4 (grid_h, grid_w); needed for the absolute gate maps."""
    outdir = Path(outdir)
    load = lambda name: np.load(outdir / name) if (outdir / name).is_file() else None
    ctx = {"signals": signals, "saliency": load("patch_percentiles.npy"), "scores": load("patch_scores.npy"),
           "grid": None if grid is None else tuple(map(int, grid))}
    ctx["gates"] = frame_gate_maps(ctx) if ctx["grid"] else {"available": False, "reason": "stage-4 grid unknown"}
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
    if "total" not in out and (out["stages"].get("stage4") or {}).get("available"):
        out["total"], out["available"] = out["stages"]["stage4"]["map"], True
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
        FROM nodes WHERE stage = 'stage4' AND pred_percentile IS NOT NULL GROUP BY br, bc""").fetchall()
    frames = con.execute("SELECT COUNT(DISTINCT frame_id) FROM nodes WHERE stage = 'stage4'").fetchone()[0]
    table = {}
    for r in rows:
        variance = max(0., float(r["mean_sq"]) - float(r["mean"]) ** 2)
        table[f"{int(r['br'])},{int(r['bc'])}"] = {"count": int(r["n"]), "mean": 100 * float(r["mean"]),
                                                     "std": 100 * math.sqrt(variance)}
    return {"blocks": table, "grid": n, "frames": int(frames),
            "definition": ("predicted-saliency percentile within each patch's own frame (graph cache), pooled over "
                           "all stage-4 patches of the visual prototype graph whose cell centre lies in the block")}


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
                grid = "stage 4" if source == "visual" or same_grid else "temporal-grid"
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
            lines.append(f"Stage-4 gate: {gate['value']:.2f}× the frame average (rank {gate['rank']} of "
                         f"{gate['out_of']} patches){' = ' + terms if terms else ''}.")
        else:
            lines.append(f"Stage-4 gate unavailable ({gate.get('reason') or 'not in the model output'}).")
        stages = _stage_gate_list(gate)
        if stages:
            lines.append(f"Gate of every decoder stage at this cell (finer stages averaged over it): {stages}.")
        lines.extend(_agreement_lines(inputs.get("gate_agreement") or {}))
        lines.append("Gate units: 1.0 is the frame average; the three stage-4 source terms add up to the gate, "
                     "so they can be compared across patches (unlike the percentages above).")
        sections.append({"key": "gate", "title": "Absolute gate at this patch", "lines": lines})
    return sections


def table_prototype_saliency(maps, anchors, graph, tgraph, grid):
    """Graph saliency (mean ± std percentile of the prototype's graph patches) of every top-3
    prototype at the salient anchors, the typical patch and the frame's peak: the prototypes the
    explanation tables list. Needs the prototype graphs, so it runs at prepare time."""
    if not maps.get("gate"):
        return {}
    gh, gw = grid
    refs = reference_cells(maps, (-1, -1))
    cells = {tuple(c) for c in refs.values() if c}
    cells |= {map_cell(a["row"], a["col"], a["grid_h"], a["grid_w"], gh, gw) for a in anchors}
    out = {}
    for bank, retriever in (("visual", graph), ("temporal", tgraph)):
        tops = (maps.get("top_prototypes") or {}).get(bank) or {}
        pids = sorted({pid for c in cells for pid, _ in tops.get(f"{c[0]},{c[1]}", [])})
        if retriever is None or not pids:
            continue
        fallback = VisualGridSaliency(graph.con) if bank == "temporal" else None
        stats = {}
        for pid in pids:
            try:
                item = graph_member_saliency(retriever, pid, fallback=fallback)
            except (ValueError, KeyError, sqlite3.Error) as error:
                print(f"Graph saliency of {bank} prototype {pid} unavailable: {error}", flush=True)
                continue
            if item.get("available"):
                stats[str(pid)] = {"mean": item["mean"], "std": item["std"], "count": item["count"]}
        out[bank] = stats
    return out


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
        "frame_file": "frame.png",
    }


def _agreement_lines(agreement):
    """Frame-level gate vs final-saliency agreement, including the one-cell offset check."""
    if not agreement.get("available"):
        return []
    stages = agreement.get("stages") or agreement.get("spearman") or {}
    names = [("stage4_gate", "stage-4 gate")] + [(s, s) for s in GATE_STAGES if s != "stage4"]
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
    head = [f"Agreement of each gate with the final saliency over the frame's {agreement['cells']} stage-4 cells:"]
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
        parts.append(f"Stage-4 gate {gate['value']:.2f} (rank {gate['rank']}/{gate['out_of']})"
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
        ahead = [s for s in GATE_STAGES if s != "stage4" and s in w_st and s in l_st
                 and w_st[s]["value"] > l_st[s]["value"] * (1 + GATE_REMARK_MARGIN)]
        where = (f"; {w_name} leads in the {', '.join(ahead)} gate{'s' if len(ahead) > 1 else ''}, whose concepts "
                 "are not interpreted" if ahead else
                 "; no decoder stage's gate favours it either, so the difference arises after gating "
                 "(feature and ungated decoder paths)")
        remarks.append(f"– Not explained by stage 4: {w_name} has higher saliency than {l_name}, but its stage-4 "
                       f"gate is lower ({winner['gate']['value']:.2f} vs {loser['gate']['value']:.2f}){where}.")
    if len(remarks) > SHARING_PATCHES_SHOWN:
        extra = len(remarks) - SHARING_PATCHES_SHOWN
        remarks = remarks[:SHARING_PATCHES_SHOWN] + [f"– … and {extra} more such patches."]
    if compared:
        remarks.insert(0, f"Stage-4 gate agrees with the saliency order for {explained} of the {compared} other "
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
                crop_source="cached model-input RGB thumbnail; uniform stage4 cell, not a receptive-field boundary")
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
        detail = result.get("concept_out", {}).get("stage4")
        if detail is None:
            raise ValueError("Replay must expose native concept_out['stage4'].")
        info = helper.extract_stage(detail, 1, "stage4")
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
            records = graph.con.execute("SELECT id,row,col,grid_h,grid_w,pred_score FROM nodes WHERE frame_id=? AND stage='stage4' ORDER BY row,col", (frame["id"],)).fetchall()
            if len(records) != h*w or any((r["grid_h"], r["grid_w"], r["row"], r["col"]) != (h, w, i//w, i%w) for i, r in enumerate(records)):
                raise ValueError("Replay stage4 grid differs from the graph.")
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
                raise ValueError("Replayed saliency differs from cached saliency. Check model source/configuration and graph provenance.")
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
        ids = [int(r[0]) for r in graph.con.execute("SELECT id FROM nodes WHERE stage='stage4' ORDER BY id")]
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


REPORT_HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Explanation Report</title>
<style>
:root{color-scheme:light;--ink:#172b3c;--muted:#657382;--line:#dce3e8;--paper:#fff;--bg:#f3f5f6;--well:#e9edf0;--accent:#146b67;--accent-soft:#e6f3f0;--temporal:#4b4fc4;--temporal-soft:#ecedfb;--position:#c48a1c;--warm:#e3a144;--shadow:0 8px 28px #172b3c0a}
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
.proto-chip{display:inline-flex;flex-direction:column;align-items:center;min-width:56px;padding:7px 10px 5px;border-radius:8px;border:1.5px solid #c9d8d4;background:#f4faf8;color:#1f5f55;font-size:19px;font-weight:700;line-height:1.1;font-variant-numeric:tabular-nums}.proto-chip small{font-size:9px;font-weight:550;color:var(--muted);margin-top:3px}.proto-chip.temporal{border-color:#cdcff1;background:#f6f6fe;color:#3b3fa6}.proto-chip.selected{background:var(--accent);border-color:var(--accent);color:white}.proto-chip.temporal.selected{background:var(--temporal);border-color:var(--temporal)}.proto-chip.selected small{color:#ffffffc8}.topk-note{font-size:10px;color:var(--muted);line-height:1.5}
.selection-prompt{margin-top:16px;border:1px dashed #bdccd2;border-radius:10px;padding:22px;text-align:center;color:var(--muted);background:#ffffff66;font-size:13px}
/* detail */
.detail{margin-top:18px;display:grid;grid-template-columns:minmax(0,2fr) minmax(0,1fr);grid-template-areas:"head head" "vevidence vpattern" "tevidence tpattern" "weights weights" "explain explain";gap:16px;scroll-margin-top:16px}
.visual-evidence{grid-area:vevidence}.temporal-evidence{grid-area:tevidence}#visual-pattern{grid-area:vpattern}#temporal-pattern{grid-area:tpattern}
.detail-header{grid-area:head;display:flex;align-items:center;justify-content:space-between;gap:18px;padding:12px 16px}.detail-ident{display:flex;align-items:center;gap:12px;min-width:0}.detail-ident img{width:46px;height:46px;object-fit:cover;background:#eef1f3;border-radius:6px}.detail-ident p{font-size:11px;color:var(--muted);margin-top:2px}.controls{display:flex;align-items:center;gap:7px}.btn{border:1px solid var(--line);background:white;border-radius:7px;min-height:30px;padding:4px 10px;font-size:12px}.btn:hover:not(:disabled){background:#f3f7f7;border-color:#a5bcbb}

.evidence-head{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:12px 14px 4px}.evidence-head p{font-size:10px;color:var(--muted)}.evidence-head select{font-size:11px;padding:4px 7px;border:1px solid var(--line);background:white;border-radius:6px}
.badge{display:inline-flex;align-items:center;gap:5px;font-size:10px;font-weight:700;border-radius:5px;padding:2px 7px;background:var(--accent-soft);color:var(--accent)}.badge.temporal{background:var(--temporal-soft);color:var(--temporal)}
.card-row{display:grid;grid-auto-flow:column;grid-auto-columns:minmax(118px,150px);justify-content:start;gap:9px;overflow-x:auto;padding:10px 14px 14px}
.mcard{border:1px solid var(--line);border-radius:8px;background:white;min-width:0;overflow:hidden;display:flex;flex-direction:column}.mcard.anchor{border-color:#79aaa1;box-shadow:inset 0 3px 0 var(--accent)}.temporal-evidence .mcard.anchor{border-color:#9ea1e3;box-shadow:inset 0 3px 0 var(--temporal)}
.mhead{display:flex;justify-content:space-between;gap:4px;padding:6px 7px;font-size:10px;font-weight:650;align-items:center}.tag{font-size:8px;font-weight:600;color:#687583;background:#eef1f4;border-radius:4px;padding:1px 4px}.tag.salient{color:#146b67;background:#e2f1ed}
.mcrop{display:block;width:100%;aspect-ratio:1;object-fit:cover;background:#edf0f2}.context{position:relative;margin:5px 5px 0;background:#111820;border-radius:3px;overflow:hidden}.context>img{display:block;width:100%;height:auto}.context-box{position:absolute;border:1.5px solid #ffc264}
.clip{display:block;width:100%;background-color:#edf0f2;background-repeat:no-repeat;background-position:100% 0}
.vtabs{display:flex;gap:4px;padding:3px;background:var(--well);border-radius:9px;flex-wrap:wrap}.vtab{border:0;background:transparent;border-radius:7px;padding:5px 11px;font-size:12px;font-weight:650;color:var(--muted);display:flex;flex-direction:column;align-items:center;line-height:1.15;min-width:64px}.vtab small{font-size:9.5px;font-weight:550;opacity:.85}.vtab:hover:not(.is-active){background:#ffffffa6;color:var(--ink)}.vtab.is-active{background:white;color:var(--accent);box-shadow:0 1px 3px #172b3c24}
.proto-chip.clickable{cursor:pointer}.proto-chip.clickable:hover:not(.selected){border-color:var(--accent)}
.play-btn{font-weight:650;color:var(--temporal);border-color:#cdcff1;white-space:nowrap}.play-btn:hover:not(:disabled){background:var(--temporal-soft);border-color:#9ea1e3}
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
/* explanation */
.explain{grid-area:explain;background:var(--well);border-radius:12px;padding:16px;display:flex;flex-direction:column;gap:10px;align-self:stretch}.explain-head{display:flex;justify-content:space-between;align-items:baseline;gap:8px}.explain-head h2{font-size:15px}.explain-head span{font-size:12px;font-weight:650;color:#2d4556}
.explain-body{background:white;border-radius:10px;border:1px solid var(--line);padding:14px 15px;flex:1;display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:13px 28px;align-items:start}.explain-body>.placeholder{grid-column:1/-1}.ex-section h4{margin:0 0 5px;font-size:10px;text-transform:uppercase;letter-spacing:.09em;color:var(--muted)}.ex-section p{font-size:12px;line-height:1.6}.ex-section .strong{font-weight:650;color:#174942;font-size:13px}
.ex-head,.ex-wide,.ex-path,.ex-inputs{grid-column:1/-1}.ex-head{display:flex;flex-direction:column;gap:6px;align-items:flex-start}.ex-summary{font-size:13.5px;line-height:1.55;color:#1d2b36}
.ex-verdict{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11px;font-weight:700;letter-spacing:.02em}.ex-explained{background:#dff3e8;color:#17603a}.ex-partial{background:#fdf0d5;color:#8a5a00}.ex-earlier,.ex-none{background:#f9e0e0;color:#8a1f1f}
.ex-prose p{font-size:13px;line-height:1.6;margin-bottom:7px;max-width:980px}.ex-maps{display:flex;flex-wrap:wrap;gap:10px;margin-top:6px}.cmp{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:18px 26px;align-items:start;margin-top:6px}@media (max-width:980px){.cmp{grid-template-columns:1fr}}.cmp-left{display:flex;flex-direction:column;gap:16px}.cmp-table{margin:0;border-top:3px solid var(--src);padding-top:6px}.cmp-table-title{font-size:12.5px;font-weight:700;color:var(--src);margin-bottom:6px}.cmp-scroll{overflow-x:auto}.cmp-table table{width:100%;border-collapse:collapse;font-size:12px}.cmp-table th,.cmp-table td{padding:5px 6px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}.cmp-table thead th{font-size:10.5px;color:var(--muted);font-weight:650}.cmp-table tbody th{text-align:left;font-weight:500;color:#2d4556;white-space:normal;cursor:help;min-width:118px}.cmp-table td.is-this{font-weight:700;color:#1d2b36;background:#f3f7f6}.cmp-table tr.is-total th,.cmp-table tr.is-total td{font-weight:700;border-top:2px solid var(--line)}.cmp-table td.is-lines{text-align:left;font-size:11px;line-height:1.5;vertical-align:top}.cmp-factor{margin:10px 0 0}.cmp-fgrid{position:absolute;inset:0;display:grid}.cmp-fcell{opacity:.62;box-sizing:border-box;border:.5px solid rgba(255,255,255,.25)}.cmp-fcell.is-self{opacity:1;border:2px solid white;box-shadow:0 0 0 1px #000,inset 0 0 0 1px #000}.cmp-fbody{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:12px;align-items:start}.cmp-flegend{display:flex;flex-direction:column;gap:8px;font-size:11.5px;color:#2d4556}.cmp-fitem{display:flex;gap:7px;align-items:flex-start;line-height:1.4}.cmp-fitem b{display:block;font-weight:650;color:#1d2b36}.cmp-fitem span{color:#4a5a66}.cmp-fitem i{flex:none;width:11px;height:11px;border-radius:2px;margin-top:3px}.cmp-right{display:flex;flex-direction:column;gap:6px}.cmp-row{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.cmp-map{margin:0;border:1px solid var(--line);border-top:3px solid var(--src,#174942);border-radius:7px;padding:5px;background:white}.cmp-map.is-explained{box-shadow:0 0 0 2px var(--src)}.cmp-map-title{font-size:11px;font-weight:700;color:var(--src,#174942);margin-bottom:4px}.cmp-formula{font-weight:500;color:var(--muted);margin-left:6px}.cmp-img{position:relative;line-height:0}.cmp-img img{width:100%;border-radius:4px}.cmp-mark{position:absolute;box-sizing:border-box}.cmp-this{border:2px solid white;box-shadow:0 0 0 1px #000,inset 0 0 0 1px #000}.cmp-ref{border:1.5px dashed #111}.cmp-ref b{position:absolute;top:-1px;left:-1px;font-size:9px;line-height:1;padding:1px 3px;background:#111;color:white;border-radius:0 0 3px 0}.cmp-value{font-size:11px;color:#2d4556;margin-top:4px;font-weight:650}.cmp-note{font-size:11px;line-height:1.45;color:#4a5a66;margin-top:3px}.cmp-legend{font-size:11.5px;color:var(--muted);line-height:1.5;margin-top:6px}.cmp-sum{text-align:center;font-size:11.5px;color:var(--muted);padding:2px 0}.cmp-big .cmp-map-title{font-size:12px}.cmp-big .cmp-note{font-size:12px}.ex-maps img{max-width:100%;border:1px solid var(--line);border-radius:6px;background:white}
.ex-path{font-size:11px;color:var(--muted)}.ex-inputs{border-top:1px solid var(--line);padding-top:8px}.ex-inputs summary{cursor:pointer;font-size:12px;font-weight:650;color:#2d4556}.ex-inputs-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:13px 28px;margin-top:10px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:3px 12px;font-size:12px}.kv span:nth-child(odd){color:var(--muted)}.kv b{font-weight:650;font-variant-numeric:tabular-nums}
table.scores{width:100%;border-collapse:collapse;font-size:12px}table.scores th,table.scores td{padding:5px 6px;border-bottom:1px solid #edf0f2;text-align:left}table.scores th{font-size:10px;color:var(--muted);font-weight:650}table.scores td.num{text-align:right;font-variant-numeric:tabular-nums}
.na{color:#9aa6b1;font-style:italic;font-weight:400}tr.matched td{background:#f0f8f6;font-weight:650}tr.invalid td{color:#a3adb7}td .src{display:inline-block;width:7px;height:7px;border-radius:2px;margin-right:5px}.placeholder{border:1.5px dashed #c3ced6;border-radius:8px;padding:14px;color:var(--muted);font-size:12px;line-height:1.6;background:#fafbfc}
.footer-note{font-size:10px;line-height:1.6;color:var(--muted);margin-top:22px}.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}
@media(max-width:1280px){.top-row{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.topk{grid-column:1/-1}}
@media(max-width:900px){.page{padding:18px 14px 30px}.top-row,.paired{grid-template-columns:1fr}.detail{grid-template-columns:minmax(0,1fr);grid-template-areas:"head" "vevidence" "vpattern" "tevidence" "tpattern" "weights" "explain"}.metrics{grid-template-columns:1fr 1fr}header{align-items:flex-start}.detail-header{flex-wrap:wrap}}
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
  <article class="card visual-evidence"><div class="evidence-head"><div><h3>Anchor and visually similar patches <span class="badge" id="visual-badge"></span></h3><p id="visual-summary"></p></div><div class="vtabs" id="visual-tabs" role="tablist" aria-label="Top-3 visual prototypes"></div></div><div class="card-row" id="visual-row" role="tabpanel" aria-labelledby="visual-tabs"></div></article>
  <article class="card temporal-evidence"><div class="evidence-head"><div><h3>Anchor and temporally similar patches <span class="badge temporal" id="temporal-badge"></span></h3><p id="temporal-summary"></p></div><div class="controls"><button class="btn play-btn" id="play-clips" type="button" aria-label="Play all patch clips once">▶ Play clips</button></div></div><div class="card-row" id="temporal-row"></div></article>
  <article class="pattern-box" id="visual-pattern" aria-label="Common visual pattern"></article>
  <article class="pattern-box" id="temporal-pattern" aria-label="Common temporal pattern"></article>
 <section class="panel-well weights" aria-label="Category contributions at this patch"><h3>Category contributions at this patch</h3><div class="wbar" id="weight-bar"></div><div class="wlegend" id="weight-legend"></div></section>
 <aside class="explain" aria-label="Explanation"><div class="explain-head"><h2>Explanation</h2><span id="llm-name"></span></div><div class="explain-body" id="explain-body"></div></aside>
</section>
<p class="footer-note">Patch boxes locate cells of the stage-4 grid; their tokens can encode wider spatial and temporal context. Flow graphics are camera-relative residual motion in canvas pixels per frame, from cached optical flow (the arrow, compass and static-mass views of the temporal-cluster viewer). Arrow colours and the flow-magnitude bars share one white→red log-speed scale; the bar marker is the patch's mean speed for the default frame gap. Patch clips end on the target frame and play slowed down. The saliency overlay is normalized only for display.</p>
<p id="selection-announcement" class="sr-only" aria-live="polite"></p>
<noscript><p>Enable JavaScript to explore the saved evidence. The Markdown report contains the same results.</p></noscript>
</main>
<script id="report-data" type="application/json">__REPORT_DATA__</script>
<script>
'use strict';
const REPORT=JSON.parse(document.getElementById('report-data').textContent);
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
 }
 if(!tab.matches.length)row.append(make('p','empty','No visual matches passed the retrieval thresholds for this concept.'));
}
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
function arrowGlyph(bin){const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('width','20');svg.setAttribute('height','20');const p=document.createElementNS(ns,'path');p.setAttribute('d','M4 10.5h11V6l6 6-6 6v-4.5H4z');p.setAttribute('fill','#4b4fc4');p.setAttribute('transform',`rotate(${bin*45} 12 12)`);svg.append(p);return svg;}
function metric(label,value,sub,extra){const m=make('div','metric');m.append(make('div','label',label));const v=make('div','value');if(value instanceof Node)v.append(value);else v.textContent=value;m.append(v);if(sub)m.append(make('div','sub',sub));if(extra)m.append(extra);return m;}
function renderVisualPattern(entry){
 const vp=$('visual-pattern'),tab=currentTab(entry)||{matches:[],pattern_analysis:{patches:[]},lowlevel:{}},a=tab.pattern_analysis;vp.replaceChildren();
 const vh=make('h3','','Common visual pattern');vh.append(make('span','badge',tab.prototype_id==null?'—':`Prototype P${tab.prototype_id}`));vp.append(vh);
 vp.append(make('div','card-note',`Mean anchor-to-member visual similarity ${num(tab.mean_similarity)??'unavailable'}`));
 const title=make('div','pattern-title');title.append(a.title?document.createTextNode(a.title):na(String(tab.query_status||'').startsWith('skipped')?'Not described: too few matches for an LLM query':'Visual pattern title pending (LLM)'));vp.append(title);
 const desc=make('p','pattern-desc');desc.append(a.description?document.createTextNode(a.description):na(tab.analysis_text&&!a.available?tab.analysis_text.slice(0,240):'Description pending'));vp.append(desc);
 if(a.semantic_similarity){const sem=make('p','pattern-desc');sem.style.marginTop='8px';const b=make('b','','Semantic similarity: ');sem.append(b,document.createTextNode(a.semantic_similarity));vp.append(sem);}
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
 const miniRose=make('div','mini-rose');miniRose.append(rose(g.direction_histogram,'#4b4fc4'));
 grid.append(metric('Direction change',dir,'',miniRose));
 const meter=make('div','meter'),bar=make('span');bar.style.width=`${100*g.static_fraction_mean}%`;meter.append(bar);
 grid.append(metric('Static mass',percent(g.static_fraction_mean),'valid pixels below motion threshold',meter));tp.append(grid);
}
const SOURCE_COLORS={visual:'#146b67',temporal:'#4b4fc4',position:'#c48a1c'};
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
 const g=entry.gate;if(g&&g.available&&g.value!=null){const t=make('span','gate-note',`Stage-4 gate ${g.value.toFixed(2)}× frame average (rank ${g.rank}/${g.out_of})`);t.title='Absolute gate: the source terms add up to it; 1.0 = frame average';legend.append(t);}
 if(w.kind&&w.kind!=='contribution'){const n=make('span','na',w.kind==='weight'?'category weights only (contributions not in the model output)':'derived from concept priorities');legend.append(n);}
}
/* ---------- explanation placeholder ---------- */
function exSection(title,...children){const s=make('section','ex-section');s.append(make('h4','',title),...children);return s;}
function scoreCell(item){const td=make('td','num');if(item&&item.available&&item.value!=null){td.textContent=num(item.value,4);td.title=item.scope||'';}else td.append(na('—'));return td;}
/* "Why this patch is salient" (explanation_flow_chart.comparison_view): factor tables on the left,
   contribution maps and their sum on the right; this patch, the typical patch (T) and the peak (P)
   are marked on every map and named in every table. */
function cmpMarks(box,v){const [gh,gw]=v.grid;
 for(const [tag,cell] of Object.entries(v.marks)){const m=make('span',tag==='this'?'cmp-mark cmp-this':'cmp-mark cmp-ref');
  Object.assign(m.style,{left:`${100*cell[1]/gw}%`,top:`${100*cell[0]/gh}%`,width:`${100/gw}%`,height:`${100/gh}%`});
  if(tag!=='this'){const b=make('b','',tag==='typical'?'T':'P');m.append(b);}box.append(m);}}
function cmpMap(card,v,big){const f=make('figure',`cmp-map${card.highlight?' is-explained':''}${big?' cmp-big':''}`);
 if(card.colour)f.style.setProperty('--src',card.colour);
 const t=make('figcaption','cmp-map-title',card.title);if(card.formula)t.append(make('span','cmp-formula',card.formula));
 const box=make('div','cmp-img');const img=make('img');img.src=card.image;img.alt=card.title;img.loading='lazy';box.append(img);cmpMarks(box,v);
 f.append(t,box);if(card.value)f.append(make('div','cmp-value',`this patch: ${card.value}`));
 if(card.note)f.append(make('p','cmp-note',card.note));for(const l of card.lines||[])f.append(make('p','cmp-note',l));return f;}
/* Dominant-factor map: each cell coloured by the factor that most separates it from this patch. */
function factorMap(fm,v){const f=make('figure','cmp-factor');f.append(make('figcaption','cmp-map-title',fm.title));
 const colour=Object.fromEntries(fm.legend.map(l=>[l.key,l.colour]));
 const box=make('div','cmp-img');const img=make('img');img.src=v.frame;img.alt='Frame';box.append(img);
 const grid=make('div','cmp-fgrid');const [gh,gw]=v.grid;grid.style.gridTemplateColumns=`repeat(${gw},1fr)`;grid.style.gridTemplateRows=`repeat(${gh},1fr)`;
 for(const row of fm.cells)for(const k of row){const c=make('span','cmp-fcell'+(k==='self'?' is-self':''));
  if(k&&k!=='self')c.style.background=colour[k]||'transparent';grid.append(c);}
 box.append(grid);const leg=make('div','cmp-flegend');
 for(const l of fm.legend){const s=make('div','cmp-fitem');const i=make('i');i.style.background=l.colour;const txt=make('div');txt.append(make('b','',`${l.label} (${l.count})`));if(l.description)txt.append(make('span','',l.description));s.append(i,txt);leg.append(s);}
 const body=make('div','cmp-fbody');body.append(box,leg);f.append(body);return f;}
function comparisonView(v){
 const wrap=make('div','cmp'),left=make('div','cmp-left'),right=make('div','cmp-right');
 for(const tb of v.tables){const f=make('figure','cmp-table');f.style.setProperty('--src',tb.colour);
  f.append(make('figcaption','cmp-table-title',tb.title));
  const table=make('table'),head=make('tr');head.append(make('th',''));for(const c of tb.columns)head.append(make('th','',c));
  const thead=make('thead');thead.append(head);const body=make('tbody');
  for(const row of tb.rows){const tr=make('tr',row.total?'is-total':'');const th=make('th','',row.label);th.title=row.why||'';tr.append(th);
   row.values.forEach((x,i)=>{const td=make('td',(i===0?'is-this':'')+(row.lines?' is-lines':''));if(Array.isArray(x))x.forEach(l=>td.append(make('div','',l)));else td.textContent=x;tr.append(td);});body.append(tr);}
  table.append(thead,body);const sc=make('div','cmp-scroll');sc.append(table);f.append(sc);if(tb.factor_map)f.append(factorMap(tb.factor_map,v));left.append(f);}
 if(!v.tables.length)left.append(make('p','cmp-note','No concept source carries a large share of this patch; see the position map.'));
 const row=make('div','cmp-row');for(const card of v.maps)row.append(cmpMap(card,v,false));right.append(row);
 if(v.combined){right.append(make('div','cmp-sum','＝ sum of the three maps'));right.append(cmpMap(v.combined,v,true));}
 wrap.append(left,right);const out=make('div','');out.append(wrap,make('p','cmp-legend',v.legend));return out;}
function renderExplanation(entry){
 // The eight explanation inputs as plain text (built in Python: explanation_facts), in the order they
 // will be given to the LLM. Only the visual and temporal prototypes used for matching are described.
 // Top: the flow-chart explanation (explanation_flow_chart.py). Below, collapsed: every input it was built from.
 const body=$('explain-body');body.replaceChildren();const ex=entry.explanation||{};
 if(ex.available){
  const head=make('div','ex-head');head.append(make('span',`ex-verdict ex-${ex.verdict_kind}`,ex.verdict));if(ex.summary)head.append(make('p','ex-summary',ex.summary));body.append(head);
  for(const sec of ex.sections||[]){const s=make('section',(sec.images||[]).length?'ex-section ex-wide':sec.key==='drivers'||sec.key==='peers'?'ex-section ex-wide ex-prose':'ex-section');s.append(make('h4','',sec.title));
   for(const line of sec.lines)s.append(make('p','',line));
   if(sec.comparison){s.classList.add('ex-wide');s.append(comparisonView(sec.comparison));}
   else if((sec.images||[]).length){const row=make('div','ex-maps');for(const im of sec.images){if(!im.file)continue;const img=make('img');img.src=im.file;img.alt=im.alt;img.loading='lazy';row.append(img);}s.append(row);}
   body.append(s);}
  if((ex.path||[]).length)body.append(make('p','ex-path',`Flow-chart path: ${ex.path.join(' → ')}`));
 }else body.append(make('div','placeholder',`Explanation unavailable (${ex.reason||'not generated'}).`));
 const facts=entry.explanation_facts||[];
 if(facts.length){const d=make('details','ex-inputs');d.append(make('summary','',`All explanation inputs (${facts.length} sections)`));
  const grid=make('div','ex-inputs-grid');
  for(const sec of facts){const s=make('section','ex-section');s.append(make('h4','',sec.title));for(const line of sec.lines)s.append(make('p','',line));grid.append(s);}
  d.append(grid);body.append(d);}
}
/* ---------- selection ---------- */
function selectAnchor(index,scroll){
 if(index<0||index>=anchors.length)return;selected=index;const entry=anchors[index],a=entry.anchor;
 document.querySelectorAll('[data-anchor-index]').forEach(e=>{const on=Number(e.dataset.anchorIndex)===index;e.classList.toggle('is-active',on);e.setAttribute('aria-pressed',String(on));});
 $('selection-prompt').hidden=true;$('detail-panel').hidden=false;$('detail-crop').src=a.crop_file;
 $('detail-title').textContent=`Patch ${String(index+1).padStart(2,'0')}`;
 $('detail-meta').textContent=`${frameIdentity(a)} (${a.target_name}) · cell ${a.row}, ${a.col} · saliency percentile ${percent(a.percentile)} · LLM: ${(entry.visual_tabs||[]).map(t=>`P${t.prototype_id} ${statusName(t.query_status)}`).join(', ')||'—'}`;
 $('previous').disabled=index===0;$('next').disabled=index===anchors.length-1;
 vtab=0;fillGaps(entry);renderVisualTabs(entry);renderTopK(entry);renderVisual();renderTemporal();renderPatterns(entry);renderWeights(entry);renderExplanation(entry);
 $('selection-announcement').textContent=`Patch ${index+1} selected.`;
 if(scroll){const reduced=window.matchMedia('(prefers-reduced-motion: reduce)').matches;$('detail-panel').scrollIntoView({behavior:reduced?'auto':'smooth',block:'start'});}
}
function closePanel(){selected=-1;$('detail-panel').hidden=true;$('selection-prompt').hidden=false;$('topk-body').replaceChildren(make('p','topk-note','Select a salient patch.'));document.querySelectorAll('[data-anchor-index]').forEach(e=>{e.classList.remove('is-active');e.setAttribute('aria-pressed','false');});if(returnFocus?.isConnected)returnFocus.focus({preventScroll:true});}
$('previous').onclick=()=>selectAnchor(selected-1,false);$('next').onclick=()=>selectAnchor(selected+1,false);$('close-panel').onclick=closePanel;$('play-clips').onclick=playClips;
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
    return {"definition": "stage4 top-k prototype candidate IDs; not forward-valid participation",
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
    return {"video": frame["video"], "frame_name": frame["target_name"], "frame_number": frame["target_index"]+1,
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
            "anchors": entries}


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
    (outdir / "report.html").write_text(REPORT_HTML.replace("__REPORT_DATA__", payload), encoding="utf-8")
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
        explanation = entry.get("explanation") or {}
        if explanation.get("available"):
            md += ['### Explanation', '', f"**{explanation['verdict']}.** {explanation.get('summary') or ''}".rstrip(), '']
            for section in explanation["sections"]:
                md += [f"**{section['title']}**", ''] + [f"- {line}" for line in section["lines"]] + ['']
                md += [f"![{image['alt']}]({image['file']})" for image in section.get("images") or []]
                comparison = section.get("comparison") or {}
                for table in comparison.get("tables") or []:
                    md += [f"*{table['title']}*", "", "| | " + " | ".join(table["columns"]) + " |",
                           "| --- |" + " --- |" * len(table["columns"])]
                    md += [f"| {row['label']} | " + " | ".join("<br>".join(v) if isinstance(v, list) else str(v)
                                                               for v in row["values"]) + " |" for row in table["rows"]]
                    md += [""]
                for card in (comparison.get("maps") or []) + ([comparison["combined"]] if comparison.get("combined") else []):
                    value = f": this patch {card['value']}." if card.get("value") else ""
                    md += [f"![{card['title']}]({card['image']}) {card['title']}{value} "
                           f"{card.get('note') or ''} {' '.join(card.get('lines') or [])}".rstrip(), ""]
        md += ['### Explanation inputs', '']
        for section in entry.get("explanation_facts") or []:
            md += [f"**{section['title']}**", ''] + [f"- {line}" for line in section["lines"]] + ['']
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


def prepare(args):
    helper = load_module(args.prototype_script, "_pattern_prototype_graph")
    source_dir = Path(args.prototype_graph_dir or helper.OUTPUT_DIR).resolve()
    frame_label = args.frame_name or f"frame_{args.frame_no}"
    outdir = Path(args.output or SCRIPT_DIR / "pattern_report_outputs" /
        (args.video_id + '_' + frame_label)).resolve()
    if outdir.exists():
        raise FileExistsError(f"Output already exists: {outdir}. Use --describe-only to finish an existing report, or choose a new --output.")
    with PrototypeGroupRetriever(helper, source_dir) as graph:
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
            "frame": frame, "replay": replay, "protocol": {"stage": "stage4", "saliency_percentile": args.saliency_percentile,
            "percentile_definition": "ascending midrank of mean raw predicted saliency_map per stage4 grid cell within its own frame; ties preserved",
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
            "pool_source": "random stage4 patches of the visual graph", "alpha": LOWLEVEL_ALPHA,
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
        report["explanation_maps"]["top_prototypes"] = cell_top_prototypes(anchor_table)
        report["explanation_maps"]["prototype_saliency"] = table_prototype_saliency(
            report["explanation_maps"], anchors, graph, tgraph, (grid_h, grid_w))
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

