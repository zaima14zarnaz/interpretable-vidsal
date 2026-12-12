#!/usr/bin/env python3
"""Find the matched patches of a salient anchor's visual and temporal concepts.

Used by explanation_report.py. Reads the prototype graphs written by
prot_graphs/generate_prot_graph.py (read-only) and implements the retrieval
contract recorded in each report:

Visual (PrototypeGroupRetriever.select)
  The anchor's top-ANCHOR_PROTOTYPE_COUNT visual prototypes by native activation
  are candidates. Each candidate's generated graph group (N patches) is scored
  by mean anchor-to-member visual similarity (stage-4 cosine + (1 - RGB MAE) +
  RGB structure cosine); the highest mean wins (ties: lowest ID). Its members
  must pass all three appearance thresholds, are ranked by similarity, reduced
  to one patch per (dataset, video) outside the anchor's video, and capped at
  query_patch_count.

Temporal (select_temporal)
  The anchor's top-TEMPORAL_PROTOTYPE_COUNT temporal prototypes are candidates.
  Every graph member is compared with the anchor's motion descriptor (circular
  EMD of direction + static mass, plus normalized speed); the LOWEST mean
  distance wins. Members are ranked by distance with the same video rule.

Stages
  The visual graph may be built for stage4 (default) or stage3
  (generate_prot_graph.py --stage); PrototypeGroupRetriever(stage=...) must match
  it, and anchors and matches carry that stage label. The temporal graph is the
  shared stage-4 temporal bank under its own label (TEMPORAL_STAGE).

The motion store passed to select_temporal needs only .descriptor(node) and
.distances(anchor_descriptor, descriptors) (explanation_report.TemporalMotionStore).
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import zlib

import numpy as np

# ---------------------------------------------------------------------------
# Retrieval settings
# ---------------------------------------------------------------------------
QUERY_PATCH_COUNT = 8  # Retrieved LLM matches, excluding anchor; 0 keeps all.
ANCHOR_PROTOTYPE_COUNT = 3  # Visual candidates per anchor (top activations).
TEMPORAL_PROTOTYPE_COUNT = 3  # Temporal candidates per anchor (top activations).
PROTOTYPE_RETRIEVAL_MODE = "top3_activation_per_prototype_groups_v1"   # one match list per top-3 prototype
# Saved reports made with earlier retrieval contracts still validate.
KNOWN_RETRIEVAL_MODES = {PROTOTYPE_RETRIEVAL_MODE, "top3_activation_best_mean_visual_group_v1",
                         "top8_activation_best_mean_visual_group_v1"}
TEMPORAL_RETRIEVAL_MODE = "top3_activation_best_mean_motion_group_v1"
TEMPORAL_QUERY_PATCH_COUNT = 5  # Temporal matches shown per anchor, excluding anchor.
MIN_STAGE4_COSINE = 0.0  # Absolute minimum cosine; -1.0 disables the feature cutoff.
STAGE4_COSINE_RELAXATION = 0.0  # Optional subtraction from MIN_STAGE4_COSINE; 0 leaves it unchanged.
MAX_RGB_MAE = 1.0
MIN_RGB_STRUCTURE_COSINE = 0.0
METRICS = ("stage4_cosine", "rgb_mae", "rgb_structure_cosine")
DIRECTION_LABELS = ("Rightward", "Down-right", "Downward", "Down-left",
                    "Leftward", "Up-left", "Upward", "Up-right")
COMPASS_LABELS = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")
MOTION_ROLES = ("invalid", "static", "moving")
VISUAL_STAGES = ("stage4", "stage3")   # decoder stages a visual prototype graph can be built for


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def sort_key(hit):
    return (-hit["stage4_cosine"], hit["rgb_mae"], -hit["rgb_structure_cosine"], hit["node_id"])


def resolve_match_thresholds(min_stage4_cosine=None,
                             stage4_cosine_relaxation=STAGE4_COSINE_RELAXATION,
                             max_rgb_mae=MAX_RGB_MAE,
                             min_rgb_structure_cosine=MIN_RGB_STRUCTURE_COSINE):
    """Use an explicit configured minimum; zero relaxation never implies 1.

    An explicit absolute cosine cutoff overrides relaxation. The returned
    effective thresholds are persisted so resumed reports use the same policy.
    """
    relaxation = float(stage4_cosine_relaxation)
    if not math.isfinite(relaxation) or relaxation < 0:
        raise ValueError("stage4_cosine_relaxation must be finite and nonnegative.")
    baseline = float(MIN_STAGE4_COSINE)
    if not math.isfinite(baseline) or not -1. <= baseline <= 1.:
        raise ValueError("MIN_STAGE4_COSINE must be finite and in [-1, 1].")
    minimum = max(-1., baseline - relaxation) if min_stage4_cosine is None else float(min_stage4_cosine)
    limits = {"min_stage4_cosine": minimum, "max_rgb_mae": float(max_rgb_mae),
              "min_rgb_structure_cosine": float(min_rgb_structure_cosine)}
    for name, low, high in (("min_stage4_cosine", -1., 1.), ("max_rgb_mae", 0., 1.),
                            ("min_rgb_structure_cosine", -1., 1.)):
        if not math.isfinite(limits[name]) or not low <= limits[name] <= high:
            raise ValueError(f"{name} must be finite and in [{low}, {high}].")
    return {**limits, "policy": "all_three_metrics_v1", "operators": {
                "stage4_cosine": ">=", "rgb_mae": "<=", "rgb_structure_cosine": ">="},
            "cosine_source": "explicit_minimum" if min_stage4_cosine is not None else "settings_minimum_minus_relaxation",
            "cosine_relaxation": relaxation, "cosine_baseline": baseline,
            "scope": "non-anchor members of the chosen graph group; before ranking/count limit"}


def failed_visual_thresholds(metrics, thresholds):
    """Return every failed metric; missing/nonfinite values never pass."""
    failed = []
    for metric, cutoff, minimum in (
            ("stage4_cosine", thresholds["min_stage4_cosine"], True),
            ("rgb_mae", thresholds["max_rgb_mae"], False),
            ("rgb_structure_cosine", thresholds["min_rgb_structure_cosine"], True)):
        value = metrics.get(metric)
        if value is None or not math.isfinite(value) or (value < cutoff if minimum else value > cutoff):
            failed.append(metric)
    return failed


class PrototypeGroupRetriever:
    """Read-only access to the exact groups displayed by the prototype graph.

    No visual-similarity graph, materialized patch edges or global patch search.
    Native activations, indexed group memberships and descriptors are reused.
    stage='stage4' (or 'stage3') reads the visual graph built for that stage;
    stage='temporal' (or the generator's TEMPORAL_STAGE) reads the temporal graph,
    which has the same schema.
    """
    def __init__(self, helper, directory, stage="stage4"):
        self.helper = helper
        self.stage = str(stage)
        self.directory = self.source_dir = Path(directory).resolve()
        required = ("connect_db", "get_node", "require_dense_cache", "load_descriptors",
                    "visual_metrics", "Stage4Capture", "rgb_descriptor", "extract_stage",
                    "restore_descriptor_settings", "build_descriptor_feature_provenance", "stage4_features_bhwc")
        missing = [name for name in required if not hasattr(helper, name)]
        if missing:
            raise ValueError(
                f"Prototype generator is outdated (missing {missing}). "
                "Use the updated generate_prot_graph.py."
            )
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest.get("status") != "complete":
            raise ValueError("Prototype graph extraction is not complete.")
        self.manifest_sha256 = helper.sha256_file(self.directory / "manifest.json")
        self.con = helper.connect_db(self.directory / "graph.sqlite", readonly=True)
        try:
            self.prototype_count = helper.require_dense_cache(self.con, self.stage)
            setting = self.con.execute("SELECT value FROM similarity_metadata WHERE key='settings'").fetchone()
            if not setting:
                raise ValueError("Prototype graph is missing its visual descriptor settings.")
            self.settings = json.loads(setting[0])
            if self.settings.get("version") != helper.SIMILARITY_VERSION:
                raise ValueError("Prototype descriptor version differs from the loaded generator. Use the matching prototype script.")
            # Replay the descriptor source recorded at extraction time.
            canonical = helper.restore_descriptor_settings(self.manifest, self.settings)
            # Old schemas omit descriptor_feature_source, meaning model_backbone.
            # Keep the disk manifest unchanged; canonical settings govern this replay.
            self.manifest = dict(self.manifest, similarity_settings=canonical)
            helper.TOP_K = int(self.manifest["top_k"])
            snapshot_path = self.directory / "neighborhood.json"
            if snapshot_path.is_file():
                snapshot = json.loads(snapshot_path.read_text())
                if snapshot.get("graph_version") != getattr(helper, "GRAPH_VERSION", None):
                    raise ValueError("Graph snapshot is not the new prototype/patch graph. Regenerate it with ACTION='view'.")
                self.group_size = int(snapshot["patches_per_prototype"])
                if snapshot.get("total_prototypes") != self.prototype_count:
                    raise ValueError("Prototype snapshot bank size differs from graph.sqlite. Regenerate ACTION='view'.")
                self.group_size_source = "neighborhood.json:patches_per_prototype"
            elif self.manifest.get("patches_per_prototype") is not None:
                self.group_size = int(self.manifest["patches_per_prototype"])
                self.group_size_source = "manifest.json:patches_per_prototype"
            else:
                raise ValueError("Cannot determine the generated graph's N. Run ACTION='view' in the prototype generator to write neighborhood.json.")
            if self.group_size < 1:
                raise ValueError("Prototype graph N must be positive.")
            rank_row = self.con.execute("SELECT value FROM prototype_graph_metadata WHERE key='ranking'").fetchone()
            if not rank_row:
                raise ValueError("Prototype ranking cache is invalid/missing. Run ACTION='view' in the prototype generator.")
            self.ranking_metadata = json.loads(rank_row[0])
            if self.ranking_metadata.get("capacity", 0) < self.group_size:
                raise ValueError("Prototype index contains fewer than the generated N matches. Regenerate ACTION='view'.")
            patch_count = int(self.con.execute("SELECT COUNT(*) FROM nodes WHERE stage=?", (self.stage,)).fetchone()[0])
            if (self.ranking_metadata.get("patch_count") != patch_count or
                    self.ranking_metadata.get("prototype_count") != self.prototype_count):
                raise ValueError("Prototype index is stale. Regenerate ACTION='view' before retrieving report patches.")
            self.expected_group_size = min(self.group_size, patch_count)
            self.source = "prototype_patches_sqlite"
            self._nodes, self._descriptors, self._groups, self._activation_frames = {}, {}, {}, {}
        except BaseException:
            self.con.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.con.close()

    def node(self, node_id):
        node_id = int(node_id)
        if node_id not in self._nodes:
            self._nodes[node_id] = self.helper.get_node(self.con, node_id)
        return dict(self._nodes[node_id])

    def descriptors(self, node_ids):
        ids = list(dict.fromkeys(map(int, node_ids)))
        missing = [nid for nid in ids if nid not in self._descriptors]
        if missing:
            self._descriptors.update(self.helper.load_descriptors(self.con, missing))
        unavailable = [nid for nid in ids if nid not in self._descriptors]
        if unavailable:
            raise ValueError(f"Visual descriptors missing for graph patches {unavailable[:10]}. Complete ACTION='cache_similarity' before making this report.")
        return {nid: self._descriptors[nid] for nid in ids}

    def frame_activations(self, frame_id, node_ids):
        frame_id = int(frame_id)
        if frame_id not in self._activation_frames:
            row = self.con.execute("SELECT * FROM prototype_activation_frames WHERE frame_id=? AND stage=?", (frame_id, self.stage)).fetchone()
            if row is None:
                raise ValueError(f"No all-prototype activations for frame {frame_id}. Run ACTION='cache_similarity'.")
            ids = np.frombuffer(zlib.decompress(row["node_ids"]), dtype='<i8')
            values = np.frombuffer(zlib.decompress(row["activations"]), dtype='<f4').reshape(row["patch_count"], row["prototype_count"])
            if (len(ids) != len(values) or len(set(ids.tolist())) != len(ids)
                    or values.shape[1] != self.prototype_count or not np.isfinite(values).all()):
                raise ValueError("Corrupt all-prototype activation frame cache.")
            self._activation_frames[frame_id] = ({int(nid): i for i, nid in enumerate(ids)}, values)
        positions, values = self._activation_frames[frame_id]
        try:
            return values[[positions[int(nid)] for nid in node_ids]]
        except KeyError as error:
            raise ValueError(f"Patch {error.args[0]} is absent from its frame activation block.") from error

    def frame_activation_matrix(self, frame_id):
        """(node IDs in cell order, [cells, prototypes] native activations) of one frame (stored or on-demand)."""
        frame_id = int(frame_id)
        if frame_id not in self._activation_frames:
            row = self.con.execute("SELECT node_ids FROM prototype_activation_frames WHERE frame_id=? AND stage=?",
                                   (frame_id, self.stage)).fetchone()
            if row is None:
                raise ValueError(f"No all-prototype activations for frame {frame_id}.")
            ids = np.frombuffer(zlib.decompress(row["node_ids"]), dtype='<i8')
            self.frame_activations(frame_id, ids[:1])   # loads and validates the whole block
        positions, values = self._activation_frames[frame_id]
        ids = sorted(positions, key=positions.get)
        return ids, values

    def register_query_frame(self, frame, info, features, rgb_descriptors, scores, percentiles):
        """Register report-local anchors in memory only; SQLite remains read-only.

        Negative IDs are allocated below both stored and prior in-memory IDs.
        This preserves numeric IDs throughout the existing report/LLM pipeline.
        """
        h, w, m = int(info['h']), int(info['w']), int(info['m'])
        count = h*w
        features, rgb_descriptors = np.asarray(features), np.asarray(rgb_descriptors)
        if (features.ndim != 2 or features.shape[0] != count or rgb_descriptors.ndim != 2
                or rgb_descriptors.shape[0] != count or not np.isfinite(features).all()
                or not np.isfinite(rgb_descriptors).all()):
            raise ValueError("Invalid on-demand query descriptor dimensions/values.")
        db_min = int(self.con.execute("SELECT COALESCE(MIN(id),0) FROM nodes").fetchone()[0])
        first = min([0, db_min, *self._nodes.keys()]) - 1
        frame_min = int(self.con.execute("SELECT COALESCE(MIN(id),0) FROM frames").fetchone()[0])
        frame_id = min([0, frame_min, *self._activation_frames.keys()]) - 1
        frame['id'] = frame_id
        ids = [first-i for i in range(count)]
        weights = np.asarray(info['weights'][0], dtype=np.float32).reshape(count, m)
        if not np.isfinite(weights).all():
            raise ValueError("Non-finite on-demand prototype activations.")
        nodes = []
        for i, nid in enumerate(ids):
            row, col = divmod(i, w)
            top = list(map(int, info['top'][0,row,col]))
            active = sorted(set(map(int, info['active'][0,row,col][info['mask'][0,row,col]])))
            node = {key:frame.get(key) for key in ('dataset','video','dataset_index','window_start',
                    'target_index','target_name','source_path','input_h','input_w','thumb_path')}
            node.update(id=nid, frame_id=frame_id, stage=self.stage, row=row, col=col, grid_h=h, grid_w=w,
                        pred_score=float(scores[row,col]), pred_percentile=float(percentiles[row,col]),
                        gt_score=None, gt_percentile=None, topk_ids=top,
                        topk_logits=list(map(float, info['logits'][0,row,col])), active_ids=active,
                        active_weights=[float(weights[i,p]) for p in active],
                        node_origin='on_demand_query', graph_node_id=None)
            self._nodes[nid] = node
            self._descriptors[nid] = (features[i].astype(np.float64), rgb_descriptors[i].astype(np.float64))
            nodes.append(node)
        self._activation_frames[frame_id] = ({nid:i for i,nid in enumerate(ids)}, weights)
        return nodes

    def _require_visual_anchor(self, anchor):
        """Visual retrieval needs a visual graph and an anchor from that graph's stage."""
        if self.stage not in VISUAL_STAGES:
            raise ValueError(f"Visual prototype-group retrieval needs a visual graph ({', '.join(VISUAL_STAGES)}); "
                             f"this reader is for {self.stage!r}.")
        if anchor.get("stage") != self.stage:
            raise ValueError(f"Anchor is a {anchor.get('stage')!r} patch but the visual graph is {self.stage!r}; "
                             "use a graph built for the anchor's stage.")

    def members(self, prototype_id):
        prototype_id = int(prototype_id)
        if not 0 <= prototype_id < self.prototype_count:
            raise ValueError(f"Unknown {self.stage} prototype {prototype_id}.")
        if prototype_id not in self._groups:
            rows = list(self.con.execute("""SELECT p.node_id,p.rank,p.activation,n.stage FROM prototype_patches p
                JOIN nodes n ON n.id=p.node_id
                WHERE p.stage=? AND p.prototype_id=? AND p.rank<=? ORDER BY p.rank""",
                (self.stage, prototype_id, self.group_size)))
            positive_counts = self.ranking_metadata.get("positive_patch_counts")
            expected_count = self.expected_group_size
            if (isinstance(positive_counts, list) and len(positive_counts) == self.prototype_count
                    and all(type(count) is int and count >= 0 for count in positive_counts)):
                expected_count = min(self.group_size, positive_counts[prototype_id])
            if (len(rows) != expected_count or
                    [int(row["rank"]) for row in rows] != list(range(1, len(rows)+1)) or
                    any(row["stage"] != self.stage for row in rows) or
                    len({int(row["node_id"]) for row in rows}) != len(rows)):
                raise ValueError(f"Prototype {prototype_id} does not have its complete generated graph group. Regenerate ACTION='view'.")
            self._groups[prototype_id] = [dict(row) for row in rows]
        return self._groups[prototype_id]

    def select(self, anchor, query_patch_count=QUERY_PATCH_COUNT, *,
               min_stage4_cosine=None, stage4_cosine_relaxation=STAGE4_COSINE_RELAXATION,
               max_rgb_mae=MAX_RGB_MAE, min_rgb_structure_cosine=MIN_RGB_STRUCTURE_COSINE):
        """Highest mean over all graph members among the anchor's top-8 activations.

        Self-membership contributes its actual similarity to that group's mean,
        as for every other graph member. It is removed only from output matches
        because the anchor is already image 1 of the unchanged LLM prompt.
        """
        self._require_visual_anchor(anchor)
        if isinstance(query_patch_count, bool) or not isinstance(query_patch_count, int) or query_patch_count < 0:
            raise ValueError("query_patch_count must be an integer >= 0 (0 keeps all graph matches).")
        thresholds = resolve_match_thresholds(min_stage4_cosine, stage4_cosine_relaxation,
                                              max_rgb_mae, min_rgb_structure_cosine)
        weights = self.frame_activations(anchor["frame_id"], [anchor["id"]])[0]
        ordered = np.lexsort((np.arange(self.prototype_count), -weights))
        candidates = ordered[weights[ordered] > 0][:min(ANCHOR_PROTOTYPE_COUNT, self.prototype_count)]
        groups = {int(pid): self.members(pid) for pid in candidates}
        needed = [anchor["id"], *[row["node_id"] for group in groups.values() for row in group]]
        descriptors = self.descriptors(needed)
        scores, candidate_hits = [], {}
        pair_cache = {}
        for candidate_rank, pid in enumerate(candidates, 1):
            pid = int(pid)
            group = groups[pid]
            hits = []
            for row in group:
                nid = int(row["node_id"])
                if nid not in pair_cache:
                    pair_cache[nid] = self.helper.visual_metrics(descriptors[int(anchor["id"])], descriptors[nid])
                metrics = pair_cache[nid]
                score = metrics.get("visual_score")
                if score is None or not math.isfinite(score):
                    raise ValueError(f"Cannot score every member of prototype {pid}: patch {nid}: {metrics.get('similarity_missing_reason')}. Repair the descriptor cache before retrieval.")
                hits.append({"node_id": nid, **metrics,
                             "prototype_graph_rank": int(row["rank"]), "prototype_activation": float(row["activation"])})
            mean_score = float(np.mean([hit["visual_score"] for hit in hits])) if hits else None
            scores.append({"prototype_id": pid, "anchor_activation_rank": candidate_rank,
                           "anchor_activation": float(weights[pid]), "graph_patch_count": len(group),
                           "graph_patch_ids": [hit["node_id"] for hit in hits],
                           "mean_visual_similarity": mean_score,
                           "anchor_is_graph_member": any(hit["node_id"] == anchor["id"] for hit in hits)})
            candidate_hits[pid] = hits
        eligible = [score for score in scores if score["mean_visual_similarity"] is not None]
        winner = min(eligible, key=lambda score: (-score["mean_visual_similarity"], score["prototype_id"])) if eligible else None
        selected_id = winner["prototype_id"] if winner else None
        hits = [dict(hit) for hit in candidate_hits.get(selected_id, []) if hit["node_id"] != anchor["id"]]
        available_before_thresholds = len(hits)
        rejected = []
        passed = []
        for hit in hits:
            failed = failed_visual_thresholds(hit, thresholds)
            if failed:
                rejected.append({"node_id": hit["node_id"], "failed_metrics": failed,
                                 **{metric: hit.get(metric) for metric in METRICS}})
            else:
                passed.append(hit)
        hits = passed
        # Reuse pair metrics from group selection; the query count never changes
        # which full graph group wins or that group's mean similarity.
        hits.sort(key=lambda hit: (-hit["visual_score"], hit["node_id"]))
        available_before_video_dedup = len(hits)
        # At most one patch per (dataset, video), never from the anchor's video.
        # Apply before query_patch_count so the LLM set is distinct-video first.
        hits = unique_video_hits(
            hits, anchor, query_patch_count,
            lambda hit: video_key(self.node(hit["node_id"])),
        )
        available_query_patch_count = available_before_video_dedup
        for rank, hit in enumerate(hits, 1):
            hit["query_visual_similarity_rank"] = rank
        trace = {"mode": PROTOTYPE_RETRIEVAL_MODE,
                 "top_activated_prototype_ids": [int(p) for p in candidates],
                 "activation_source": "native cached visual_activations, full bank; ties by prototype ID",
                 "visual_similarity_formula": self.helper.SIMILARITY_FORMULA,
                 "selection": "maximum mean anchor-to-group visual similarity; lowest prototype ID breaks ties",
                 "group_mean_scope": "every generated graph member, including anchor self-membership when present",
                 "graph_group_size": self.group_size, "group_size_source": self.group_size_source,
                 "candidate_scores": scores, "selected_prototype_id": selected_id,
                 "selected_mean_visual_similarity": winner["mean_visual_similarity"] if winner else None,
                 "selected_graph_patch_ids": winner["graph_patch_ids"] if winner else [],
                 "query_patch_count": query_patch_count,
                 "thresholds": thresholds,
                 "available_before_thresholds": available_before_thresholds,
                 "threshold_pass_count": len(passed),
                 "threshold_rejected_count": len(rejected),
                 "threshold_failure_counts": {metric: sum(metric in row["failed_metrics"] for row in rejected)
                                              for metric in METRICS},
                 "threshold_rejections": rejected,
                 "available_before_video_dedup": available_before_video_dedup,
                 "available_query_patch_count": available_query_patch_count,
                 "returned_query_patch_count": len(hits),
                 "query_patch_ranking": (
                     "visual_score descending; node ID ascending for ties; "
                     "one patch per (dataset, video), excluding anchor video; "
                     "then query_patch_count (0 keeps all distinct-video survivors)"
                 ),
                 "video_deduplication": "one_match_per_dataset_video_excluding_anchor",
                 "returned_match_ids": [hit["node_id"] for hit in hits],
                 "anchor_removed_from_match_list": bool(winner and winner["anchor_is_graph_member"])}
        return hits, trace


    def _scored_groups(self, anchor):
        """Top-3 candidates by activation and every member's visual metrics to the anchor."""
        self._require_visual_anchor(anchor)
        weights = self.frame_activations(anchor["frame_id"], [anchor["id"]])[0]
        ordered = np.lexsort((np.arange(self.prototype_count), -weights))
        candidates = [int(p) for p in ordered[weights[ordered] > 0][:min(ANCHOR_PROTOTYPE_COUNT, self.prototype_count)]]
        groups = {pid: self.members(pid) for pid in candidates}
        descriptors = self.descriptors([anchor["id"], *[row["node_id"] for g in groups.values() for row in g]])
        pair_cache, scored = {}, {}
        for pid in candidates:
            hits = []
            for row in groups[pid]:
                nid = int(row["node_id"])
                if nid not in pair_cache:
                    pair_cache[nid] = self.helper.visual_metrics(descriptors[int(anchor["id"])], descriptors[nid])
                metrics = pair_cache[nid]
                if metrics.get("visual_score") is None or not math.isfinite(metrics["visual_score"]):
                    raise ValueError(f"Cannot score every member of prototype {pid}: patch {nid}: "
                                     f"{metrics.get('similarity_missing_reason')}. Repair the descriptor cache.")
                hits.append({"node_id": nid, **metrics, "prototype_graph_rank": int(row["rank"]),
                             "prototype_activation": float(row["activation"])})
            scored[pid] = hits
        return candidates, weights, scored

    def _rank_hits(self, anchor, hits, thresholds, query_patch_count):
        """Thresholds -> similarity order -> one patch per other (dataset, video) -> count cap."""
        hits = [dict(hit) for hit in hits if hit["node_id"] != anchor["id"]]
        before, rejected, passed = len(hits), [], []
        for hit in hits:
            failed = failed_visual_thresholds(hit, thresholds)
            if failed:
                rejected.append({"node_id": hit["node_id"], "failed_metrics": failed,
                                 **{metric: hit.get(metric) for metric in METRICS}})
            else:
                passed.append(hit)
        passed.sort(key=lambda hit: (-hit["visual_score"], hit["node_id"]))
        ranked = unique_video_hits(passed, anchor, query_patch_count, lambda hit: video_key(self.node(hit["node_id"])))
        for rank, hit in enumerate(ranked, 1):
            hit["query_visual_similarity_rank"] = rank
        return ranked, {"available_before_thresholds": before, "threshold_pass_count": len(passed),
                        "threshold_rejected_count": len(rejected),
                        "threshold_failure_counts": {m: sum(m in r["failed_metrics"] for r in rejected) for m in METRICS},
                        "threshold_rejections": rejected, "available_before_video_dedup": len(passed),
                        "returned_query_patch_count": len(ranked), "returned_match_ids": [h["node_id"] for h in ranked]}

    def select_groups(self, anchor, query_patch_count=QUERY_PATCH_COUNT, *,
                      min_stage4_cosine=None, stage4_cosine_relaxation=STAGE4_COSINE_RELAXATION,
                      max_rgb_mae=MAX_RGB_MAE, min_rgb_structure_cosine=MIN_RGB_STRUCTURE_COSINE):
        """Matches for EACH of the anchor's top-3 visual prototypes (no winner is chosen).

        Every candidate's generated graph group is ranked by anchor-to-member visual
        similarity under the same thresholds, video rule and count cap. Returns
        (groups, trace): groups in activation order, each {prototype_id, activation_rank,
        activation, mean_visual_similarity, hits, ranking}."""
        if isinstance(query_patch_count, bool) or not isinstance(query_patch_count, int) or query_patch_count < 0:
            raise ValueError("query_patch_count must be an integer >= 0 (0 keeps all graph matches).")
        thresholds = resolve_match_thresholds(min_stage4_cosine, stage4_cosine_relaxation,
                                              max_rgb_mae, min_rgb_structure_cosine)
        candidates, weights, scored = self._scored_groups(anchor)
        groups, scores = [], []
        for rank, pid in enumerate(candidates, 1):
            hits, ranking = self._rank_hits(anchor, scored[pid], thresholds, query_patch_count)
            mean = float(np.mean([h["visual_score"] for h in scored[pid]])) if scored[pid] else None
            groups.append({"prototype_id": pid, "activation_rank": rank, "activation": float(weights[pid]),
                           "mean_visual_similarity": mean, "graph_patch_count": len(scored[pid]),
                           "anchor_is_graph_member": any(h["node_id"] == anchor["id"] for h in scored[pid]),
                           "hits": hits, "ranking": ranking})
            scores.append({"prototype_id": pid, "anchor_activation_rank": rank, "anchor_activation": float(weights[pid]),
                           "graph_patch_count": len(scored[pid]), "mean_visual_similarity": mean})
        trace = {"mode": PROTOTYPE_RETRIEVAL_MODE, "top_activated_prototype_ids": candidates,
                 "candidate_scores": scores,
                 "activation_source": "native cached visual_activations, full bank; ties by prototype ID",
                 "visual_similarity_formula": self.helper.SIMILARITY_FORMULA,
                 "selection": "every top-3 prototype is kept; each group's members are ranked separately",
                 "graph_group_size": self.group_size, "group_size_source": self.group_size_source,
                 "query_patch_count": query_patch_count, "thresholds": thresholds,
                 "query_patch_ranking": ("per group: visual_score descending, node ID ties; one patch per "
                                         "(dataset, video) excluding the anchor video; then query_patch_count"),
                 "video_deduplication": "one_match_per_dataset_video_excluding_anchor (within each group)"}
        return groups, trace

def validate_retrieved_matches(anchor, matches, report):
    if report.get("protocol", {}).get("retrieval_mode") not in KNOWN_RETRIEVAL_MODES:
        # Resuming old saved reports preserves their previous retrieval contract.
        return validate_match_videos(anchor, matches)
    ids = [int(node["id"]) for node in matches]
    if len(ids) != len(set(ids)) or int(anchor["id"]) in ids:
        raise ValueError("Prototype-group matches must be unique patches distinct from the anchor.")
    stage = report.get("protocol", {}).get("stage") or "stage4"
    for node in matches:
        if node.get("stage") != stage:
            raise ValueError(f"Prototype-group matches must be {stage} patches (the report's stage).")
        thresholds = report.get("protocol", {}).get("thresholds")
        if thresholds and thresholds.get("policy") == "all_three_metrics_v1":
            failed = failed_visual_thresholds(node, thresholds)
            if failed:
                raise ValueError(f"Saved match {node['id']} fails required visual thresholds: {failed}. "
                                 "Prepare a new report; failing patches cannot be sent to the LLM.")
    validate_match_videos(anchor, matches)


def video_key(node):
    """Video IDs are scoped by their graph dataset, as in cross-video retrieval."""
    if node.get("dataset") is None or node.get("video") is None:
        raise ValueError("Missing dataset/video metadata; cannot guarantee distinct-video matches. Prepare a new report.")
    return node["dataset"], node["video"]


def unique_video_hits(hits, anchor, top_k, key_for_hit):
    """Keep similarity-ordered hits with distinct (dataset, video), excluding the anchor video.

    top_k=0 keeps every distinct-video survivor; top_k>0 stops after that many.
    """
    seen = {video_key(anchor)}
    selected = []
    for hit in hits:
        key = key_for_hit(hit)
        if key in seen:
            continue
        seen.add(key)
        selected.append(hit)
        if top_k and len(selected) >= top_k:
            break
    return selected


def validate_match_videos(anchor, matches):
    seen = {video_key(anchor)}
    for node in matches:
        key = video_key(node)
        if key in seen:
            raise ValueError(
                "Matches must come from distinct other videos (one patch per video per anchor, "
                "never the anchor's video). Prepare a new report with a new --output directory."
            )
        seen.add(key)


def map_cell(row, col, grid_h, grid_w, target_h, target_w):
    """Map a cell centre between two uniform grids over the same canvas."""
    if (grid_h, grid_w) == (target_h, target_w):
        return int(row), int(col)
    return (min(target_h - 1, int((row + .5) * target_h / grid_h)),
            min(target_w - 1, int((col + .5) * target_w / grid_w)))


def motion_summary(descriptor):
    """Readable speed / direction / static share of one flow-only descriptor."""
    if descriptor is None:
        return None
    hist = np.asarray(descriptor["flow_hist"], dtype=np.float64)
    moving = hist[:8]
    mass = float(moving.sum())
    mean = np.asarray(descriptor["flow_mean"], dtype=np.float64)
    role = MOTION_ROLES[int(descriptor["role"])]
    dominant = int(np.argmax(moving)) if mass > 1e-12 else None
    return {"speed": float(descriptor["flow_magnitude"]),
            "static_fraction": float(hist[8]),
            "moving_fraction": mass,
            "direction_histogram": (moving / mass).tolist() if mass > 1e-12 else [0.] * 8,
            "dominant_bin": dominant,
            "direction": DIRECTION_LABELS[dominant] if dominant is not None else None,
            "compass": COMPASS_LABELS[dominant] if dominant is not None else None,
            "dominant_share": float(moving[dominant] / mass) if dominant is not None else None,
            "mean_vector": mean.tolist(),
            "mean_angle_degrees": float(np.degrees(np.arctan2(mean[1], mean[0]))),
            "role": role, "flow_valid": bool(descriptor["flow_valid"]),
            "valid_fraction": float(descriptor["flow_valid_fraction"])}


def group_motion_summary(descriptors):
    """Prototype-level motion from its graph members' cached descriptors."""
    usable = [d for d in descriptors if d is not None and bool(d["flow_valid"])]
    if not usable:
        return {"available": False, "member_count": len(descriptors), "usable_count": 0}
    speed = np.array([float(d["flow_magnitude"]) for d in usable])
    hist = np.stack([np.asarray(d["flow_hist"], dtype=np.float64) for d in usable])
    moving = hist[:, :8].sum(axis=0)
    mass = float(moving.sum())
    mean = np.stack([np.asarray(d["flow_mean"], dtype=np.float64) for d in usable]).mean(axis=0)
    roles = Counter(MOTION_ROLES[int(d["role"])] for d in usable)
    dominant = int(np.argmax(moving)) if mass > 1e-12 else None
    return {"available": True, "member_count": len(descriptors), "usable_count": len(usable),
            "speed_mean": float(speed.mean()), "speed_std": float(speed.std(ddof=0)),
            "speed_median": float(np.median(speed)),
            "static_fraction_mean": float(hist[:, 8].mean()),
            "direction_histogram": (moving / mass).tolist() if mass > 1e-12 else [0.] * 8,
            "dominant_bin": dominant,
            "direction": DIRECTION_LABELS[dominant] if dominant is not None else None,
            "compass": COMPASS_LABELS[dominant] if dominant is not None else None,
            "dominant_share": float(moving[dominant] / mass) if dominant is not None else None,
            "mean_vector": mean.tolist(),
            "mean_angle_degrees": float(np.degrees(np.arctan2(mean[1], mean[0]))),
            "role_counts": dict(roles),
            "definition": ("cached flow-only descriptors of the prototype's temporal-graph members: "
                           "mean residual speed (canvas px/frame), pooled 8-bin direction mass and static "
                           "fraction over the cached frame gaps; camera-relative")}


def select_temporal(tgraph, motion, anchor, anchor_descriptor, weights, query_patch_count):
    """Top-3 activated temporal prototypes -> lowest mean motion distance group."""
    weights = np.asarray(weights, dtype=np.float64)
    ordered = np.lexsort((np.arange(len(weights)), -weights))
    candidates = ordered[weights[ordered] > 0][:min(TEMPORAL_PROTOTYPE_COUNT, len(weights))]
    scores, hits_by_prototype, descriptors_by_prototype = [], {}, {}
    for rank, pid in enumerate(candidates, 1):
        pid = int(pid)
        group = tgraph.members(pid)
        nodes = [tgraph.node(row["node_id"]) for row in group]
        descriptors = [motion.descriptor(node) for node in nodes]
        descriptors_by_prototype[pid] = descriptors
        usable = [(row, node, d) for row, node, d in zip(group, nodes, descriptors) if d is not None]
        distances = motion.distances(anchor_descriptor, [d for _, _, d in usable]) if usable else np.zeros(0)
        hits = [{"node_id": int(row["node_id"]), "motion_distance": float(dist),
                 "prototype_graph_rank": int(row["rank"]), "prototype_activation": float(row["activation"]),
                 "motion": motion_summary(d)} for (row, _, d), dist in zip(usable, distances)]
        hits_by_prototype[pid] = hits
        scores.append({"prototype_id": pid, "anchor_activation_rank": rank,
                       "anchor_activation": float(weights[pid]), "graph_patch_count": len(group),
                       "descriptor_count": len(usable), "missing_descriptor_count": len(group) - len(usable),
                       "mean_motion_distance": float(np.mean(distances)) if len(distances) else None})
    eligible = [s for s in scores if s["mean_motion_distance"] is not None]
    winner = min(eligible, key=lambda s: (s["mean_motion_distance"], s["prototype_id"])) if eligible else None
    selected = winner["prototype_id"] if winner else None
    hits = sorted(hits_by_prototype.get(selected, []), key=lambda h: (h["motion_distance"], h["node_id"]))
    before = len(hits)
    hits = unique_video_hits(hits, anchor, query_patch_count, lambda h: video_key(tgraph.node(h["node_id"])))
    for rank, hit in enumerate(hits, 1):
        hit["query_motion_rank"] = rank
    trace = {"mode": TEMPORAL_RETRIEVAL_MODE,
             "top_activated_prototype_ids": [int(p) for p in candidates],
             "activation_source": "native temporal activations at the anchor cell; ties by prototype ID",
             "selection": "minimum mean anchor-to-member motion distance; lowest prototype ID breaks ties",
             "candidate_scores": scores, "selected_prototype_id": selected,
             "selected_mean_motion_distance": winner["mean_motion_distance"] if winner else None,
             "available_before_video_dedup": before, "returned_match_ids": [h["node_id"] for h in hits],
             "query_patch_count": query_patch_count,
             "query_patch_ranking": "motion distance ascending, node ID ties; one per (dataset, video), excluding anchor video",
             "group_motion": group_motion_summary(descriptors_by_prototype.get(selected, [])) if selected is not None else None,
             # Mean residual speed of every member with reliable flow (for the speed percentile).
             "member_speeds": [float(d["flow_magnitude"]) for d in descriptors_by_prototype.get(selected, [])
                               if d is not None and bool(d["flow_valid"])]}
    return hits, trace


# ---------------------------------------------------------------------------
# Patches of one frame that activate the same top-k prototypes
# ---------------------------------------------------------------------------

def top_prototypes(weights, k):
    """Top-k prototype IDs by activation, highest first; ties by lowest ID; positive activations only.

    Same ranking as the retrieval candidates (PrototypeGroupRetriever.select / select_temporal)."""
    weights = np.asarray(weights, dtype=np.float64)
    ordered = np.lexsort((np.arange(len(weights)), -weights))
    return [int(p) for p in ordered[weights[ordered] > 0][:k]]


def prototype_in_top_k(weights, prototype_id, anchor_index, k):
    """How many cells of a frame have `prototype_id` among their top-k activated prototypes.

    weights: [cells, prototypes] native activations of every cell of the frame;
    ranking as top_prototypes. anchor_index marks this patch (counted if it qualifies)."""
    weights = np.asarray(weights, dtype=np.float64)
    if prototype_id is None:
        return {"available": False, "reason": "no chosen prototype"}
    cells = [i for i in range(len(weights)) if int(prototype_id) in top_prototypes(weights[i], k)]
    return {"available": True, "prototype_id": int(prototype_id), "k": k, "count": len(cells),
            "total": int(len(weights)), "anchor_included": anchor_index in cells, "cell_indices": cells,
            "definition": ("cells whose top-k prototypes by native activation (positive only, ties by lowest ID) "
                           "include the chosen prototype")}
