"""
Stage-3 / stage-4 gate ablations in ONE pass over the validation set.

Scores five versions of the same checkpoint on the same batches:

    original          nothing changed
    stage3 shuffle    stage-3 gate cells randomly permuted within each frame
    stage3 uniform    stage-3 gate = 1 at every patch
    stage4 shuffle    stage-4 gate cells randomly permuted within each frame
    stage4 uniform    stage-4 gate = 1 at every patch

This file lives in src/ablations/ and reuses src/evaluation.py. Run it from src/:

    python ablations/ablate_stage_maps.py --checkpoint /path/to/best.pth
    python ablations/ablate_stage_maps.py --dataset ucfsports --checkpoint best.pth --pad-start

How one pass is enough: the data loading, backbone, concept modules and temporal
encoder run once per batch. Only the decoder, where the gates act, is run again
for each ablation on the same inputs. The original map is scored by
train.validate_one_epoch as usual; the other four with the same metric function.

The interventions are evaluation.py's own, so each row equals
    python evaluation.py --gate_ablation shuffle|uniform --ablation_stages stage3|stage4
including the random permutations (every shuffle row has its own generator,
seeded with SEED). With the bounded stage 3, --stage3_ablation_point has the same
meaning and default (before_bound) as there.

Results: <src>/evaluation_outputs/ablate_stage_maps/<dataset>__<checkpoint>/
stage_map_ablations.{json,md}, plus evaluation.py's usual evaluation_results.json
for the original model.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

SRC_DIR = Path(__file__).resolve().parents[1]  # src/ablations/ -> src/
sys.path.insert(0, str(SRC_DIR))

# Before torch: evaluation.py sets PYTORCH_CUDA_ALLOC_CONF for the first CUDA allocation.
import evaluation as ev  # noqa: E402
import torch  # noqa: E402

train_cfg = ev.train_cfg

# (stage, intervention), in the order of the table.
ABLATIONS: Tuple[Tuple[str, str], ...] = (
    ("stage3", "shuffle"),
    ("stage3", "uniform"),
    ("stage4", "shuffle"),
    ("stage4", "uniform"),
)
METRICS = ("CC", "SIM", "AUC", "NSS")


class StageMapAblations:
    """Runs the decoder once more per ablation and averages each one's metrics."""

    def __init__(self, stage3_point: str):
        self.stage3_point = stage3_point
        self.active: Optional[Tuple[str, str]] = None  # ablation of the current decoder run
        self.maps: Dict[Tuple[str, str], torch.Tensor] = {}  # current batch only
        self.averagers = {key: train_cfg.MetricAverager() for key in ABLATIONS}
        self.generators = {
            key: torch.Generator().manual_seed(ev.SEED) for key in ABLATIONS
        }
        self.checks: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.batches = 0

    def _new_check(self, block) -> Dict[str, Any]:
        """The evidence evaluation.gate_ablation collects, for evaluation._finish_checks."""
        return {
            "calls": 0, "gate_std_before": 0.0, "gate_std_after": 0.0,
            "max_abs_gate_minus_1": 0.0, "max_sorted_value_diff": 0.0,
            "cells_moved": 0.0, "max_removed_source_weight": 0.0,
            "mask_strength": ev._block_mask_strength(block),
            "seed_from_mask": bool(getattr(block, "seed_from_mask", False)),
            "bounded_calls": 0,
            "ablation_point": None,
        }

    def _wrap_priority(self, stage: str, original):
        """_source_weighted_priority that changes the gate only while its ablation is active.

        Same steps as evaluation.gate_ablation for uniform / shuffle."""

        def wrapped(*args, **kwargs):
            result, token_modality = original(*args, **kwargs)
            if self.active is None or self.active[0] != stage:
                return result, token_modality
            mode = self.active[1]
            check, generator = self.checks[self.active], self.generators[self.active]
            bounded = "patch_priority_gate_raw" in result
            if bounded:
                check["bounded_calls"] += 1
                check["ablation_point"] = self.stage3_point
            if bounded and self.stage3_point == "before_bound":
                # Change stage 3's own gate, then bound it again around stage 4's.
                raw = ev._unbounded_result(result)
                changed_raw = ev._intervened_gate(raw, mode, generator)
                ev._record_check(check, raw, changed_raw, (mode,))
                changed = ev._bound_gate_to_reference(
                    changed_raw, result["refine_reference_gate"], result["refine_max_factor"]
                )
            else:
                changed = ev._intervened_gate(result, mode, generator)
                ev._record_check(check, result, changed, (mode,))
            return changed, token_modality

        return wrapped

    def _wrap_decoder(self, original):
        """decoder.forward that also computes the four ablated maps for the batch."""

        def forward(*args, **kwargs):
            if self.maps:
                raise RuntimeError(
                    "The previous batch's ablated maps were never scored: "
                    "train.validate_one_epoch no longer calls "
                    "_compute_batch_metrics_excluding_empty_fixations once per batch."
                )
            out = original(*args, **kwargs)  # unablated; this is what the model returns
            quiet = {**kwargs, "return_details": False}
            try:
                for key in ABLATIONS:
                    self.active = key
                    self.maps[key] = original(*args, **quiet)["saliency_map"].detach()
            finally:
                self.active = None
            return out

        return forward

    def _wrap_metrics(self, original):
        """Batch metrics of the original map, plus those of the four stored maps."""

        def compute(model_out, *args, **kwargs):
            result = original(model_out, *args, **kwargs)
            if len(self.maps) != len(ABLATIONS):
                raise RuntimeError("No ablated maps for this batch: the decoder was not run.")
            for key in ABLATIONS:
                ablated = {**model_out, "saliency_map": self.maps.pop(key)}
                values, valid_count = original(ablated, *args, **kwargs)
                if values is not None:
                    self.averagers[key].update(values, batch_size=valid_count)
            self.batches += 1
            return result

        return compute

    @contextmanager
    def installed(self, model, *_args, **_kwargs) -> Iterator[None]:
        """Stands in for evaluation.gate_ablation inside evaluation.evaluate_checkpoint."""
        stages = tuple(dict.fromkeys(stage for stage, _ in ABLATIONS))
        blocks = ev._gated_blocks(model, stages)
        decoder = ev._unwrap_model(model).saliency_prediction
        self.checks = {key: self._new_check(blocks[key[0]]) for key in ABLATIONS}
        metric_name = "_compute_batch_metrics_excluding_empty_fixations"
        original_metrics = getattr(train_cfg, metric_name)
        try:
            for stage, block in blocks.items():
                block._source_weighted_priority = self._wrap_priority(
                    stage, block._source_weighted_priority
                )
            decoder.forward = self._wrap_decoder(decoder.forward)
            setattr(train_cfg, metric_name, self._wrap_metrics(original_metrics))
            yield
        finally:
            setattr(train_cfg, metric_name, original_metrics)
            decoder.__dict__.pop("forward", None)  # back to the class methods
            for block in blocks.values():
                block.__dict__.pop("_source_weighted_priority", None)
        self._verify()

    def _verify(self) -> None:
        """Stop if an ablation did not really change its gate (evaluation.py's checks)."""
        if self.maps or self.batches == 0:
            raise RuntimeError("The ablated maps of at least one batch were not scored.")
        for (stage, mode), check in self.checks.items():
            print(f"{stage} {mode}:")
            ev.GATE_ABLATION_CHECK.clear()
            ev.GATE_ABLATION_CHECK[stage] = check
            ev._finish_checks((mode,))
        ev.GATE_ABLATION_CHECK.clear()


def _table(rows: List[Dict[str, Any]], title: str) -> str:
    lines = [
        title,
        "Changes are relative to the original model.",
        "",
        "| Ablation | " + " | ".join(METRICS) + " | "
        + " | ".join(f"{m} change" for m in METRICS) + " |",
        "|" + "---|" * (1 + 2 * len(METRICS)),
    ]
    for row in rows:
        values = [
            "—" if row["metrics"][m] is None else f"{row['metrics'][m]:.4f}" for m in METRICS
        ]
        changes = [
            "—" if row["change_percent"][m] is None else f"{row['change_percent'][m]:+.1f}%"
            for m in METRICS
        ]
        lines.append(f"| {row['label']} | " + " | ".join(values + changes) + " |")
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> Dict[str, Any]:
    ablations = StageMapAblations(args.stage3_ablation_point)
    out_dir = (
        SRC_DIR / "evaluation_outputs" / "ablate_stage_maps"
        / f"{args.dataset}__{Path(args.checkpoint).parent.name}_{Path(args.checkpoint).stem}"
        f"{'__padstart' if args.pad_start else ''}"
        f"{'__stage3-after_bound' if args.stage3_ablation_point == 'after_bound' else ''}"
        f"{'' if args.stage3_refine_max_factor is None else '__refine-' + args.stage3_refine_max_factor}"
    )

    # evaluate_checkpoint loads and scores the original model; the hook adds the
    # ablations to that same pass.
    original_hook, original_output = ev.gate_ablation, ev.OUTPUT_DIR
    ev.gate_ablation, ev.OUTPUT_DIR = ablations.installed, str(out_dir)
    try:
        original = ev.evaluate_checkpoint(
            args.checkpoint,
            bank_source_arg=args.bank_source,
            stage3_refine_override=args.stage3_refine_max_factor,
            pad_start=args.pad_start,
            pad_flow_backend=args.pad_flow_backend,
        )
    finally:
        ev.gate_ablation, ev.OUTPUT_DIR = original_hook, original_output

    def row(label, stage, mode, metrics, check):
        reference = original["metrics"]
        metrics = {m: (float(metrics[m]) if metrics.get(m) is not None else None) for m in METRICS}
        return {
            "label": label, "stage": stage, "intervention": mode, "metrics": metrics,
            "change_percent": {
                m: (
                    None if mode is None or metrics[m] is None or not reference.get(m)
                    else 100.0 * (metrics[m] / float(reference[m]) - 1.0)
                )
                for m in METRICS
            },
            "check": copy.deepcopy(check),
        }

    rows = [row("Original (nothing changed)", None, None, original["metrics"], None)]
    for stage, mode in ABLATIONS:
        rows.append(row(
            f"Stage {stage[-1]} {mode}", stage, mode,
            ablations.averagers[(stage, mode)].mean() or {}, ablations.checks[(stage, mode)],
        ))

    bound = original["stage3_refine_max_factor_applied"]
    title = (
        f"Stage-map ablations: {args.dataset}, final map, {original['num_windows']} windows"
        f"{', padded start' if args.pad_start else ''}, stage-3 bound "
        + (f"{bound:g} (stage 3 ablated {args.stage3_ablation_point})" if bound else "off") + "."
    )
    markdown = _table(rows, title)
    results = {
        "checkpoint": original["checkpoint"],
        "checkpoint_epoch": original["checkpoint_epoch"],
        "dataset": args.dataset,
        "num_windows": original["num_windows"],
        "pad_start": args.pad_start,
        "temporal_cache_dir": ev.TEMPORAL_CACHE_DIR if ev.TEMPORAL_CONCEPTS_ON else None,
        "stage3_refine_max_factor_applied": bound,
        "stage3_ablation_point": args.stage3_ablation_point if bound else None,
        "seed": ev.SEED,
        "decoder_config": original["decoder_config"],
        "rows": rows,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage_map_ablations.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (out_dir / "stage_map_ablations.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)
    print(f"Saved: {out_dir}/stage_map_ablations.json and stage_map_ablations.md")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", default=ev.CHECKPOINT_PATH,
                        help=f"Checkpoint to evaluate. Default: {ev.CHECKPOINT_PATH}")
    parser.add_argument("--dataset", choices=train_cfg.SUPPORTED_DATASETS,
                        default=train_cfg.DEFAULT_DATASET)
    parser.add_argument("--bank-source", choices=train_cfg.BANK_SOURCES, default="dataset",
                        help="Cluster banks: dhf1k, or the dataset's own (default, as in evaluation.py).")
    parser.add_argument("--temporal-cache-dir", default=None,
                        help="Optical-flow cache folder. Default: as in evaluation.py.")
    parser.add_argument("--gpu", type=int, default=ev.EVALUATION_GPU_ID,
                        help=f"GPU index. Default: {ev.EVALUATION_GPU_ID}, evaluation.py's setting.")
    parser.add_argument("--pad-start", action="store_true",
                        help="Score every frame (windows padded with the first frame).")
    parser.add_argument("--pad-flow-backend", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--stage3_ablation_point", choices=ev.STAGE3_ABLATION_POINTS,
                        default="before_bound",
                        help="Bounded stage 3 only: change its own gate and bound it again "
                             "(default), or change the applied gate.")
    parser.add_argument("--stage3_refine_max_factor", default=None,
                        help="Override the checkpoint's stage-3 bound (a number > 1, or 'none').")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.isfile(args.checkpoint):
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    ev.EVALUATION_GPU_ID = args.gpu
    ev.TEMPORAL_CACHE_OVERRIDE = args.temporal_cache_dir
    ev.configure_dataset(args.dataset, args.bank_source)
    run(args)


if __name__ == "__main__":
    main()
