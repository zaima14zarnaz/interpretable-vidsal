"""
M_vis, M_tmp and M_pos scored as saliency maps, in ONE pass over the validation set.

    M_vis   stage-4 visual concept priority, before the source weights
    M_tmp   stage-4 temporal concept priority, before the source weights
    M_pos   stage-4 position prior, before the source weights

The final predicted map is scored in the same pass as the reference. The model
runs once per batch: the three maps are read from the stage-4 gate while the
final map is computed. Each row equals
    python evaluation.py --stage_map_eval M_vis|M_tmp|M_pos
with the same post-processing (evaluation.py's own functions).

This file lives in src/ablations/ and reuses src/evaluation.py. Run it from src/:

    python ablations/evaluate_priority_maps.py --checkpoint /path/to/best.pth

Results: <src>/evaluation_outputs/evaluate_priority_maps/<dataset>__<checkpoint>/
evaluate_priority_maps.{json,md}, plus evaluation.py's usual evaluation_results.json
for the final map.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List

SRC_DIR = Path(__file__).resolve().parents[1]  # src/ablations/ -> src/
sys.path.insert(0, str(SRC_DIR))

# Before torch: evaluation.py sets PYTORCH_CUDA_ALLOC_CONF for the first CUDA allocation.
import evaluation as ev  # noqa: E402
import torch  # noqa: E402

train_cfg = ev.train_cfg

# Map name -> label, in the order of the table.
MAPS = {
    "M_vis": "M_vis (visual priority)",
    "M_tmp": "M_tmp (temporal priority)",
    "M_pos": "M_pos (position prior)",
}
METRICS = ("CC", "SIM", "AUC", "NSS")
METRIC_FUNCTION = "_compute_batch_metrics_excluding_empty_fixations"


class MapScorer:
    """Collects the extra maps of each batch and averages their metrics."""

    def __init__(self):
        self.maps: Dict[str, torch.Tensor] = {}  # current batch only
        self.averagers = {name: train_cfg.MetricAverager() for name in MAPS}
        self.batches = 0
        self.captured: Dict[str, torch.Tensor] = {}  # last-frame patch maps
        # The counters evaluation._source_priority_map fills, one set per map.
        self.checks: Dict[str, Dict[str, Any]] = {
            name: dict(source=ev.SOURCE_MAPS[name], frames=0, flat_frames=0,
                       mean_mismatch_frames=0, min_weight=float("inf"), max_weight=0.0)
            for name in MAPS
        }

    def _wrap_priority(self, original):
        """Stage 4's _source_weighted_priority; its result is only read, never changed."""

        def wrapped(*args, **kwargs):
            result, token_modality = original(*args, **kwargs)
            shared_check = ev.SOURCE_MAP_CHECK
            try:
                for name in MAPS:
                    ev.SOURCE_MAP_CHECK = self.checks[name]
                    self.captured[name] = ev._source_priority_map(result, ev.SOURCE_MAPS[name])
            finally:
                ev.SOURCE_MAP_CHECK = shared_check
            return result, token_modality

        return wrapped

    def _wrap_decoder(self, original):
        """decoder.forward that also turns the captured maps into saliency maps."""

        def forward(*args, **kwargs):
            if self.maps:
                raise RuntimeError(
                    "The previous batch's maps were never scored: train.validate_one_epoch "
                    f"no longer calls {METRIC_FUNCTION} once per batch."
                )
            self.captured.clear()
            out = original(*args, **kwargs)
            if len(self.captured) != len(MAPS):
                raise RuntimeError("The stage-4 gate was not computed in this decoder run.")
            for name in MAPS:
                self.maps[name] = ev._patch_map_to_saliency(
                    self.captured[name], out["saliency_map"]
                )
            return out

        return forward

    def _wrap_metrics(self, original):
        """Batch metrics of the final map, plus those of the extra maps."""

        def compute(model_out, *args, **kwargs):
            result = original(model_out, *args, **kwargs)
            if len(self.maps) != len(MAPS):
                raise RuntimeError("The extra maps of this batch were not computed.")
            for name in MAPS:
                other = {**model_out, "saliency_map": self.maps.pop(name)}
                values, valid_count = original(other, *args, **kwargs)
                if values is not None:
                    self.averagers[name].update(values, batch_size=valid_count)
            self.batches += 1
            return result

        return compute

    @contextmanager
    def installed(self, model, *_args, **_kwargs) -> Iterator[None]:
        """Stands in for evaluation.gate_ablation inside evaluation.evaluate_checkpoint."""
        decoder = ev._unwrap_model(model).saliency_prediction
        original_metrics = getattr(train_cfg, METRIC_FUNCTION)
        block = ev._gated_blocks(model, ("stage4",))["stage4"]
        try:
            block._source_weighted_priority = self._wrap_priority(block._source_weighted_priority)
            decoder.forward = self._wrap_decoder(decoder.forward)
            setattr(train_cfg, METRIC_FUNCTION, self._wrap_metrics(original_metrics))
            yield
        finally:
            setattr(train_cfg, METRIC_FUNCTION, original_metrics)
            decoder.__dict__.pop("forward", None)  # back to the class methods
            block.__dict__.pop("_source_weighted_priority", None)
        if self.maps or self.batches == 0:
            raise RuntimeError("The extra maps of at least one batch were not scored.")
        for name, check in self.checks.items():
            print(
                f"  {name} check | frames={check['frames']} | flat maps={check['flat_frames']} | "
                f"{check['source']} weight (all patches) "
                f"{check['min_weight']:.4f} to {check['max_weight']:.4f}"
            )
        mismatched = max(check["mean_mismatch_frames"] for check in self.checks.values())
        if mismatched:
            print(
                f"  WARNING: in {mismatched} frames the recovered M_vis, M_tmp and M_pos do not "
                "share one scale; check that source_contributions = source_weights * M."
            )


def _table(rows: List[Dict[str, Any]], title: str) -> str:
    lines = [
        title,
        "Changes are relative to the final map.",
        "",
        "| Map | " + " | ".join(METRICS) + " | "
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
    scorer = MapScorer()
    checkpoint = Path(args.checkpoint)
    refine = args.stage3_refine_max_factor
    out_dir = (
        SRC_DIR / "evaluation_outputs" / "evaluate_priority_maps"
        / f"{args.dataset}__{checkpoint.parent.name}_{checkpoint.stem}"
        f"{'__padstart' if args.pad_start else ''}"
        f"{'' if refine is None else '__refine-' + refine}"
    )

    # evaluate_checkpoint loads the model and scores the final map; the hook
    # scores the other maps in that same pass.
    original_hook, original_output = ev.gate_ablation, ev.OUTPUT_DIR
    ev.gate_ablation, ev.OUTPUT_DIR = scorer.installed, str(out_dir)
    try:
        final = ev.evaluate_checkpoint(
            args.checkpoint,
            bank_source_arg=args.bank_source,
            stage3_refine_override=refine,
            pad_start=args.pad_start,
            pad_flow_backend=args.pad_flow_backend,
        )
    finally:
        ev.gate_ablation, ev.OUTPUT_DIR = original_hook, original_output

    reference = final["metrics"]

    def row(name, label, metrics):
        metrics = {
            m: (float(metrics[m]) if metrics.get(m) is not None else None) for m in METRICS
        }
        return {
            "map": name, "label": label, "metrics": metrics,
            "change_percent": {
                m: (
                    None if name == "final" or metrics[m] is None or not reference.get(m)
                    else 100.0 * (metrics[m] / float(reference[m]) - 1.0)
                )
                for m in METRICS
            },
        }

    rows = [row("final", "Final map", reference)]
    rows += [row(name, label, scorer.averagers[name].mean()) for name, label in MAPS.items()]
    title = (
        f"Stage-4 priority maps: {args.dataset}, {final['num_windows']} windows"
        f"{', padded start' if args.pad_start else ''}."
    )
    markdown = _table(rows, title)
    results = {
        "checkpoint": final["checkpoint"],
        "checkpoint_epoch": final["checkpoint_epoch"],
        "dataset": args.dataset,
        "num_windows": final["num_windows"],
        "pad_start": args.pad_start,
        "temporal_cache_dir": ev.TEMPORAL_CACHE_DIR if ev.TEMPORAL_CONCEPTS_ON else None,
        "stage3_refine_max_factor_applied": final["stage3_refine_max_factor_applied"],
        "decoder_config": final["decoder_config"],
        "map_postprocess": (
            f"last frame, bilinear upsample, Gaussian blur sigma={ev.STAGE_MAP_BLUR_SIGMA:g} "
            "x width, per-sample min-max (not applied to the final map)"
        ),
        "source_map_checks": scorer.checks,
        "rows": rows,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evaluate_priority_maps.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "evaluate_priority_maps.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)
    print(f"Saved: {out_dir}/evaluate_priority_maps.json and .md")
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
