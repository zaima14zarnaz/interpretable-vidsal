"""
Final map without the visual concepts, temporal concepts or position prior.

Scores the final predicted map of one checkpoint four times:

    nothing removed
    without the visual concept bank
    without the temporal concept bank
    without the position prior

One source is removed at a time, at stages 3 and 4 by default, and the source
weights are renormalised over the other two. Removing all three at once leaves
no gate; for that, see the uniform rows of ablate_stage_maps.py. Each row is one
pass over the validation set and equals
    python evaluation.py --gate_ablation visual|temporal|position --ablation_stages stage3,stage4

This file lives in src/ablations/ and reuses src/evaluation.py. Run it from src/:

    python ablations/ablate_sources.py --checkpoint /path/to/best.pth

Results: <src>/evaluation_outputs/ablate_sources/<dataset>__<checkpoint>/
ablate_sources.{json,md}, plus evaluation.py's evaluation_results.json per row.
The table is saved after every row, so a stopped run keeps its finished rows.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

SRC_DIR = Path(__file__).resolve().parents[1]  # src/ablations/ -> src/
sys.path.insert(0, str(SRC_DIR))

# Before torch: evaluation.py sets PYTORCH_CUDA_ALLOC_CONF for the first CUDA allocation.
import evaluation as ev  # noqa: E402
import torch  # noqa: E402

train_cfg = ev.train_cfg

# (--gate_ablation value, label), in the order of the table.
ROWS = (
    ("none", "Nothing removed"),
    ("visual", "Visual concept bank"),
    ("temporal", "Temporal concept bank"),
    ("position", "Position prior"),
)
METRICS = ("CC", "SIM", "AUC", "NSS")


def _table(rows: List[Dict[str, Any]], title: str) -> str:
    lines = [
        title,
        "Changes are relative to the unablated model.",
        "",
        "| Removed | " + " | ".join(METRICS) + " | "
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
    checkpoint = Path(args.checkpoint)
    refine = args.stage3_refine_max_factor
    out_dir = (
        SRC_DIR / "evaluation_outputs" / "ablate_sources"
        / f"{args.dataset}__{checkpoint.parent.name}_{checkpoint.stem}__{'+'.join(args.ablation_stages)}"
        f"{'__summaries-kept' if args.ablated_source_summaries == 'kept' else ''}"
        f"{'__padstart' if args.pad_start else ''}"
        f"{'' if refine is None else '__refine-' + refine}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    ev.OUTPUT_DIR = str(out_dir)

    rows: List[Dict[str, Any]] = []
    results: Dict[str, Any] = {}
    markdown = ""
    for index, (source, label) in enumerate(ROWS, start=1):
        print(f"\n===== {index}/{len(ROWS)}: {label} =====", flush=True)
        scored = ev.evaluate_checkpoint(
            args.checkpoint,
            bank_source_arg=args.bank_source,
            ablation=(source,),
            ablation_stages=args.ablation_stages,
            stage3_refine_override=refine,
            pad_start=args.pad_start,
            pad_flow_backend=args.pad_flow_backend,
            ablated_source_summaries=args.ablated_source_summaries,
        )
        metrics = {
            m: (float(scored["metrics"][m]) if scored["metrics"].get(m) is not None else None)
            for m in METRICS
        }
        reference = rows[0]["metrics"] if rows else None
        rows.append({
            "removed": source,
            "label": label,
            "metrics": metrics,
            "change_percent": {
                m: (
                    None if reference is None or metrics[m] is None or not reference[m]
                    else 100.0 * (metrics[m] / reference[m] - 1.0)
                )
                for m in METRICS
            },
            "check": scored["gate_ablation_check"],
        })
        results = {
            "checkpoint": scored["checkpoint"],
            "checkpoint_epoch": scored["checkpoint_epoch"],
            "dataset": args.dataset,
            "num_windows": scored["num_windows"],
            "pad_start": args.pad_start,
            "ablation_stages": list(args.ablation_stages),
            "ablated_source_summaries": args.ablated_source_summaries,
            "temporal_cache_dir": ev.TEMPORAL_CACHE_DIR if ev.TEMPORAL_CONCEPTS_ON else None,
            "stage3_refine_max_factor_applied": scored["stage3_refine_max_factor_applied"],
            "decoder_config": scored["decoder_config"],
            "complete": index == len(ROWS),
            "rows": rows,
            "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        }
        markdown = _table(rows, (
            f"Source ablations: {args.dataset}, final map, {scored['num_windows']} windows"
            f"{', padded start' if args.pad_start else ''}, each source removed at "
            f"{', '.join(args.ablation_stages)} (its source-weight input "
            f"{args.ablated_source_summaries})."
        ))
        (out_dir / "ablate_sources.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        (out_dir / "ablate_sources.md").write_text(markdown, encoding="utf-8")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + markdown)
    print(f"Saved: {out_dir}/ablate_sources.json and .md")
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
    parser.add_argument("--ablation_stages", type=ev._parse_stages, default=("stage3", "stage4"),
                        help="Decoder stages the source is removed from (default: stage3,stage4).")
    parser.add_argument("--ablated_source_summaries", choices=("zeroed", "kept"), default="zeroed",
                        help="Also zero the removed source's input to the source-weight MLP "
                             "(default), or keep it (how runs before 22 Dec 2026 worked).")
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
