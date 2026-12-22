"""
Evaluate every checkpoint in a directory on the validation set (stride 1) and
report the results in a CSV.

Workflow:
1. List the checkpoint files in CHECKPOINT_DIR (CHECKPOINT_PATTERN, default
   *.pth), ordered by the epoch number in their names (epoch_012.pth, ...),
   then by name.
2. Evaluate each one with evaluation.evaluate_checkpoint(): the model is built
   from that checkpoint's own saved config, exactly as evaluation.py does, and
   scored on every validation window (stride 1).
3. Append one row per checkpoint (CC, SIM, NSS, loss, ...) to RESULTS_CSV as
   soon as it finishes. Rerunning skips checkpoints already in the CSV; rows
   that failed are tried again.

Run:

    python find_best_ckpt.py
"""

from __future__ import annotations

import csv
import gc
import json
import os
import re
import traceback

# Reduce CUDA fragmentation (must be set before the first CUDA allocation).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

import evaluation as ev
import train as train_cfg

# ---------------------------------------------------------------------------
# Edit these directly (no argparse).
# ---------------------------------------------------------------------------
CHECKPOINT_DIR = (
    "/home/z/zaimazarnaz/research1/ExplainableSaliency/src/training_outputs/ckpts/20260907_182210"
)
CHECKPOINT_PATTERN = "*.pth"
SKIP_EPOCHS: set = set()          # e.g. {63, 80, 106}
DATASET = train_cfg.DEFAULT_DATASET  # "dhf1k" or "ucfsports"
BANK_SOURCE = "dataset"           # same default as evaluation.py --bank-source
PAD_START = False                 # True = score every frame (TMFI-Net protocol)
STAGE_MAP_EVAL = "final"          # final predicted map
OUTPUT_DIR = ev.OUTPUT_DIR
RESULTS_CSV = os.path.join(
    OUTPUT_DIR, f"all_ckpts__{DATASET}__{Path(CHECKPOINT_DIR).name}.csv"
)
PER_CKPT_JSON_DIR = os.path.join(
    OUTPUT_DIR, "all_ckpts_json", f"{DATASET}__{Path(CHECKPOINT_DIR).name}"
)

_EPOCH_RE = re.compile(r"epoch[_-]?(\d+)", re.IGNORECASE)
METRICS = ("CC", "SIM", "NSS", "AUC", "sAUC")  # missing ones are left blank
CSV_COLUMNS = (
    "checkpoint", "file", "epoch", "checkpoint_epoch", "dataset",
    "mean_loss", *METRICS, "num_windows", "evaluated_at", "error",
)


def epoch_from_name(path: Path) -> Optional[int]:
    match = _EPOCH_RE.search(path.stem)
    return int(match.group(1)) if match else None


def list_checkpoints(checkpoint_dir: str, pattern: str = CHECKPOINT_PATTERN) -> List[Path]:
    """Checkpoint files, ordered by epoch in the name, then by name."""
    directory = Path(checkpoint_dir).expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(f"Checkpoint directory not found: {directory}")
    paths = [p for p in directory.glob(pattern) if p.is_file()]

    def order(p: Path):
        epoch = epoch_from_name(p)
        return (0, epoch, p.name) if epoch is not None else (1, 0, p.name)

    return sorted(paths, key=order)


def read_results(csv_path: str = RESULTS_CSV) -> List[Dict[str, str]]:
    if not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0:
        return []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != CSV_COLUMNS:
            raise ValueError(
                f"{csv_path} exists with different columns; move it aside or "
                "change RESULTS_CSV."
            )
        return list(reader)


def append_result_row(row: Dict[str, Any], csv_path: str = RESULTS_CSV) -> None:
    """Append one row without modifying existing CSV contents."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    write_header = not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in CSV_COLUMNS})


def print_summary(csv_path: str = RESULTS_CSV) -> None:
    rows = [r for r in read_results(csv_path) if not r.get("error") and r.get("CC")]
    if not rows:
        print("No successful evaluations in the results CSV.")
        return
    print(f"\nBest of {len(rows)} evaluated checkpoints ({csv_path}):")
    for metric in ("CC", "SIM", "NSS"):
        best = max(rows, key=lambda r: float(r[metric]))
        print(
            f"  best {metric:<3}: {best['file']} | CC {float(best['CC']):.4f} | "
            f"SIM {float(best['SIM']):.4f} | NSS {float(best['NSS']):.4f}"
        )


def evaluate_all_checkpoints(
    checkpoint_dir: str = CHECKPOINT_DIR,
    csv_path: str = RESULTS_CSV,
) -> List[Dict[str, Any]]:
    ev.configure_dataset(DATASET, BANK_SOURCE)

    checkpoints = list_checkpoints(checkpoint_dir)
    if not checkpoints:
        raise FileNotFoundError(f"No files matching {CHECKPOINT_PATTERN!r} in {checkpoint_dir}")

    done = {r["checkpoint"] for r in read_results(csv_path) if not r.get("error")}
    todo = [
        p for p in checkpoints
        if str(p) not in done and epoch_from_name(p) not in SKIP_EPOCHS
    ]
    print(
        f"Found {len(checkpoints)} checkpoints in {checkpoint_dir} | "
        f"{len(checkpoints) - len(todo)} already done or skipped | {len(todo)} to evaluate"
    )
    print(f"Results CSV: {csv_path}")

    new_rows: List[Dict[str, Any]] = []
    for index, path in enumerate(todo, start=1):
        print(f"\n{'=' * 78}\n[{index}/{len(todo)}] {path.name}\n{'=' * 78}")
        # evaluate_checkpoint may switch the banks for one checkpoint; reset each time.
        ev.configure_dataset(DATASET, BANK_SOURCE)
        row: Dict[str, Any] = {
            "checkpoint": str(path),
            "file": path.name,
            "epoch": epoch_from_name(path),
            "dataset": DATASET,
        }
        try:
            result = ev.evaluate_checkpoint(
                str(path),
                stage_map_eval=STAGE_MAP_EVAL,
                bank_source_arg=BANK_SOURCE,
                pad_start=PAD_START,
            )
            metrics = result.get("metrics") or {}
            row.update(
                checkpoint_epoch=result.get("checkpoint_epoch"),
                mean_loss=float(result["mean_loss"]),
                num_windows=result.get("num_windows"),
                evaluated_at=result.get("evaluated_at"),
            )
            for metric in METRICS:
                if metrics.get(metric) is not None:
                    row[metric] = float(metrics[metric])
            # evaluation.py overwrites one evaluation_results.json; keep a copy per checkpoint.
            os.makedirs(PER_CKPT_JSON_DIR, exist_ok=True)
            with open(os.path.join(PER_CKPT_JSON_DIR, f"{path.stem}.json"), "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, default=str)
        except Exception as exc:  # record the failure and continue
            traceback.print_exc()
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["evaluated_at"] = datetime.now().isoformat(timespec="seconds")
            print(f"  FAILED: {row['error']} (recorded; continuing)")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        append_result_row(row, csv_path)
        new_rows.append(row)
        print(f"  Appended ({index}/{len(todo)}) to: {csv_path}")

    print_summary(csv_path)
    return new_rows


def main() -> None:
    evaluate_all_checkpoints()


if __name__ == "__main__":
    main()
