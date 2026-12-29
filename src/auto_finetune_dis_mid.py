"""Wait for the initial DHF1K run, keep its best checkpoint, then start finetuning.

1. Wait for the training process (TRAIN_PID) to exit.
2. Stop without changing anything unless it completed all FINAL_EPOCH epochs.
3. Pick the best validated epoch in val_metrics_hw2.csv: lowest average rank over
   Val Loss (lower is better), CC, SIM and NSS (higher is better); ties go to CC.
4. Move that checkpoint to SAVED and check that it loads and is the right epoch.
5. Delete the other .pth files of this run (only the two folders in RUN_DIRS).
6. Start finetuning, logging to out.log.

    python auto_finetune_dis_mid.py --dry-run   # show the choice so far, change nothing
"""
import csv
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SRC = Path("/home/z/zaimazarnaz/research1/ExplainableSaliency/src")
OUT = SRC / "training_outputs"
CSV_PATH = OUT / "val_metrics_hw2.csv"
LOG = SRC / "out.log"
SAVED = OUT / "saved_weights" / "dhf1k_initial_dis_mid.pth"

PHASE = "finetune"
TRAIN_PID, TRAIN_STARTTIME = 9148, "45823"  # start time guards against PID reuse
FINAL_EPOCH = 200
# The run was resumed after epoch 84, so its checkpoints are in two folders.
OLD_DIR = OUT / "ckpts" / "20261226_211658"  # epochs 1-84
NEW_DIR = OUT / "ckpts" / "20261227_113705"  # epochs 85-200
RUN_DIRS = (OLD_DIR, NEW_DIR)
LAST_OLD_EPOCH = 84

METRICS = {"Val Loss": -1, "CC": 1, "SIM": 1, "NSS": 1}  # sign: 1 = higher is better
DHF1K = "/data/quantization/zaima/videosal_datasets/dhf1k"
COMMAND = [
    sys.executable, "train.py",
    "--phase", PHASE,
    "--dataset", "dhf1k",
    "--gpu", "0",
    "--checkpoint", str(SAVED),
    "--temporal-cluster-dir", f"{DHF1K}/concept_clusters/temporal_clusters/dis_medium",
    "--temporal-cache-dir",
    f"{DHF1K}/cached_temporal_feats/dis-medium/optical_flow_training_inputs_v1/"
    "380221dfee3ab5b568f79246ed99b059c1b5802902ddfff19219eacd270bd941",
]


def say(message):
    print(f"[{datetime.now():%F %T}] {message}", flush=True)


def stop(message):
    say(f"STOPPED: {message}")
    sys.exit(1)


def training_alive():
    try:
        stat = Path(f"/proc/{TRAIN_PID}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    fields = stat.rsplit(")", 1)[1].split()
    return fields[19] == TRAIN_STARTTIME and fields[0] != "Z"


def read_epochs():
    """(last epoch in the CSV, validated rows)."""
    with open(CSV_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    validated = []
    for row in rows:
        try:
            values = {m: float(row[m]) for m in METRICS}
        except ValueError:  # "-" = validation skipped
            continue
        if all(math.isfinite(v) for v in values.values()):
            validated.append({"epoch": int(row["Epoch_no"]), **values})
    return int(rows[-1]["Epoch_no"]), validated


def rank_epochs(rows):
    for row in rows:
        ranks = [
            1 + sum(sign * other[m] > sign * row[m] for other in rows)
            for m, sign in METRICS.items()
        ]
        row["avg_rank"] = sum(ranks) / len(ranks)
    return sorted(rows, key=lambda r: (r["avg_rank"], -r["CC"]))


def checkpoint_of(epoch):
    folder = OLD_DIR if epoch <= LAST_OLD_EPOCH else NEW_DIR
    return folder / f"epoch_{epoch:03d}.pth"


def verify(path, epoch):
    import torch
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if int(ckpt["epoch"]) != epoch or not ckpt["model_state_dict"]:
        raise ValueError(f"{path} is not a valid epoch {epoch} checkpoint")


def main():
    dry_run = "--dry-run" in sys.argv
    os.chdir(SRC)
    if not dry_run:
        if not training_alive():
            stop(f"training process {TRAIN_PID} is not running.")
        say(f"Waiting for training process {TRAIN_PID} (phase afterwards: {PHASE}).")
        while training_alive():
            time.sleep(30)
        say("Training process exited.")
        time.sleep(30)  # let the GPU memory and workers go

    last_epoch, rows = read_epochs()
    if not dry_run:
        if last_epoch != FINAL_EPOCH or "Training complete." not in LOG.read_text(errors="replace"):
            stop(f"the run did not complete (last epoch {last_epoch}). Nothing was changed.")
        if SAVED.exists():
            stop(f"{SAVED} already exists. Nothing was changed.")

    ranked = rank_epochs(rows)
    say(f"Best of {len(ranked)} validated epochs (average rank over {', '.join(METRICS)}):")
    for row in ranked[:5]:
        print("   epoch {epoch:3d} | avg rank {avg_rank:5.2f} | loss {Val Loss:.4f} | "
              "CC {CC:.4f} | SIM {SIM:.4f} | NSS {NSS:.4f}".format(**row), flush=True)
    epoch = ranked[0]["epoch"]
    chosen = checkpoint_of(epoch)
    others = [p for d in RUN_DIRS for p in sorted(d.glob("*.pth")) if p != chosen]

    if dry_run:
        verify(chosen, epoch)
        say(f"DRY RUN: {chosen} loads. Would move it to {SAVED},")
        say(f"delete {len(others)} other checkpoints and run:\n   {' '.join(COMMAND)}")
        return

    verify(chosen, epoch)
    # Finetuning reuses both files; keep the initial run's.
    shutil.copy2(CSV_PATH, OUT / "val_metrics_initial_dis_mid.csv")
    shutil.copy2(LOG, SRC / "out_initial_dis_mid.log")
    shutil.move(str(chosen), str(SAVED))
    verify(SAVED, epoch)
    say(f"Moved epoch {epoch} to {SAVED}")
    for path in others:
        path.unlink()
    say(f"Deleted {len(others)} other checkpoints.")

    with open(LOG, "w") as log:
        process = subprocess.Popen(
            COMMAND, cwd=SRC, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
    say(f"Started {PHASE} as process {process.pid}, logging to {LOG}")
    try:
        code = process.wait(timeout=900)
        stop(f"{PHASE} exited after less than 15 minutes with code {code}; see {LOG}")
    except subprocess.TimeoutExpired:
        say(f"{PHASE} is still running after 15 minutes. Done.")


if __name__ == "__main__":
    main()
