#!/bin/bash
# Wait for reassign_temporal_cache.py (PID $1), then start the dis_fast initial run.
# Training starts only if the reassigned cache is complete.
cd /home/z/zaimazarnaz/research1/ExplainableSaliency/src || exit 1
export PATH=/home/z/zaimazarnaz/miniconda3/envs/explainable_vidsal/bin:$PATH
D=/data/quantization/zaima/videosal_datasets/dhf1k
BANK=$D/concept_clusters/temporal_clusters/dis_fast
CACHE=$D/cached_temporal_feats/dis-fast/optical_flow_training_inputs_v1/34308979f302704d2045c34c75c4d8e06726976fc94321bfd989fb0f68d58b9a
say() { echo "[$(date '+%F %T')] $*"; }
running() { [ -r "/proc/$1/cmdline" ] && tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null | grep -q "$2"; }

running "$1" reassign_temporal_cache.py || { say "STOPPED: process $1 is not the reassign job."; exit 1; }
say "Waiting for reassign job $1."
while running "$1" reassign_temporal_cache.py; do sleep 15; done
say "Reassign job exited."

python - "$BANK" "$CACHE" <<'PY' || { say "STOPPED: cache not ready; training not started."; exit 1; }
import json, sys
bank, cache = (json.load(open(p + "/manifest.json")) for p in sys.argv[1:])
print("cache:", cache["status"], cache.get("error") or "", "| clusters:", cache["contract"]["num_prototypes"])
sys.exit(not (cache["status"] == bank["status"] == "complete"
              and cache["contract"]["bank_reference_sha256"] == bank["references_sha256"]))
PY
if pgrep -u "$(id -u)" -f 'python.* train\.py' > /dev/null; then
  say "STOPPED: a train.py is already running."; exit 1
fi
# The new run overwrites both files; keep the dis_medium run's (never replacing a copy).
[ -e training_outputs/val_metrics_initial_dis_medium.csv ] || cp -p training_outputs/val_metrics_hw2.csv training_outputs/val_metrics_initial_dis_medium.csv || exit 1
[ -e out_initial_dis_medium.log ] || cp -p out.log out_initial_dis_medium.log || exit 1

nohup python train.py \
  --phase initial \
  --dataset dhf1k \
  --gpu 0 \
  --temporal-cluster-dir "$BANK" \
  --temporal-cache-dir "$CACHE" \
  > out.log 2>&1 < /dev/null &
pid=$!
say "Started training as process $pid, logging to out.log"
for _ in $(seq 60); do
  sleep 15
  kill -0 $pid 2>/dev/null || { say "FAILED: training exited within 15 minutes; see out.log"; exit 1; }
done
say "Training is still running after 15 minutes. Done."
