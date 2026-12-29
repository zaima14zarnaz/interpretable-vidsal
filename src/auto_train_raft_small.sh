#!/bin/bash
# Wait until GPU 0 or 1 has enough free memory, then start the raft_small initial run on it.
# Start:  setsid nohup ./auto_train_raft_small.sh >> auto_train_raft_small.log 2>&1 < /dev/null &
# Stop:   kill $(cat auto_train_raft_small.pid)     (does not stop a training run already started)
# Settings (environment): NEED_MIB free memory required, POLL seconds between checks.
cd /home/z/zaimazarnaz/research1/ExplainableSaliency/src || exit 1
PY=/home/z/zaimazarnaz/miniconda3/envs/explainable_vidsal/bin/python
D=/data/quantization/zaima/videosal_datasets/dhf1k
BANK=$D/concept_clusters/temporal_clusters/raft_small
CACHE=$D/cached_temporal_feats/raft-small/optical_flow_training_inputs_v1/ec83bc0cca371be3eec934d52a02e8e27e52ce99acfb97946de94766afb7c2b1
NEED_MIB=${NEED_MIB:-16384}
POLL=${POLL:-10}
MAX_TRIES=5
say() { echo "[$(date '+%F %T')] $*"; }
my_training() { pgrep -u "$(id -u)" -f '^[^ ]*python[0-9.]* ([^ ]*/)?train\.py( |$)' > /dev/null; }
# Index of the GPU (0 or 1) with the most free memory, if it has at least NEED_MIB.
pick_gpu() {
  nvidia-smi -i 0,1 --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null |
    awk -F', *' -v need="$NEED_MIB" '$2+0 >= need && $2+0 > best {best=$2+0; g=$1} END {if (g != "") print g}'
}

if [ "$1" = "--check" ]; then
  echo "free enough: GPU '$(pick_gpu)' (need $NEED_MIB MiB)"; my_training && echo "own train.py running" || echo "no own train.py"
  exit 0
fi

exec 9> auto_train_raft_small.lock
flock -n 9 || { say "Another watcher is already running."; exit 1; }
echo $$ > auto_train_raft_small.pid
say "Watching GPUs 0 and 1 for $NEED_MIB MiB free, every ${POLL}s."

try=0; last=""
while :; do
  gpu=$(pick_gpu)
  # Two readings in a row, so a momentary dip does not trigger a start.
  if [ -z "$gpu" ] || [ "$gpu" != "$last" ]; then last=$gpu; sleep "$POLL"; continue; fi
  if my_training; then say "STOPPED: one of your train.py runs is already running."; exit 1; fi
  try=$((try + 1)); last=""
  nohup "$PY" train.py \
    --phase initial \
    --dataset dhf1k \
    --gpu "$gpu" \
    --temporal-cluster-dir "$BANK" \
    --temporal-cache-dir "$CACHE" \
    > out.log 2>&1 < /dev/null 9>&- &
  pid=$!
  say "Started training on GPU $gpu as process $pid (try $try), logging to out.log"
  for _ in $(seq 60); do
    sleep 15
    kill -0 $pid 2>/dev/null || break
  done
  if kill -0 $pid 2>/dev/null; then say "Training is still running after 15 minutes. Done."; exit 0; fi
  if ! grep -qiE "out of memory|OutOfMemoryError" out.log; then
    say "FAILED: training exited, not from GPU memory; see out.log. Not retrying."; exit 1
  fi
  if [ $try -ge $MAX_TRIES ]; then say "FAILED: out of GPU memory $try times. Giving up."; exit 1; fi
  say "Out of GPU memory; watching again."
done
