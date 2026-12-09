#!/bin/bash
# Run up to 4 training variants at once, one per TPU chip (each a separate single-chip PJRT process).
# Usage: bash tpu/run_branch_variants.sh "<args for variant 0>" "<args for variant 1>" ...
#   e.g. bash tpu/run_branch_variants.sh "--layer 17 --kind branch" "--layer 23 --kind branch"
# Common args come from $COMMON (model, tag, data, tokens, save_at). Logs: results_tpu/logs/train_<name>.log
set -u
cd "$(dirname "$0")/.."
source tpu/env_tpu.sh
i=0
for v in "$@"; do
  name=$(echo "$COMMON $v" | grep -o -- '--tag [^ ]*' | cut -d' ' -f2)_$(echo "$v" | grep -o -- '--kind [^ ]*' | cut -d' ' -f2)_L$(echo "$v" | grep -o -- '--layer [^ ]*' | cut -d' ' -f2)
  TPU_VISIBLE_CHIPS=$i TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1 \
  TPU_PROCESS_PORT=$((8476 + i)) TPU_PROCESS_ADDRESSES=localhost:$((8476 + i)) CLOUD_TPU_TASK_ID=0 PJRT_DEVICE=TPU \
    python tpu/train_branch.py $COMMON $v --name "$name" > "results_tpu/logs/train_$name.log" 2>&1 &
  i=$((i + 1))
done
wait
