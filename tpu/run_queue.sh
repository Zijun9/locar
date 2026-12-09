#!/bin/bash
# Unattended job queue for the TPU VM. One job = one line of a queue file (a shell command run from the repo root
# with tpu/env_tpu.sh sourced). Jobs run one at a time (each takes all 4 chips); finished lines are moved to
# <queue>.done, failed ones to <queue>.failed, logs go to results_tpu/logs/. Lines can be appended while it runs.
# Start inside tmux:   tmux new -d -s queue 'bash tpu/run_queue.sh tpu/queues/map13.txt'  (a name that is no prefix of another session: tmux -t matches prefixes)
# Stop after the current job:  touch results_tpu/STOP      (pause; restart the same command later to resume)
# Stop now: tmux kill-session -t queue, then pkill -f tf_eval.py; a killed job keeps its finished rows
#   (<output>.work/part*.jsonl) and the next run of the same job only scores what is missing.
# Before each job it waits while the root disk is >= 90% full, and while another user holds the TPU (tpu-info shows HBM in use); teammates' python processes are logged.
set -u
cd "$(dirname "$0")/.."
source tpu/env_tpu.sh
Q=$1
mkdir -p "$RESULTS/logs"
while true; do
  [ -e "$RESULTS/STOP" ] && { echo "STOP file found, exiting"; rm -f "$RESULTS/STOP"; break; }
  job=$(grep -v '^\s*\(#\|$\)' "$Q" | head -1)
  [ -z "$job" ] && { echo "queue empty"; break; }
  # yield to teammates: wait while any chip shows HBM in use (between our jobs that can only be someone else) or
  # another user runs python. Read-only checks (tpu-info metrics, ps); never touches locks or other processes.
  while true; do
    hbm=$(~/.venvs/tools/bin/tpu-info 2>/dev/null | grep -oE '\| [0-9.]+ GiB /' | grep -oE '[0-9.]+' | awk '$1 > 0.1' | head -1)
    others=$(ps -eo user=,comm= | awk '$1 ~ /^cs239s/ && $1 != ENVIRON["USER"] && $2 ~ /^python/' | head -1)
    [ -n "$others" ] && echo "[$(date '+%F %T')] note: another user runs python ($others)"
    [ -z "$hbm" ] && break
    echo "[$(date '+%F %T')] TPU busy (HBM in use: ${hbm} GiB on a chip); waiting"
    sleep 120
    [ -e "$RESULTS/STOP" ] && break
  done
  [ -e "$RESULTS/STOP" ] && continue
  # disk guard: shared root disk below 90%, and for 8B jobs enough /dev/shm left (their weights live there)
  while true; do
    root=$(df --output=pcent / | tail -1 | tr -dc 0-9)
    shm_free=$(df --output=avail -BG /dev/shm | tail -1 | tr -dc 0-9)
    if [ "$root" -ge 90 ]; then echo "[$(date '+%F %T')] root disk at ${root}%; waiting"; sleep 300; continue; fi
    if echo "$job" | grep -q -- '--model nv_' && [ "$shm_free" -lt 20 ]; then
      echo "[$(date '+%F %T')] /dev/shm has ${shm_free}G free (< 20G); waiting"; sleep 300; continue; fi
    break
  done
  name=$(echo "$job" | grep -o -- '--tag [^ ]*' | cut -d' ' -f2)_$(date +%m%d_%H%M%S)
  echo "[$(date '+%F %T')] start: $job"
  t0=$(date +%s)
  if bash -c "$job" > "$RESULTS/logs/$name.log" 2>&1; then st=done; else st=failed; fi
  echo "[$(date '+%F %T')] $st ($(( $(date +%s) - t0 ))s): $job"
  echo "$job" >> "$Q.$st"
  # remove the first occurrence of this exact line from the queue
  python3 - "$Q" "$job" <<'EOF'
import sys
q, job = sys.argv[1], sys.argv[2]
lines = open(q).read().split("\n")
for i, l in enumerate(lines):
    if l == job:
        del lines[i]; break
open(q, "w").write("\n".join(lines))
EOF
done
