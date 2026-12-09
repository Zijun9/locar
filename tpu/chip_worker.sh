#!/bin/bash
# One worker per TPU chip: after the PID given as $2 has exited (the chained script that currently owns the chip),
# repeatedly wait until no process holds /dev/accel$1, pop the first line of tpu/queues/chips.txt (under flock) and run
# it with CHIP=$1 and that chip's single-chip PJRT environment. Finished lines go to chips.txt.done, failed to .failed.
# Usage: setsid nohup bash tpu/chip_worker.sh <chip> [pid to wait for] &
set -u
cd "$(dirname "$0")/.."
source tpu/env_tpu.sh
c=$1; w=${2:-}
Q=tpu/queues/chips.txt
[ -n "$w" ] && while kill -0 $w 2>/dev/null; do sleep 60; done
held() { for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q "accel$c\$" && return 0; done; return 1; }
while true; do
  while held; do sleep 60; done
  job=$(flock $Q.lock bash -c "l=\$(grep -v '^\s*\(#\|$\)' $Q | head -1); [ -n \"\$l\" ] && grep -vxF \"\$l\" $Q > $Q.tmp && mv $Q.tmp $Q; echo \"\$l\"")
  [ -z "$job" ] && { sleep 120; continue; }
  echo "[$(date '+%F %T')] chip $c: $job" >> results_tpu/logs/chip_worker.log
  if CHIP=$c TPU_VISIBLE_CHIPS=$c TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_PORT=$((8476 + c)) \
     TPU_PROCESS_ADDRESSES=localhost:$((8476 + c)) CLOUD_TPU_TASK_ID=0 PJRT_DEVICE=TPU bash -c "$job"; then
    echo "$job" >> $Q.done
  else
    echo "$job" >> $Q.failed
  fi
done
