#!/bin/bash
# Detached watchdog for the per-chip queue (tpu/chip_worker.sh): every 5 minutes
#  - failed jobs (tpu/queues/chips.txt.failed): requeue each line once (record in chips.txt.retried), write ALERT
#  - no TPU job process for more than 10 minutes while the queue is not empty: write ALERT
#  - also records free host memory, /dev/shm and root disk use in the alert
# Start:  setsid nohup bash tpu/watchdog.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/.."
Q=tpu/queues/chips.txt; A=results_tpu/ALERT.txt; idle_since=""
touch $Q.retried
while true; do
  now=$(date -u '+%F %T')
  if [ -s $Q.failed ]; then
    while IFS= read -r l; do
      [ -z "$l" ] && continue
      if grep -qxF "$l" $Q.retried; then
        echo "[$now] FAILED TWICE, not requeued: ${l:0:160}" >> $A
      else
        flock $Q.lock bash -c 'echo "$1" >> "$2"' _ "$l" "$Q"
        echo "$l" >> $Q.retried
        echo "[$now] failed job requeued once: ${l:0:160}" >> $A
      fi
    done < $Q.failed
    flock $Q.lock bash -c ": > $Q.failed"
  fi
  running=$(ps -u $USER -o args= | grep -cE "^python tpu/(fix_eval|train_branch|tf_eval)\.py")
  left=$(grep -vc '^\s*\(#\|$\)' $Q)
  if [ "$running" -eq 0 ] && [ "$left" -gt 0 ]; then
    [ -z "$idle_since" ] && idle_since=$(date +%s)
    if [ $(( $(date +%s) - idle_since )) -gt 600 ]; then
      echo "[$now] TPU IDLE > 10 min with $left queued jobs; workers: $(ps -u $USER -o args= | grep -c '[c]hip_worker'); mem free $(free -g | awk '/Mem/{print $7}')G; shm $(df --output=pcent /dev/shm | tail -1); root $(df --output=pcent / | tail -1)" >> $A
      idle_since=$(date +%s)
    fi
  else
    idle_since=""
  fi
  sleep 300
done
