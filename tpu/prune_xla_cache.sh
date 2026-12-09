#!/bin/bash
# Keep the persistent XLA compile cache in /dev/shm (RAM) bounded: every 5 min, if it exceeds HIGH GB, delete the
# least recently used entries until it is below LOW GB. A deleted entry only means that graph compiles again.
#   tmux new -d -s cachecap 'bash tpu/prune_xla_cache.sh /dev/shm/$USER/xla_cache 40 30'
D=${1:-/dev/shm/$USER/xla_cache}; HIGH=${2:-40}; LOW=${3:-30}
while true; do
  used=$(du -sBG "$D" 2>/dev/null | cut -f1 | tr -dc 0-9)
  if [ -n "$used" ] && [ "$used" -gt "$HIGH" ]; then
    # oldest access time first
    find "$D" -type f -printf '%A@ %s %p\n' | sort -n | while read -r at sz p; do
      rm -f -- "$p"
      used=$(du -sBG "$D" | cut -f1 | tr -dc 0-9)
      [ "$used" -le "$LOW" ] && break
    done
    echo "[$(date '+%F %T')] pruned $D to $(du -sh "$D" | cut -f1)"
  fi
  sleep 300
done
