#!/bin/bash
# Evaluate one trained branch / LoRA checkpoint on one TPU chip: CCEval 1857 (generation), RepoBench rbxfile 344
# (generation and teacher-forced). Same code path as the same-path plain runs (fix_eval vwbb, tau 2: the read-out
# gate never fires), so the change vs plain is the branch alone.
# Usage: bash tpu/eval_branch.sh <chip> <model> <tag> <layer> <kind> <ckpt> <name> [extra fix_eval args] [cconly]
set -eu   # stop at the first failing step, so a failed eval is not recorded as done
cd "$(dirname "$0")/.."
source tpu/env_tpu.sh
chip=$1; model=$2; tag=$3; layer=$4; kind=$5; ckpt=$6; name=$7; extra=${8:-}; only=${9:-}
export TPU_VISIBLE_CHIPS=$chip TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1 \
  TPU_PROCESS_PORT=$((8486 + chip)) TPU_PROCESS_ADDRESSES=localhost:$((8486 + chip)) CLOUD_TPU_TASK_ID=0 PJRT_DEVICE=TPU
B="--branch_ckpt $ckpt --branch_layer $layer --branch_kind $kind $extra"
case $tag in
  gdn) L=10,17,18,20,21;; deltanet) L=13,15,16,17,18;; gla) L=12,13,19,20,21;; *) L=11,15,16,17,19;;
esac
log=results_tpu/logs/eval_$name.log
if [[ "$tag" == *transformer* ]]; then   # no linear layers: plain greedy through the cad path with alpha 0 (generation only)
  common="--model $model --tag $tag --mode cad --alpha 0.0 $B --xla_cache /dev/shm/$USER/xla_cache_c$chip"
  python tpu/fix_eval.py $common ${ONLY---only_ids results_tpu/p1cad_ids/sol1857.txt} --suffix _br_${name} >> $log 2>&1
  python tpu/fix_eval.py $common --bench rbxfile --suffix _br_${name}_rbxfile >> $log 2>&1
else
  common="--model $model --tag $tag --mode vwbb --tau 2.0 --budget uniform --m 64 --layers $L $B --xla_cache /dev/shm/$USER/xla_cache_c$chip"
  python tpu/fix_eval.py $common ${ONLY---only_ids results_tpu/p1cad_ids/sol1857.txt} --suffix _br_${name} >> $log 2>&1
  if [ "$only" != cconly ]; then
    python tpu/fix_eval.py $common --bench rbxfile --suffix _br_${name}_rbxfile >> $log 2>&1
    python tpu/fix_eval.py $common --bench rbxfile --forced --suffix _br_${name}_rbxfile_tf >> $log 2>&1
  fi
fi
echo "eval done $name" >> $log
