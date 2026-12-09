#!/bin/bash
# Evaluate a v3 learned read-out checkpoint on one chip (CCEval 1857 generation; RepoBench with a 4th arg "rb").
# Usage: bash tpu/eval_lro.sh <chip> <model> <tag> <ckpt> <lro_layers> <name> [rb|rb,imp]
set -eu   # stop at the first failing step, so a failed eval is not recorded as done
cd "$(dirname "$0")/.."
source tpu/env_tpu.sh
chip=$1; model=$2; tag=$3; ckpt=$4; layers=$5; name=$6; rb=${7:-}
export TPU_VISIBLE_CHIPS=$chip TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1 \
  TPU_PROCESS_PORT=$((8486 + chip)) TPU_PROCESS_ADDRESSES=localhost:$((8486 + chip)) CLOUD_TPU_TASK_ID=0 PJRT_DEVICE=TPU
case $tag in
  gdn) L=10,17,18,20,21;; deltanet) L=13,15,16,17,18;; gla) L=12,13,19,20,21;; *) L=11,15,16,17,19;;
esac
common="--model $model --tag $tag --mode vwbb --tau 2.0 --budget uniform --m 64 --layers $L --lro_ckpt $ckpt --lro_layers $layers ${EXTRA:-} --xla_cache /dev/shm/$USER/xla_cache_c$chip"
log=results_tpu/logs/eval_$name.log
python tpu/fix_eval.py $common ${ONLY---only_ids results_tpu/p1cad_ids/sol1857.txt} --suffix _br_${name} >> $log 2>&1
if [[ "$rb" == *rb* ]]; then
  python tpu/fix_eval.py $common --bench rbxfile --suffix _br_${name}_rbxfile >> $log 2>&1
  python tpu/fix_eval.py $common --bench rbxfile --forced --suffix _br_${name}_rbxfile_tf >> $log 2>&1
fi
if [[ "$rb" == *imp* ]]; then
  python tpu/fix_eval.py $common --bench rbimport --suffix _br_${name}_rbimport >> $log 2>&1
fi
echo "eval done $name" >> $log
