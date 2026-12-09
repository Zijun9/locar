#!/bin/bash
# xfile-names v1 (Feiyang's benchmark, tpu/xfile_names.py) on one chip: generation and teacher-forced, same-path
# (fix_eval vwbb, tau 2: the training-free gate never fires), optionally with a v3m checkpoint.
# Usage: bash tpu/run_xnames.sh <model> <tag> <xnames|xnames_noctx> <name> [lro_ckpt lro_layers]
# XN_EXTRA: extra fix_eval args (e.g. a T + LoRA checkpoint: "--branch_ckpt C --branch_kind lora --lora_layers L")
set -eu   # stop at the first failing step, so a failed eval is not recorded as done
cd "$(dirname "$0")/.."
source tpu/env_tpu.sh
export XNAMES=${XNAMES:-$HOME/xfile_bench/out/xfile_names_v1.jsonl}
model=$1; tag=$2; bench=$3; name=$4; lro=${5:-}; lrol=${6:-}
X="${XN_EXTRA:-}"; [ -n "$lro" ] && X="$X --lro_ckpt $lro --lro_layers $lrol"
common="--model $model --tag $tag --mode vwbb --tau 2.0 --budget uniform --m 64 --layers 1,2,3,4,5 --bench $bench $X --xla_cache /dev/shm/$USER/xla_cache_c${CHIP:-0}"
log=results_tpu/logs/xn_$name.log
python tpu/fix_eval.py $common --suffix _xn_$name >> $log 2>&1
python tpu/fix_eval.py $common --forced --suffix _xn_${name}_tf >> $log 2>&1
echo "xn done $name" >> $log
