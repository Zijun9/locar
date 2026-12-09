#!/bin/bash
# Long Code Arena eval.txt (2360 items, --lang lca) on one chip, generation only, same path as the plain runs
# (fix_eval vwbb, tau 2: the training-free gate never fires), optionally with a v3m checkpoint.
# Usage: bash tpu/run_lca.sh <model> <tag> <name> [lro_ckpt lro_layers]
# XN_EXTRA: extra fix_eval args (e.g. a T + LoRA checkpoint, --batch)
set -eu   # stop at the first failing step, so a failed eval is not recorded as done
cd "$(dirname "$0")/.."
source tpu/env_tpu.sh
model=$1; tag=$2; name=$3; lro=${4:-}; lrol=${5:-}
X="${XN_EXTRA:-}"; [ -n "$lro" ] && X="$X --lro_ckpt $lro --lro_layers $lrol"
python tpu/fix_eval.py --model $model --tag $tag --mode vwbb --tau 2.0 --budget uniform --m 64 --layers ${LCA_LAYERS:-1,2,3,4,5} \
  --lang lca --only_ids results_tpu/lca_ids/eval.txt $X --suffix _lca_$name --xla_cache /dev/shm/$USER/xla_cache_c${CHIP:-0} \
  >> results_tpu/logs/lca_$name.log 2>&1
echo "lca done $name" >> results_tpu/logs/lca_$name.log
