#!/bin/bash
# Unmodified-benchmark runs (CrossCodeEval Python + RepoBench v1.1), all 9 models, with / without context.
# Usage: run_bench.sh <gpu> <parallel> <group>
#   group = map_cceval | map_repobench | nv_transformer | nv_ssm   (the job lists below)
#   or a file whose lines are "<model> <tag> <bench> <setting> <max_len> [extra args]"
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
G=$1; P=$2; F=$3
mkdir -p results/bench/logs

MAP="m-a-p/transformer_1.3B_baseline transformer
m-a-p/1.3B-100B-GLA-pure gla
m-a-p/1.3B-100B-DeltaNet-pure deltanet
m-a-p/1.3B-100B-GatedDeltaNet-pure gdn
m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1 gdn_h3
m-a-p/1.3B-100B-GatedDeltaNet-hybrid-12-1 gdn_h12"
T8=/scratch/$USER/cs239/nv_hf/gpt3-8b; M8=ib-ssm/mamba2-8b-3t-4k-hf
jobs() {
  case $1 in
    map_cceval|map_repobench) b=${1#map_}
      for s in ctx noctx; do echo "$MAP" | while read m t; do echo "$m $t $b $s 2048"; done; done ;;
    nv_transformer)
      for s in ctx noctx; do echo "$T8 nv_transformer cceval $s 2048"; done
      for s in ctx noctx; do echo "$T8 nv_transformer repobench $s 4096"; done ;;
    nv_ssm)
      for b in "cceval 2048" "repobench 4096"; do set -- $b
        for s in ctx noctx; do echo "$M8 nv_mamba2 $1 $s $2"; echo "nv_hybrid nv_hybrid $1 $s $2"; done; done ;;
    *) grep -v '^#' "$1" ;;
  esac
}

run1() {
  set -- $1
  m=$1; t=$2; b=$3; s=$4; L=$5; shift 5
  E=""; case $t in nv_*) E="NO_FLA=1 PYTHONPATH=$HOME/project/lib PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True";; esac
  env CUDA_VISIBLE_DEVICES=$G $E python lib/bench_eval.py --model $m --tag $t --bench $b --setting $s --max_len $L "$@" \
    >> results/bench/logs/${t}_${b}_${s}.log 2>&1
}
export -f run1; export G
jobs "$F" | xargs -P $P -I{} bash -c 'run1 "{}"'
