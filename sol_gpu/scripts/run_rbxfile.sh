#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/bench/logs
for p in "m-a-p/transformer_1.3B_baseline transformer" "m-a-p/1.3B-100B-GLA-pure gla" "m-a-p/1.3B-100B-DeltaNet-pure deltanet" \
         "m-a-p/1.3B-100B-GatedDeltaNet-pure gdn" "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1 gdn_h3" "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-12-1 gdn_h12"; do
  set -- $p
  CUDA_VISIBLE_DEVICES=0 python sol_gpu/benchmarks/rb_xfile.py --model $1 --tag $2 --max_len 2048 > $L/rbxfile_$2.log 2>&1
done
for t in nv_transformer nv_mamba2 nv_hybrid; do
  case $t in nv_transformer) m=/scratch/$USER/cs239/nv_hf/gpt3-8b;; nv_mamba2) m=ib-ssm/mamba2-8b-3t-4k-hf;; nv_hybrid) m=nv_hybrid;; esac
  NO_FLA=1 PYTHONPATH=$HOME/project/lib PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 python sol_gpu/benchmarks/rb_xfile.py --model $m --tag $t --max_len 4096 > $L/rbxfile_$t.log 2>&1
done
