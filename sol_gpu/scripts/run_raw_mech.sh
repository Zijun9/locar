#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/bench/logs
for p in "m-a-p/transformer_1.3B_baseline transformer" "m-a-p/1.3B-100B-GLA-pure gla" "m-a-p/1.3B-100B-DeltaNet-pure deltanet" \
         "m-a-p/1.3B-100B-GatedDeltaNet-pure gdn" "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1 gdn_h3" "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-12-1 gdn_h12"; do
  set -- $p
  CUDA_VISIBLE_DEVICES=0 python sol_gpu/mechanism/raw_mech.py --model $1 --tag $2 --mode time > $L/mech_time_$2.log 2>&1
  case $2 in gdn_h*) CUDA_VISIBLE_DEVICES=0 python sol_gpu/mechanism/raw_mech.py --model $1 --tag $2 --mode mask > $L/mech_mask_$2.log 2>&1;; esac
done
