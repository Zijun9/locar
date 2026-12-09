#!/bin/bash
# Table 5 only (same as the masking block of run_phase2.sh)
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/phase2_logs
TF=m-a-p/transformer_1.3B_baseline; GDN=m-a-p/1.3B-100B-GatedDeltaNet-pure; H3=m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1
CUDA_VISIBLE_DEVICES=0 python lib/mask_hybrid.py --model $H3 --tag gdn_h3 --limit ${N_MASK:-300} > $L/mask_gdn_h3.log 2>&1 &
( CUDA_VISIBLE_DEVICES=0 python lib/mask_hybrid.py --model $TF --tag transformer --limit ${N_MASK:-300} > $L/mask_transformer.log 2>&1
  CUDA_VISIBLE_DEVICES=0 python lib/mask_hybrid.py --model $GDN --tag gdn --limit ${N_MASK:-300} > $L/mask_gdn.log 2>&1 ) &
wait
