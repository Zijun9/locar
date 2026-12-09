#!/bin/bash
# Phase 2 (after run_controlled.sh): masking and state probe on the core three.
# Run with:  srun --jobid=<job> --overlap -n1 --mem=100G -c 8 bash sol_gpu/phase1_controlled/scripts/run_phase2.sh
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/phase2_logs; mkdir -p $L
TF=m-a-p/transformer_1.3B_baseline; GDN=m-a-p/1.3B-100B-GatedDeltaNet-pure; H3=m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1

# Masking (hybrid + references) and state probe. (Consistency / copy sanity checks and the trained call-site
# probe were removed in the cleanup; see git history d6c6d31.)
(
  CUDA_VISIBLE_DEVICES=1 python lib/mask_hybrid.py --model $H3 --tag gdn_h3 --limit ${N_MASK:-300} > $L/mask_gdn_h3.log 2>&1
  CUDA_VISIBLE_DEVICES=1 python lib/mask_hybrid.py --model $TF --tag transformer --limit ${N_MASK:-300} > $L/mask_transformer.log 2>&1
  CUDA_VISIBLE_DEVICES=1 python lib/mask_hybrid.py --model $GDN --tag gdn --limit ${N_MASK:-300} > $L/mask_gdn.log 2>&1
) &
(
  CUDA_VISIBLE_DEVICES=1 python sol_gpu/phase1_controlled/state_probe.py --model $GDN --tag gdn --limit ${N_STATE:-300} > $L/state_gdn.log 2>&1
  CUDA_VISIBLE_DEVICES=1 python sol_gpu/phase1_controlled/state_probe.py --model $H3 --tag gdn_h3 --limit ${N_STATE:-300} > $L/state_gdn_h3.log 2>&1
) &
wait
