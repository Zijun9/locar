#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/bench/logs
CUDA_VISIBLE_DEVICES=0 python sol_gpu/mechanism/rb_swap.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --sets "pick:10,17,18,20,21" > $L/rbswap_gdn.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/mechanism/rb_swap.py --model m-a-p/1.3B-100B-DeltaNet-pure --tag deltanet --sets "pickA:13,15,16,17,18;pickB:14,15,16,17,18" > $L/rbswap_deltanet.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/mechanism/rb_swap.py --model m-a-p/1.3B-100B-GLA-pure --tag gla --sets "pickA:12,13,19,20,21;pickB:12,17,19,20,21" > $L/rbswap_gla.log 2>&1 &
wait
