#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/bench/logs
G="--betas 0.1,0.25,0.4,0.6,0.8 --n_random 0 --absent_every 2 --out adapt"
CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/refresh_pilot.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --layers 10,17,18,20,21 --all_betas 0.1 $G > $L/adapt_gdn.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/refresh_pilot.py --model m-a-p/1.3B-100B-GLA-pure --tag gla --layers 8,12,19,20,21 --all_betas 0.1 $G > $L/adapt_gla.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/refresh_pilot.py --model m-a-p/1.3B-100B-DeltaNet-pure --tag deltanet --layers 15,16,17,18,19 --all_betas 0.1 $G > $L/adapt_deltanet.log 2>&1 &
wait
