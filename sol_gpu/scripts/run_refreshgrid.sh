#!/bin/bash
# runs inside the follow-on GPU job
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/bench/logs
G="--betas 0.1,0.2,0.25,0.3,0.4,0.5,0.75 --all_betas 0.025,0.05,0.1,0.15,0.2,0.25,0.5 --n_random 5 --absent_every 4 --out refreshgrid"
CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/refresh_pilot.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --layers 10,17,18,20,21 $G > $L/refreshgrid_gdn.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/refresh_pilot.py --model m-a-p/1.3B-100B-DeltaNet-pure --tag deltanet --layers 13,15,16,17,18 --layers2 14,15,16,17,18 $G > $L/refreshgrid_deltanet.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/refresh_pilot.py --model m-a-p/1.3B-100B-GLA-pure --tag gla --layers 12,13,19,20,21 --layers2 12,17,19,20,21 $G > $L/refreshgrid_gla.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/cad_gen.py --model m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1 --tag gdn_h3 --alpha 0.25 > $L/cadgen_gdn_h3b.log 2>&1 &
wait
