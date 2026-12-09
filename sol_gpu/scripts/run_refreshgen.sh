#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/bench/logs
CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/refresh_gen.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --layers 10,17,18,20,21 --beta 0.25 --revert > $L/refreshgen_gdn.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/refresh_gen.py --model m-a-p/1.3B-100B-GLA-pure --tag gla --layers 12,17,19,20,21 --beta 0.3 --revert > $L/refreshgen_gla.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/refresh_gen.py --model m-a-p/1.3B-100B-DeltaNet-pure --tag deltanet --layers 14,15,16,17,18 --beta 0.25 --revert > $L/refreshgen_deltanet.log 2>&1 &
wait
