#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/bench/logs
CUDA_VISIBLE_DEVICES=0 python sol_gpu/mechanism/raw_decay.py --model m-a-p/1.3B-100B-GLA-pure --tag gla > $L/rawdecay_gla.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/mechanism/raw_decay.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn > $L/rawdecay_gdn.log 2>&1 &
wait
