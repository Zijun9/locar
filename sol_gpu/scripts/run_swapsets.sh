#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
CUDA_VISIBLE_DEVICES=1 python sol_gpu/mechanism/raw_swap.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --sets "top5:10,17,18,20,21;l17_21:17,18,19,20,21;l17:17" --n_random 20 > results/bench/logs/swapsets_gdn.log 2>&1
CUDA_VISIBLE_DEVICES=1 python sol_gpu/mechanism/raw_swap.py --model m-a-p/1.3B-100B-DeltaNet-pure --tag deltanet --sets "topA:13,15,16,17,18;topB:14,15,16,17,18" --n_random 20 > results/bench/logs/swapsets_deltanet.log 2>&1
