#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
CUDA_VISIBLE_DEVICES=0 python sol_gpu/phase1_controlled/state_first_item.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --limit 300 > results/phase3_logs/first_item_gdn.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/phase1_controlled/state_first_item.py --model m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1 --tag gdn_h3 --limit 300 > results/phase3_logs/first_item_gdn_h3.log 2>&1 &
wait
