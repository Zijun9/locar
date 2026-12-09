#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/bench/logs
CUDA_VISIBLE_DEVICES=1 python sol_gpu/mechanism/tuned_lens.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn > $L/lens_gdn.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/mechanism/tuned_lens.py --model m-a-p/1.3B-100B-GLA-pure --tag gla > $L/lens_gla.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python sol_gpu/mechanism/tuned_lens.py --model m-a-p/1.3B-100B-DeltaNet-pure --tag deltanet > $L/lens_deltanet.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python sol_gpu/mechanism/tuned_lens.py --model m-a-p/transformer_1.3B_baseline --tag transformer > $L/lens_transformer.log 2>&1 &
wait
