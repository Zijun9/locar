#!/bin/bash
# NVIDIA 8B trio (same 3.5T tokens incl. code): table 2 conditions, 200 examples, prefix and full metrics.
source $HOME/project/sol_gpu/env.sh
unset PYTHONPATH   # real flash-attn / SDPA; the fla shim is not needed here
export NO_FLA=1
cd $HOME/project
C=def0,def4,def8,def16,def32,nodef0,nodef4,nodef8,nodef16,nodef32,cmt32,nodef_cmt32
CUDA_VISIBLE_DEVICES=0 python lib/eval_controlled.py --model /scratch/$USER/cs239/nv_hf/gpt3-8b --tag nv_transformer --limit 200 --conds $C > results/controlled/logs/nv_transformer.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python lib/eval_controlled.py --model ib-ssm/mamba2-8b-3t-4k-hf --tag nv_mamba2 --limit 200 --conds $C > results/controlled/logs/nv_mamba2.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python lib/eval_controlled.py --model nv_hybrid --tag nv_hybrid --limit 200 --conds $C > results/controlled/logs/nv_hybrid.log 2>&1 &
wait
