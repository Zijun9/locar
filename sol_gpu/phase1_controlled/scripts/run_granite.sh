#!/bin/bash
# Granite 4.0 1B dense vs Mamba-2 hybrid: behaviour only (table 2 conditions), same prompts and metrics.
# The hybrid runs on HF's naive Mamba-2 path (no mamba_ssm kernels on Sol), ~1.3 s per prompt.
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
C=def0,def4,def8,def16,def32,nodef0,nodef4,nodef8,nodef16,nodef32,cmt32,nodef_cmt32
CUDA_VISIBLE_DEVICES=0 python lib/eval_controlled.py --model ibm-granite/granite-4.0-1b-base --tag granite_dense --limit ${NG:-200} --conds $C > results/controlled/logs/granite_dense.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python lib/eval_controlled.py --model ibm-granite/granite-4.0-h-1b-base --tag granite_hybrid --limit ${NG:-200} --conds $C > results/controlled/logs/granite_hybrid.log 2>&1 &
wait
