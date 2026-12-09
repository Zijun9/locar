#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
C=rep32,nodef_rep32
CUDA_VISIBLE_DEVICES=0 python lib/eval_controlled.py --model ibm-granite/granite-4.0-1b-base --tag granite_dense_filler --limit 200 --data /scratch/$USER/cs239/data/filler.jsonl --conds $C > results/controlled/logs/granite_dense_filler.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python lib/eval_controlled.py --model ibm-granite/granite-4.0-h-1b-base --tag granite_hybrid_filler --limit 200 --data /scratch/$USER/cs239/data/filler.jsonl --conds $C > results/controlled/logs/granite_hybrid_filler.log 2>&1 &
wait
