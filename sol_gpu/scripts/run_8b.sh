#!/bin/bash
# 8B group follow-ups; runs inside the GPU job
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
export NO_FLA=1 PYTHONPATH=$HOME/project/lib PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=results/bench/logs
T=/scratch/$USER/cs239/nv_hf/gpt3-8b; M=ib-ssm/mamba2-8b-3t-4k-hf; H=nv_hybrid
(
  # GPU0: CAD scoring, CCEval (all buckets, 2048) and RepoBench (xfile + raw, 4096)
  for p in "$T nv_transformer" "$M nv_mamba2" "$H nv_hybrid"; do set -- $p
    CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/cad_pilot.py --model $1 --tag $2 > $L/cad_$2.log 2>&1
    CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/rb_cad.py --model $1 --tag $2 --max_len 4096 --set xfile > $L/rbcad_$2_xfile.log 2>&1
    CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/rb_cad.py --model $1 --tag $2 --max_len 4096 --set raw > $L/rbcad_$2_raw.log 2>&1
  done
) &
(
  # GPU1: RepoBench mechanism for the 8B group
  CUDA_VISIBLE_DEVICES=1 python sol_gpu/mechanism/rb_decay.py --model $T --tag nv_transformer --max_len 4096 > $L/rbdecay_nv_transformer.log 2>&1
  CUDA_VISIBLE_DEVICES=1 python sol_gpu/mechanism/raw_decay_mamba.py --model $M --tag nv_mamba2 --bench repobench --max_len 4096 > $L/rawdecay_nv_mamba2_rb.log 2>&1
  CUDA_VISIBLE_DEVICES=1 python sol_gpu/mechanism/raw_swap_mamba.py --model $M --tag nv_mamba2 --bench repobench --max_len 4096 > $L/swap_nv_mamba2_rb.log 2>&1
) &
wait
