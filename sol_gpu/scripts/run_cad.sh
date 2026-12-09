#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/bench/logs
for p in "m-a-p/transformer_1.3B_baseline transformer" "m-a-p/1.3B-100B-GLA-pure gla" "m-a-p/1.3B-100B-DeltaNet-pure deltanet" \
         "m-a-p/1.3B-100B-GatedDeltaNet-pure gdn"; do
  set -- $p
  CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/cad_pilot.py --model $1 --tag $2 > $L/cad_$2.log 2>&1
done
