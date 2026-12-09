#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/bench/logs
for p in "m-a-p/transformer_1.3B_baseline transformer 0.5" "m-a-p/1.3B-100B-GatedDeltaNet-pure gdn 0.25" \
         "m-a-p/1.3B-100B-DeltaNet-pure deltanet 0.5" "m-a-p/1.3B-100B-GLA-pure gla 0.5" "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1 gdn_h3 0.25"; do
  set -- $p
  CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/cad_gen.py --model $1 --tag $2 --alpha $3 > $L/cadgen_$2.log 2>&1
done
