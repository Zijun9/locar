#!/bin/bash
# Table 3 v3: look-alikes share only the first token, 6 m-a-p models, two at a time
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
declare -A MODEL=( [transformer]=m-a-p/transformer_1.3B_baseline [gla]=m-a-p/1.3B-100B-GLA-pure
  [gdn_h12]=m-a-p/1.3B-100B-GatedDeltaNet-hybrid-12-1 [gdn]=m-a-p/1.3B-100B-GatedDeltaNet-pure
  [deltanet]=m-a-p/1.3B-100B-DeltaNet-pure [gdn_h3]=m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1 )
run() { for t in "$@"; do CUDA_VISIBLE_DEVICES=$G python lib/eval_controlled.py --model ${MODEL[$t]} --tag ${t}_sim3 \
  --data /scratch/$USER/cs239/data/sim3.jsonl --limit 400 > results/controlled/logs/${t}_sim3.log 2>&1; done; }
G=0 run transformer gla gdn_h12 &
G=1 run gdn deltanet gdn_h3 &
wait
