#!/bin/bash
# Table 1-3 / fig 1: score m-a-p models on the controlled prompts, several models per GPU at once.
# Run with:  srun --jobid=<job> --overlap -n1 --mem=90G -c 4 bash sol_gpu/phase1_controlled/scripts/run_controlled.sh [tag ...]
# (-n1 matters: with -c alone srun may start 2 tasks, i.e. two copies of every model writing the same file)
# (the step needs --mem: the default step limit is 8G and the loaders get OOM-killed)
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
mkdir -p results/controlled/logs
N=${N:-600}
declare -A MODEL=( [transformer]=m-a-p/transformer_1.3B_baseline [gla]=m-a-p/1.3B-100B-GLA-pure
  [gdn_h12]=m-a-p/1.3B-100B-GatedDeltaNet-hybrid-12-1 [gdn]=m-a-p/1.3B-100B-GatedDeltaNet-pure
  [deltanet]=m-a-p/1.3B-100B-DeltaNet-pure [gdn_h3]=m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1 )
declare -A GPU=( [transformer]=0 [gla]=0 [gdn_h12]=0 [gdn]=1 [deltanet]=1 [gdn_h3]=1 )
TAGS=${@:-transformer gla gdn_h12 gdn deltanet gdn_h3}
for t in $TAGS; do
  CUDA_VISIBLE_DEVICES=${GPU[$t]} python lib/eval_controlled.py --model ${MODEL[$t]} --tag $t --limit $N > results/controlled/logs/$t.log 2>&1 &
done
wait
