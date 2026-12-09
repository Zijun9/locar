#!/bin/bash
# Distance vs content checks: low-content filler (all 6 m-a-p models) and forget-gate decay (GLA, GDN, GDN 3:1),
# then the state probe at the first name token. Run with: srun --jobid=<job> --overlap -n1 -c 4 --mem=60G bash sol_gpu/phase1_controlled/scripts/run_extra.sh
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/phase2_logs; mkdir -p $L
C=cmt8,nodef_cmt8,rep8,nodef_rep8,rep32,nodef_rep32
declare -A MODEL=( [transformer]=m-a-p/transformer_1.3B_baseline [gla]=m-a-p/1.3B-100B-GLA-pure
  [gdn_h12]=m-a-p/1.3B-100B-GatedDeltaNet-hybrid-12-1 [gdn]=m-a-p/1.3B-100B-GatedDeltaNet-pure
  [deltanet]=m-a-p/1.3B-100B-DeltaNet-pure [gdn_h3]=m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1 )
i=0
for t in transformer gla deltanet gdn gdn_h3 gdn_h12; do
  CUDA_VISIBLE_DEVICES=$((i % 2)) python lib/eval_controlled.py --model ${MODEL[$t]} --tag ${t}_filler --limit ${N_FILL:-600} \
    --data /scratch/$USER/cs239/data/filler.jsonl --conds $C > results/controlled/logs/${t}_filler.log 2>&1 &
  i=$((i + 1))
done
( for t in gla gdn gdn_h3; do CUDA_VISIBLE_DEVICES=1 python sol_gpu/phase1_controlled/gate_decay.py --model ${MODEL[$t]} --tag $t > $L/gate_$t.log 2>&1; done ) &
wait
# state probe read with the query of the first name token (GDN, GDN 3:1)
for t in gdn gdn_h3; do
  CUDA_VISIBLE_DEVICES=1 python sol_gpu/phase1_controlled/state_probe.py --model ${MODEL[$t]} --tag $t --pos first --limit 400 > $L/state_first_$t.log 2>&1
done
