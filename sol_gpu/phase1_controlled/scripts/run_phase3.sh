#!/bin/bash
# State probe over time on 2000 big examples (fig A). (The trained big-set probes were removed; see git history d6c6d31.)
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/phase3_logs
TF=m-a-p/transformer_1.3B_baseline; GDN=m-a-p/1.3B-100B-GatedDeltaNet-pure; H3=m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1
( for p in "$GDN gdn" "$H3 gdn_h3"; do set -- $p
    CUDA_VISIBLE_DEVICES=1 python sol_gpu/phase1_controlled/state_probe.py --model $1 --tag $2 --pos first --data /scratch/$USER/cs239/data/controlled_big.jsonl \
      --limit 2000 --suffix _big --rank 16 --wd 0.05 > $L/state_big_$2.log 2>&1
  done ) &
wait
