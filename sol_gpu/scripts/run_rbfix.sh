#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/bench/logs
run() { CUDA_VISIBLE_DEVICES=$1 python sol_gpu/fixes/rb_fix.py --model $2 --tag $3 --layers "$4" --beta $5 --alpha $6 --set $7 --suffix "$8" > $L/rbfix_$3_$7$8.log 2>&1; }
T=m-a-p/transformer_1.3B_baseline; G=m-a-p/1.3B-100B-GatedDeltaNet-pure; A=m-a-p/1.3B-100B-GLA-pure; D=m-a-p/1.3B-100B-DeltaNet-pure
# 1 + 2: one run, original picks, cross-file-only and raw
( run 0 $T transformer "" 0 0.5 xfile _v2; run 0 $T transformer "" 0 0.5 raw _v2 ) &
( run 0 $G gdn 10,17,18,20,21 0.25 0.25 xfile _v2; run 0 $G gdn 10,17,18,20,21 0.25 0.25 raw _v2 ) &
( run 1 $A gla 12,17,19,20,21 0.3 0.5 xfile _v2; run 1 $A gla 12,17,19,20,21 0.3 0.5 raw _v2 ) &
( run 1 $D deltanet 14,15,16,17,18 0.25 0.5 xfile _v2; run 1 $D deltanet 14,15,16,17,18 0.25 0.5 raw _v2 ) &
wait
# 3: strict pick sets on cross-file-only
( run 0 $G gdn 10,17,18,20,21 0.1 0.25 xfile _devpick; run 0 $G gdn 10,17,18,20,22 0.3 0.5 xfile _testpick ) &
( run 1 $A gla 8,12,19,20,21 0.3 0.5 xfile _devpick; run 1 $A gla 12,14,19,20,21 0.4 0.25 xfile _testpick ) &
( run 1 $D deltanet 15,16,17,18,19 0.25 0.5 xfile _devpick; run 0 $D deltanet 15,16,17,18,20 0.4 0.5 xfile _testpick ) &
wait
