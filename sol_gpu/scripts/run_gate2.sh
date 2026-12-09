#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/bench/logs; G=m-a-p/1.3B-100B-GatedDeltaNet-pure; LY=10,17,18,20,21
D="--only_ids sol_gpu/results/fixes/cad_dev_ids.txt --suffix _testpick"; T="--only_ids sol_gpu/results/fixes/cad_test_ids.txt --suffix _devpick"
CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/refresh_gen.py --model $G --tag gdn --layers $LY --beta 0.1 --revert --gate_tau 0.8 $D > $L/gate_gdn_sw.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/refresh_gen.py --model $G --tag gdn --layers $LY --beta 0.1 --revert --gate_tau 0.8 --cad_alpha 0.5 $D > $L/gatecad_gdn_sw.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/refresh_gen.py --model $G --tag gdn --layers $LY --beta 0.8 --revert --gate_tau 0.4 --cad_alpha 0.25 $T > $L/gatecad_gdn.log 2>&1 &
wait
