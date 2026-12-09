#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/bench/logs; T=sol_gpu/results/fixes/cad_test_ids.txt
CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/refresh_gen.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --layers 10,17,18,20,21 --beta 0.1 --revert --cad_alpha 0.25 --only_ids $T --suffix _devpick > $L/combo_gdn.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/refresh_gen.py --model m-a-p/1.3B-100B-GLA-pure --tag gla --layers 8,12,19,20,21 --beta 0.3 --revert --cad_alpha 0.5 --only_ids $T --suffix _devpick > $L/combo_gla.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/refresh_gen.py --model m-a-p/1.3B-100B-DeltaNet-pure --tag deltanet --layers 15,16,17,18,19 --beta 0.25 --revert --cad_alpha 0.5 --only_ids $T --suffix _devpick > $L/combo_deltanet.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/cad_gen.py --model m-a-p/1.3B-100B-GLA-pure --tag gla --alpha 0.5 --name_only > $L/cadgenname_gla.log 2>&1 &
wait
