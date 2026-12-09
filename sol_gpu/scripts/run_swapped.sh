#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/bench/logs; D=sol_gpu/results/fixes/cad_dev_ids.txt; S="--only_ids $D --suffix _testpick"
CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/refresh_gen.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --layers 10,17,18,20,22 --beta 0.3 --revert $S > $L/sw_rf_gdn.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/refresh_gen.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --layers 10,17,18,20,22 --beta 0.3 --revert --cad_alpha 0.5 $S > $L/sw_cb_gdn.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/cad_gen.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --alpha 0.5 --name_only $S > $L/sw_cad_gdn.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/refresh_gen.py --model m-a-p/1.3B-100B-GLA-pure --tag gla --layers 12,14,19,20,21 --beta 0.4 --revert $S > $L/sw_rf_gla.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/refresh_gen.py --model m-a-p/1.3B-100B-GLA-pure --tag gla --layers 12,14,19,20,21 --beta 0.4 --revert --cad_alpha 0.25 $S > $L/sw_cb_gla.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/cad_gen.py --model m-a-p/1.3B-100B-GLA-pure --tag gla --alpha 0.25 --name_only $S > $L/sw_cad_gla.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/refresh_gen.py --model m-a-p/1.3B-100B-DeltaNet-pure --tag deltanet --layers 15,16,17,18,20 --beta 0.4 --revert $S > $L/sw_rf_deltanet.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/refresh_gen.py --model m-a-p/1.3B-100B-DeltaNet-pure --tag deltanet --layers 15,16,17,18,20 --beta 0.4 --revert --cad_alpha 0.5 $S > $L/sw_cb_deltanet.log 2>&1 &
wait
