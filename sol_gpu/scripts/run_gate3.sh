#!/bin/bash
source $HOME/project/sol_gpu/env.sh
cd $HOME/project
L=results/bench/logs; A=m-a-p/1.3B-100B-GLA-pure; D=m-a-p/1.3B-100B-DeltaNet-pure
TE="--only_ids sol_gpu/results/fixes/cad_test_ids.txt --suffix _devpick"; DV="--only_ids sol_gpu/results/fixes/cad_dev_ids.txt --suffix _testpick"
for cad in 0 1; do
  c1=""; c2=""; c3=""; c4=""
  if [ $cad = 1 ]; then c1="--cad_alpha 0.5"; c2="--cad_alpha 0.25"; c3="--cad_alpha 0.5"; c4="--cad_alpha 0.5"; fi
  CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/refresh_gen.py --model $A --tag gla --layers 8,12,19,20,21 --beta 0.25 --revert --gate_tau 0.2 $c1 $TE > $L/g3_gla_te_$cad.log 2>&1 &
  CUDA_VISIBLE_DEVICES=0 python sol_gpu/fixes/refresh_gen.py --model $A --tag gla --layers 12,14,19,20,21 --beta 0.8 --revert --gate_tau 0.4 $c2 $DV > $L/g3_gla_dv_$cad.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/refresh_gen.py --model $D --tag deltanet --layers 15,16,17,18,19 --beta 0.4 --revert --gate_tau 0.8 $c3 $TE > $L/g3_dn_te_$cad.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 python sol_gpu/fixes/refresh_gen.py --model $D --tag deltanet --layers 15,16,17,18,20 --beta 0.4 --revert --gate_tau 0.4 $c4 $DV > $L/g3_dn_dv_$cad.log 2>&1 &
done
wait
