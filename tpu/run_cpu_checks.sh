#!/bin/bash
# Checks that need no data and no model download (CPU, fp32, about a minute):
#   1. fla_torch: the pure-PyTorch delta-rule / gated delta-rule / GLA / short-conv kernels vs fla's naive references
#   2. mamba2_torch: the Mamba-2 port vs transformers' Mamba2Mixer.torch_forward (random 8B-layout config)
#   3. build_lca_cceval: Long Code Arena conversion on a synthetic repository
# Usage: bash tpu/run_cpu_checks.sh
set -eu
cd "$(dirname "$0")"
export PJRT_DEVICE=CPU PYTHONWARNINGS=ignore PYTHONPATH=.:../lib:../lib/shims
status=0
for t in test_fla_torch test_mamba2_torch test_build_lca; do
  echo "== $t"
  python "$t.py" || status=1
done
[ $status -eq 0 ] && echo "all CPU checks passed" || { echo "some CPU checks failed"; exit 1; }
