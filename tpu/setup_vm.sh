#!/bin/bash
# Rebuild everything on a fresh course TPU VM (v4-8, Ubuntu 22.04, Python 3.10, no sudo). Run from your workstation:
#   bash tpu/setup_vm.sh            (ssh alias "tpu"; copies this clone over, then installs on the VM)
# Steps: repo copy -> venvs (txla: torch_xla + fla; tools: tpu-info) -> data (CrossCodeEval, RepoBench) -> 1.3B models
# (~/hf) -> NVIDIA 8B models (/dev/shm, RAM) -> CPU tests. Each step skips what is already there. ~1 h, mostly downloads.
set -eu
cd "$(dirname "$0")/.."
HOST=${TPU_HOST:-tpu}
rsync -az --exclude .git --exclude results_tpu --exclude __pycache__ ./ "$HOST":code-attn-analysis/
[ -d results_tpu ] && rsync -az results_tpu/ "$HOST":code-attn-analysis/results_tpu/   # resume from the backup
# data built on the old VM (checksums: final backup manifests *_train_py / *_lca_cceval / *_xfile_bench_out.sha256)
BD=${BACKUP_DATA:-$HOME/cs239/vm_backup_data}
if [ -d "$BD" ]; then
  ssh "$HOST" 'mkdir -p ~/data/train_py ~/data/cceval/extracted/lca ~/xfile_bench/out'
  [ -d "$BD/train_py" ] && rsync -az "$BD/train_py/" "$HOST":data/train_py/                       # tpu/build_train_data.py + masks
  [ -d "$BD/lca_cceval" ] && rsync -az "$BD/lca_cceval/" "$HOST":data/cceval/extracted/lca/       # tpu/build_lca_cceval.py output
  [ -d "$BD/xfile_bench_out" ] && rsync -az "$BD/xfile_bench_out/" "$HOST":xfile_bench/out/       # xfile-names v1 (benchmark branch build.py)
fi
ssh "$HOST" bash -s <<'EOF'
set -eu
cd ~/code-attn-analysis
# --- venvs
if [ ! -x ~/.venvs/txla/bin/python ]; then
  python3 -m venv ~/.venvs/txla
  P=~/.venvs/txla/bin/pip
  $P install -q -U pip
  $P install -q torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
  $P install -q "torch_xla[tpu]==2.9.0" "transformers==4.55.4" einops safetensors sentencepiece tokenizers accelerate \
      huggingface_hub pandas pyarrow triton==3.5.0 fuzzywuzzy "tree_sitter>=0.22" tree-sitter-python tree-sitter-java \
      tree-sitter-c-sharp tree-sitter-typescript
  $P install -q --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2
fi
if [ ! -x ~/.venvs/tools/bin/tpu-info ]; then
  python3 -m venv ~/.venvs/tools && ~/.venvs/tools/bin/pip install -q -U pip tpu-info libtpu==0.0.21
fi
source tpu/env_tpu.sh
export HF_HUB_OFFLINE=0   # downloads below
# --- data
mkdir -p ~/data/cceval
if [ ! -d ~/data/cceval/extracted/python ]; then
  curl -sL -o ~/data/cceval/crosscodeeval_data.tar.xz https://github.com/amazon-science/cceval/raw/main/data/crosscodeeval_data.tar.xz
  mkdir -p ~/data/cceval/extracted && tar -xJf ~/data/cceval/crosscodeeval_data.tar.xz -C ~/data/cceval/extracted
fi
python - <<'PY'
import os
from huggingface_hub import snapshot_download as s
for lang in ("python", "java"):
    d = os.path.expanduser(f"~/data/repobench/{lang}")
    if not os.path.isdir(d + "/data"):
        s(f"tianyang/repobench_{lang}_v1.1", repo_type="dataset", local_dir=d)
for m in ["m-a-p/transformer_1.3B_baseline", "m-a-p/1.3B-100B-GatedDeltaNet-pure", "m-a-p/1.3B-100B-GLA-pure",
          "m-a-p/1.3B-100B-DeltaNet-pure", "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1",
          "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-6-1", "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-12-1",
          "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-24-1",
          "fla-hub/transformer-1.3B-100B", "fla-hub/delta_net-1.3B-100B", "fla-hub/gla-1.3B-100B",
          "fla-hub/transformer-2.7B-100B", "fla-hub/delta_net-2.7B-100B", "fla-hub/gla-2.7B-100B"]:
    s(m)
PY
# --- NVIDIA 8B in /dev/shm (needs ~50 GB of RAM-backed space)
mkdir -p /dev/shm/$USER && chmod 700 /dev/shm/$USER
if [ ! -d /dev/shm/$USER/nv_hf/gpt3-8b ]; then
  HF_HUB_OFFLINE=0 HF_HOME=/dev/shm/$USER/hf python -c "
from huggingface_hub import snapshot_download as s
for m in ['ib-ssm/mamba2-8b-3t-4k-hf', 'nvidia/gpt3-8b-multi-3.5t-base', 'nvidia/mamba2-hybrid-8b-3t-4k']: s(m)"
  S=/dev/shm/$USER/hf/hub
  NV_TOKDIR=$(ls -d $S/models--ib-ssm--mamba2-8b-3t-4k-hf/snapshots/*/) python sol_gpu/setup/convert_nv_gpt3.py \
    $S/models--nvidia--gpt3-8b-multi-3.5t-base/snapshots/*/release/mp_rank_00/model_optim_rng.pt /dev/shm/$USER/nv_hf/gpt3-8b
  rm -rf $S/models--nvidia--gpt3-8b-multi-3.5t-base
fi
# --- CPU tests (no TPU needed)
PJRT_DEVICE=CPU python tpu/test_fla_torch.py | tail -1
PJRT_DEVICE=CPU python tpu/test_mamba2_torch.py | tail -1
echo "setup done; start a queue with: tmux new -d -s queue 'bash tpu/run_queue.sh tpu/queues/<file>.txt'"
EOF
