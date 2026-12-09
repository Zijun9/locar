#!/bin/bash
# Build the cs239 env (torch + fla + transformers) as a venv under scratch.
# (conda create failed: the shared conda pkg cache has a corrupted _openmp_mutex)
set -e
ENV=/scratch/$USER/conda_envs/cs239
export PIP_CACHE_DIR=/scratch/$USER/.pip_cache
[ -x $ENV/bin/python ] || python3 -m venv $ENV
source $ENV/bin/activate
pip install -U pip
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install "transformers>=4.45,<4.56" accelerate datasets einops ninja huggingface_hub pandas pyarrow matplotlib scikit-learn
pip install flash-linear-attention
python -c "import torch,fla,transformers;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.device_count());print('fla',fla.__version__,'tf',transformers.__version__)"
