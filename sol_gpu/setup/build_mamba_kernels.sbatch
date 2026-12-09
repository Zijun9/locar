#!/bin/bash
# Build the Mamba-2 fast-path kernels for the venv (Sol: glibc 2.28, prebuilt wheels don't load):
#  - causal-conv1d 1.5.2 compiled from source (CUDA extension) with gcc 12.5 + CUDA 12.6, like flash-attn
#  - mamba-ssm 2.2.5 installed without its CUDA extension (MAMBA_SKIP_CUDA_BUILD); the Mamba-2 path in
#    transformers only needs its Triton kernels (ssd_combined, selective_state_update)
#SBATCH --job-name=cs239_mamba_build
#SBATCH --partition=htc
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/$USER/cs239/logs/mamba_build_%j.log
set -eo pipefail
BUILD=/scratch/$USER/cs239/mamba_build
GCC_ROOT=/packages/apps/gcc/12.5.0
export CUDA_HOME=/packages/apps/spack/21/opt/spack/linux-rocky8-zen3/gcc-12.1.0/cuda-12.6.1-cf4xlcbcfpwchqwo5bktxyhjagryzcx6
unset PYTHONPATH LD_LIBRARY_PATH CPATH LIBRARY_PATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH CFLAGS CXXFLAGS LDFLAGS CUDA_PATH
export PATH=$CUDA_HOME/bin:$GCC_ROOT/bin:/usr/local/bin:/usr/bin:/bin
source /scratch/$USER/conda_envs/cs239/bin/activate
export CC=$GCC_ROOT/bin/gcc CXX=$GCC_ROOT/bin/g++
export TMPDIR=$BUILD/tmp PIP_CACHE_DIR=$BUILD/pip_cache MAX_JOBS=12
mkdir -p "$TMPDIR" $BUILD/wheels
echo "host=$(hostname) start=$(date)"; nvcc --version | tail -1; $CC --version | head -1
export CAUSAL_CONV1D_FORCE_BUILD=TRUE TORCH_CUDA_ARCH_LIST="8.0"
pip wheel causal-conv1d==1.5.2 --no-build-isolation --no-deps -w $BUILD/wheels -v 2>&1 | tail -n 30
pip install --no-deps --force-reinstall $BUILD/wheels/causal_conv1d-*.whl
export MAMBA_SKIP_CUDA_BUILD=TRUE MAMBA_FORCE_BUILD=TRUE
pip install mamba-ssm==2.2.5 --no-build-isolation --no-deps -v 2>&1 | tail -n 15
cd /tmp
python -c "import causal_conv1d, causal_conv1d_cuda; print('causal_conv1d', causal_conv1d.__version__)" || echo "causal_conv1d import failed (libcuda-only errors are fine on a CPU node)"
python -c "from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined; from mamba_ssm.ops.triton.selective_state_update import selective_state_update; print('mamba_ssm triton ops import OK')" || echo "mamba_ssm import failed"
echo "done $(date)"
