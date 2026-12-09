#!/bin/bash
# Build flash-attn 2.8.3 from source on a CPU node, sm_80 (A100) only.
# Attempt 1 (an earlier build script, removed) failed because torch 2.7 headers require GCC >= 9
#   (c10/util/C++17.h: "#error ... We need GCC 9 or later") and system gcc is 8.5.
# Here: host compiler gcc 12.5.0 (/packages/apps/gcc/12.5.0), nvcc 12.6.1 (spack module path).
# libstdc++: the venv's python (base conda python, python3.10) has RPATH $ORIGIN/../lib and
# always loads <conda env>/lib/libstdc++.so.6.0.32 (GLIBCXX_3.4.32); setuptools' LDSHARED also adds
# -Wl,-rpath,<conda env>/lib. So a gcc-12 .so (needs <= GLIBCXX_3.4.30) resolves against that.
#SBATCH --job-name=cs239_fa_build2
#SBATCH --partition=htc
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/$USER/cs239/logs/flash_attn_build2_%j.log
set -eo pipefail

BUILD=/scratch/$USER/cs239/flash_attn_build
SRC=$BUILD/src/flash_attn-2.8.3
OUT=$BUILD/wheels
GCC_ROOT=/packages/apps/gcc/12.5.0
export CUDA_HOME=/packages/apps/spack/21/opt/spack/linux-rocky8-zen3/gcc-12.1.0/cuda-12.6.1-cf4xlcbcfpwchqwo5bktxyhjagryzcx6

# Clean, explicit toolchain (drop ~/miniconda3/bin which has an nvcc 12.9; no module-provided CPATH etc.)
unset PYTHONPATH LD_LIBRARY_PATH CPATH LIBRARY_PATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH CFLAGS CXXFLAGS LDFLAGS CUDA_PATH
export PATH=$CUDA_HOME/bin:$GCC_ROOT/bin:/usr/local/bin:/usr/bin:/bin
source /scratch/$USER/conda_envs/cs239/bin/activate
export CC=$GCC_ROOT/bin/gcc CXX=$GCC_ROOT/bin/g++
export TMPDIR=$BUILD/tmp PIP_CACHE_DIR=$BUILD/pip_cache
mkdir -p "$TMPDIR" "$OUT"
export FLASH_ATTN_CUDA_ARCHS=80 FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=${MAX_JOBS:-8} NVCC_THREADS=1
export NO_AI_TRACKING=true

echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
echo "python=$(which python) pip=$(which pip) ninja=$(which ninja)"
echo "nvcc=$(which nvcc)"; nvcc --version | tail -2
echo "CC=$CC"; $CC --version | head -1
echo "MAX_JOBS=$MAX_JOBS NVCC_THREADS=$NVCC_THREADS FLASH_ATTN_CUDA_ARCHS=$FLASH_ATTN_CUDA_ARCHS"
python -c "import torch; print('torch', torch.__version__, torch.version.cuda, 'cxx11abi', torch._C._GLIBCXX_USE_CXX11_ABI)"

# Memory monitor: total RSS of this job's processes + cgroup usage, every 60 s
CG=/sys/fs/cgroup/memory/slurm/uid_$(id -u)/job_$SLURM_JOB_ID
( while sleep 60; do
    rss=$(ps -u "$USER" -o rss= | awk '{s+=$1} END {printf "%.1f", s/1048576}')
    njobs=$(pgrep -u "$USER" -c cicc || true)
    cg=""; [ -r $CG/memory.max_usage_in_bytes ] && cg="cgroup_max=$(awk '{printf "%.1fG", $1/1073741824}' $CG/memory.max_usage_in_bytes)"
    echo "[mem $(date +%T)] rss_total=${rss}G cicc_procs=$njobs $cg"
  done ) &
MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT

cd "$SRC"
# In-tree build: object files stay in $SRC/build so a re-run after a link error only re-links.
pip wheel . --no-build-isolation --no-deps -w "$OUT" -v
echo "build finished: $(date)"
ls -la "$OUT"

WHL=$(ls -t "$OUT"/flash_attn-2.8.3-*.whl | head -1)
SO=$(ls "$SRC"/build/lib*/flash_attn_2_cuda*.so | head -1)
echo "== wheel: $WHL"; echo "== so: $SO ($(du -h "$SO" | cut -f1))"
echo "== GLIBCXX versions required:"; objdump -T "$SO" | grep -o 'GLIBCXX_[0-9.]*' | sort -uV | tr '\n' ' '; echo
echo "== CXXABI versions required:";  objdump -T "$SO" | grep -o 'CXXABI_[0-9.]*' | sort -uV | tr '\n' ' '; echo
echo "== GLIBC versions required:";   objdump -T "$SO" | grep -o 'GLIBC_[0-9.]*' | sort -uV | tr '\n' ' '; echo
echo "== GCC (libgcc_s) versions required:"; objdump -T "$SO" | grep -o ' GCC_[0-9.]*' | sort -uV | tr '\n' ' '; echo
readelf -d "$SO" | grep -E 'NEEDED|RPATH|RUNPATH'

# Install into the venv (no deps; torch etc. untouched) and import-test in a clean env.
pip install --no-deps --force-reinstall "$WHL"
cd /tmp
env -u LD_LIBRARY_PATH -u PYTHONPATH python -c "
import torch, flash_attn, flash_attn_2_cuda
from flash_attn import flash_attn_func, flash_attn_varlen_func
print('import OK: flash_attn', flash_attn.__version__, flash_attn.__file__)
print('libstdc++ in process:', sorted(set(l.split()[-1] for l in open('/proc/self/maps') if 'libstdc++' in l)))
" || echo "IMPORT TEST FAILED (a libcuda-only error is acceptable on a CPU node; GLIBC/GLIBCXX is not)"
echo "done: $(date)"
