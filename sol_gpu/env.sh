# source this before running anything on the GPU node
source /scratch/$USER/conda_envs/cs239/bin/activate
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=$HOME/project/lib:$HOME/project/lib/shims
export PYTHONWARNINGS=ignore
