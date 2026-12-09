# source this before running anything on the TPU VM (the Sol counterpart is ../sol_gpu/env.sh)
[ -f ~/.venvs/txla/bin/activate ] && source ~/.venvs/txla/bin/activate   # the TPU venv from tpu/README.md, if present
TPU_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME=~/hf HF_HUB_OFFLINE=1
export PYTHONPATH=$TPU_REPO/tpu:$TPU_REPO/lib:$TPU_REPO/lib/shims
export PYTHONWARNINGS=ignore TOKENIZERS_PARALLELISM=false
export CCEVAL_DIR=~/data/cceval/extracted          # <lang>/line_completion*.jsonl
export REPOBENCH_DIR=~/data/repobench              # *.parquet
export RESULTS=$TPU_REPO/results_tpu               # bench/, bench_mech/, ... (kept out of git)
# lib/bench_metrics.py
export BENCH_RESULTS=$RESULTS/bench CCEVAL_PY=$CCEVAL_DIR/python/line_completion.jsonl BENCH_SUFFIX=_full
export BENCH_TABLES=$RESULTS/bench_tables.md
