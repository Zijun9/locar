# LoCaR: Located Cache Read-out

**Where Linear-Attention Code Models Lose Cross-File Names and How to Read Them Back**

Code, result tables and the xfile-names benchmark for the UCLA CS239 (Fall 2026) course project report
(Yeqiao Fu, Zijun Gao, Steven Li, Feiyang Zhou).

A code model can complete a call with the wrong function or class name even when the correct name is in a snippet the
retriever put in the prompt. We compare linear-attention models (GLA, DeltaNet, Gated DeltaNet) with Transformers
**trained on the same data** and find that the gap is largest when the target name appears only in another file. We
localize where the name is lost (about five layers per model), show that delta-rule models lose it by **erasure** from
later writes while GLA loses it by **decay**, and use this diagnosis to place **LoCaR (Located Cache Read-out)**: a small learned read-out (0.66M
trainable parameters at 1.3B, frozen backbone, 10M training tokens) at the diagnosed layers that reads the name back
from a cache of the layer's own keys and values.

## Headline result

Cross-file-only items, first-identifier accuracy (the first identifier the model generates equals the target name).
*Gap closed* = gain / (reference − plain), where the reference is the same group's Transformer with a LoRA of matched
parameter count. Models are compared only within their training-data group. Paired bootstrap 95% CIs.

| benchmark | model | plain | + LoCaR | gain [95% CI] | gap closed |
|---|---|---|---|---|---|
| CrossCodeEval (363) | m-a-p GDN 1.3B | 20.7 | 34.7 | +14.0 [+10.2, +17.6] | 61% |
| | m-a-p DeltaNet 1.3B | 21.2 | 33.9 | +12.7 [+9.1, +16.3] | 57% |
| | m-a-p GLA 1.3B | 9.9 | 10.5 | +0.6 [+0.0, +1.4] | 2% |
| | fla-hub DeltaNet 1.3B | 39.4 | 51.2 | +11.8 [+8.3, +15.4] | 81% |
| | fla-hub DeltaNet 2.7B (held out) | 40.2 | 49.0 | +8.8 [+5.8, +12.1] | 53% |
| Long Code Arena (593) | m-a-p GDN 1.3B | 17.9 | 32.9 | +15.0 [+12.1, +18.0] | 59% |
| | m-a-p DeltaNet 1.3B | 18.5 | 30.9 | +12.3 [+9.4, +15.2] | 49% |
| | fla-hub DeltaNet 1.3B | 42.5 | 55.0 | +12.5 [+9.6, +15.3] | 125% |
| | fla-hub DeltaNet 2.7B (held out) | 42.0 | 54.1 | +12.1 [+9.3, +14.8] | 73% |

For fla-hub DeltaNet 2.7B the layer-selection rule and training settings were fixed before it was evaluated. Every
number in the report, with its source file and the script that computed it, is in
[docs/FROZEN_NUMBERS.md](docs/FROZEN_NUMBERS.md) (machine-readable: [docs/frozen_numbers.json](docs/frozen_numbers.json)).
LoCaR does not help GLA, which loses names by decay rather than erasure; the same module at random layers gains
little (+1.7 vs +14.0 on GDN), so the placement found by the diagnosis is what makes it work.

## Repository layout

| folder | contents |
|---|---|
| [`tpu/`](tpu/) | main code: pure-PyTorch port of the fla kernels (`fla_torch.py`) for TPU / any device, teacher-forced scoring (`tf_eval.py`), generation with fixes and the read-out (`fix_eval.py`, `static_gen.py`), LoCaR and the LoRA controls (`attn_branch.py`, `train_branch.py`; `--kind lro`), training data (`build_train_data.py`, `build_train_masks.py`), retention attribution (`retention.py`, `run_retention.py`), Long Code Arena conversion (`build_lca_cceval.py`), analyses (`analyze_*.py`), tables and figures (`make_frozen.py`, `make_figures.py`), tests (`test_*.py`) |
| [`lib/`](lib/) | shared modules: benchmark prompts and metrics, model loading, the NVIDIA 8B hybrid, an SDPA stand-in for flash-attn (`lib/shims/`) |
| [`sol_gpu/`](sol_gpu/) | first phase on A100 GPUs with the fla Triton kernels: gap measurement, controlled insertion test, state restore, decay vs. overwrite, attention masking in hybrids, tuned lens, training-free fixes |
| [`benchmark/`](benchmark/) | **xfile-names v1**: 3852 Python items, 6 name categories × 3 distance bins × 214 (builder, item list, statistics) |
| [`results_tpu/`](results_tpu/) | result tables (markdown, small json, item id lists) |
| [`experiments/`](experiments/) | one note per experiment: question, design, how settings were chosen, results, decision, including methods that did not work |
| [`docs/`](docs/) | frozen numbers and figures used in the report |

Older notes and file names use short codes: P1 = training-free cache read-out (`p1_*.md`, `fix_eval` modes `vwb*`);
vwbb = that read-out with a per-head budget; v3m = LoCaR (the learned read-out; `lro` in code); B1 = prompt repetition / snippet placement;
B3 = erase protection; Exp A = retention attribution; combo = state refresh + name-only context-aware decoding; Sol
halves = the two halves of the 363 CrossCodeEval cross-file-only items used for two-fold layer selection
(`results_tpu/sol_halves.json`).

## Quick start (CPU, no data, no model download)

```bash
git clone https://github.com/Zijun9/locar && cd locar
python -m venv .venv && source .venv/bin/activate
pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2
bash tpu/run_cpu_checks.sh            # kernel ports vs fla / transformers references, LCA conversion
python tpu/make_figures.py            # redraws the report's figures from docs/frozen_numbers.json
```

## Setup

**Models** (Hugging Face): m-a-p 1.3B group (`m-a-p/transformer_1.3B_baseline`, `m-a-p/1.3B-100B-GLA-pure`,
`m-a-p/1.3B-100B-DeltaNet-pure`, `m-a-p/1.3B-100B-GatedDeltaNet-pure` and the GDN hybrids; 100B FineWeb-Edu tokens),
fla-hub group (`fla-hub/transformer-1.3B-100B`, `fla-hub/gla-1.3B-100B`, `fla-hub/delta_net-1.3B-100B`, and the 2.7B
Transformer and DeltaNet; 100B SlimPajama tokens), NVIDIA 8B (Transformer, Mamba-2, Mamba-2 hybrid; inference only).

**Data**: CrossCodeEval (`data/crosscodeeval_data.tar.xz` from
[amazon-science/cceval](https://github.com/amazon-science/cceval)), RepoBench v1.1
(`tianyang/repobench_python_v1.1`), Long Code Arena project-level completion
(`JetBrains-Research/lca-project-level-code-completion`, converted with `tpu/build_lca_cceval.py`), and for training
`codeparrot/codeparrot-clean` (built with `tpu/build_train_data.py`, test repositories excluded). Datasets are not
redistributed here; see each source for its license.

**TPU / CPU (main code path)**: see [`tpu/README.md`](tpu/README.md). torch 2.9.0, torch_xla 2.9.0,
transformers 4.55.4, flash-linear-attention 0.5.2 with its Triton kernels replaced by pure PyTorch
(`tpu/fla_torch.py`); exact versions in `tpu/requirements-txla.txt`. Then `source tpu/env_tpu.sh` (sets `PYTHONPATH`,
`CCEVAL_DIR`, `REPOBENCH_DIR`, `RESULTS`). The ported kernels also run on CPU (`PJRT_DEVICE=CPU`), which the tests use.

**GPU (first phase)**: [`sol_gpu/setup/make_env.sh`](sol_gpu/setup/make_env.sh) and
[`sol_gpu/README.md`](sol_gpu/README.md). The scripts there were written for a Slurm cluster and default to
`~/project` for the repository and `/scratch/$USER` for data; adjust these paths for your machine.

## Reproducing the main steps

The commands below are the ones we ran (the full record of every queued job is in `tpu/queues/*.done`). One TPU v4 chip
per job unless noted; see the top of each script for options.

```bash
source tpu/env_tpu.sh

# 1. Gap: teacher-forced name accuracy, with and without the cross-file block (4 chips, data-parallel)
python tpu/tf_eval.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --setting ctx --subset xfile
python tpu/tf_eval.py --model m-a-p/transformer_1.3B_baseline   --tag transformer --setting ctx --subset xfile

# 2. Where the name is lost: single-layer and layer-set state restore (GPU phase)
#    sol_gpu/mechanism/raw_swap.py, analyzed by sol_gpu/mechanism/analyze_swap.py

# 3. How it is lost: retention attribution (CPU, fp32)
PJRT_DEVICE=CPU python tpu/run_retention.py --tag gdn --procs 4 --threads 12

# 4. LoCaR: training data, masks, training at the 5 located layers, evaluation
python tpu/build_train_data.py  --tok m-a-p/1.3B-100B-GatedDeltaNet-pure --name map --tokens 60000000
python tpu/build_train_masks.py --tok m-a-p/1.3B-100B-GatedDeltaNet-pure --name map --procs 32
python tpu/train_branch.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --layer 17 --kind lro \
  --lro_layers 10,17,18,20,21 --lro_rank 16 --copy_weight 10 --accum 2 --seed 0 \
  --data $HOME/data/train_py/map --tokens 10000000 --save_at 2000000,5000000,10000000 --name gdn_v3m_5L
bash tpu/eval_lro.sh 0 m-a-p/1.3B-100B-GatedDeltaNet-pure gdn \
  results_tpu/branch_ckpt/gdn_v3m_5L/ckpt_10M.pt 10,17,18,20,21 gdn_v3m_5L_10M rb    # CrossCodeEval + RepoBench
bash tpu/run_lca.sh m-a-p/1.3B-100B-GatedDeltaNet-pure gdn gdn_v3m_5L \
  results_tpu/branch_ckpt/gdn_v3m_5L/ckpt_10M.pt 10,17,18,20,21                       # Long Code Arena

# 5. Tables and figures
python tpu/make_frozen.py      # needs the per-item outputs; writes docs/FROZEN_NUMBERS.md and docs/frozen_numbers.json
python tpu/make_figures.py     # draws docs/figures/ from docs/frozen_numbers.json only
```

Layer sets per model, the fold-clean selection and every control (parameter-matched and 8× LoRA, random layers,
lowest-share layers, seeds, training tokens) are described in
[`experiments/gdn_v3m_ablation_inputs.md`](experiments/gdn_v3m_ablation_inputs.md) and
[`experiments/v3m_extensions.md`](experiments/v3m_extensions.md).

**Not included**: per-item model outputs, tensors, logs and checkpoints (the tables in `results_tpu/` and `docs/` were
computed from them); trained LoCaR weights may be released separately.

## Method rules we followed

- No gold answer in any gate, trigger or setting choice; gold is used only for scoring and labelled diagnostics.
- Every choice made with target names is two-fold: pick on one half, report the other, swap, pool.
- Models are compared only within a group trained on the same data.
- A fix is compared with the plain model run through the same code path, with paired bootstrap 95% CIs.

## Team

- **Zijun Gao**: project direction and experimental design; GPU and TPU experiments (gap measurement, state restore,
  decay/erase counterfactuals, retention attribution, training-free fixes, LoCaR and its controls); TPU
  port; repository and result tables.
- **Feiyang Zhou**: the xfile-names v1 benchmark (`benchmark/`).
- **Steven Li**: Long Code Arena conversion and evaluation; team TPU access.
- **Yeqiao Fu**: report writing; fixed-name TPU experiment.

## Citation

```bibtex
@misc{fu2026locar,
  title  = {Where Linear-Attention Code Models Lose Cross-File Names and How to Read Them Back},
  author = {Fu, Yeqiao and Gao, Zijun and Li, Steven and Zhou, Feiyang},
  year   = {2026},
  note   = {UCLA CS239 course project report}
}
```

## Acknowledgements

TPU resources were provided by Google for the UCLA CS239 course. We build on
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention) and the model checkpoints released by
m-a-p, fla-hub and NVIDIA.

## License

Code: MIT (see [LICENSE](LICENSE)). The xfile-names item list is derived from CrossCodeEval (Apache-2.0) and
RepoBench v1.1 (CC BY 4.0); see [`benchmark/README.md`](benchmark/README.md).
