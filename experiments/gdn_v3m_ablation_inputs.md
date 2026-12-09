# Inputs for the GDN v3m ablation (matching vs read-out strength)

The files are on the orphan branch `backup/gdn-v3m-ablation-inputs` (commits b950dc7, 9d1dc88; `SHA256SUMS` there),
not in this repository (`.pt` / `.jsonl` files are not released). Paths below are relative to
`results_tpu/`, as on the machine that ran them.

| file | bytes | what |
|---|---|---|
| `branch_ckpt/gdn_v3m_5L/ckpt_10M.pt` | 2,624,990 | v3m parameters (state dict) |
| `branch_ckpt/gdn_v3m_5L/config.json` | 359 | training config (data path replaced by a pointer) |
| `branch_ckpt/gdn_v3m_5L/train_log.jsonl` | 4,931 | loss / tokens / lr every 20 steps |
| `bench_fix/gdn_vwbb_br_gdn_plain1chip.jsonl` | 343,056 | GDN plain, CCEval Python, same code path and chip setup as v3m |
| `bench_fix/gdn_vwbb_br_gdn_v3m_5L_10M.jsonl` | 344,533 | GDN + v3m, CCEval Python |
| `bench/gdn_cceval_ctx_full.jsonl` | 958,630 | GDN plain via tf_eval: carries the target name and the buckets |
| `sol_halves.json` | 10,494 | the two halves of the 363 xfile items used for every two-fold choice |

## Checkpoint

State dict of `tpu/attn_branch.py:LRO` (float32):

| tensor | shape | meaning (per layer, per head) |
|---|---|---|
| `beta` | (5, 8) | temperature β_h on the cosine score (init 10) |
| `bias` | (5, 8) | logit b_h of the null slot (value 0) (init 0) |
| `c` | (5, 8) | output scale c_h (init 0: identical to the base model at step 0) |
| `Uq`, `Vq` | (5, 8, 256, 16) | query metric A_h = I + U_q V_qᵀ (U init 0, V random) |
| `Uk`, `Vk` | (5, 8, 256, 16) | key metric B_h = I + U_k V_kᵀ |

Dimension 0 follows `lro_layers` = 10, 17, 18, 20, 21 (layers numbered from 0); 8 heads per layer; key / query head
dimension 256. 655,480 parameters.

Computation (`tpu/fla_torch.py:_lro`), at each chosen layer, each head h and every position t (prefill and decoding):

  w = softmax( [ b_h , β_h · cos(A_h q_t, B_h k_i) for block identifier tokens i ≤ t ] ), null column dropped
  o_t ← o_t + c_h · Σ_i w_i v_i

q, k, v are the layer's own projections at the input of the GDN recurrence (after the short convolution; the cosine
makes the kernel's own L2 normalization irrelevant); o_t is the recurrence output before the layer's gated norm and
output projection. Block identifier tokens: every piece of a non-keyword identifier in the cross-file block
(`tpu/build_train_masks.py:block_mask`, gold-free). With no block the key set is empty and the output equals the base
model exactly.

## Base model and software

`m-a-p/1.3B-100B-GatedDeltaNet-pure`, revision `930ed6ae4ac629c86cb9855bb3dcb0a0974a29aa`; bf16 on TPU v4.
flash-linear-attention / fla-core 0.5.2 (patched to pure PyTorch by `tpu/fla_torch.py`), torch 2.9.0, torch-xla 2.9.0,
transformers 4.55.4 (`tpu/requirements-txla.txt`).

## Training

```
python tpu/train_branch.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --layer 17 --kind lro \
  --lro_layers 10,17,18,20,21 --lro_rank 16 --copy_weight 10 --accum 2 --seed 0 \
  --data $HOME/data/train_py/map --tokens 10000000 --save_at 2000000,5000000,10000000 --name gdn_v3m_5L
```

Data: `tpu/build_train_data.py` (codeparrot-clean Python, same-repository snippets in the CrossCodeEval layout, test
repositories of CrossCodeEval and RepoBench excluded; manifest `results_tpu/train_data/map.manifest.json`) and
`tpu/build_train_masks.py` (block mask, copy targets). Next-token loss on in-file tokens, copy targets (in-file
identifier starts whose name is in the block and not earlier in the file) weighted 10×; batch 8 × 2048, AdamW
(β 0.9 / 0.95, no weight decay), lr 1e-3, 100 warm-up steps then cosine; 610 steps = 9,994,240 tokens; one TPU v4 chip.

## Evaluation (same path for plain and v3m)

```
# one chip: TPU_VISIBLE_CHIPS=0 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1 PJRT_DEVICE=TPU ...
python tpu/fix_eval.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --mode vwbb --tau 2.0 --budget uniform \
  --m 64 --layers 10,17,18,20,21 --only_ids results_tpu/p1cad_ids/sol1857.txt \
  --lro_ckpt results_tpu/branch_ckpt/gdn_v3m_5L/ckpt_10M.pt --lro_layers 10,17,18,20,21 --suffix _br_gdn_v3m_5L_10M
```

`--mode vwbb --tau 2.0` keeps the training-free read-out's gate closed, so the only change is v3m; without
`--lro_ckpt` the same command is the plain run (`bash tpu/eval_lro.sh` wraps it). The stored plain file was produced
by `tpu/eval_branch.sh` with an all-zero branch (`branch_ckpt/zero_branch.pt`), which adds exactly 0 (checked 4/4
identical predictions on CPU), i.e. the same computation. Greedy, batch 16, prompts ≤ 2048.

## Per-item files

- fix_eval rows (`bench_fix/*.jsonl`): `id` (CrossCodeEval task id), `gt` (rest of the line), `pred` (generated line),
  `vwb_fired` / `vwb_on` / `cad_on` (bookkeeping, unused here). ES: `bench_metrics.score_rows(rows, "cceval")` adds
  `es`; first-id: `analyze_fix.first(pred, name)` = 100 if the first identifier of `pred` equals the target name.
- tf_eval rows (`bench/gdn_cceval_ctx_full.jsonl`): `name` (target), `name_in_ctx`, `name_in_infile`, `prefix`.
  Bucket (`analyze_fix.bucket`): infile if `name_in_infile`, else xfile (ctx) if `name_in_ctx`, else absent.
  1857 items have a block: xfile 363, infile 204, absent 1290.
- Two-fold: the GDN layer set {10,17,18,20,21} was picked on both Sol halves, so no composite is needed for GDN; for
  any new choice, pick on one half of `sol_halves.json` (xfile items; other items by md5(id) % 2) and report on the
  other. Reference numbers: plain xfile first-id 20.7, v3m 34.7 (+14.0 [+10.2, +18.2]), all ES +1.1 [+0.4, +1.8]
  (`results_tpu/summary_main.md`).

## Switches for "matching vs read-out strength" (edit the state dict, no code change)

```python
import torch
s = torch.load("ckpt_10M.pt")
s["Uq"].zero_(); s["Uk"].zero_()        # A = B = I: plain cosine matching, keep learned β / b / c (strength only)
# s["c"].fill_(c0)                      # fixed read-out strength
# s["beta"].fill_(10.0)                 # fixed temperature (the init value)
# s["bias"].fill_(-1e9)                 # no null slot: always read
# s["c"][j, h] = 0                      # switch off head h of layer index j (dimension 0 order: 10,17,18,20,21)
torch.save(s, "ckpt_ablation.pt")       # then --lro_ckpt ckpt_ablation.pt
```

Diagnostic of where it looks: `tpu/diag_lro_attn.py --ckpt ... --layers 10,17,18,20,21` (attention mass on the gold
name, gold used only there). The training-free read-out on the same cache is `--mode vwbb --tau 0.5 --max_cache 2048`
without `--lro_ckpt` (xfile +20.4).
