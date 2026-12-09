# Evaluating on xfile-names v1 and Long Code Arena before the VM is deleted (pre-registration)

Written 2026-11-17 01:00 UTC, before any run on these benchmarks with these settings. The benchmark is Feiyang's
`origin/benchmark` (commit 5153b6e, not merged into main): 3852 Python items = 6 name categories × 3 distance bins ×
214, built from CrossCodeEval and RepoBench v1.1 with the m-a-p tokenizer; generation scored by the first identifier,
teacher forcing on `prompt + trailing_ws + target`.

## A. Rebuild and check

`benchmark/build.py` (from that commit, unchanged, in a separate directory on the VM) rebuilds
`xfile_names_v1.jsonl`; its ids must equal `benchmark/data/item_ids.tsv` item for item (3852). If not, stop.

## B. Adapter

A new file under `tpu/` reads the jsonl for tf_eval / fix_eval (no change to the benchmark code): the prompt is
`prompt`; teacher forcing tokenizes `prompt + trailing_ws + target`; generation starts from `prompt`. The cross-file
block is the part before the current file (block length from the item). Check on CPU on 20 items for T and GDN that
the adapter reproduces the item's own token counts and that teacher-forced scoring runs.

## C. m-a-p group on xfile-names v1

T, GLA, DN, GDN, GDN 3-1 / 6-1 / 12-1 / 24-1, with and without the cross-file part; teacher-forced prefix and
generation first-id; tables by category × distance bin; each linear / hybrid model vs T with paired bootstrap 95% CI.
Prediction (from CrossCodeEval / RepoBench): GLA < DN ≈ GDN < hybrids ≈ T, and the pure linear models' gap grows with
distance.

## D. v3m on the new benchmarks (no retraining, no re-picking)

Existing checkpoints (GDN five layers; DN Sol picks A/B composed by md5 of the item id): xfile-names v1 (all 3852
items) and Long Code Arena eval.txt (2360 items; with and without trailing space reported separately), each vs the
same-path plain; the training-free read-out alongside (on LCA the existing runs). Prediction: v3m gains on both
benchmarks for GDN and DN with all-item ES not significantly negative.

## E. If time allows

fla-hub T / DN 1.3B on xfile-names v1, plain and v3m, after a check with the fla-hub tokenizer: items whose prompt +
target exceeds 2048 − 50 tokens or whose prompt tokenization changes when the target is appended are dropped and
counted.

Order on the TPU: D (GDN, DN on xfile-names v1), C (T, GDN, DN, GLA first; hybrids after), D on LCA, E. Anything that
cannot finish before 2026-11-17 17:00 PT is left for the new VM (setup with `tpu/setup_vm.sh`).

## Results

(to be filled)
