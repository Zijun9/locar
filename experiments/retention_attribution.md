# Retention attribution: is the name's write still readable at the call?

Question. On the xfile items, does the state at the call position still contain the write of the name, and if not, which later tokens removed it, by decay or by erasure?

Design. CPU, fp32, one forward per item with the linear layers' q, k, v, β, gates captured (`tpu/run_retention.py`, `tpu/retention.py`). For each layer and head, the output at the call position T is decomposed exactly into contributions of every earlier write (backward pass of the query through the transitions). The readout share is the norm of the part that comes from the name's tokens divided by the norm of the output. For each name token, the forward pass of its key direction gives the log retention at T, split into a decay part (Σ log a_t) and an erase part (the (I − β k kᵀ) factors for delta rules), and a per-token loss that is attributed to the token type of the later token. GLA and Mamba-2 use a diagonal or scalar decay; since 2026-11-08 their attribution is computed in fp64 log space, so nothing underflows.

Settings. m-a-p GDN, DeltaNet, GLA; fla-hub GLA and DeltaNet 1.3B / 2.7B; NVIDIA Mamba-2 8B (358 xfile items with its tokenizer). Labels (right / wrong) come from the teacher-forced prefix runs.

Status. Done for all of these.

Results.

| model | AUROC of readout share for "wrong" | top readout layers vs restore set | main loss | tokens that remove the name (loss share / token share) |
|---|---|---|---|---|
| GDN 1.3B | 0.652 [0.598, 0.711] | top [10,17,18,20,22], 4 of 5 shared with restore {10,17,18,20,21} | erase −0.55 vs decay −0.03 nats | keyword 1.97, newline 1.91, whitespace 1.57, identifier 0.64 |
| DeltaNet 1.3B | 0.641 [0.587, 0.702] | top [16,17,18,19,20], 3 of 5 shared with restore {13,...,18} | erase only (median −0.61) | identifier 1.14, keyword 1.00, newline 0.81, whitespace 0.51 |
| GLA 1.3B | 0.606 [0.548, 0.671] | [10,12,19,20,21] vs restore [12,13,17,19,20,21] (4 of 5) | decay (median −1.37) | comment mark 2.03, newline 1.97, keyword 1.24 |
| Mamba-2 8B | 0.719 [0.629, 0.804] (max-head 0.734) | top [4,11,13,37,38], no restore run | decay only (median −0.59) | identifier 1.62, number 0.71, newline 0.60, keyword 0.52 |

Files: `results_tpu/retention.md` (1.3B models), `results_tpu/retention_gla_v2.md` (GLA in log space; replaces the GLA rows of the earlier table: comment mark 2.48 → 2.03), `results_tpu/retention_nv_mamba2_v2.md` (Mamba-2 in log space; the earlier `retention_nv_mamba2.md` had 81% of the per-token losses underflowed and is superseded).

Correction (2026-11-09): an earlier version of this note listed DeltaNet with newline/keyword ratios near 2; the table above is the measured one. In DeltaNet the erasure is spread over token types roughly in proportion to their frequency, with identifiers slightly above their share.

What it decided. In both delta-rule models the name is lost by erasure, not decay, in a few layers that are also the layers where restoring the state rescues the name. In GDN the erasure is concentrated on structural tokens (newline, keyword, whitespace); in DeltaNet it is not. This is what the cache read-out targets. Mamba-2 behaves differently (decay on content tokens), so the read-out derivation does not carry over directly.

## RepoBench rbxfile (2026-11-09)

Same attribution on the 344 RepoBench cross-file-only items, labels from the same-path plain teacher-forced runs (`results_tpu/retention_rbxfile.md`).

| model | AUROC, readout share (max head) | top layers by readout share | right − wrong top layers | overlap with the restore set | median log erase | token ratios |
|---|---|---|---|---|---|---|
| GDN | 0.676 [0.620, 0.731] | [17,18,20,21,22] | [8,17,18,20,22] | 4 / 3 of 5 | −0.58 | keyword 2.15, newline 1.84, whitespace 1.46, identifier 0.64 |
| DeltaNet | 0.659 [0.601, 0.716] | [18,19,20,21,22] | [15,18,20,21,22] | 1 / 2 of 5 | −0.75 | identifier 1.13, newline 0.90, keyword 0.95 |

GDN reads the name from the same layers on both benchmarks, and its token pattern is the same. DeltaNet reads it from later layers on RepoBench (18 to 22) than on CCEval (16 to 20) and than its restore sets (13 to 18), and erases more. A direct test (read-out at the RepoBench-picked layers, `experiments/cache_readout.md`) did not recover a gain, so the layer shift alone does not explain DeltaNet's non-transfer.
