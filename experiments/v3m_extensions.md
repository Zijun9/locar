# v3m extensions before the VM is deleted (pre-registration)

Written 2026-11-11 06:45 UTC, before any of these runs. Each model is compared only with itself without the fix
(same one-chip code path) and, for gaps, with the Transformer of its own group.

## 1. Cross-language transfer: CCEval Java, no retraining

The v3m modules trained on Python (`experiments/attention_branch_pilot.md`; GDN five layers, DN Sol picks A/B,
fla-hub DN 1.3B retention picks h0/h1) are evaluated unchanged on CCEval Java (`--lang java`: `//` comments, Java
keywords excluded from the block mask), all items with a cross-file block, layers as picked on Python (DN and fla-hub
composites by md5 half of the Java item id). Same-path plain = the zero branch with `--lang java`. Reported: xfile
first-id (m-a-p Java has few xfile items, about 21: descriptive only) and all ES; the group's Transformer on Java from
the existing tf_eval runs where present (no fla-hub Java Transformer run exists).
Prediction: all ES not significantly negative on all three models; xfile change non-negative (no CI requirement given
the small n).

## 2. Larger LoRA control (GDN)

LoRA rank 64 on q/k/v/o at the same five layers {10,17,18,20,21} (5.2M parameters, 8× v3m), same data, loss (copy ×10)
and 10M tokens. Prediction: v3m − LoRA-64 on CCEval xfile first-id has a CI above 0 (more LoRA capacity does not
reach the read-out).

## 3. RepoBench xfile 344, matched gap

Collected or run: fla-hub DN 2.7B v3m (h0/h1, fold-clean by md5), GDN seeds 1 and 2, the matched T + LoRA of each group
(already run), and Transformer plain through the same CAD path with α 0 (m-a-p T, fla-hub T 1.3B and 2.7B). Reported:
generation first-id, teacher-forced prefix (linear models), ES, and the gap closed against T plain and the matched
T + LoRA. Descriptive (RepoBench generation first-id is near the floor, 5%; prefix is the more sensitive metric).

## 4. Qwen3.5 at long range (CPU, analysis only)

Does a cross-file name gap appear in Qwen3.5 0.8B when the name is far from the call? CCEval xfile items (Qwen
tokenizer), 150 items (md5-sorted), distance raised by inserting unrelated code (cross-file blocks of other
repositories, the swap rule of `fix_eval --swap_block`) between the cross-file block and the in-file part, to total
lengths of about 8k and 16k tokens, plus the original prompt with nothing inserted (setting "0"). Arms per length: plain; repeat_filt (identifier list before
the call: the name moved close, an upper bound on what better retrieval could give); all attention layers blocked from
the original block. Measured: teacher-forced first-token and prefix accuracy.
Prediction: the headroom repeat_filt − plain is ≈ 0 at 2k (already measured) and grows with length; reading rule: a
CI-clear positive headroom at 16k means a gap appears at long range in a production hybrid; otherwise the hybrid's
attention layers keep retrieving the name at that range.

## Results

### 1. Java (2026-11-17 01:30 UTC; `results_tpu/v3m_java.md`, `tpu/analyze_v3m_java.py`)

CCEval Java, 1495 items with a block, 57 xfile items (buckets from the tf_eval rows; fla-hub uses the GDN run's buckets).

| model | plain xfile first-id | xfile change | all ES | infile ES | absent ES |
|---|---|---|---|---|---|
| m-a-p GDN | 8.8 | +5.3 [0.0, +12.3] | −0.2 n.s. | −0.2 n.s. | +0.2 n.s. |
| m-a-p DN | 7.0 | +5.3 [0.0, +12.3] | +0.7 n.s. | +0.9 [0.0, +1.9] | −2.3 [−4.2, −0.3] |
| fla-hub DN 1.3B | 24.6 | 0.0 | +0.6 n.s. | +0.8 [+0.1, +1.7] | −0.4 n.s. |

m-a-p T on Java xfile: 21.1. Prediction (all ES not significantly negative) holds on all three; DN loses ES on the
absent subset. The xfile gains point the same way for GDN and DN but are not CI-clear (57 items).

### 2. LoRA rank 64 (rerun 2026-11-17; the first run was killed on 2026-11-11)

CCEval Python, same path: LoRA-64 xfile first-id +10.2 [+6.3, +14.3] vs plain, all ES +0.0 n.s.; v3m − LoRA-64
+3.9 [−0.3, +8.0]. The prediction (CI > 0) is not met: at 8× the parameters, LoRA reaches within a CI of v3m on
CCEval xfile first-id. (Rank 8: v3m − LoRA +10.2 [+6.1, +14.3].)

### 3. RepoBench (2026-11-17; `results_tpu/summary_main.md`)

T plain first-id through the same path: m-a-p 9.6, fla-hub 1.3B 20.6, fla-hub 2.7B 24.1. Gap closed vs T plain /
vs matched T + LoRA: GDN 62% / 50%, DN 38% / 30%, fla-hub DN 1.3B 64% / 64%, fla-hub DN 2.7B 23% / 20%.

### 4. Qwen3.5-0.8B at long range (CPU; `results_tpu/qwen_long.md`)

130 of the 150 items: shard 1 of 4 stopped after 18 of its 38 items (killed at 2026-11-11 07:49 UTC, in the same
window in which host memory ran out and TPU jobs were killed; four CPU processes at 16k context most likely caused it).
The 130 are the items the four shards finished (md5 order, not selected by outcome). Correction: an earlier version of
this note attributed the 20 missing items to tokenization.

| setting | median tokens | plain prefix | headroom repeat_filt − plain (prefix) | all attention blocked − plain | headroom (first token) |
|---|---|---|---|---|---|
| original prompt | 884 | 82.3 | +2.3 [−3.1, +8.5] | −53.8 | +6.2 [−0.8, +13.8] |
| 8k | 8307 | 78.5 | +4.6 [−0.8, +10.0] | −50.8 | +9.2 [+1.5, +16.9] |
| 16k | 16523 | 75.4 | +7.7 [+2.3, +13.1] | −46.9 | +12.3 [+5.4, +20.0] |

By the pre-registered rule: the headroom at 16k is CI-clear positive, so a cross-file name gap appears at long range
in this production hybrid (0.8B): plain prefix falls from 82.3 to 75.4 while moving the name next to the call recovers
7.7 points.

## 5. Java at a larger sample: RepoBench v1.1 Java cross-file-only (pre-registered 2026-11-17 01:40 UTC)

Items: `tpu/rbxfile_java.py`, the rule of `tpu/rbxfile.py` with `//` comments and Java keywords / literals excluded
(2048-token budget, levels 2k + 4k): cross_file_first 569, cross_file_random 314, 883 in total (m-a-p tokenizer;
fla-hub's is identical). The Python-trained v3m modules, no retraining, Python layer picks (DN and fla-hub DN composed
by md5 of the item id), each vs its same-path plain; m-a-p T and fla-hub T plain for reference. Generation first-id
and ES, teacher-forced prefix. Pass: xfile first-id CI > 0 and ES not significantly negative; reported per set and
pooled, and together with the 57 CCEval Java xfile items (sources listed separately). (RepoBench items are all
cross-file-only, so the absent-bucket ES check of CCEval Java has no counterpart here.)

## 6. LoRA rank 64 at random layers (GDN; pre-registered 2026-11-17 06:20 UTC, before the run)

Same as §2 (rank 64 on q/k/v/o, same data, loss with copy ×10, 10M tokens, seed 0) but at the random layer set of the
v3m random-layer control, {8, 9, 14, 16, 23} (`gdn_v3m_rand5`). Evaluated on CCEval Python 1857 (fix_eval same path).
Reported: xfile first-id (363) and all ES change vs plain; paired differences picked-layer LoRA-64 − random-layer
LoRA-64 and v3m − random-layer LoRA-64. Reading rule: picked − random CI > 0 means the located layers matter for a
large LoRA as well; CI covering 0 means a 5.2M-parameter LoRA does not depend on the layer choice. Queued at the end of
the queue; if it does not finish before the VM is deleted it runs on the new VM.

## 7. LoRA-64 vs v3m on the other buckets (CPU, existing per-item rows; pre-registered 2026-11-17 06:20 UTC)

CCEval Python 1857 (buckets from the GDN tf_eval rows: xfile 363, infile 204, absent 1290): for picked-layer LoRA-64
and v3m, each vs the same-path plain, first-id and ES change per bucket, number of items whose prediction changed, and
the paired v3m − LoRA-64 difference, paired bootstrap 95% CI. RepoBench import-only 1147: v3m was run; LoRA-64 is
queued (same path as the v3m run). Harm criterion as §6 of `summary_tables.md`: a CI-clear negative ES or first-id
change on infile / absent / import-only.

## 8. Evaluation-only extensions before the VM is deleted (pre-registered 2026-11-17 09:50 UTC, before any run)

No training; existing checkpoints only. Every arm vs the same-path plain (fix_eval vwbb tau 2, one chip); two-half
modules (DN A/B, fla-hub h0/h1) composed by md5 of the item id; Transformers through the same path. Priority order;
jobs not started by 2026-11-18 00:00 UTC are dropped.

1. fla-hub group on Long Code Arena eval.txt (2360; `tpu/run_lca.sh`): fla-hub T 1.3B and DN 1.3B plain, DN 1.3B v3m
   (h0/h1); matched T + LoRA (rank 8, §1) of m-a-p and fla-hub 1.3B, and m-a-p T plain through the same path, for the
   gap closed. Reported as `analyze_lca_v3m.py` (xfile / infile / none, prompts ending in a space separately).
2. fla-hub 2.7B: DN 2.7B plain and v3m (h0/h1), T 2.7B plain and T + LoRA 2.7B, on xfile-names v1 and LCA eval.txt.
3. Seeds: GDN v3m seeds 1 and 2 (existing checkpoints) on xfile-names v1 and LCA eval.txt.
4. Boundary: m-a-p GLA v3m (A/B) on xfile-names v1. Prediction: change ≈ 0 (CCEval: +0.6).

Predictions (descriptive; no new pass rule): on each new model / benchmark, v3m first-id change on the cross-file items
has a CI above 0 except GLA; seeds 1 and 2 within the CI of seed 0.

## 9. Last evaluation-only batch (pre-registered 2026-11-17 20:40 UTC, before any run)

No training. Every job must end by 2026-11-17 23:30 UTC; unfinished jobs are killed then and reported as not run.
(a) Matched T + LoRA (rank 8, §1) of m-a-p and fla-hub 1.3B on RepoBench Java cross-file-only 883 (same path as the
T plain runs of §5), giving the gap closed against the matched reference on Java. (b) DN v3m seed 1 (picks A/B, existing
checkpoints `deltanet_v3m_5LA_s1` / `5LB_s1`, composed by md5) on xfile-names v1 and LCA eval.txt, vs the seed-0 runs.
Prediction (descriptive): DN seed 1 within the CI of seed 0 on both.
