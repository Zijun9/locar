# Attention-branch pilot (light training): pre-registration

Written 2026-11-10 before any training run.

## Question

Does a small attention branch added to one layer of a frozen linear-attention model close the cross-file name gap
to a Transformer trained on the same data, and does the layer chosen by our mechanism analysis matter?

## Method

- Frozen backbone (m-a-p GDN 1.3B first). At one layer the token mixer becomes o = o_mixer(x) + Attn(x): causal
  softmax attention, 4 heads × 64 dims, RoPE, q/k/v projections hidden → 256 and an output projection 256 → hidden
  (2.10M parameters). The output projection is initialised to zero, so step 0 is identical to the base model (checked
  on CPU: max |logit difference| reported in the results). Only the branch trains. (The spec's scalar gate a = 0 was
  replaced by the zero output projection: with a = 0 every other branch weight has zero gradient at step 0.)
- Code: `tpu/attn_branch.py`, `tpu/train_branch.py`; data `tpu/build_train_data.py`.
- Data: Python files from codeparrot/codeparrot-clean (public GitHub), grouped by repository; same-repository snippets
  prepended in the CrossCodeEval layout (10-line windows ranked by identifier overlap with the target file, block
  ≤ 512 tokens), length 2048, next-token loss on the in-file tokens only. Every repository in the CrossCodeEval Python
  and RepoBench Python test sets is excluded by owner/repo; the overlap count is in the data manifest.
- Budget 50M tokens per run (batch 8 × 2048, AdamW lr 1e-3, 100 warm-up steps, cosine), seed 0, the same data order
  for every variant. Checkpoints at 10M / 25M / 50M tokens.

## Variants (same data, steps, seed)

| variant | what | why |
|---|---|---|
| GDN branch L17 | branch at layer 17 | mechanism pick: in the state-restore set {10,17,18,20,21} on both halves, the layer whose attention carries the name in the 3-1 hybrid |
| GDN branch L23 | branch at layer 23 | the attention position of the m-a-p 24-1 hybrid |
| GDN branch L3, L14 | branch at two random layers | drawn with `random.Random(2027).sample([l for l in range(24) if l not in (17, 23)], 2)` = [3, 14] |
| GDN LoRA L17 | rank-r LoRA on layer 17's q/k/v/o projections, r matched to 2.10M parameters, no attention | is it the attention or just extra trainable capacity |
| T LoRA L17 | the same-size LoRA on the Transformer's layer 17 | gap reference trained on the same tokens |

## Pre-registered prediction and pass rule

- Prediction: L17 > L23 and L17 > both random layers on CCEval xfile first-id.
- Pass: (1) GDN branch L17 closes at least half of the xfile first-id gap to T + LoRA (gap measured on the same items
  against the plain GDN), and (2) GDN branch L17 is significantly better than GDN LoRA L17 and than each random-layer
  branch (paired bootstrap 95% CI of the difference > 0).
- Harm: all-item ES not significantly negative vs plain GDN; WikiText perplexity of base vs base + branch reported.
- Evaluation: CCEval 1857 (xfile / infile / absent: generation first-id, ES), RepoBench xfile 344 (generation first-id,
  ES, teacher-forced prefix); paired bootstrap 95% CIs; at the 10M / 25M / 50M checkpoints.
- If the GDN pilot passes: DN (its top restore layer), GLA, then fla-hub DN / GLA with their own T.

## Amendment 1 (2026-11-10 11:40 UTC, before any v2 result)

v1 result that triggered it: the L17 branch at 25M tokens is harmful on CCEval xfile first-id, −4.4 [−7.4, −1.9]
vs plain GDN (16.3 vs 20.7), all ES −0.5 n.s. A CPU check on 16 held-out training sequences shows the eval path equals
the training path (max |logit diff| 0) and that the branch lowers loss mostly on ordinary tokens (2.74 → 1.76) and much
less on copy targets (2.12 → 1.88): it learned local code modeling of the training domain, not cross-file copying.
v1 random-layer runs: L3 does not fit on one chip even at 2 × 4 micro-batches (dropped); L14 postponed until a branch
helps. v1 L17 and L23 at 50M and T + LoRA continue as pre-registered.

v2 (new, pre-registered here): the branch's keys and values are restricted to the cross-file block's identifier
tokens (every piece of a non-keyword identifier before the first in-file token; gold-free, the same positions the
training-free cache read-out caches) plus one learnable null key with value 0, so the branch can only read names from
the block or nothing (2,097,408 parameters). Two runs at L17, same data order and seed:
- v2a: loss on all in-file tokens (as v1);
- v2b: copy targets (in-file identifier starts whose name occurs in the block and not earlier in the file; training
  labels only, 2.5% of in-file tokens) weighted 10×.
Checkpoints at 5M / 10M / 25M / 50M; CCEval 1857 first, RepoBench once a variant is positive; held-out loss split
(copy targets vs other tokens) per checkpoint.
Pass for v2: same rule as above (≥ half of the xfile gap to T + LoRA; better than the parameter-matched LoRA), plus
all ES not significantly negative. Comparisons reported alongside: the training-free read-out on the same cache
(+20.7 on GDN) and the gated attention-over-cache baseline (+16.5): v2 is a learned attention over the same cache.
Closest prior work: HOLA (2607.02303), an exact KV cache of the tokens a delta-rule state forgets, trained, not on
code. If v2 at L17 is clearly positive: the placement test with v2 (L23, random layers), then DN and fla-hub DN,
where the training-free fixes failed.

## Amendment 2 (2026-11-10 14:00 UTC, before any v3 result)

v2 result: no variant is clearly positive by 10M tokens (v2a L17 −3.9, v2b L17 +2.8 [−0.3, +5.8] xfile first-id). A
diagnostic on 50 CCEval xfile items (gold used only to locate the name) shows why: at the call position the branch puts
0.02–0.04 of its attention on the gold name's block tokens, the chance level (the name is 3.0% of the block's
identifier tokens), the top key is the name in 0–4% of items, and the null key is unused (~0.006). A 2M-parameter
attention trained from scratch did not learn query–key matching in 10M tokens.

v3 (pre-registered here): attention over the layer's own frozen block keys and values (the cache the training-free
read-out uses): o += c_h Σ_i w_i v_i, w = softmax over {null logit b_h, β_h cos(q_t, k_i)} for block identifier tokens
i ≤ t, at every position (training and decoding alike), added to the token-mixer output so it passes through the
layer's own norm and output projection. Trainable per (layer, head): β (init 10), b (init 0), c (init 0: identity at
step 0). v3m adds a learned metric A = I + U Vᵀ (rank 16, U = 0 at init) on q and on k per head, so step 0 is the
training-free cos matching and training can only reshape it. Loss: all in-file tokens, copy targets ×10. Runs on GDN:
v3m at L17, v3m and v3 at the read-out's five layers {10,17,18,20,21}; 10M tokens; checkpoints 2M / 5M / 10M;
CCEval 1857 first. The read-out's residual form (v_i − Sᵀk_i) is not trainable at every position because the state S_t
is not available per position in the chunked forward; it stays the training-free comparison (+20.7), with gated
attention over the cache (+16.5).
Pass for v3: xfile first-id gain above the training-free read-out on the same model with all ES not significantly
negative; on DN and fla-hub DN (the models that decide whether training adds anything), a gain with CI > 0 where the
training-free read-out failed. v2a stopped at 50M (evaluated); v2b stopped at ~38M; v1 L14 and the GDN LoRA control
dropped (they only matter if the v1 branch worked).

## Amendment 3 (2026-11-10 16:30 UTC, before any of these results): controls for v3m

Queued in `tpu/queues/chips.txt` (one job per free chip, `tpu/chip_worker.sh`):
- Parameter-matched LoRA on GDN at the same five layers {10,17,18,20,21} (rank 8 on q/k/v/o = 655k parameters, as
  v3m), same loss (copy targets ×10) and 10M tokens: is the gain extra capacity / code exposure?
- T reference matched to v3m: LoRA rank 8 at the same five layers, same loss, 10M tokens; plus the existing T + LoRA L17
  run at its 10M and 25M checkpoints. Gap closure is reported against T plain, T + LoRA (50M, all-token loss) and the
  matched T + LoRA, always all three.
- Placement: v3m at 5 random layers and at the 5 lowest-readout-share layers. To keep the backward depth comparable to
  the read-out set (starts at layer 10; layers below 8 do not fit on one chip), both are drawn from layers 8–23 outside
  the read-out set: random `random.Random(2027).sample([8,9,11,12,13,14,15,16,19,22,23], 5)` = {8,9,14,16,23};
  lowest mean max-head readout share (`retention.md`) = {9,11,13,16,23}. Prediction: the read-out set beats both
  (paired CI of the xfile first-id difference > 0).
- v3m 5-layer GDN on RepoBench xfile 344 and import-only 1147 (harm). WikiText perplexity is not run: with no
  cross-file block the v3m key set is empty, so the output equals the base model exactly (as for the training-free
  read-out).

## Results (2026-11-10 16:15 UTC; tables `results_tpu/branch_pilot.md`, `results_tpu/v3_models.md`)

CCEval 1857, change vs the same model's plain run through the same one-chip path, paired bootstrap 95% CI.
T plain 42.4; T + LoRA L17 (50M tokens, same data) 38.0: the training data itself lowers T on CCEval xfile.

| variant | model | tokens | xfile first-id | all ES |
|---|---|---|---|---|
| v1 branch L17 | GDN | 50M | −4.4 [−7.2, −1.9] | −0.8 [−1.5, −0.0] |
| v1 branch L23 | GDN | 50M | +0.8 [−0.8, +2.8] | −1.0 [−1.6, −0.4] |
| v2b (restricted, copy ×10) L17 | GDN | 25M | +3.9 [+0.3, +7.4] | −0.6 n.s. |
| v3m L17 | GDN | 10M | +7.7 [+4.7, +10.7] | +0.3 n.s. |
| v3m 5 read-out layers | GDN | 10M | +14.0 [+10.2, +18.2] (34.7; 81% of the gap to T + LoRA) | +1.1 [+0.4, +1.8] |
| v3m L17 | DN | 10M | +5.2 [+2.5, +8.3] | −0.4 n.s. |
| v3m L17 | fla-hub DN | 10M | +1.4 [0.0, +2.8] | −0.1 n.s. |

Pre-registered v1 prediction (L17 > L23): not met (L17 − L23 −5.2 [−8.0, −2.5]). v3 attention diagnostic (GDN L17,
50 xfile items, gold only to locate the name): head 2 puts 31% of its weight on the name (chance 3%), top key = name
in 48% of items; the other heads are near uniform. DN v3m L17 on RepoBench xfile: prefix +3.8 [+0.9, +6.7], first-id
+0.6 n.s., ES −0.1 n.s. (training-free read-out there: prefix −3.8, ES −1.4). v3m on five layers (`results_tpu/v3_5l.md`, 18:40 UTC):

| model | layers | xfile first-id | gap closed (T / T + LoRA 50M) | all ES | RepoBench xfile |
|---|---|---|---|---|---|
| GDN | {10,17,18,20,21} | +14.0 [+10.2, +18.2] (20.7 → 34.7) | 65% / 81% | +1.1 [+0.4, +1.8] | first-id +2.9 [+0.6, +5.2], prefix +7.8 [+4.4, +11.6], ES −0.2 n.s. |
| DN | Sol restore sets, fold-clean | +12.7 [+9.1, +16.5] (21.2 → 33.9) | 60% / 75% | +0.6 n.s. | first-id +1.7 [0.0, +3.8], prefix +3.2 n.s., ES +0.2 n.s. |
| fla-hub DN 1.3B | retention picks; h1 run only (half-0 items, n = 893) | +14.5 [+9.8, +19.7] (38.2 → 52.6; T 43.4) | above T | −0.2 n.s. | pending |

On DN and fla-hub DN, where the training-free read-out failed (+10.2 with ES −0.8; +2.5 n.s. with ES −4.8), the
learned read-out gives a large gain with no measurable harm. Controls (matched LoRA, matched T + LoRA, random and
low-share layers) are running.

### Controls and matched Transformer references (2026-11-10 23:20 UTC, `results_tpu/v3_controls.md`)

- GDN, same five layers, same data / loss / 10M tokens: parameter-matched LoRA +3.9 [+0.8, +6.9] (v3m − LoRA +10.2
  [+6.1, +14.3]); v3m at 5 random layers {8,9,14,16,23} +1.7 n.s.; at the 5 lowest-share layers {9,11,13,16,23} −0.3
  n.s. (v3m − each +12.4 / +14.3, CI > 0): the pre-registered placement prediction holds.
- Irrelevant block (swap): GDN −0.6 n.s., fla-hub DN +0.6 [0.0, +1.7]. Fake name in the block: the first identifier is
  the fake name for 9.1% → 23.4% (GDN) and 17.3% → 29.5% (fla-hub DN, half 0) of xfile items, plain → v3m.
- Transformer references (xfile first-id): the matched T + LoRA (rank 8 at five layers, 10M tokens, copy ×10) lifts
  T by +1.1 [−1.4, +3.9] (m-a-p, 42.4 → 43.5) and +6.3 [+3.9, +8.8] (fla-hub, 47.7 → 54.0), all ES flat; the all-token
  T + LoRA L17 lowers it (39.4 at 10M, 38.0 at 25M and 50M). Gap closed by v3m, reported against all three:

| model | T plain | T + LoRA L17 all-token 50M | T + LoRA matched (main) |
|---|---|---|---|
| GDN | 65% | 81% | 61% |
| DN | 60% | 75% | 57% |
| fla-hub DN 1.3B | above T (143%) | – | 81% |

  T plain comes from tf_eval and the LoRA references from the fix_eval CAD path with α 0; on GDN / DN the two paths
  differ by ≤ 0.4 on every metric (`plainpath.md`).

### GLA (2026-11-11 00:50 UTC)

v3m on GLA, fold-clean (m-a-p GLA: Sol picks {12,13,19,20,21} / {12,17,19,20,21}; fla-hub GLA 1.3B: retention picks
{11,13,14,15,17} / {13,14,15,16,17}), 10M tokens, copy ×10: xfile first-id +0.6 [0.0, +1.4] on both (2 items gained,
0 lost, of 363; the identical intervals are a coincidence: m-a-p GLA changes 498 predictions overall, fla-hub GLA 92),
all ES flat. No effect. GLA's keys are the most crowded of all models measured (read-out-layer mean key cosine 0.47 /
0.46), so its own query–key matching cannot single out the cached name even with the learned metric; the fla-hub DN
1.3B (0.38) still works. GLA also loses the name by decay rather than erasure, so the cache holds what was written but
the layer cannot address it.

### Harm, size curve, held-out 2.7B (2026-11-11 03:30 UTC)

- RepoBench import-only 1147 (name reachable in the in-file imports), v3m vs plain: GDN first-id +0.3 n.s., ES +0.4
  n.s.; DN (fold-clean) +0.0 / +0.1 n.s.; fla-hub DN (fold-clean) +0.7 / +0.2 n.s. No harm.
- Size curve (GDN, five layers, CCEval xfile first-id): 2M tokens +12.1 [+8.5, +16.0], 5M +13.5 [+9.6, +17.4], 10M
  +14.0 [+10.2, +18.2]; all ES positive at every point (+1.0 / +1.4 / +1.1). Most of the gain is reached by 2M tokens.
- fla-hub DN 2.7B (held out; the training-free read-out fails there, +0.8 n.s.): v3m on the retention-picked layers,
  fold-clean: xfile first-id +8.8 [+5.8, +12.1] (40.2 → 49.0; T 2.7B 52.6, 71% of the gap to T plain; against T plain only, not the main number until the
  matched T 2.7B + LoRA is in), all ES +0.1 n.s.

## Amendment 4 (2026-11-11 03:40 UTC, before the run): matched reference for fla-hub 2.7B

T 2.7B + LoRA matched to the 2.7B v3m: rank 8 on q/k/v/o at the five layers {11,14,15,19,20} (the h0 retention pick;
5 × 20,480 × 8 = 819,200 parameters vs v3m's 819,500), 10M tokens of the fla-hub data, copy targets ×10, then CCEval
xfile first-id and all ES. The 2.7B gap closure is reported against T plain and this matched reference, the latter as
the main number.

### Seeds, hybrid boundary, matched 2.7B reference (2026-11-11 06:30 UTC)

- Seeds (five layers, 10M tokens; CCEval xfile first-id / all ES): GDN seed 0 +14.0 / +1.1, seed 1 +12.9 [+9.4, +16.8]
  / +0.6 n.s., seed 2 +11.6 [+8.0, +15.4] / +1.0; DN (fold-clean) seed 0 +12.7 / +0.6 n.s., seed 1 +11.6 [+8.0, +15.2]
  / +0.1 n.s. Spread across seeds 2.4 points (GDN) and 1.1 (DN), every seed CI-clear above 0 with no ES loss.
- GDN 24-1 hybrid (its attention layer already retrieves the name; layers {8,16,18,20,22} from the retention rule):
  v3m xfile first-id −0.8 [−3.6, +1.9], all ES −0.2 n.s.: no effect, as expected (boundary).
- fla-hub 2.7B matched reference (amendment 4): T 2.7B + LoRA (rank 8, five layers, 10M tokens, copy ×10) lifts T by
  +4.1 [+1.4, +7.2] (52.6 → 56.7). Gap closed by v3m on fla-hub DN 2.7B: 71% vs T plain, **53% vs the matched
  reference (main number)**.

Summary of gap closure (main = matched T + LoRA): GDN 61%, DN 57%, fla-hub DN 1.3B 81%, fla-hub DN 2.7B 53%.
