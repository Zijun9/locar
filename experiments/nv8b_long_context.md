# NVIDIA 8B group at 4k context: does the cross-file name gap grow with distance? (pre-registration)

Written 2026-11-10 23:00 UTC, before any run in this setting. Evaluation only (no training, no fix).

## Why

At ≤ 2k tokens the 8B gap is small (CCEval xfile prefix, vs the 8B Transformer 93.9: Mamba-2 −3.9 [−6.7, −1.1],
hybrid −1.4 n.s.), so the paper cannot yet say the problem matters beyond 1.3B. Two earlier hints that it grows with
distance: on CCEval at 2k, Mamba-2 is −9.2 [−15.3, −3.1] in the longest-distance bucket (Sol,
`sol_gpu/results/benchmarks/bench_followup.md`); on RepoBench cross-file-only (Sol, 4096-token prompts,
`sol_gpu/results/benchmarks/bench_rbxfile.md`) Mamba-2 is −7.2 [−11.7, −2.7] in its long-distance column. This run is the
CCEval counterpart at the models' trained length (4k), which has not been run: CCEval was only run at 2048.

## Setting (fixed now)

- Models (same 3.5T-token data; compared only within this group): nv_transformer, nv_mamba2, nv_hybrid.
- CCEval Python, official prompt construction (`bench_eval.cceval_items`), max_len 4096 instead of 2048: the cross-file
  block keeps its 512-token budget, the in-file part is left-truncated to the remaining budget, so names sit further
  from the call where the file is long. Items: xfile (name only in the cross-file block) under the 4k prompt, the same
  item set for all three models (tokenizers differ: an item enters only if it is xfile for all three).
- Metrics: teacher-forced prefix (as before) and generation first-id (greedy). Distance = tokens from the name's last
  occurrence in the block to the call (`d_last`), buckets < 1024 / 1024–2047 / ≥ 2048. Per item, recorded: whether the
  in-file part was truncated at 4096 and at 2048 (gold always kept: the target line is the end of the prompt).
- Statistics: paired bootstrap 95% CI of Mamba-2 − T and hybrid − T, overall and per bucket.

## Prediction and reading rule

- Prediction: Mamba-2 − T on xfile prefix becomes more negative with distance; in the ≥ 2048 bucket it is below −5
  with the CI upper bound below 0; the hybrid stays within 2 points of T in every bucket.
- If Mamba-2 − T in the ≥ 2048 bucket has a CI upper bound below −5: the problem matters at 8B at long range (paper
  claims it). If the CI includes −2 or higher: the paper scopes the gap claim to ~1B models and short-to-medium range.
  In between: reported as a moderate effect.
- Too few items in a bucket (< 40): that bucket is reported without a conclusion.

## Results (2026-11-11 03:30 UTC, teacher-forced prefix; generation pending; `results_tpu/nv8b_4k.md`)

355 items are xfile for all three models at 4k. Mamba-2 − T (T prefix 93.2): all −3.7 [−6.2, −1.1]; < 1024 tokens
(227) −0.9 n.s.; 1024–2047 (98) −8.2 [−14.3, −2.0]; ≥ 2048 (30) −10.0 [−23.3, 0.0]. Hybrid − T within ±2 and n.s. in
every bucket. Same items at 2k: Mamba-2 − T −4.5 [−7.6, −1.7].

Reading by the pre-registered rule: the ≥ 2048 bucket has only 30 items (< 40), so no conclusion there. CCEval files
are mostly short, so raising the budget to 4k moved few names beyond 2k tokens. The gap does grow with distance
(−0.9 below 1k, −8.2 at 1–2k) while the hybrid stays at T: the 8B evidence supports a distance-dependent gap, but a
benchmark with longer repositories is needed to test the ≥ 2k range.

### Side by side with RepoBench at 4096 (Sol, `sol_gpu/results/benchmarks/bench_rbxfile.md`; cross-file-only, n = 396)

| benchmark | distance | n | Mamba-2 − T | hybrid − T |
|---|---|---|---|---|
| CCEval 4k (this run) | < 1024 | 227 | −0.9 n.s. | +0.4 n.s. |
| CCEval 4k (this run) | 1024–2047 | 98 | −8.2 [−14.3, −2.0] | −2.0 n.s. |
| CCEval 4k (this run) | ≥ 2048 | 30 | −10.0 [−23.3, 0.0], no conclusion (n < 40) | 0.0 n.s. |
| RepoBench 4096 (Sol) | < 1024 | 174 | −2.3 [−5.7, +1.1] | +1.7 n.s. |
| RepoBench 4096 (Sol) | ≥ 1024 | 222 | −7.2 [−11.7, −2.7] | −1.8 n.s. |

Both benchmarks show the same pattern at 8B: no measurable gap below 1k tokens and a 7–8 point gap beyond 1k for
Mamba-2, none for the hybrid. The 8B models are trained at 4k, so no longer setting is run.

Generation first-id (same 355 items; T 69.6): Mamba-2 − T −4.2 [−8.2, −0.3] overall; < 1024 −0.9 n.s.; 1024–2047
−9.2 [−16.3, −2.0]; ≥ 2048 −13.3 [−26.7, −3.3] (n = 30, no conclusion by the rule). Hybrid − T n.s. in every bucket.
