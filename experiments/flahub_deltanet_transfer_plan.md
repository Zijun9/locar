# Cache read-out on the fla-hub SlimPajama DeltaNet 1.3B / 2.7B: plan and 1.3B result

Status. Run for 1.3B on 2026-11-09 (result below); 2.7B not run, by the rule agreed beforehand. The paper direction is analysis first, so this transfer is optional; it would show that the read-out follows from the mechanism in a second training-data group whose pretraining data contains code.

Why these models. Same tokenizer family and evaluation as the m-a-p group, a different training corpus (SlimPajama, about 4% GitHub), and a smaller but clear xfile gap: DeltaNet 1.3B −7.2 [−11.3, −3.0], 2.7B −8.5 [−12.7, −4.4] vs the group's Transformer (`results_tpu/buckets_flahub.md`). There are no Sol restore runs for them, so the layer set has to be chosen another way.

Choosing layers without restore runs. Retention attribution already exists for both models (`results_tpu/retention.md`): per item, per layer and head, the share of the call-position output read from the name's writes. Gold labels are used only to define the xfile items, as for the m-a-p models. Fold-clean selection on the md5 halves of the 363 xfile items:
1. On half A, rank layers by the mean max-head readout share among items the model gets right minus among items it gets wrong (the "right − wrong" column; it matched the restore sets for GLA, 4 of 5 layers). Take the top 5.
2. Score half B with half A's set, and vice versa. Items outside the 363 use either set by md5 parity, since they never informed a pick.
3. Sanity check, gold-free: the chosen layers should also rank high on the mean readout share over all items. If the two rankings disagree badly, report both.
As a check on the rule, apply the same procedure to m-a-p GDN and DeltaNet and compare with their restore sets: GDN {10,17,18,20,21}, DeltaNet {13,15,16,17,18} / {14,15,16,17,18}.

Runs.

| step | what | where | time |
|---|---|---|---|
| 1 | layer ranking from the existing retention files (both models, both halves) and the m-a-p check | CPU, minutes | 0.5 h incl. writing |
| 2 | gate shares (`run_gate.py`) for the two models, needed for the vwbb budget | CPU, one at a time | about 1.5 h each |
| 3 | same-path plain (τ 2) and read-out with each half's set, 1857 items, generation | TPU, 3 jobs per model | about 0.5 h per job at 1.3B, 1 h at 2.7B, so about 4.5 h |
| 4 | analysis with the same tables as `cache_readout.md` (xfile / infile / absent, first-id and ES, CIs) | CPU | 0.5 h |

Total about 8 to 9 h of wall time, most of it TPU. Settings (τ 0.5, vwbb, m 64, first-identifier window) are the GDN ones, with no re-pick.

What would count. A CI-clear xfile first-id gain with all-items ES no worse than −1, on at least the 1.3B model. If the readout-share layer rule reproduces the m-a-p restore sets, that is itself a result for the paper: the localization can be found from the attribution alone.

## Result, 1.3B (2026-11-09)

The layer rule passed the pre-registered check on m-a-p GDN and DeltaNet (`results_tpu/flahub_gate.md`), so the 1.3B runs started automatically. Picks from its retention on md5 halves: {11,15,16,17,19} / {11,14,15,17,19}. Uncapped cache, GDN settings, same-path plain, 1857 items (`results_tpu/p1_flahub.md`):

| bucket | first-id | ES |
|---|---|---|
| xfile (363) | +2.5 [−1.9, +6.9] | −1.8 [−4.0, +0.5] |
| infile (204) | −15.2 [−22.1, −8.3] | −6.5 [−9.5, −3.5] |
| absent (1290) | −4.3 [−5.5, −3.1] | −5.4 [−6.5, −4.4] |
| all (1857) | −4.1 [−5.7, −2.7] | −4.8 [−5.7, −4.0] |

No CI-clear xfile gain and a large cost everywhere else, so the 2.7B runs were not queued. The plain model is much stronger here than m-a-p DeltaNet (xfile first-id 39.7 vs 21.5), so there is less to recover. The configurations match except the number of heads (16 heads of 128 dims vs 8 of 256), so the τ = 0.5 gate and the per-head budget transferred from GDN may be miscalibrated for this model. Not investigated further; reported as a negative transfer result.

## τ and budget, two-fold within fla-hub, and gate firing (2026-11-09)

τ ∈ {0.5, 0.6, 0.7} × m ∈ {64, 32}, layers from the retention rule, setting picked by strict two-fold on md5 halves within fla-hub (`results_tpu/p1_flahub_twofold.md`). Each setting on all items: xfile first-id between −1.9 and +2.5, none CI-clear; all ES between −2.0 and −4.8, all CI-clear negative. Two-fold pick (τ 0.7 with m 32 / 64): xfile first-id −1.1 [−4.4, +1.9], all ES −2.4 [−3.1, −1.7].

The gate fires far more on fla-hub than on m-a-p DeltaNet: a gated write in 98% of the read-out layer-steps at τ 0.5 (m-a-p DeltaNet: 24%), and still 77 to 81% at τ 0.7, in every bucket. Over-firing explains the side costs; raising τ reduces them but does not produce a gain. The cos gate that separates useful entries in the m-a-p models does not separate them here (fla-hub keys and queries are much more aligned at 128 dimensions per head), so the read-out as defined does not transfer to this model. Reported as a negative result with this diagnosis.
