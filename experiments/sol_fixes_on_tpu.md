# Refresh, CAD and their combination (Sol fixes, reproduced on the TPU)

Question. Do the two inference-time fixes found on Sol reproduce on the TPU port, and what do they cost on the other buckets?

Design (`tpu/fix_eval.py --mode refresh|cad|combo`, token-identical to the Sol scripts on CPU, `tpu/test_fix_eval.py`).
- refresh: at the restore layers, the state after the prompt minus its last token is mixed with the state right after the cross-file block, S ← (1 − b) S_end + b S_block. The last prompt token and the first identifier are decoded from the mixed state; the rest of the line from the unmixed state.
- CAD (context-aware decoding, arXiv 2305.14739), name-only: while the first identifier is generated, score (1 + a) log p(· | prompt) − a log p(· | in-file part only).
- combo: both, with the CAD contrast taken against the refreshed stream.
Settings are Sol's two-fold picks: each CAD half (`sol_gpu/results/fixes/cad_dev_ids.txt`, `cad_test_ids.txt`) uses b, a and the layer set picked on the other half. Generation, 1857 CCEval items with a cross-file block.

Status. Done for GDN, DeltaNet, GLA (2026-11-07) and the Transformer (CAD only, 2026-11-08).

Results (change vs plain, paired 95% CI). GDN and DeltaNet combo are against the same-path plain (`results_tpu/plainpath.md`); the other cells are against the tf_eval plain run, which agrees with the same-path plain to within 0.4 points.

| model | xfile first-id, refresh | xfile first-id, CAD | xfile first-id, combo | xfile ES, combo | all-items ES, combo |
|---|---|---|---|---|---|
| GDN | +4.7 [+2.5, +6.9] | +7.4 [+4.4, +10.7] | +13.8 [+9.9, +17.6] | +4.5 | −0.2 [−0.8, +0.4] |
| DeltaNet | +6.1 [+3.3, +9.1] | +7.7 [+4.4, +11.0] | +15.7 [+11.0, +20.7] | +4.2 | −1.3 [−2.0, −0.6] |
| GLA | +8.0 [+5.0, +11.3] | +5.0 [+2.2, +8.0] | +11.6 [+7.2, +16.3] | +2.1 | −1.7 [−2.4, −0.9] |

GDN combo +13.8 reproduces Sol's +14.6 [+10.7, +18.5]. Transformer + CAD (α 0.5 / 0.25 by two-fold) reaches 46.8 xfile first-id against 42.4 plain. On RepoBench rbxfile (344, held out) the TPU combo gives GDN generation first-id +2.9 [+0.6, +5.2]; Sol's teacher-forced combo there is +12.5 prefix (GDN), +10.5 (DN).

Files: `results_tpu/fix.md`, `results_tpu/plainpath.md`, `results_tpu/p1_checks_gdn.md` (Transformer levels), `results_tpu/rb_more.md`.

What it decided. combo is the robust baseline: it helps all three linear models on both benchmarks, at a cost of about 1 to 2 ES points on the side buckets. The cache read-out is compared against it.
