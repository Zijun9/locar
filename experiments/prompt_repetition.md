# Prompt repetition and snippet placement

Question. If the cross-file names are placed close to the line being completed, does the gap close? This tests the distance explanation directly and is the simplest possible fix (prompt only, no change to the model).

Design (`tpu/tf_eval.py --placement`).
- near: the cross-file block moved from the top of the prompt to just before the current function.
- repeat: one comment line inserted right before the line to complete, listing the identifiers of the cross-file block (`# gen_begin_reuse settings ...`).
- repeat_filt: the same line, but only identifiers that are plausible continuations of the text before the cursor (for `generator.` only names seen after `generator.` in the block), at most 20.
- trim: control that removes the same in-file tokens repeat removes to make room, without inserting a line.
- Gated variants use the repeated prompt only where a gold-free signal fires: the block readout share at the last prompt token (`tpu/run_gate.py`) or the plain model's own top-1 log-prob there. Threshold and direction are picked by strict two-fold.

Status. Done (2026-11-06/07) for the m-a-p group and fla-hub 1.3B.

Results (CCEval Python, change vs the official prompt, paired 95% CI).

| model | xfile prefix, near | xfile prefix, repeat | infile prefix, repeat | absent prefix, repeat |
|---|---|---|---|---|
| Transformer | −3.9 [−8.5, +1.1] | +2.2 [−1.4, +6.1] | −9.3 [−15.7, −3.4] | −3.7 [−5.1, −2.4] |
| GLA | +15.2 [+9.9, +20.7] | +22.6 [+17.1, +28.1] | −9.3 [−15.7, −2.9] | −4.0 [−5.3, −2.5] |
| DeltaNet | +1.1 [−3.9, +6.3] | +8.8 [+4.1, +13.5] | −6.9 [−12.7, −1.0] | −3.5 [−5.0, −2.0] |
| GDN | +3.0 [−1.9, +8.0] | +10.7 [+6.3, +15.4] | −7.4 [−13.2, −1.5] | −2.9 [−4.2, −1.5] |

With generation, repeat costs 5 to 7 ES points over all items; trim alone costs −0.1 to −0.2 ES, so the inserted line causes the loss. repeat_filt keeps most of the gain (xfile first-id +10.7 GDN, +11.6 DN, +14.9 GLA) and costs 2.7 to 3.5 ES. The best gold-free gates bring the net over all items to about +1 prefix point (GDN readout gate with repeat_filt +1.1, DN top-1 gate with repeat +1.0, GLA repeat_filt +2.4).

Files: `results_tpu/buckets_map.md` (placement table and gap under each layout), `results_tpu/gate_readout_*.md`, `results_tpu/gate_top1_*.md`, `results_tpu/fix.md` (repeat_filt generation column).

What it decided. Distance matters (the gap under repeat drops from −17.4 to −8.8 for GDN), but editing the prompt harms the other buckets and gating cannot separate the cases well enough. The work moved to fixes inside the model.
