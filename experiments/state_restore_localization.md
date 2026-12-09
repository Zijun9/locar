# State-restore localization: which layers lose the name (Sol phase)

Question. If the recurrent state of some layers is put back to what it was right after the name was written, does the model copy the name again, and which layers matter?

Design. On CCEval xfile items that the model gets wrong, run the prompt up to the end of the name's last cross-file mention, save each linear layer's state, run on to the start of the line, then replace the state of a chosen set of layers with the saved one and score the name (prefix metric). Control: the same with a donor prompt where the name is replaced by a dummy string, so the restored state contains no name. Net rescue = rescue with the real state minus rescue with the control. Layer sets are picked by single-layer net rescue on half A of the wrong items (even index in the raw_swap file order) and scored on half B, and vice versa (`mechanism/raw_swap.py`, `mechanism/analyze_joint.py`). Layers are numbered from 0.

Status. Done on Sol (October 2026). The halves were reconstructed exactly on the TPU (`tpu/sol_halves.py`, 363 items; per-half wrong counts match Sol).

Results (net rescue among wrong items, in %; every number is from `sol_gpu/results/mechanism/bench_joint.md`):

| model | wrong items | five-layer set picked on A / on B | five-layer set, scored on the other half (on B / on A) [95% CI] | five-layer set, both halves pooled | all linear layers [95% CI] | 20 random 5-layer sets (median / max) |
|---|---|---|---|---|---|---|
| GDN | 146 | {10,17,18,20,21} on both halves | +53.7 [+41.8, +65.7] / +59.5 [+48.1, +69.6] | 56.8 | +54.1 [+45.9, +62.3] | 26.7 / 40.4 |
| DeltaNet | 147 | {13,15,16,17,18} / {14,15,16,17,18} | +52.8 [+41.7, +63.9] / +48.0 [+37.3, +60.0] | 50.3 | +50.3 [+42.2, +58.5] | 15.0 / 45.6 |
| GLA | 237 | {12,13,19,20,21} / {12,17,19,20,21} | +53.9 [+44.3, +62.6] / +59.0 [+50.8, +68.0] | 56.5 | +58.2 [+51.5, +65.4] | 7.6 / 42.6 |

How to read it. The pooled column is the item-weighted mean of the two split-half scores (GDN: 67 items scored on B, 79 on A). The five-layer set rescues about as many wrong items as restoring every linear layer: GDN 56.8 against 54.1, DeltaNet 50.3 against 50.3, GLA 56.5 against 58.2; each pooled value lies inside the all-layer interval. The chosen sets beat all 20 random 5-layer sets for every model.

Single layers (GDN, `sol_gpu/results/mechanism/bench_swap.md`): layer 17 +24.7, 20 +17.8, 18 +14.4, 10 +8.9, 21 +6.2, 22 +3.4, 14 +2.1, every other layer below 1.5. The "all" row of that file comes from the separate single-layer run and differs from the joint run above by up to 1.4 points (GDN +52.7, DeltaNet +49.7, GLA +58.5; GLA has 236 wrong items there).

Files: `sol_gpu/results/mechanism/bench_joint.md`, `sol_gpu/results/mechanism/bench_swap.md`, `results_tpu/sol_halves.json`.

What it decided. Five layers carry most of the recoverable name. These sets are the layers where the cache read-out and refresh act. Because the sets were picked with gold labels, every later use is fold-clean: items of one half use the set picked on the other half (`results_tpu/p1_foldclean.md`).
