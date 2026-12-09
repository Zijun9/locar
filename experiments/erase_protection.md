# Erase protection on structural tokens

Question. Retention attribution says the name is erased mostly while the model reads newline, keyword and whitespace tokens in a few layers. If those updates are weakened, does the name survive?

Design (`tpu/tf_eval.py --protect`). At the restore layers, on tokens of the chosen types after the cross-file block and before the call, scale the update: version 1 multiplies β (GDN, DN) or the decay gk (GLA) by s; version 2 (GDN, DN) scales only the erase term, a(I − s β k kᵀ) S + β k vᵀ, so the token's own write is kept. s ∈ {0, 0.25, 0.5}, picked by strict two-fold over all items. Teacher-forced prefix, all CCEval items.

Status. Done (v1 2026-11-07, v2 2026-11-08).

Results (two-fold pick, change vs the official prompt).

| model | version | xfile prefix | all items prefix |
|---|---|---|---|
| GDN | v1 | +1.9 [+0.0, +4.1] | +0.8 [+0.2, +1.5] |
| DeltaNet | v1 | −1.1 [−2.8, +0.3] | −0.9 [−1.6, −0.3] |
| GLA | v1 | +0.8 [+0.0, +1.9] | −0.1 [−0.4, +0.3] |
| GDN | v2 | −0.6 [−2.8, +1.9] | +0.3 [−0.5, +1.1] |
| DeltaNet | v2 | +0.3 [−0.6, +1.4] | −0.1 [−0.4, +0.2] |

Files: `results_tpu/b3.md`, `results_tpu/b3erase.md`.

What it decided. Weakening the erasure by token type does not bring the name back. The erase step removes the name direction together with whatever else that token overwrites, and a type-level rule cannot target the name. The fix has to put the name back explicitly (cache read-out) or contrast it out (CAD).
