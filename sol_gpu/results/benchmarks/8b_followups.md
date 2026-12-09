## NVIDIA 8B group follow-ups (scripts/run_8b.sh, finished 2026-10-18; tables written 2026-10-25)

Same-data group only (8B Transformer, Mamba-2, Mamba-2-Hybrid; 3.5T tokens incl. code): compare within this group, never against the m-a-p 1.3B models.
Prefix metric (first name token given). Cells: accuracy, and change vs the plain model (a=0) with paired bootstrap 95% CI.
CAD: contrast strength a=0.5 is the primary setting (the one used for the 1.3B models); a=0.25 is shown as a secondary check. Picks were not tuned on the 8B models.
Raw outputs: results/bench_fix/nv_*_cad.jsonl, nv_*_rbcad_{xfile,raw}.jsonl; results/bench_mech/nv_transformer_rbdecay4096.jsonl, nv_mamba2_rawdecay_rb.jsonl, nv_mamba2_swap_rb.jsonl.

### CAD scoring, CrossCodeEval (fixes/cad_pilot.py)

| model | location | n | a=0 | a=0.5 (primary) | a=0.25 |
|---|---|---|---|---|---|
| 8B Transformer | name only in cross-file context | 358 | 93.9 | 94.7 (+0.8 [−0.8, +2.8]) | 95.5 (+1.7 [+0.6, +3.4]) |
| 8B Transformer | name in the in-file prompt | 194 | 91.8 | 89.2 (−2.6 [−5.7, 0.0]) | 90.2 (−1.5 [−4.1, +0.5]) |
| 8B Transformer | name not in the prompt | 1241 | 35.8 | 35.1 (−0.6 [−1.6, +0.2]) | 35.4 (−0.4 [−1.1, +0.3]) |
| 8B Mamba-2 | name only in cross-file context | 358 | 89.9 | 91.6 (+1.7 [−0.3, +3.6]) | 91.6 (+1.7 [+0.6, +3.1]) |
| 8B Mamba-2 | name in the in-file prompt | 194 | 87.6 | 86.1 (−1.5 [−3.6, 0.0]) | 86.6 (−1.0 [−2.6, 0.0]) |
| 8B Mamba-2 | name not in the prompt | 1241 | 35.8 | 33.8 (−1.9 [−3.1, −0.8]) | 34.6 (−1.1 [−1.9, −0.2]) |
| 8B hybrid | name only in cross-file context | 358 | 92.5 | 94.1 (+1.7 [0.0, +3.4]) | 93.9 (+1.4 [0.0, +2.8]) |
| 8B hybrid | name in the in-file prompt | 194 | 88.7 | 86.6 (−2.1 [−4.6, 0.0]) | 87.6 (−1.0 [−3.1, +1.0]) |
| 8B hybrid | name not in the prompt | 1241 | 37.5 | 35.9 (−1.6 [−2.7, −0.5]) | 36.6 (−0.9 [−1.8, −0.1]) |

a ≥ 1 hurts in-file and absent names for all three (a=1: −5 to −6 in-file; a=2: −13 to −14 in-file).

### CAD scoring, RepoBench (fixes/rb_cad.py, teacher-forced as in benchmarks/rb_xfile.py)

| model | set | n | a=0 | a=0.5 (primary) | a=0.25 |
|---|---|---|---|---|---|
| 8B Transformer | cross-file-only | 396 | 87.1 | 89.4 (+2.3 [0.0, +4.8]) | 90.2 (+3.0 [+1.0, +5.3]) |
| 8B Mamba-2 | cross-file-only | 396 | 82.1 | 84.6 (+2.5 [0.0, +5.1]) | 84.3 (+2.3 [+0.5, +4.0]) |
| 8B hybrid | cross-file-only | 396 | 86.9 | 87.4 (+0.5 [−1.5, +2.8]) | 87.4 (+0.5 [−1.3, +2.3]) |
| 8B Transformer | raw (name also in-file) | 1621 | 97.8 | 96.9 (−0.9 [−1.4, −0.4]) | 97.5 (−0.3 [−0.7, 0.0]) |
| 8B Mamba-2 | raw | 1621 | 95.9 | 93.2 (−2.7 [−3.6, −1.9]) | 94.4 (−1.5 [−2.2, −0.9]) |
| 8B hybrid | raw | 1621 | 97.5 | 96.5 (−1.0 [−1.5, −0.5]) | 97.2 (−0.4 [−0.8, 0.0]) |

Reading: CAD gives the 8B Transformer and Mamba-2 about the same small gain on cross-file names (+1 to +3), so there is no "helps the linear model more" effect at 8B; it costs Mamba-2 the most on names that are also in-file.

### Decay vs overwrite, RepoBench cross-file-only (mechanism/rb_decay.py, mechanism/raw_decay_mamba.py)

| model | n | metric | natural | intervention |
|---|---|---|---|---|
| 8B Transformer | 395 | prefix | 87.3 | span removed 85.3 (−2.0 [−5.8, +1.8]) |
| 8B Transformer | 395 | full | 57.5 | span removed 42.3 (−15.2 [−20.3, −10.1]) |
| 8B Mamba-2 | 395 | prefix | 82.0 | decay-only 74.9 (−7.1 [−11.4, −2.3]); t0 85.1 (t0 − decay-only +10.1 [+6.6, +13.9]) |
| 8B Mamba-2 | 395 | full | 47.1 | decay-only 37.7 (−9.4 [−14.2, −4.1]); t0 41.3 (t0 − decay-only +3.5 [−0.8, +7.8]) |

Reading: as on CrossCodeEval, removing the span's writes hurts Mamba-2 8B (the span helps; decay alone costs ~7). Unlike the 1.3B Transformer (+13.4 with the span removed), the 8B Transformer does not gain from removing the span.

### Mamba-2 8B state restore, RepoBench cross-file-only (mechanism/raw_swap_mamba.py --bench repobench)

71 examples wrong as is (layers from 0, 56 layers). Rescued (real donor) vs control (dummy-name donor):

| restored | all | L0-7 | L8-15 | L16-23 | L24-31 | L32-39 | L40-47 | L48-55 |
|---|---|---|---|---|---|---|---|---|
| rescued | 35 | 9 | 14 | 13 | 18 | 11 | 4 | 1 |
| control | 7 | 6 | 4 | 7 | 10 | 6 | 2 | 0 |

Best single layers (net = real − control): L38 +7, L13 +6, L31/L16/L11 +4. No localized layer set; replicates the CrossCodeEval result (spread over L8-31).
