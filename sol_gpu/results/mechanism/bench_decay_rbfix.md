## Decay vs overwrite on unmodified CrossCodeEval (name only in the cross-file context)

Span = text between the end of the context chunk naming the target and the call line. decay_only = drop what the span wrote, keep the gates' decay; no_decay = gates forced open over the span. Cells: accuracy (change vs natural [paired 95% CI]).

| model | n | metric | natural | decay_only | no_decay |
|---|---|---|---|---|---|
| gla | 363 | prefix | 34.7 | 43.8 (+9.1 [+3.0, +15.2]) | 1.4 (-33.3 [-38.0, -28.4]) |
| gla | 363 | full | 9.9 | 9.6 (-0.3 [-4.1, +3.3]) | 0.0 (-9.9 [-12.9, -6.9]) |
| gdn | 363 | prefix | 60.1 | 75.8 (+15.7 [+9.9, +21.5]) | 41.3 (-18.7 [-24.2, -13.2]) |
| gdn | 363 | full | 21.5 | 43.0 (+21.5 [+16.3, +26.7]) | 9.6 (-11.8 [-16.0, -7.4]) |

## Fix transfer to RepoBench cross-file-only (teacher-forced; picks from CrossCodeEval, no tuning)

| model | n | metric | plain | refresh | CAD | combo | combo − CAD |
|---|---|---|---|---|---|---|---|
| gdn | 344 | full | 6.7 | 7.8 (+1.2 [+0.0, +2.6]) | 9.0 (+2.3 [+0.6, +4.4]) | 11.6 (+4.9 [+2.3, +7.8]) | +2.6 [+0.6, +4.7] |
| gdn | 344 | prefix | 49.4 | 56.1 (+6.7 [+3.8, +9.9]) | 53.2 (+3.8 [+1.7, +6.4]) | 61.9 (+12.5 [+8.7, +16.3]) | +8.7 [+5.5, +11.9] |
| gla | 344 | full | 2.9 | 4.7 (+1.7 [+0.0, +3.5]) | 4.1 (+1.2 [-0.6, +2.9]) | 7.0 (+4.1 [+1.5, +6.7]) | +2.9 [+0.9, +4.9] |
| gla | 344 | prefix | 32.3 | 39.5 (+7.3 [+4.1, +10.8]) | 35.5 (+3.2 [+0.3, +6.1]) | 45.3 (+13.1 [+8.4, +17.7]) | +9.9 [+5.8, +14.0] |
| deltanet | 344 | full | 6.7 | 7.0 (+0.3 [-0.9, +1.5]) | 9.9 (+3.2 [+0.9, +5.8]) | 12.8 (+6.1 [+2.9, +9.3]) | +2.9 [+0.3, +5.5] |
| deltanet | 344 | prefix | 51.2 | 54.1 (+2.9 [+0.6, +5.5]) | 55.2 (+4.1 [+1.2, +7.0]) | 61.9 (+10.8 [+7.0, +14.5]) | +6.7 [+3.5, +9.9] |

## Mamba-2 8B decay-only (dt couples decay and write, so no_decay is not separable)

| model | n | metric | natural | decay_only (vs natural) | t0: call right after the chunk |
|---|---|---|---|---|---|
| Mamba-2 8B | 358 | prefix | 89.9 | 81.8 (-8.1 [-12.0, -4.2]) | 87.7 (t0 − decay_only +5.9 [+2.2, +9.5]) |
| Mamba-2 8B | 358 | full | 70.1 | 58.4 (-11.7 [-17.0, -6.4]) | 63.7 (t0 − decay_only +5.3 [+0.3, +10.1]) |

8B Transformer reference on the same 358 (no recurrent state): prefix natural 93.9, t0 89.7 (t0 − natural −4.2 [−7.8, −0.6]); full natural 76.0, t0 66.2 (−9.8 [−15.1, −4.2]). So at 8B moving the call next to the chunk hurts the Transformer too: the in-file code itself helps.
Mamba-2 8B per-example agreement decay_only vs t0: prefix 313 / 358 (281 both right, 12 decay_only only, 33 t0 only); full 277 / 358 (178 both right, 31 / 50). Mamba-2 natural − t0: prefix +2.2 [−2.0, +6.1], full +6.4 [+0.6, +12.0].

## Mamba-2 8B single-layer state restore (descriptive; 36 wrong CCEval cross-file-only examples; layers from 0, 56 layers)

Rescued / 36, real donor vs dummy-name control: all layers 22 vs 3; blocks of 8: L0–7 8 vs 5, L8–15 12 vs 3, L16–23 11 vs 6, L24–31 11 vs 4, L32–39 2 vs 0, L40–47 1 vs 1, L48–55 0 vs 0. Best single layers (real − control): L11 5−1, L8 3−1, L13 3−1, L14 3−1, L16 4−2, L26 3−1, L31 3−1. In this group no small set of layers stands out (n 36, descriptive); the rescues sit in layers 8–31.
