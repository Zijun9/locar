# m-a-p 1.3B (same 100B FineWeb-Edu tokens)

600 examples, same for every model
cells: gap = acc(with def) − acc(def removed), in points ± paired standard error; raw accuracy in brackets

## metric = prefix

### Table 1: RepoBench's own layout (examples whose prompt fits in 2040 tokens, no name leak in the baseline)

| model | n | gap | acc | no-def | mean log p(name) | no-def log p |
|---|---|---|---|---|---|---|
| Transformer | 68 | +47.1 ± 6.1 | 60.3 | 13.2 | -7.66 | -14.92 |
| GLA | 68 | +19.1 ± 4.8 | 32.4 | 13.2 | -10.18 | -14.96 |
| DeltaNet | 68 | +35.3 ± 5.8 | 48.5 | 13.2 | -7.85 | -14.91 |
| GDN | 68 | +32.4 ± 5.7 | 48.5 | 16.2 | -7.83 | -14.40 |
| GDN hybrid 3:1 | 68 | +44.1 ± 6.1 | 58.8 | 14.7 | -7.55 | -14.47 |
| GDN hybrid 12:1 | 68 | +44.1 ± 6.1 | 57.4 | 13.2 | -7.49 | -14.52 |

### Table 2: number of intervening definitions (all prompts <= 2040 tokens)

| model | 0 defs | 4 defs | 8 defs | 16 defs | 32 defs | 32 comments | eff. distance [95% CI] |
|---|---|---|---|---|---|---|---|
| Transformer | +63.3 ± 2.0 (79) | +57.7 ± 2.0 (74) | +56.0 ± 2.0 (72) | +50.7 ± 2.0 (68) | +45.2 ± 2.0 (60) | +58.0 ± 2.0 (73) | >32 [>32, >32] |
| GLA | +48.7 ± 2.0 (63) | +36.0 ± 2.0 (51) | +27.2 ± 1.8 (42) | +16.2 ± 1.6 (31) | +6.7 ± 1.1 (21) | +8.7 ± 1.2 (23) | 10.1 [7.9, 12.0] |
| DeltaNet | +57.7 ± 2.0 (72) | +49.7 ± 2.0 (65) | +44.0 ± 2.1 (59) | +32.2 ± 1.9 (47) | +20.8 ± 1.7 (36) | +24.5 ± 1.8 (38) | 20.7 [15.8, 24.7] |
| GDN | +55.3 ± 2.0 (70) | +45.3 ± 2.0 (62) | +40.0 ± 2.0 (56) | +33.7 ± 2.0 (50) | +26.7 ± 1.9 (42) | +29.5 ± 1.9 (44) | 29.7 [22.8, >32] |
| GDN hybrid 3:1 | +61.7 ± 2.0 (79) | +56.8 ± 2.0 (74) | +52.0 ± 2.1 (70) | +46.7 ± 2.1 (64) | +40.7 ± 2.0 (58) | +49.2 ± 2.1 (66) | >32 [>32, >32] |
| GDN hybrid 12:1 | +61.5 ± 2.0 (78) | +58.5 ± 2.0 (75) | +53.5 ± 2.1 (70) | +49.7 ± 2.0 (65) | +43.2 ± 2.0 (58) | +47.5 ± 2.0 (64) | >32 [>32, >32] |

### Table 2b: drop from 0 to K defs, compared with Transformer (paired bootstrap, 95% CI)

drop = gap(0 defs) − gap(K defs); retained = gap(K defs) / gap(0 defs), i.e. relative to each model's own headroom above its no-def baseline.

| model | K | drop | drop − reference's drop [CI] | retained | retained − reference's [CI] |
|---|---|---|---|---|---|
| GLA | 8 | +21.5 | +14.2 [+9.5, +18.7] | 0.56 | -0.33 [-0.40, -0.25] |
| GLA | 16 | +32.5 | +19.8 [+14.8, +24.8] | 0.33 | -0.47 [-0.54, -0.40] |
| GLA | 32 | +42.0 | +23.8 [+18.8, +28.8] | 0.14 | -0.58 [-0.64, -0.51] |
| DeltaNet | 8 | +13.7 | +6.3 [+1.8, +11.0] | 0.76 | -0.12 [-0.19, -0.05] |
| DeltaNet | 16 | +25.5 | +12.8 [+8.2, +17.8] | 0.56 | -0.24 [-0.32, -0.17] |
| DeltaNet | 32 | +36.8 | +18.7 [+13.7, +23.8] | 0.36 | -0.35 [-0.42, -0.28] |
| GDN | 8 | +15.3 | +8.0 [+3.8, +12.2] | 0.72 | -0.16 [-0.23, -0.10] |
| GDN | 16 | +21.7 | +9.0 [+4.7, +13.3] | 0.61 | -0.19 [-0.25, -0.12] |
| GDN | 32 | +28.7 | +10.5 [+5.7, +15.7] | 0.48 | -0.23 [-0.30, -0.16] |
| GDN hybrid 3:1 | 8 | +9.7 | +2.3 [-1.7, +6.2] | 0.84 | -0.04 [-0.10, +0.02] |
| GDN hybrid 3:1 | 16 | +15.0 | +2.3 [-2.5, +7.5] | 0.76 | -0.04 [-0.12, +0.03] |
| GDN hybrid 3:1 | 32 | +21.0 | +2.8 [-1.7, +7.3] | 0.66 | -0.05 [-0.12, +0.01] |
| GDN hybrid 12:1 | 8 | +8.0 | +0.7 [-3.3, +5.0] | 0.87 | -0.01 [-0.08, +0.05] |
| GDN hybrid 12:1 | 16 | +11.8 | -0.8 [-5.2, +3.3] | 0.81 | +0.01 [-0.05, +0.07] |
| GDN hybrid 12:1 | 32 | +18.3 | +0.2 [-5.0, +5.0] | 0.70 | -0.01 [-0.09, +0.06] |

### Table 3: look-alike names among the 16 intervening definitions

Change vs the same 16-def prompt without look-alikes (negative = look-alikes hurt). Confusion = among prefix-wrong 3-look-alike prompts, share where the model wrote one of the look-alikes (first token given).

| model | acc, 0 look-alikes | 1 look-alike | 3 look-alikes | confusion at 3 | leak check: no-def 3 − no-def 0 |
|---|---|---|---|---|---|
| Transformer | 67.5 | -10.2 ± 1.8 | -6.7 ± 2.0 | 48.0% (110/229) | +10.7 ± 1.9 |
| GLA | 30.7 | +9.2 ± 1.6 | +18.2 ± 1.9 | 24.7% (72/291) | +22.5 ± 1.9 |
| DeltaNet | 46.7 | -1.8 ± 2.0 | +6.5 ± 2.1 | 36.4% (99/272) | +23.3 ± 2.0 |
| GDN | 50.0 | -6.2 ± 2.1 | +2.0 ± 2.2 | 38.3% (108/282) | +17.0 ± 2.0 |
| GDN hybrid 3:1 | 64.2 | -2.8 ± 1.7 | -4.5 ± 1.9 | 46.4% (111/239) | +8.7 ± 1.8 |
| GDN hybrid 12:1 | 65.2 | -10.5 ± 2.0 | -7.8 ± 2.2 | 49.6% (123/248) | +6.0 ± 1.9 |

## metric = full

### Table 1: RepoBench's own layout (examples whose prompt fits in 2040 tokens, no name leak in the baseline)

| model | n | gap | acc | no-def | mean log p(name) | no-def log p |
|---|---|---|---|---|---|---|
| Transformer | 68 | +4.4 ± 2.5 | 7.4 | 2.9 | -7.66 | -14.92 |
| GLA | 68 | +1.5 ± 1.5 | 2.9 | 1.5 | -10.18 | -14.96 |
| DeltaNet | 68 | +0.0 ± 0.0 | 0.0 | 0.0 | -7.85 | -14.91 |
| GDN | 68 | +2.9 ± 2.1 | 5.9 | 2.9 | -7.83 | -14.40 |
| GDN hybrid 3:1 | 68 | +5.9 ± 2.9 | 7.4 | 1.5 | -7.55 | -14.47 |
| GDN hybrid 12:1 | 68 | +4.4 ± 2.5 | 7.4 | 2.9 | -7.49 | -14.52 |

### Table 2: number of intervening definitions (all prompts <= 2040 tokens)

| model | 0 defs | 4 defs | 8 defs | 16 defs | 32 defs | 32 comments | eff. distance [95% CI] |
|---|---|---|---|---|---|---|---|
| Transformer | +8.8 ± 1.2 (12) | +8.0 ± 1.1 (11) | +6.3 ± 1.0 (10) | +4.2 ± 0.8 (7) | +4.0 ± 0.9 (6) | +5.8 ± 1.0 (8) | 15.1 [8.8, >32] |
| GLA | +5.8 ± 1.0 (8) | +4.3 ± 0.9 (7) | +3.0 ± 0.7 (5) | +1.7 ± 0.5 (4) | +1.2 ± 0.5 (3) | +0.8 ± 0.4 (3) | 8.5 [4.0, 16.0] |
| DeltaNet | +6.8 ± 1.1 (9) | +3.7 ± 0.8 (6) | +3.3 ± 0.8 (5) | +2.0 ± 0.6 (4) | +1.8 ± 0.6 (4) | +1.7 ± 0.6 (4) | 7.0 [3.1, 14.2] |
| GDN | +8.7 ± 1.1 (11) | +6.3 ± 1.0 (8) | +5.2 ± 0.9 (7) | +3.0 ± 0.7 (6) | +2.2 ± 0.6 (4) | +3.0 ± 0.7 (5) | 11.1 [6.3, 16.0] |
| GDN hybrid 3:1 | +10.0 ± 1.3 (13) | +9.8 ± 1.2 (13) | +6.7 ± 1.0 (10) | +4.8 ± 0.9 (8) | +2.8 ± 0.7 (6) | +5.0 ± 0.9 (8) | 15.3 [7.8, 24.6] |
| GDN hybrid 12:1 | +11.8 ± 1.4 (15) | +9.8 ± 1.2 (12) | +8.0 ± 1.2 (11) | +4.8 ± 0.9 (8) | +4.2 ± 0.8 (7) | +5.3 ± 0.9 (8) | 13.3 [8.4, 24.0] |

### Table 2b: drop from 0 to K defs, compared with Transformer (paired bootstrap, 95% CI)

drop = gap(0 defs) − gap(K defs); retained = gap(K defs) / gap(0 defs), i.e. relative to each model's own headroom above its no-def baseline.

| model | K | drop | drop − reference's drop [CI] | retained | retained − reference's [CI] |
|---|---|---|---|---|---|
| GLA | 8 | +2.8 | +0.3 [-2.5, +3.0] | 0.51 | -0.20 [-0.50, +0.13] |
| GLA | 16 | +4.2 | -0.5 [-2.7, +2.0] | 0.29 | -0.19 [-0.41, +0.05] |
| GLA | 32 | +4.7 | -0.2 [-2.8, +2.5] | 0.20 | -0.25 [-0.50, +0.02] |
| DeltaNet | 8 | +3.5 | +1.0 [-2.0, +3.8] | 0.49 | -0.23 [-0.51, +0.06] |
| DeltaNet | 16 | +4.8 | +0.2 [-2.8, +3.2] | 0.29 | -0.18 [-0.40, +0.09] |
| DeltaNet | 32 | +5.0 | +0.2 [-2.3, +3.0] | 0.27 | -0.18 [-0.41, +0.06] |
| GDN | 8 | +3.5 | +1.0 [-2.2, +3.8] | 0.60 | -0.12 [-0.41, +0.15] |
| GDN | 16 | +5.7 | +1.0 [-1.7, +3.8] | 0.35 | -0.13 [-0.36, +0.10] |
| GDN | 32 | +6.5 | +1.7 [-1.2, +4.5] | 0.25 | -0.20 [-0.43, +0.03] |
| GDN hybrid 3:1 | 8 | +3.3 | +0.8 [-2.2, +3.5] | 0.67 | -0.05 [-0.32, +0.22] |
| GDN hybrid 3:1 | 16 | +5.2 | +0.5 [-2.3, +3.2] | 0.48 | +0.01 [-0.23, +0.26] |
| GDN hybrid 3:1 | 32 | +7.2 | +2.3 [-0.3, +5.5] | 0.28 | -0.17 [-0.38, +0.03] |
| GDN hybrid 12:1 | 8 | +3.8 | +1.3 [-1.5, +4.2] | 0.68 | -0.04 [-0.30, +0.20] |
| GDN hybrid 12:1 | 16 | +7.0 | +2.3 [-0.5, +5.8] | 0.41 | -0.06 [-0.28, +0.13] |
| GDN hybrid 12:1 | 32 | +7.7 | +2.8 [-0.2, +5.8] | 0.35 | -0.10 [-0.29, +0.10] |

### Table 3: look-alike names among the 16 intervening definitions

Change vs the same 16-def prompt without look-alikes (negative = look-alikes hurt). Confusion = among prefix-wrong 3-look-alike prompts, share where the model wrote one of the look-alikes (first token given).

| model | acc, 0 look-alikes | 1 look-alike | 3 look-alikes | confusion at 3 | leak check: no-def 3 − no-def 0 |
|---|---|---|---|---|---|
| Transformer | 7.2 | +1.0 ± 0.5 | +3.3 ± 0.8 | 48.0% (110/229) | +3.3 ± 0.8 |
| GLA | 3.7 | +1.0 ± 0.5 | +3.3 ± 0.8 | 24.7% (72/291) | +3.8 ± 0.8 |
| DeltaNet | 4.0 | +1.7 ± 0.8 | +4.3 ± 1.0 | 36.4% (99/272) | +3.8 ± 0.8 |
| GDN | 5.7 | +2.0 ± 0.8 | +4.3 ± 1.0 | 38.3% (108/282) | +4.2 ± 0.8 |
| GDN hybrid 3:1 | 7.8 | +2.7 ± 0.8 | +4.5 ± 1.0 | 46.4% (111/239) | +2.7 ± 0.7 |
| GDN hybrid 12:1 | 7.7 | +4.0 ± 0.8 | +7.0 ± 1.2 | 49.6% (123/248) | +3.8 ± 0.9 |

# NVIDIA 8B (same 3.5T tokens incl. code; layer counts differ)

200 examples, same for every model
cells: gap = acc(with def) − acc(def removed), in points ± paired standard error; raw accuracy in brackets

## metric = prefix

### Table 1: RepoBench's own layout (examples whose prompt fits in 2040 tokens, no name leak in the baseline)

| model | n | gap | acc | no-def | mean log p(name) | no-def log p |
|---|---|---|---|---|---|---|

### Table 2: number of intervening definitions (all prompts <= 2040 tokens)

| model | 0 defs | 4 defs | 8 defs | 16 defs | 32 defs | 32 comments | eff. distance [95% CI] |
|---|---|---|---|---|---|---|---|
| Transformer 8B | +52.0 ± 3.5 (84) | +57.0 ± 3.5 (90) | +53.5 ± 3.5 (86) | +53.5 ± 3.5 (88) | +51.5 ± 3.5 (85) | +53.0 ± 3.5 (85) | >32 [>32, >32] |
| Mamba-2 8B | +46.0 ± 3.7 (80) | +49.0 ± 3.5 (85) | +47.5 ± 3.5 (84) | +47.0 ± 3.5 (83) | +39.5 ± 3.5 (75) | +51.5 ± 3.5 (84) | >32 [>32, >32] |
| Mamba-2-Hybrid 8B | +56.0 ± 3.7 (88) | +49.5 ± 3.5 (84) | +49.0 ± 3.5 (84) | +49.0 ± 3.5 (83) | +44.5 ± 3.5 (80) | +58.0 ± 3.5 (87) | >32 [>32, >32] |

### Table 2b: drop from 0 to K defs, compared with Transformer 8B (paired bootstrap, 95% CI)

drop = gap(0 defs) − gap(K defs); retained = gap(K defs) / gap(0 defs), i.e. relative to each model's own headroom above its no-def baseline.

| model | K | drop | drop − reference's drop [CI] | retained | retained − reference's [CI] |
|---|---|---|---|---|---|
| Mamba-2 8B | 8 | -1.5 | +0.0 [-7.0, +8.0] | 1.03 | +0.00 [-0.16, +0.16] |
| Mamba-2 8B | 16 | -1.0 | +0.5 [-6.5, +8.0] | 1.02 | -0.01 [-0.16, +0.15] |
| Mamba-2 8B | 32 | +6.5 | +6.0 [-1.5, +14.5] | 0.86 | -0.13 [-0.31, +0.02] |
| Mamba-2-Hybrid 8B | 8 | +7.0 | +8.5 [+0.5, +16.0] | 0.88 | -0.15 [-0.30, -0.01] |
| Mamba-2-Hybrid 8B | 16 | +7.0 | +8.5 [+1.5, +16.0] | 0.88 | -0.15 [-0.29, -0.02] |
| Mamba-2-Hybrid 8B | 32 | +11.5 | +11.0 [+3.0, +20.0] | 0.79 | -0.20 [-0.35, -0.05] |

### Table 3: look-alike names among the 16 intervening definitions

Change vs the same 16-def prompt without look-alikes (negative = look-alikes hurt). Confusion = among prefix-wrong 3-look-alike prompts, share where the model wrote one of the look-alikes (first token given).

| model | acc, 0 look-alikes | 1 look-alike | 3 look-alikes | confusion at 3 | leak check: no-def 3 − no-def 0 |
|---|---|---|---|---|---|

## metric = full

### Table 1: RepoBench's own layout (examples whose prompt fits in 2040 tokens, no name leak in the baseline)

| model | n | gap | acc | no-def | mean log p(name) | no-def log p |
|---|---|---|---|---|---|---|

### Table 2: number of intervening definitions (all prompts <= 2040 tokens)

| model | 0 defs | 4 defs | 8 defs | 16 defs | 32 defs | 32 comments | eff. distance [95% CI] |
|---|---|---|---|---|---|---|---|
| Transformer 8B | +29.5 ± 3.2 (40) | +33.0 ± 3.3 (44) | +28.5 ± 3.2 (39) | +24.0 ± 3.0 (38) | +27.0 ± 3.1 (38) | +31.5 ± 3.3 (42) | >32 [>32, >32] |
| Mamba-2 8B | +32.5 ± 3.3 (42) | +32.0 ± 3.3 (44) | +25.5 ± 3.1 (37) | +25.0 ± 3.1 (36) | +15.5 ± 2.6 (25) | +26.0 ± 3.1 (36) | 30.7 [24.0, >32] |
| Mamba-2-Hybrid 8B | +37.0 ± 3.4 (48) | +29.0 ± 3.2 (40) | +28.5 ± 3.2 (38) | +23.5 ± 3.0 (33) | +22.0 ± 2.9 (32) | +34.0 ± 3.4 (44) | >32 [18.7, >32] |

### Table 2b: drop from 0 to K defs, compared with Transformer 8B (paired bootstrap, 95% CI)

drop = gap(0 defs) − gap(K defs); retained = gap(K defs) / gap(0 defs), i.e. relative to each model's own headroom above its no-def baseline.

| model | K | drop | drop − reference's drop [CI] | retained | retained − reference's [CI] |
|---|---|---|---|---|---|
| Mamba-2 8B | 8 | +7.0 | +6.0 [-1.5, +13.0] | 0.78 | -0.18 [-0.44, +0.05] |
| Mamba-2 8B | 16 | +7.5 | +2.0 [-5.5, +10.0] | 0.77 | -0.04 [-0.29, +0.18] |
| Mamba-2 8B | 32 | +17.0 | +14.5 [+7.0, +22.0] | 0.48 | -0.44 [-0.66, -0.24] |
| Mamba-2-Hybrid 8B | 8 | +8.5 | +7.5 [+0.0, +15.5] | 0.77 | -0.20 [-0.43, +0.01] |
| Mamba-2-Hybrid 8B | 16 | +13.5 | +8.0 [+0.5, +15.5] | 0.64 | -0.18 [-0.39, +0.01] |
| Mamba-2-Hybrid 8B | 32 | +15.0 | +12.5 [+5.0, +21.0] | 0.59 | -0.32 [-0.57, -0.12] |

### Table 3: look-alike names among the 16 intervening definitions

Change vs the same 16-def prompt without look-alikes (negative = look-alikes hurt). Confusion = among prefix-wrong 3-look-alike prompts, share where the model wrote one of the look-alikes (first token given).

| model | acc, 0 look-alikes | 1 look-alike | 3 look-alikes | confusion at 3 | leak check: no-def 3 − no-def 0 |
|---|---|---|---|---|---|

# Granite 4.0 1B base (dense vs Mamba-2 hybrid; width and position encoding also differ)

200 examples, same for every model
cells: gap = acc(with def) − acc(def removed), in points ± paired standard error; raw accuracy in brackets

## metric = prefix

### Table 1: RepoBench's own layout (examples whose prompt fits in 2040 tokens, no name leak in the baseline)

| model | n | gap | acc | no-def | mean log p(name) | no-def log p |
|---|---|---|---|---|---|---|

### Table 2: number of intervening definitions (all prompts <= 2040 tokens)

| model | 0 defs | 4 defs | 8 defs | 16 defs | 32 defs | 32 comments | eff. distance [95% CI] |
|---|---|---|---|---|---|---|---|
| Granite dense | +53.5 ± 3.5 (88) | +53.5 ± 3.5 (88) | +50.0 ± 3.5 (86) | +45.0 ± 3.5 (83) | +47.0 ± 3.5 (82) | +53.0 ± 3.5 (88) | >32 [>32, >32] |
| Granite hybrid | +56.5 ± 3.5 (88) | +53.0 ± 3.5 (84) | +55.5 ± 3.5 (86) | +54.5 ± 3.5 (85) | +50.5 ± 3.6 (80) | +57.0 ± 3.5 (86) | >32 [>32, >32] |

### Table 2b: drop from 0 to K defs, compared with Granite dense (paired bootstrap, 95% CI)

drop = gap(0 defs) − gap(K defs); retained = gap(K defs) / gap(0 defs), i.e. relative to each model's own headroom above its no-def baseline.

| model | K | drop | drop − reference's drop [CI] | retained | retained − reference's [CI] |
|---|---|---|---|---|---|
| Granite hybrid | 8 | +1.0 | -2.5 [-9.5, +4.5] | 0.98 | +0.05 [-0.08, +0.17] |
| Granite hybrid | 16 | +2.0 | -6.5 [-14.0, +0.0] | 0.96 | +0.12 [+0.01, +0.27] |
| Granite hybrid | 32 | +6.0 | -0.5 [-8.0, +6.5] | 0.89 | +0.02 [-0.11, +0.15] |

### Table 3: look-alike names among the 16 intervening definitions

Change vs the same 16-def prompt without look-alikes (negative = look-alikes hurt). Confusion = among prefix-wrong 3-look-alike prompts, share where the model wrote one of the look-alikes (first token given).

| model | acc, 0 look-alikes | 1 look-alike | 3 look-alikes | confusion at 3 | leak check: no-def 3 − no-def 0 |
|---|---|---|---|---|---|

## metric = full

### Table 1: RepoBench's own layout (examples whose prompt fits in 2040 tokens, no name leak in the baseline)

| model | n | gap | acc | no-def | mean log p(name) | no-def log p |
|---|---|---|---|---|---|---|

### Table 2: number of intervening definitions (all prompts <= 2040 tokens)

| model | 0 defs | 4 defs | 8 defs | 16 defs | 32 defs | 32 comments | eff. distance [95% CI] |
|---|---|---|---|---|---|---|---|
| Granite dense | +32.0 ± 3.3 (42) | +29.0 ± 3.2 (38) | +24.5 ± 3.0 (34) | +22.0 ± 2.9 (35) | +22.0 ± 2.9 (32) | +29.5 ± 3.2 (39) | >32 [>32, >32] |
| Granite hybrid | +37.0 ± 3.4 (47) | +32.5 ± 3.3 (43) | +30.0 ± 3.2 (40) | +29.5 ± 3.2 (40) | +25.5 ± 3.2 (32) | +30.0 ± 3.2 (40) | >32 [>32, >32] |

### Table 2b: drop from 0 to K defs, compared with Granite dense (paired bootstrap, 95% CI)

drop = gap(0 defs) − gap(K defs); retained = gap(K defs) / gap(0 defs), i.e. relative to each model's own headroom above its no-def baseline.

| model | K | drop | drop − reference's drop [CI] | retained | retained − reference's [CI] |
|---|---|---|---|---|---|
| Granite hybrid | 8 | +7.0 | -0.5 [-7.5, +6.0] | 0.81 | +0.05 [-0.13, +0.23] |
| Granite hybrid | 16 | +7.5 | -2.5 [-10.0, +5.0] | 0.80 | +0.11 [-0.08, +0.30] |
| Granite hybrid | 32 | +11.5 | +1.5 [-6.5, +9.5] | 0.69 | +0.00 [-0.22, +0.19] |

### Table 3: look-alike names among the 16 intervening definitions

Change vs the same 16-def prompt without look-alikes (negative = look-alikes hurt). Confusion = among prefix-wrong 3-look-alike prompts, share where the model wrote one of the look-alikes (first token given).

| model | acc, 0 look-alikes | 1 look-alike | 3 look-alikes | confusion at 3 | leak check: no-def 3 − no-def 0 |
|---|---|---|---|---|---|

