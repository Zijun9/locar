# Follow-up analyses

## 1. Distance within location (CrossCodeEval, unmodified)

Distance buckets use the Transformer's tokenizer counts for m-a-p (same tokenizer for all six) and the 8B tokenizer for NVIDIA.

**name only in the cross-file context** — prefix accuracy by distance (tokens from the last earlier mention to the call); cells: acc, n, gap vs Transformer [95% paired CI]

| model | < 256 | 256–1023 | ≥ 1024 |
|---|---|---|---|
| Transformer | 90.9 (n=11) | 80.6 (n=216) | 70.6 (n=136) |
| GLA | 54.5 (-36.4 [-63.6, -9.1]) | 40.7 (-39.8 [-47.2, -32.9]) | 23.5 (-47.1 [-55.1, -39.0]) |
| DeltaNet | 72.7 (-18.2 [-54.5, +18.2]) | 63.4 (-17.1 [-23.1, -11.6]) | 52.2 (-18.4 [-27.2, -10.3]) |
| GDN | 63.6 (-27.3 [-54.5, +0.0]) | 64.8 (-15.7 [-21.3, -9.7]) | 52.2 (-18.4 [-26.5, -11.0]) |
| GDN hybrid 3-1 | 90.9 (+0.0 [+0.0, +0.0]) | 81.5 (+0.9 [-3.2, +5.1]) | 72.8 (+2.2 [-2.9, +7.4]) |
| GDN hybrid 12-1 | 81.8 (-9.1 [-27.3, +0.0]) | 76.4 (-4.2 [-8.8, +0.0]) | 68.4 (-2.2 [-7.4, +2.9]) |

**name in the in-file prompt** — prefix accuracy by distance (tokens from the last earlier mention to the call); cells: acc, n, gap vs Transformer [95% paired CI]

| model | < 256 | 256–1023 | ≥ 1024 |
|---|---|---|---|
| Transformer | 81.7 (n=153) | 74.5 (n=47) | 75.0 (n=4) |
| GLA | 66.7 (-15.0 [-22.9, -6.5]) | 40.4 (-34.0 [-51.1, -19.1]) | 25.0 (-50.0 [-100.0, +0.0]) |
| DeltaNet | 74.5 (-7.2 [-13.7, +0.0]) | 63.8 (-10.6 [-27.7, +4.3]) | 75.0 (+0.0 [-75.0, +75.0]) |
| GDN | 73.2 (-8.5 [-15.7, -2.0]) | 66.0 (-8.5 [-23.4, +6.4]) | 100.0 (+25.0 [+0.0, +75.0]) |
| GDN hybrid 3-1 | 83.7 (+2.0 [-3.3, +7.8]) | 74.5 (+0.0 [-10.6, +12.8]) | 75.0 (+0.0 [-75.0, +75.0]) |
| GDN hybrid 12-1 | 72.5 (-9.2 [-15.7, -3.3]) | 70.2 (-4.3 [-14.9, +6.4]) | 75.0 (+0.0 [-75.0, +75.0]) |

**name only in the cross-file context** — prefix accuracy by distance (tokens from the last earlier mention to the call); cells: acc, n, gap vs Transformer 8B [95% paired CI]

| model | < 256 | 256–1023 | ≥ 1024 |
|---|---|---|---|
| Transformer 8B | 100.0 (n=12) | 93.0 (n=215) | 94.7 (n=131) |
| Mamba-2 8B | 100.0 (+0.0 [+0.0, +0.0]) | 92.1 (-0.9 [-3.7, +1.9]) | 85.5 (-9.2 [-15.3, -3.1]) |
| Mamba-2-Hybrid 8B | 100.0 (+0.0 [+0.0, +0.0]) | 93.5 (+0.5 [-2.8, +3.7]) | 90.1 (-4.6 [-9.2, +0.0]) |

**name in the in-file prompt** — prefix accuracy by distance (tokens from the last earlier mention to the call); cells: acc, n, gap vs Transformer 8B [95% paired CI]

| model | < 256 | 256–1023 | ≥ 1024 |
|---|---|---|---|
| Transformer 8B | 91.7 (n=144) | 91.1 (n=45) | 100.0 (n=5) |
| Mamba-2 8B | 87.5 (-4.2 [-7.6, -1.4]) | 86.7 (-4.4 [-11.1, +0.0]) | 100.0 (+0.0 [+0.0, +0.0]) |
| Mamba-2-Hybrid 8B | 88.2 (-3.5 [-6.9, -0.7]) | 91.1 (+0.0 [+0.0, +0.0]) | 80.0 (-20.0 [-60.0, +0.0]) |

## 2. CAD pilot: counts and gain vs the Transformer's gain

x/n for the name-only-in-cross-file-context examples, a=0 vs a=0.5:

- transformer: 280/363 -> 298/363 (fixed 24, broken 6)
- gla: 128/363 -> 146/363 (fixed 29, broken 11)
- deltanet: 214/363 -> 248/363 (fixed 42, broken 8)
- gdn: 217/363 -> 251/363 (fixed 41, broken 7)
- gdn_h3: 285/363 -> 302/363 (fixed 22, broken 5)

a chosen per model on a random half (dev, all examples); reported on the other half (test). Gain = acc(a) − acc(0); gain diff = linear gain − Transformer gain (Transformer at its own dev-chosen a), paired 95% CI.

| model | chosen a | test gain, all | test gain, ctx-only | gain diff vs TF, all | gain diff vs TF, ctx-only |
|---|---|---|---|---|---|
| transformer | 0.5 | -0.3 [-1.5, +0.9] (n=929) | +4.9 [+1.0, +8.9] (n=203) | – | – |
| gla | 0.5 | -0.2 [-1.6, +1.2] (n=929) | +3.0 [-1.5, +6.9] (n=203) | +0.1 [-1.7, +2.0] | -2.0 [-7.9, +3.9] |
| deltanet | 0.5 | +1.8 [+0.3, +3.3] (n=929) | +9.4 [+4.9, +14.3] (n=203) | +2.2 [+0.3, +4.1] | +4.4 [-1.5, +10.8] |
| gdn | 0.25 | +0.3 [-0.5, +1.2] (n=929) | +3.4 [+0.0, +6.9] (n=203) | +0.6 [-0.6, +1.9] | -1.5 [-5.9, +3.4] |
| gdn_h3 | 0.25 | +1.3 [+0.4, +2.3] (n=929) | +5.4 [+2.5, +8.4] (n=203) | +1.6 [+0.2, +3.2] | +0.5 [-4.4, +5.4] |

Gap vs Transformer, full set, fixed a=0.5 on both sides (a was picked after seeing results, so treat as exploratory):

| model | gap all, plain | gap all, both CAD | gap ctx-only, plain | gap ctx-only, both CAD | gain diff ctx-only [CI] |
|---|---|---|---|---|---|
| gla | -11.8 | -11.7 | -41.9 | -41.9 | +0.0 [-4.4, +4.1] |
| deltanet | -4.8 | -3.7 | -18.2 | -13.8 | +4.4 [+0.0, +9.1] |
| gdn | -4.9 | -4.1 | -17.4 | -12.9 | +4.4 [+0.6, +8.3] |
| gdn_h3 | +0.4 | +0.8 | +1.4 | +1.1 | -0.3 [-3.9, +3.3] |
