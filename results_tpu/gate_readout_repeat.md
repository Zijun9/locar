# Selective repeat gated by readout (gold-free; strict two-fold, CrossCodeEval Python)

## gdn (n=1858; rule picked per fold: repeat if feat > 2.535 / > 1.856; repeat used on 59% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 59.8 | +10.7 [+6.3, +15.4] | +6.3 [+2.8, +9.9] | -4.4 [-7.4, -1.7] |
| infile | 204 | 72.1 | -7.4 [-13.2, -1.5] | -5.9 [-11.3, -1.0] | +1.5 [-1.0, +4.4] |
| none | 1291 | 13.8 | -2.9 [-4.2, -1.5] | -1.8 [-2.9, -0.8] | +1.1 [+0.2, +1.9] |
| all | 1858 | 29.2 | -0.7 [-2.1, +0.8] | -0.6 [-1.8, +0.5] | +0.1 [-0.8, +0.9] |

## deltanet (n=1858; rule picked per fold: repeat if feat > 3.740 / < 2.423; repeat used on 21% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 59.5 | +8.8 [+4.1, +13.5] | +1.9 [+0.0, +3.9] | -6.9 [-11.3, -2.8] |
| infile | 204 | 72.1 | -6.9 [-12.7, -1.0] | -1.5 [-3.9, +0.5] | +5.4 [+0.5, +10.8] |
| none | 1291 | 13.9 | -3.5 [-5.0, -2.0] | -0.4 [-1.0, +0.2] | +3.1 [+1.7, +4.5] |
| all | 1858 | 29.2 | -1.5 [-3.0, +0.2] | -0.1 [-0.7, +0.6] | +1.4 [-0.1, +2.8] |

## gla (n=1858; rule picked per fold: repeat if feat > 1.180 / > 1.771; repeat used on 70% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 35.5 | +22.6 [+17.1, +28.1] | +16.8 [+11.8, +21.8] | -5.8 [-8.5, -3.0] |
| infile | 204 | 60.3 | -9.3 [-15.7, -2.9] | -4.9 [-10.3, +1.0] | +4.4 [+1.0, +8.3] |
| none | 1291 | 12.7 | -4.0 [-5.3, -2.5] | -3.1 [-4.3, -1.9] | +0.9 [+0.1, +1.6] |
| all | 1858 | 22.4 | +0.6 [-0.9, +2.4] | +0.6 [-0.8, +2.0] | -0.1 [-1.0, +0.8] |

## fh_gla_1.3b (n=1858; rule picked per fold: repeat if feat > 2.824 / > 3.047; repeat used on 47% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 67.2 | +12.1 [+8.3, +16.0] | +5.2 [+2.8, +7.7] | -6.9 [-9.9, -3.9] |
| infile | 204 | 78.9 | -7.8 [-13.2, -3.4] | -1.5 [-4.4, +1.5] | +6.4 [+2.5, +10.8] |
| none | 1291 | 22.5 | -3.7 [-5.4, -2.0] | -0.9 [-1.9, +0.2] | +2.9 [+1.6, +4.2] |
| all | 1858 | 37.5 | -1.1 [-2.5, +0.4] | +0.3 [-0.6, +1.2] | +1.3 [+0.2, +2.5] |

## fh_deltanet_1.3b (n=1858; rule picked per fold: repeat if feat > 4.687 / > 4.541; repeat used on 61% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 73.6 | +10.5 [+6.1, +14.3] | +5.0 [+1.7, +8.0] | -5.5 [-8.3, -3.0] |
| infile | 204 | 85.8 | -6.9 [-11.8, -1.5] | -2.5 [-6.4, +1.5] | +4.4 [+1.5, +7.8] |
| none | 1291 | 22.6 | -3.1 [-4.6, -1.5] | -1.5 [-2.6, -0.5] | +1.5 [+0.5, +2.6] |
| all | 1858 | 39.5 | -0.9 [-2.3, +0.6] | -0.4 [-1.5, +0.8] | +0.5 [-0.6, +1.5] |

