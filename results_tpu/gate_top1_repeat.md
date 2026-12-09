# Selective repeat gated by top1 (gold-free; strict two-fold, CrossCodeEval Python)

## gdn (n=1858; rule picked per fold: repeat if feat < -1.330 / < -1.000; repeat used on 49% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 59.8 | +10.7 [+6.3, +15.4] | +5.5 [+2.8, +8.3] | -5.2 [-9.1, -1.7] |
| infile | 204 | 72.1 | -7.4 [-13.2, -1.5] | -1.5 [-5.4, +2.5] | +5.9 [+1.5, +10.3] |
| none | 1291 | 13.8 | -2.9 [-4.2, -1.5] | -0.6 [-1.5, +0.3] | +2.2 [+1.2, +3.3] |
| all | 1858 | 29.2 | -0.7 [-2.1, +0.8] | +0.5 [-0.4, +1.4] | +1.2 [+0.1, +2.4] |

## deltanet (n=1858; rule picked per fold: repeat if feat < -1.555 / < -1.564; repeat used on 31% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 59.5 | +8.8 [+4.1, +13.5] | +5.5 [+3.0, +8.3] | -3.3 [-7.4, +0.6] |
| infile | 204 | 72.1 | -6.9 [-12.7, -1.0] | +0.5 [-1.5, +2.9] | +7.4 [+2.5, +12.7] |
| none | 1291 | 13.9 | -3.5 [-5.0, -2.0] | -0.2 [-1.0, +0.7] | +3.3 [+2.1, +4.5] |
| all | 1858 | 29.2 | -1.5 [-3.0, +0.2] | +1.0 [+0.2, +1.9] | +2.5 [+1.2, +3.8] |

## gla (n=1858; rule picked per fold: repeat if feat < -1.266 / < -0.452; repeat used on 63% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 35.5 | +22.6 [+17.1, +28.1] | +14.6 [+10.5, +18.7] | -8.0 [-11.8, -4.1] |
| infile | 204 | 60.3 | -9.3 [-15.7, -2.9] | -4.4 [-9.3, +0.5] | +4.9 [+0.5, +9.3] |
| none | 1291 | 12.7 | -4.0 [-5.3, -2.5] | -1.9 [-3.0, -0.9] | +2.0 [+1.2, +2.9] |
| all | 1858 | 22.4 | +0.6 [-0.9, +2.4] | +1.0 [-0.2, +2.3] | +0.4 [-0.8, +1.6] |

## fh_gla_1.3b (n=1858; rule picked per fold: repeat if feat < -1.000 / < -2.313; repeat used on 26% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 67.2 | +12.1 [+8.3, +16.0] | +2.2 [+0.6, +3.9] | -9.9 [-13.5, -6.3] |
| infile | 204 | 78.9 | -7.8 [-13.2, -3.4] | -1.5 [-3.9, +0.5] | +6.4 [+2.0, +11.3] |
| none | 1291 | 22.5 | -3.7 [-5.4, -2.0] | -0.5 [-1.3, +0.2] | +3.2 [+1.7, +4.6] |
| all | 1858 | 37.5 | -1.1 [-2.5, +0.4] | -0.1 [-0.8, +0.6] | +1.0 [-0.4, +2.3] |

## fh_deltanet_1.3b (n=1858; rule picked per fold: repeat if feat > -1.000 / < -1.015; repeat used on 51% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 73.6 | +10.5 [+6.1, +14.3] | +2.2 [-0.6, +5.0] | -8.3 [-11.3, -5.2] |
| infile | 204 | 85.8 | -6.9 [-11.8, -1.5] | -3.4 [-6.9, +0.5] | +3.4 [+0.0, +7.4] |
| none | 1291 | 22.6 | -3.1 [-4.6, -1.5] | -1.5 [-2.7, -0.3] | +1.5 [+0.5, +2.6] |
| all | 1858 | 39.5 | -0.9 [-2.3, +0.6] | -1.0 [-2.0, +0.0] | -0.2 [-1.2, +0.8] |

