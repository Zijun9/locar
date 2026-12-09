# Selective repeatfilt gated by top1 (gold-free; strict two-fold, CrossCodeEval Python)

## gdn (n=1858; rule picked per fold: repeat if feat < -1.330 / < -0.450; repeat used on 59% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 59.8 | +9.4 [+5.2, +13.5] | +5.5 [+3.0, +8.0] | -3.9 [-7.2, -0.6] |
| infile | 204 | 72.1 | -2.5 [-6.9, +2.5] | +0.5 [-3.4, +4.4] | +2.9 [+0.5, +5.9] |
| none | 1291 | 13.8 | -1.6 [-2.9, -0.3] | -0.7 [-1.8, +0.3] | +0.9 [+0.2, +1.7] |
| all | 1858 | 29.2 | +0.4 [-0.9, +1.7] | +0.6 [-0.3, +1.6] | +0.2 [-0.6, +1.1] |

## deltanet (n=1858; rule picked per fold: repeat if feat < -1.094 / < -0.760; repeat used on 56% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 59.5 | +8.5 [+4.1, +12.9] | +6.9 [+3.9, +9.9] | -1.7 [-5.0, +1.7] |
| infile | 204 | 72.1 | -1.0 [-5.9, +3.9] | +0.0 [-3.4, +3.4] | +1.0 [-2.9, +4.9] |
| none | 1291 | 13.9 | -2.7 [-4.0, -1.4] | -1.6 [-2.6, -0.6] | +1.1 [+0.3, +1.9] |
| all | 1858 | 29.2 | -0.3 [-1.7, +1.1] | +0.2 [-0.8, +1.3] | +0.5 [-0.4, +1.5] |

## gla (n=1858; rule picked per fold: repeat if feat < -0.776 / < -0.116; repeat used on 81% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 35.5 | +22.0 [+16.8, +27.0] | +18.5 [+13.8, +22.9] | -3.6 [-6.6, -1.1] |
| infile | 204 | 60.3 | -2.5 [-8.8, +3.9] | -1.5 [-7.4, +4.4] | +1.0 [-1.0, +2.9] |
| none | 1291 | 12.7 | -2.4 [-3.6, -1.2] | -1.7 [-2.9, -0.5] | +0.7 [+0.2, +1.3] |
| all | 1858 | 22.4 | +2.4 [+0.8, +3.9] | +2.3 [+1.0, +3.6] | -0.1 [-0.8, +0.6] |

## fh_gla_1.3b (n=1858; rule picked per fold: repeat if feat > -0.502 / < -2.313; repeat used on 22% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 67.2 | +9.6 [+6.1, +13.2] | +3.0 [+1.1, +5.0] | -6.6 [-9.6, -3.6] |
| infile | 204 | 78.9 | -3.9 [-8.3, +0.5] | -0.5 [-2.5, +1.5] | +3.4 [-0.5, +7.4] |
| none | 1291 | 22.5 | -2.6 [-4.1, -1.2] | -0.9 [-1.6, -0.2] | +1.7 [+0.5, +3.0] |
| all | 1858 | 37.5 | -0.4 [-1.7, +1.0] | -0.1 [-0.8, +0.6] | +0.3 [-0.9, +1.5] |

## fh_deltanet_1.3b (n=1858; rule picked per fold: repeat if feat < -1.561 / < -1.015; repeat used on 31% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 73.6 | +6.6 [+2.5, +10.5] | +0.3 [-1.4, +1.9] | -6.3 [-9.6, -2.8] |
| infile | 204 | 85.8 | -5.9 [-10.3, -1.0] | +0.0 [-2.0, +2.0] | +5.9 [+1.5, +10.3] |
| none | 1291 | 22.6 | -3.1 [-4.5, -1.5] | -0.9 [-1.7, +0.0] | +2.2 [+1.0, +3.4] |
| all | 1858 | 39.5 | -1.5 [-2.9, -0.1] | -0.5 [-1.2, +0.2] | +1.0 [-0.3, +2.2] |

