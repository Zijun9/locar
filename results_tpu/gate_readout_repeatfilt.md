# Selective repeatfilt gated by readout (gold-free; strict two-fold, CrossCodeEval Python)

## gdn (n=1858; rule picked per fold: repeat if feat > 2.573 / > 2.636; repeat used on 39% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 59.8 | +9.4 [+5.2, +13.5] | +5.0 [+2.2, +7.7] | -4.4 [-7.4, -1.4] |
| infile | 204 | 72.1 | -2.5 [-6.9, +2.5] | +1.0 [-1.5, +3.4] | +3.4 [-0.5, +7.4] |
| none | 1291 | 13.8 | -1.6 [-2.9, -0.3] | +0.0 [-0.9, +0.8] | +1.6 [+0.6, +2.6] |
| all | 1858 | 29.2 | +0.4 [-0.9, +1.7] | +1.1 [+0.2, +1.9] | +0.6 [-0.4, +1.7] |

## deltanet (n=1858; rule picked per fold: repeat if feat > 2.875 / > 3.566; repeat used on 36% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 59.5 | +8.5 [+4.1, +12.9] | +2.5 [-0.6, +5.2] | -6.1 [-9.6, -2.8] |
| infile | 204 | 72.1 | -1.0 [-5.9, +3.9] | +2.5 [+0.0, +5.4] | +3.4 [-1.0, +7.8] |
| none | 1291 | 13.9 | -2.7 [-4.0, -1.4] | -0.8 [-1.4, -0.2] | +1.9 [+0.8, +3.0] |
| all | 1858 | 29.2 | -0.3 [-1.7, +1.1] | +0.2 [-0.6, +1.0] | +0.5 [-0.6, +1.7] |

## gla (n=1858; rule picked per fold: repeat if feat > 1.008 / > 1.461; repeat used on 80% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 35.5 | +22.0 [+16.8, +27.0] | +19.3 [+14.3, +24.0] | -2.8 [-5.0, -0.8] |
| infile | 204 | 60.3 | -2.5 [-8.8, +3.9] | -2.9 [-8.3, +2.5] | -0.5 [-3.4, +2.5] |
| none | 1291 | 12.7 | -2.4 [-3.6, -1.2] | -1.9 [-3.0, -0.9] | +0.5 [-0.2, +1.1] |
| all | 1858 | 22.4 | +2.4 [+0.8, +3.9] | +2.1 [+0.7, +3.4] | -0.3 [-1.0, +0.4] |

## fh_gla_1.3b (n=1858; rule picked per fold: repeat if feat > 2.575 / > 3.299; repeat used on 48% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 67.2 | +9.6 [+6.1, +13.2] | +3.9 [+1.4, +6.3] | -5.8 [-8.5, -3.3] |
| infile | 204 | 78.9 | -3.9 [-8.3, +0.5] | -1.0 [-3.4, +1.5] | +2.9 [-1.0, +6.9] |
| none | 1291 | 22.5 | -2.6 [-4.1, -1.2] | -0.8 [-1.6, +0.1] | +1.9 [+0.7, +3.0] |
| all | 1858 | 37.5 | -0.4 [-1.7, +1.0] | +0.1 [-0.7, +0.9] | +0.5 [-0.6, +1.5] |

## fh_deltanet_1.3b (n=1858; rule picked per fold: repeat if feat > 4.687 / > 4.538; repeat used on 61% of items)

| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |
|---|---|---|---|---|---|
| xfile | 363 | 73.6 | +6.6 [+2.5, +10.5] | +4.1 [+1.1, +7.4] | -2.5 [-5.0, -0.3] |
| infile | 204 | 85.8 | -5.9 [-10.3, -1.0] | -2.0 [-4.9, +1.0] | +3.9 [+0.5, +7.4] |
| none | 1291 | 22.6 | -3.1 [-4.5, -1.5] | -1.1 [-2.1, -0.1] | +2.0 [+0.9, +3.0] |
| all | 1858 | 39.5 | -1.5 [-2.9, -0.1] | -0.2 [-1.1, +0.9] | +1.3 [+0.4, +2.3] |

