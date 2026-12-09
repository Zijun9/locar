# DAG++-style gate for repeat (gold-free; strict two-fold; prefix metric, CCEval Python)

## gdn (n=1858; (a) fires on 36% of items)

AUROC for 'fix helps' among the 199 items where the fix changes the outcome: (a) 0.504; -min over subtokens 0.633

### (a) only (tau per fold -1000000000.000 / -1000000000.000; fix used on 36%)

| bucket | n | official | always fix (vs official) | gated (vs official) | gated vs always |
|---|---|---|---|---|---|
| xfile | 363 | 59.8 | +10.7 [+6.3, +15.4] | +5.2 [+2.8, +8.0] | -5.5 [-9.4, -1.7] |
| infile | 204 | 72.1 | -7.4 [-13.2, -1.5] | +0.5 [-2.5, +3.9] | +7.8 [+2.9, +12.7] |
| none | 1291 | 13.8 | -2.9 [-4.2, -1.5] | -1.9 [-2.9, -0.9] | +1.0 [+0.0, +2.0] |
| all | 1858 | 29.2 | -0.7 [-2.1, +0.8] | -0.2 [-1.1, +0.7] | +0.5 [-0.7, +1.6] |

### (a) or min over subtokens < tau (tau per fold -1.244 / -1.842; fix used on 59%)

| bucket | n | official | always fix (vs official) | gated (vs official) | gated vs always |
|---|---|---|---|---|---|
| xfile | 363 | 59.8 | +10.7 [+6.3, +15.4] | +7.2 [+3.9, +10.5] | -3.6 [-6.9, -0.3] |
| infile | 204 | 72.1 | -7.4 [-13.2, -1.5] | -1.5 [-5.4, +2.9] | +5.9 [+1.5, +10.3] |
| none | 1291 | 13.8 | -2.9 [-4.2, -1.5] | -1.9 [-2.9, -0.8] | +1.0 [+0.2, +1.9] |
| all | 1858 | 29.2 | -0.7 [-2.1, +0.8] | -0.1 [-1.1, +1.0] | +0.6 [-0.4, +1.7] |

## deltanet (n=1858; (a) fires on 34% of items)

AUROC for 'fix helps' among the 215 items where the fix changes the outcome: (a) 0.568; -min over subtokens 0.666

### (a) only (tau per fold -1000000000.000 / -1000000000.000; fix used on 34%)

| bucket | n | official | always fix (vs official) | gated (vs official) | gated vs always |
|---|---|---|---|---|---|
| xfile | 363 | 59.5 | +8.8 [+4.1, +13.5] | +7.2 [+4.4, +10.2] | -1.7 [-5.5, +2.2] |
| infile | 204 | 72.1 | -6.9 [-12.7, -1.0] | +0.0 [-2.9, +2.9] | +6.9 [+2.5, +11.8] |
| none | 1291 | 13.9 | -3.5 [-5.0, -2.0] | -1.7 [-2.6, -0.8] | +1.8 [+0.6, +2.9] |
| all | 1858 | 29.2 | -1.5 [-3.0, +0.2] | +0.2 [-0.7, +1.2] | +1.7 [+0.5, +2.9] |

### (a) or min over subtokens < tau (tau per fold -2.492 / -1.797; fix used on 43%)

| bucket | n | official | always fix (vs official) | gated (vs official) | gated vs always |
|---|---|---|---|---|---|
| xfile | 363 | 59.5 | +8.8 [+4.1, +13.5] | +7.7 [+4.7, +10.7] | -1.1 [-5.0, +2.5] |
| infile | 204 | 72.1 | -6.9 [-12.7, -1.0] | -0.5 [-3.4, +2.9] | +6.4 [+2.0, +11.3] |
| none | 1291 | 13.9 | -3.5 [-5.0, -2.0] | -1.8 [-2.9, -0.7] | +1.7 [+0.7, +2.7] |
| all | 1858 | 29.2 | -1.5 [-3.0, +0.2] | +0.2 [-0.8, +1.3] | +1.7 [+0.6, +2.9] |

## gla (n=1858; (a) fires on 43% of items)

AUROC for 'fix helps' among the 262 items where the fix changes the outcome: (a) 0.496; -min over subtokens 0.637

### (a) only (tau per fold -1000000000.000 / -1000000000.000; fix used on 43%)

| bucket | n | official | always fix (vs official) | gated (vs official) | gated vs always |
|---|---|---|---|---|---|
| xfile | 363 | 35.5 | +22.6 [+17.1, +28.1] | +10.7 [+7.2, +14.6] | -11.8 [-16.0, -7.4] |
| infile | 204 | 60.3 | -9.3 [-15.7, -2.9] | -2.5 [-5.9, +1.0] | +6.9 [+1.0, +12.7] |
| none | 1291 | 12.7 | -4.0 [-5.3, -2.5] | -2.3 [-3.3, -1.3] | +1.6 [+0.7, +2.6] |
| all | 1858 | 22.4 | +0.6 [-0.9, +2.4] | +0.2 [-0.9, +1.3] | -0.4 [-1.8, +0.8] |

### (a) or min over subtokens < tau (tau per fold -1.834 / -0.960; fix used on 67%)

| bucket | n | official | always fix (vs official) | gated (vs official) | gated vs always |
|---|---|---|---|---|---|
| xfile | 363 | 35.5 | +22.6 [+17.1, +28.1] | +17.1 [+12.7, +21.8] | -5.5 [-8.8, -1.9] |
| infile | 204 | 60.3 | -9.3 [-15.7, -2.9] | -5.9 [-10.8, -1.0] | +3.4 [-1.5, +7.8] |
| none | 1291 | 12.7 | -4.0 [-5.3, -2.5] | -2.9 [-4.1, -1.7] | +1.0 [+0.3, +1.8] |
| all | 1858 | 22.4 | +0.6 [-0.9, +2.4] | +0.6 [-0.6, +2.0] | +0.0 [-1.0, +1.0] |

