# DAG++-style gate for repeatfilt (gold-free; strict two-fold; prefix metric, CCEval Python)

## gdn (n=1858; (a) fires on 36% of items)

AUROC for 'fix helps' among the 160 items where the fix changes the outcome: (a) 0.535; -min over subtokens 0.660

### (a) only (tau per fold -1000000000.000 / -1000000000.000; fix used on 36%)

| bucket | n | official | always fix (vs official) | gated (vs official) | gated vs always |
|---|---|---|---|---|---|
| xfile | 363 | 59.8 | +9.4 [+5.2, +13.5] | +6.1 [+3.6, +8.5] | -3.3 [-6.6, +0.0] |
| infile | 204 | 72.1 | -2.5 [-6.9, +2.5] | +0.5 [-2.0, +3.4] | +2.9 [-1.0, +6.9] |
| none | 1291 | 13.8 | -1.6 [-2.9, -0.3] | -1.1 [-2.0, -0.2] | +0.5 [-0.3, +1.4] |
| all | 1858 | 29.2 | +0.4 [-0.9, +1.7] | +0.5 [-0.4, +1.4] | +0.1 [-1.0, +1.0] |

### (a) or min over subtokens < tau (tau per fold -1.333 / -1.842; fix used on 58%)

| bucket | n | official | always fix (vs official) | gated (vs official) | gated vs always |
|---|---|---|---|---|---|
| xfile | 363 | 59.8 | +9.4 [+5.2, +13.5] | +6.6 [+3.9, +9.4] | -2.8 [-6.1, +0.3] |
| infile | 204 | 72.1 | -2.5 [-6.9, +2.5] | +1.0 [-2.0, +4.4] | +3.4 [+0.0, +7.4] |
| none | 1291 | 13.8 | -1.6 [-2.9, -0.3] | -1.1 [-2.2, -0.1] | +0.5 [-0.2, +1.3] |
| all | 1858 | 29.2 | +0.4 [-0.9, +1.7] | +0.6 [-0.3, +1.6] | +0.2 [-0.7, +1.1] |

## deltanet (n=1858; (a) fires on 34% of items)

AUROC for 'fix helps' among the 170 items where the fix changes the outcome: (a) 0.537; -min over subtokens 0.645

### (a) only (tau per fold -1000000000.000 / -1000000000.000; fix used on 34%)

| bucket | n | official | always fix (vs official) | gated (vs official) | gated vs always |
|---|---|---|---|---|---|
| xfile | 363 | 59.5 | +8.5 [+4.1, +12.9] | +5.0 [+2.2, +7.7] | -3.6 [-6.9, +0.0] |
| infile | 204 | 72.1 | -1.0 [-5.9, +3.9] | +1.5 [-1.5, +4.4] | +2.5 [-1.5, +6.9] |
| none | 1291 | 13.9 | -2.7 [-4.0, -1.4] | -1.3 [-2.2, -0.5] | +1.4 [+0.4, +2.4] |
| all | 1858 | 29.2 | -0.3 [-1.7, +1.1] | +0.2 [-0.6, +1.1] | +0.5 [-0.5, +1.6] |

### (a) or min over subtokens < tau (tau per fold -1.487 / -1.659; fix used on 55%)

| bucket | n | official | always fix (vs official) | gated (vs official) | gated vs always |
|---|---|---|---|---|---|
| xfile | 363 | 59.5 | +8.5 [+4.1, +12.9] | +6.9 [+3.9, +10.2] | -1.7 [-5.0, +1.7] |
| infile | 204 | 72.1 | -1.0 [-5.9, +3.9] | +2.0 [-1.5, +5.9] | +2.9 [-0.5, +6.4] |
| none | 1291 | 13.9 | -2.7 [-4.0, -1.4] | -1.5 [-2.5, -0.5] | +1.2 [+0.4, +2.0] |
| all | 1858 | 29.2 | -0.3 [-1.7, +1.1] | +0.5 [-0.5, +1.6] | +0.8 [-0.1, +1.8] |

## gla (n=1858; (a) fires on 43% of items)

AUROC for 'fix helps' among the 220 items where the fix changes the outcome: (a) 0.500; -min over subtokens 0.607

### (a) only (tau per fold -1000000000.000 / -1000000000.000; fix used on 43%)

| bucket | n | official | always fix (vs official) | gated (vs official) | gated vs always |
|---|---|---|---|---|---|
| xfile | 363 | 35.5 | +22.0 [+16.8, +27.0] | +9.6 [+6.6, +13.2] | -12.4 [-16.5, -8.3] |
| infile | 204 | 60.3 | -2.5 [-8.8, +3.9] | -0.5 [-3.9, +3.4] | +2.0 [-2.9, +6.4] |
| none | 1291 | 12.7 | -2.4 [-3.6, -1.2] | -1.2 [-2.1, -0.2] | +1.2 [+0.4, +2.2] |
| all | 1858 | 22.4 | +2.4 [+0.8, +3.9] | +1.0 [+0.0, +2.0] | -1.3 [-2.5, -0.3] |

### (a) or min over subtokens < tau (tau per fold -0.856 / -0.217; fix used on 89%)

| bucket | n | official | always fix (vs official) | gated (vs official) | gated vs always |
|---|---|---|---|---|---|
| xfile | 363 | 35.5 | +22.0 [+16.8, +27.0] | +19.8 [+14.9, +24.5] | -2.2 [-4.4, -0.3] |
| infile | 204 | 60.3 | -2.5 [-8.8, +3.9] | -2.0 [-7.8, +3.9] | +0.5 [-1.0, +2.0] |
| none | 1291 | 12.7 | -2.4 [-3.6, -1.2] | -2.1 [-3.3, -0.9] | +0.3 [-0.1, +0.8] |
| all | 1858 | 22.4 | +2.4 [+0.8, +3.9] | +2.2 [+0.8, +3.6] | -0.2 [-0.7, +0.4] |

