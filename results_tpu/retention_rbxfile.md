# Experiment A: retention of the name's writes (RepoBench rbxfile, labels from the same-path plain teacher-forced runs, CPU fp32)

## gdn (n=344, wrong 175)

| predictor (lower = more likely wrong) | AUROC for wrong [95% CI] |
|---|---|
| readout share, sum over layers and heads | 0.671 [0.617, 0.728] |
| readout share, max head per layer, summed | 0.676 [0.620, 0.731] |
| readout share in the state-restore set | 0.663 [0.608, 0.720] |
| best log retention, max over layers | 0.576 [0.516, 0.632] |

Top-5 layers by mean readout share: [17, 18, 20, 21, 22]; by (right - wrong) share: [8, 17, 18, 20, 22]; state-restore set: [10, 17, 18, 20, 21]; overlap 4 / 3 of 5.

| layer | mean max-head share | right − wrong |
|---|---|---|
| 0 | 0.000 | +0.000 |
| 1 | 0.000 | +0.000 |
| 2 | 0.000 | +0.000 |
| 3 | 0.000 | +0.000 |
| 4 | 0.007 | +0.002 |
| 5 | 0.027 | +0.008 |
| 6 | 0.003 | +0.001 |
| 7 | 0.019 | +0.006 |
| 8 | 0.057 | +0.026 |
| 9 | 0.000 | +0.000 |
| 10 * | 0.066 | +0.023 |
| 11 | 0.008 | +0.000 |
| 12 | 0.014 | +0.001 |
| 13 | 0.011 | -0.000 |
| 14 | 0.037 | +0.013 |
| 15 | 0.020 | +0.007 |
| 16 | 0.009 | +0.002 |
| 17 * | 0.094 | +0.064 |
| 18 * | 0.106 | +0.055 |
| 19 | 0.016 | +0.006 |
| 20 * | 0.121 | +0.060 |
| 21 * | 0.082 | +0.021 |
| 22 | 0.122 | +0.068 |
| 23 | 0.009 | +0.001 |

State-restore set, top readout head, best-kept name token: median log decay -0.04, median log erase -0.58 (nats; retention = exp(decay + erase)).

| token type (after the name, up to the call) | share of tokens | share of name loss | ratio |
|---|---|---|---|
| identifier | 49.1% | 31.4% | 0.64 |
| punctuation | 25.4% | 28.3% | 1.11 |
| newline | 8.7% | 16.1% | 1.84 |
| keyword | 5.3% | 11.4% | 2.15 |
| whitespace | 7.4% | 10.8% | 1.46 |
| comment mark | 0.6% | 1.5% | 2.28 |
| number | 3.4% | 0.6% | 0.17 |

## deltanet (n=344, wrong 167)

| predictor (lower = more likely wrong) | AUROC for wrong [95% CI] |
|---|---|
| readout share, sum over layers and heads | 0.637 [0.579, 0.694] |
| readout share, max head per layer, summed | 0.659 [0.601, 0.716] |
| readout share in the state-restore set | 0.642 [0.585, 0.699] |
| best log retention, max over layers | 0.617 [0.558, 0.677] |

Top-5 layers by mean readout share: [18, 19, 20, 21, 22]; by (right - wrong) share: [15, 18, 20, 21, 22]; state-restore set: [13, 14, 15, 16, 17, 18]; overlap 1 / 2 of 5.

| layer | mean max-head share | right − wrong |
|---|---|---|
| 0 | 0.032 | +0.013 |
| 1 | 0.052 | +0.031 |
| 2 | 0.040 | +0.006 |
| 3 | 0.039 | +0.009 |
| 4 | 0.034 | +0.007 |
| 5 | 0.030 | +0.003 |
| 6 | 0.035 | +0.006 |
| 7 | 0.041 | +0.008 |
| 8 | 0.083 | +0.001 |
| 9 | 0.028 | +0.008 |
| 10 | 0.030 | +0.003 |
| 11 | 0.024 | -0.000 |
| 12 | 0.048 | +0.013 |
| 13 * | 0.030 | +0.005 |
| 14 * | 0.073 | -0.001 |
| 15 * | 0.080 | +0.035 |
| 16 * | 0.075 | +0.034 |
| 17 * | 0.084 | +0.021 |
| 18 * | 0.138 | +0.071 |
| 19 | 0.195 | +0.024 |
| 20 | 0.225 | +0.063 |
| 21 | 0.117 | +0.054 |
| 22 | 0.103 | +0.034 |
| 23 | 0.027 | +0.005 |

State-restore set, top readout head, best-kept name token: median log decay 0.00, median log erase -0.75 (nats; retention = exp(decay + erase)).

| token type (after the name, up to the call) | share of tokens | share of name loss | ratio |
|---|---|---|---|
| identifier | 49.1% | 55.3% | 1.13 |
| punctuation | 25.4% | 23.6% | 0.93 |
| newline | 8.7% | 7.8% | 0.90 |
| whitespace | 7.4% | 5.3% | 0.71 |
| keyword | 5.3% | 5.0% | 0.95 |
| number | 3.4% | 2.3% | 0.65 |
| comment mark | 0.6% | 0.7% | 1.13 |

