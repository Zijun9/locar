# Experiment A: retention of the name's writes (CrossCodeEval cross-file-only, CPU fp32)

## gdn (n=363, wrong 145)

| predictor (lower = more likely wrong) | AUROC for wrong [95% CI] |
|---|---|
| readout share, sum over layers and heads | 0.652 [0.598, 0.711] |
| readout share, max head per layer, summed | 0.646 [0.590, 0.705] |
| readout share in the state-restore set | 0.654 [0.601, 0.713] |
| best log retention, max over layers | 0.623 [0.564, 0.680] |

Top-5 layers by mean readout share: [10, 17, 18, 20, 22]; by (right - wrong) share: [10, 17, 18, 20, 22]; state-restore set: [10, 17, 18, 20, 21]; overlap 4 / 4 of 5.

| layer | mean max-head share | right − wrong |
|---|---|---|
| 0 | 0.000 | +0.000 |
| 1 | 0.000 | +0.000 |
| 2 | 0.000 | +0.000 |
| 3 | 0.000 | +0.000 |
| 4 | 0.006 | -0.000 |
| 5 | 0.044 | +0.011 |
| 6 | 0.003 | +0.001 |
| 7 | 0.029 | +0.012 |
| 8 | 0.101 | +0.020 |
| 9 | 0.000 | +0.000 |
| 10 * | 0.116 | +0.031 |
| 11 | 0.010 | +0.002 |
| 12 | 0.021 | +0.002 |
| 13 | 0.012 | +0.002 |
| 14 | 0.059 | +0.026 |
| 15 | 0.036 | +0.007 |
| 16 | 0.011 | +0.003 |
| 17 * | 0.228 | +0.098 |
| 18 * | 0.203 | +0.060 |
| 19 | 0.016 | +0.004 |
| 20 * | 0.216 | +0.080 |
| 21 * | 0.115 | +0.024 |
| 22 | 0.155 | +0.039 |
| 23 | 0.009 | +0.001 |

State-restore set, top readout head, best-kept name token: median log decay -0.03, median log erase -0.55 (nats; retention = exp(decay + erase)).

| token type (after the name, up to the call) | share of tokens | share of name loss | ratio |
|---|---|---|---|
| identifier | 48.9% | 31.3% | 0.64 |
| punctuation | 25.1% | 28.7% | 1.14 |
| newline | 8.5% | 16.2% | 1.91 |
| whitespace | 6.9% | 10.8% | 1.57 |
| keyword | 5.2% | 10.3% | 1.97 |
| comment mark | 2.0% | 2.1% | 1.05 |
| number | 3.4% | 0.7% | 0.20 |

## deltanet (n=363, wrong 147)

| predictor (lower = more likely wrong) | AUROC for wrong [95% CI] |
|---|---|
| readout share, sum over layers and heads | 0.641 [0.587, 0.702] |
| readout share, max head per layer, summed | 0.641 [0.588, 0.702] |
| readout share in the state-restore set | 0.635 [0.581, 0.697] |
| best log retention, max over layers | 0.643 [0.580, 0.700] |

Top-5 layers by mean readout share: [16, 17, 18, 19, 20]; by (right - wrong) share: [16, 17, 18, 19, 20]; state-restore set: [13, 14, 15, 16, 17, 18]; overlap 3 / 3 of 5.

| layer | mean max-head share | right − wrong |
|---|---|---|
| 0 | 0.027 | +0.007 |
| 1 | 0.086 | +0.039 |
| 2 | 0.039 | +0.007 |
| 3 | 0.039 | +0.007 |
| 4 | 0.031 | +0.003 |
| 5 | 0.031 | +0.005 |
| 6 | 0.033 | +0.006 |
| 7 | 0.049 | +0.022 |
| 8 | 0.107 | +0.012 |
| 9 | 0.046 | +0.016 |
| 10 | 0.030 | +0.006 |
| 11 | 0.028 | +0.005 |
| 12 | 0.069 | +0.023 |
| 13 * | 0.055 | +0.021 |
| 14 * | 0.146 | +0.027 |
| 15 * | 0.136 | +0.035 |
| 16 * | 0.169 | +0.068 |
| 17 * | 0.180 | +0.059 |
| 18 * | 0.222 | +0.056 |
| 19 | 0.367 | +0.103 |
| 20 | 0.362 | +0.100 |
| 21 | 0.134 | +0.032 |
| 22 | 0.144 | +0.036 |
| 23 | 0.031 | +0.007 |

State-restore set, top readout head, best-kept name token: median log decay 0.00, median log erase -0.61 (nats; retention = exp(decay + erase)).

| token type (after the name, up to the call) | share of tokens | share of name loss | ratio |
|---|---|---|---|
| identifier | 48.9% | 55.8% | 1.14 |
| punctuation | 25.1% | 23.6% | 0.94 |
| newline | 8.5% | 6.9% | 0.81 |
| keyword | 5.2% | 5.2% | 1.00 |
| whitespace | 6.9% | 3.5% | 0.51 |
| comment mark | 2.0% | 2.8% | 1.38 |
| number | 3.4% | 2.2% | 0.66 |

## gla (n=363, wrong 235)

| predictor (lower = more likely wrong) | AUROC for wrong [95% CI] |
|---|---|
| readout share, sum over layers and heads | 0.606 [0.548, 0.671] |
| readout share, max head per layer, summed | 0.590 [0.532, 0.654] |
| readout share in the state-restore set | 0.606 [0.548, 0.667] |
| best log retention, max over layers | 0.563 [0.502, 0.627] |

Top-5 layers by mean readout share: [10, 12, 19, 20, 21]; by (right - wrong) share: [12, 14, 19, 20, 21]; state-restore set: [12, 13, 17, 19, 20, 21]; overlap 4 / 4 of 5.

| layer | mean max-head share | right − wrong |
|---|---|---|
| 0 | 0.001 | -0.000 |
| 1 | 0.000 | +0.000 |
| 2 | 0.003 | +0.000 |
| 3 | 0.002 | +0.000 |
| 4 | 0.001 | +0.000 |
| 5 | 0.002 | +0.001 |
| 6 | 0.001 | +0.000 |
| 7 | 0.001 | +0.000 |
| 8 | 0.005 | +0.002 |
| 9 | 0.004 | +0.001 |
| 10 | 0.021 | +0.002 |
| 11 | 0.007 | +0.002 |
| 12 * | 0.050 | +0.009 |
| 13 * | 0.007 | +0.002 |
| 14 | 0.020 | +0.008 |
| 15 | 0.013 | +0.003 |
| 16 | 0.016 | +0.004 |
| 17 * | 0.010 | +0.002 |
| 18 | 0.007 | +0.002 |
| 19 * | 0.105 | +0.023 |
| 20 * | 0.138 | +0.027 |
| 21 * | 0.109 | +0.029 |
| 22 | 0.005 | +0.003 |
| 23 | 0.002 | +0.001 |

State-restore set, top readout head, best-kept name token: median log decay -1.37, median log erase 0.00 (nats; retention = exp(decay + erase)).

| token type (after the name, up to the call) | share of tokens | share of name loss | ratio |
|---|---|---|---|
| identifier | 48.9% | 40.7% | 0.83 |
| punctuation | 25.1% | 23.9% | 0.95 |
| newline | 8.5% | 16.5% | 1.95 |
| keyword | 5.2% | 7.0% | 1.35 |
| whitespace | 6.9% | 5.3% | 0.78 |
| comment mark | 2.0% | 5.0% | 2.48 |
| number | 3.4% | 1.6% | 0.46 |

## fh_deltanet_1.3b (n=363, wrong 96)

| predictor (lower = more likely wrong) | AUROC for wrong [95% CI] |
|---|---|
| readout share, sum over layers and heads | 0.689 [0.622, 0.754] |
| readout share, max head per layer, summed | 0.711 [0.651, 0.771] |
| readout share in the top-5 readout layers (no restore run for this model) | 0.714 [0.655, 0.774] |
| best log retention, max over layers | 0.595 [0.526, 0.663] |

Top-5 layers by mean readout share: [11, 15, 16, 17, 19]; by (right - wrong) share: [11, 14, 15, 17, 19].

| layer | mean max-head share | right − wrong |
|---|---|---|
| 0 | 0.050 | +0.002 |
| 1 | 0.051 | +0.006 |
| 2 | 0.047 | +0.004 |
| 3 | 0.040 | +0.004 |
| 4 | 0.048 | +0.006 |
| 5 | 0.061 | +0.014 |
| 6 | 0.087 | +0.025 |
| 7 | 0.066 | +0.023 |
| 8 | 0.033 | +0.010 |
| 9 | 0.109 | +0.032 |
| 10 | 0.127 | +0.053 |
| 11 * | 0.199 | +0.105 |
| 12 | 0.088 | +0.047 |
| 13 | 0.031 | +0.015 |
| 14 | 0.145 | +0.068 |
| 15 * | 0.239 | +0.099 |
| 16 * | 0.148 | +0.067 |
| 17 * | 0.201 | +0.095 |
| 18 | 0.103 | +0.045 |
| 19 * | 0.153 | +0.076 |
| 20 | 0.117 | +0.045 |
| 21 | 0.074 | +0.035 |
| 22 | 0.027 | +0.011 |
| 23 | 0.012 | +0.001 |

Top-5 readout layers (no restore run for this model), top readout head, best-kept name token: median log decay 0.00, median log erase -0.47 (nats; retention = exp(decay + erase)).

| token type (after the name, up to the call) | share of tokens | share of name loss | ratio |
|---|---|---|---|
| identifier | 48.9% | 56.8% | 1.16 |
| punctuation | 25.1% | 23.9% | 0.95 |
| newline | 8.5% | 6.9% | 0.81 |
| keyword | 5.2% | 4.8% | 0.93 |
| whitespace | 6.9% | 3.4% | 0.50 |
| comment mark | 2.0% | 2.1% | 1.05 |
| number | 3.4% | 2.0% | 0.59 |

## fh_gla_1.3b (n=363, wrong 119)

| predictor (lower = more likely wrong) | AUROC for wrong [95% CI] |
|---|---|
| readout share, sum over layers and heads | 0.727 [0.669, 0.783] |
| readout share, max head per layer, summed | 0.733 [0.677, 0.787] |
| readout share in the top-5 readout layers (no restore run for this model) | 0.732 [0.676, 0.787] |
| best log retention, max over layers | 0.581 [0.516, 0.642] |

Top-5 layers by mean readout share: [11, 13, 14, 15, 17]; by (right - wrong) share: [11, 13, 14, 15, 17].

| layer | mean max-head share | right − wrong |
|---|---|---|
| 0 | 0.004 | +0.000 |
| 1 | 0.006 | +0.002 |
| 2 | 0.003 | +0.001 |
| 3 | 0.002 | +0.000 |
| 4 | 0.004 | +0.001 |
| 5 | 0.000 | +0.000 |
| 6 | 0.002 | +0.001 |
| 7 | 0.001 | +0.000 |
| 8 | 0.004 | +0.001 |
| 9 | 0.008 | +0.002 |
| 10 | 0.052 | +0.013 |
| 11 * | 0.080 | +0.035 |
| 12 | 0.012 | +0.004 |
| 13 * | 0.108 | +0.056 |
| 14 * | 0.227 | +0.106 |
| 15 * | 0.077 | +0.035 |
| 16 | 0.063 | +0.032 |
| 17 * | 0.084 | +0.038 |
| 18 | 0.010 | +0.004 |
| 19 | 0.002 | +0.001 |
| 20 | 0.002 | +0.001 |
| 21 | 0.006 | +0.001 |
| 22 | 0.002 | +0.001 |
| 23 | 0.001 | +0.000 |

Top-5 readout layers (no restore run for this model), top readout head, best-kept name token: median log decay -1.38, median log erase 0.00 (nats; retention = exp(decay + erase)).

| token type (after the name, up to the call) | share of tokens | share of name loss | ratio |
|---|---|---|---|
| identifier | 48.9% | 40.4% | 0.83 |
| punctuation | 25.1% | 24.1% | 0.96 |
| newline | 8.5% | 17.8% | 2.10 |
| keyword | 5.2% | 9.1% | 1.76 |
| whitespace | 6.9% | 4.8% | 0.70 |
| comment mark | 2.0% | 2.3% | 1.15 |
| number | 3.4% | 1.4% | 0.42 |

## fh_gla_2.7b (n=363, wrong 99)

| predictor (lower = more likely wrong) | AUROC for wrong [95% CI] |
|---|---|
| readout share, sum over layers and heads | 0.694 [0.627, 0.759] |
| readout share, max head per layer, summed | 0.710 [0.650, 0.772] |
| readout share in the top-5 readout layers (no restore run for this model) | 0.711 [0.653, 0.772] |
| best log retention, max over layers | 0.545 [0.484, 0.605] |

Top-5 layers by mean readout share: [14, 16, 17, 18, 19]; by (right - wrong) share: [14, 16, 17, 18, 19].

| layer | mean max-head share | right − wrong |
|---|---|---|
| 0 | 0.005 | +0.001 |
| 1 | 0.007 | +0.001 |
| 2 | 0.007 | +0.002 |
| 3 | 0.006 | +0.002 |
| 4 | 0.005 | +0.001 |
| 5 | 0.000 | +0.000 |
| 6 | 0.001 | +0.000 |
| 7 | 0.005 | +0.001 |
| 8 | 0.004 | +0.000 |
| 9 | 0.005 | +0.001 |
| 10 | 0.000 | +0.000 |
| 11 | 0.007 | +0.002 |
| 12 | 0.004 | +0.001 |
| 13 | 0.017 | +0.002 |
| 14 * | 0.094 | +0.030 |
| 15 | 0.011 | +0.001 |
| 16 * | 0.057 | +0.020 |
| 17 * | 0.047 | +0.029 |
| 18 * | 0.193 | +0.089 |
| 19 * | 0.224 | +0.101 |
| 20 | 0.039 | +0.012 |
| 21 | 0.010 | +0.002 |
| 22 | 0.005 | +0.001 |
| 23 | 0.017 | +0.006 |
| 24 | 0.009 | +0.003 |
| 25 | 0.005 | +0.001 |
| 26 | 0.005 | +0.002 |
| 27 | 0.004 | +0.001 |
| 28 | 0.003 | +0.001 |
| 29 | 0.003 | +0.001 |
| 30 | 0.006 | +0.002 |
| 31 | 0.001 | +0.000 |

Top-5 readout layers (no restore run for this model), top readout head, best-kept name token: median log decay -0.96, median log erase 0.00 (nats; retention = exp(decay + erase)).

| token type (after the name, up to the call) | share of tokens | share of name loss | ratio |
|---|---|---|---|
| identifier | 48.9% | 38.2% | 0.78 |
| punctuation | 25.1% | 25.3% | 1.01 |
| newline | 8.5% | 18.6% | 2.19 |
| keyword | 5.2% | 9.0% | 1.72 |
| whitespace | 6.9% | 5.2% | 0.76 |
| comment mark | 2.0% | 2.4% | 1.16 |
| number | 3.4% | 1.4% | 0.41 |

