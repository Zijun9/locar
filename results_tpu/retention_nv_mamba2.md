# Experiment A: retention of the name's writes (CrossCodeEval cross-file-only, CPU fp32)

## nv_mamba2 (n=358, wrong 37)

| predictor (lower = more likely wrong) | AUROC for wrong [95% CI] |
|---|---|
| readout share, sum over layers and heads | 0.719 [0.629, 0.804] |
| readout share, max head per layer, summed | 0.734 [0.652, 0.812] |
| readout share in the top-5 readout layers (no restore run for this model) | 0.729 [0.644, 0.812] |
| best log retention, max over layers | 0.631 [0.537, 0.726] |

Top-5 layers by mean readout share: [4, 11, 13, 37, 38]; by (right - wrong) share: [13, 21, 22, 37, 38].

| layer | mean max-head share | right − wrong |
|---|---|---|
| 0 | 0.005 | +0.003 |
| 1 | 0.046 | +0.006 |
| 2 | 0.022 | +0.013 |
| 3 | 0.091 | +0.022 |
| 4 * | 0.411 | +0.176 |
| 5 | 0.068 | +0.034 |
| 6 | 0.222 | +0.064 |
| 7 | 0.073 | +0.007 |
| 8 | 0.301 | +0.057 |
| 9 | 0.059 | +0.004 |
| 10 | 0.060 | +0.011 |
| 11 * | 0.428 | +0.160 |
| 12 | 0.114 | +0.026 |
| 13 * | 0.488 | +0.201 |
| 14 | 0.310 | +0.055 |
| 15 | 0.304 | +0.094 |
| 16 | 0.323 | +0.045 |
| 17 | 0.102 | +0.036 |
| 18 | 0.187 | +0.089 |
| 19 | 0.213 | +0.070 |
| 20 | 0.260 | +0.146 |
| 21 | 0.374 | +0.188 |
| 22 | 0.375 | +0.202 |
| 23 | 0.257 | +0.103 |
| 24 | 0.233 | +0.066 |
| 25 | 0.351 | +0.130 |
| 26 | 0.373 | +0.181 |
| 27 | 0.097 | +0.042 |
| 28 | 0.241 | +0.038 |
| 29 | 0.311 | +0.101 |
| 30 | 0.350 | +0.098 |
| 31 | 0.371 | +0.154 |
| 32 | 0.185 | +0.065 |
| 33 | 0.380 | +0.146 |
| 34 | 0.282 | +0.057 |
| 35 | 0.253 | +0.069 |
| 36 | 0.206 | +0.088 |
| 37 * | 0.434 | +0.186 |
| 38 * | 0.516 | +0.205 |
| 39 | 0.238 | +0.111 |
| 40 | 0.328 | +0.134 |
| 41 | 0.120 | +0.045 |
| 42 | 0.148 | +0.078 |
| 43 | 0.056 | +0.034 |
| 44 | 0.039 | +0.010 |
| 45 | 0.294 | +0.045 |
| 46 | 0.173 | +0.074 |
| 47 | 0.105 | +0.040 |
| 48 | 0.191 | +0.091 |
| 49 | 0.014 | +0.006 |
| 50 | 0.137 | +0.093 |
| 51 | 0.024 | +0.011 |
| 52 | 0.024 | +0.006 |
| 53 | 0.025 | +0.008 |
| 54 | 0.016 | +0.005 |
| 55 | 0.018 | +0.007 |

Top-5 readout layers (no restore run for this model), top readout head, best-kept name token: median log decay -0.59, median log erase 0.00 (nats; retention = exp(decay + erase)).

| token type (after the name, up to the call) | share of tokens | share of name loss | ratio |
|---|---|---|---|
| identifier | 47.5% | 78.0% | 1.64 |
| punctuation | 25.8% | 19.5% | 0.76 |
| number | 3.6% | 1.0% | 0.28 |
| keyword | 5.2% | 0.7% | 0.14 |
| newline | 8.8% | 0.6% | 0.07 |
| comment mark | 2.2% | 0.2% | 0.07 |
| whitespace | 6.9% | 0.0% | 0.00 |

