# Experiment A: retention of the name's writes (CrossCodeEval cross-file-only, CPU fp32)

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
| identifier | 48.9% | 40.1% | 0.82 |
| punctuation | 25.1% | 24.7% | 0.98 |
| newline | 8.5% | 16.7% | 1.97 |
| keyword | 5.2% | 6.5% | 1.24 |
| whitespace | 6.9% | 6.1% | 0.89 |
| comment mark | 2.0% | 4.1% | 2.03 |
| number | 3.4% | 1.8% | 0.53 |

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

