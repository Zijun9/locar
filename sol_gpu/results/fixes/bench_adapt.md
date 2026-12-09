## Adaptive refresh (scoring, CrossCodeEval): gate on the plain model's top-1 prob at the name's first token

Chosen on the dev half (in-file loss ≤ 1, not-in-prompt loss ≤ 0.5); test-half gains vs no refresh [paired 95% CI]. Not-in-prompt bucket sampled 1 in 2.

### metric: full

| model | method | picked | cross-file only | in-file | not in prompt |
|---|---|---|---|---|---|
| gdn | fixed b | none qualifies | – | – | – |
| gdn | gated b | b=0.8, tau=0.4 | +12.3 [+7.9, +17.7] (n=203) | -2.7 [-8.1, +2.7] (n=111) | -0.3 [-1.9, +1.0] (n=313) |
| gla | fixed b | none qualifies | – | – | – |
| gla | gated b | b=0.25, tau=0.2 | +2.5 [+0.5, +4.9] (n=203) | -2.7 [-7.2, +0.9] (n=111) | +0.3 [+0.0, +1.0] (n=313) |
| deltanet | fixed b | b=0.4, tau=— | +8.9 [+4.4, +13.3] (n=203) | -5.4 [-10.8, +0.0] (n=111) | -0.3 [-1.6, +1.0] (n=313) |
| deltanet | gated b | b=0.4, tau=0.8 | +8.9 [+4.9, +13.3] (n=203) | -3.6 [-8.1, +0.9] (n=111) | -0.3 [-1.6, +1.0] (n=313) |

### metric: prefix

| model | method | picked | cross-file only | in-file | not in prompt |
|---|---|---|---|---|---|
| gdn | fixed b | b=0.1, tau=— | +3.0 [+0.5, +5.4] (n=203) | +1.8 [+0.0, +4.5] (n=111) | -0.3 [-1.6, +1.0] (n=313) |
| gdn | gated b | b=0.4, tau=0.7 | +8.4 [+4.4, +12.8] (n=203) | -1.8 [-8.1, +4.5] (n=111) | -1.0 [-3.2, +1.3] (n=313) |
| gla | fixed b | b=0.1, tau=— | +2.5 [+0.5, +4.9] (n=203) | +0.0 [-2.7, +2.7] (n=111) | +0.0 [-1.0, +1.0] (n=313) |
| gla | gated b | b=0.1, tau=— | +2.5 [+0.5, +4.9] (n=203) | +0.0 [-2.7, +2.7] (n=111) | +0.0 [-1.0, +1.0] (n=313) |
| deltanet | fixed b | none qualifies | – | – | – |
| deltanet | gated b | b=0.25, tau=0.2 | +3.9 [+1.5, +6.9] (n=203) | +0.0 [+0.0, +0.0] (n=111) | +0.0 [-1.0, +1.0] (n=313) |

