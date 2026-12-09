## Consistency checks (call-site logits vs one full forward pass)

```
transformer: call-site logits vs one full pass, 5 def16 examples (logit scale: max |logit| about 9.0)
  seg3          max |diff| 0.1250   argmax agrees 5/5
  seg18         max |diff| 0.1875   argmax agrees 5/5
  snap_restore  max |diff| 0.1250   argmax agrees 5/5
  empty_block   max |diff| 0.1250   argmax agrees 5/5
  q_hook        max |diff| 0.0000   argmax agrees 5/5
gdn: call-site logits vs one full pass, 5 def16 examples (logit scale: max |logit| about 11.9)
  seg3          max |diff| 0.1016   argmax agrees 5/5
  seg18         max |diff| 0.0967   argmax agrees 5/5
  snap_restore  max |diff| 0.1016   argmax agrees 5/5
  empty_block   max |diff| 0.0000   argmax agrees 5/5
  q_hook        max |diff| 0.0000   argmax agrees 5/5
gdn_h3 [bf16]: call-site logits vs one full pass, 5 def16 examples (logit scale: max |logit| about 10.2)
  seg3          max |diff| 0.1094   argmax agrees 5/5
  seg18         max |diff| 0.1094   argmax agrees 5/5
  snap_restore  max |diff| 0.1094   argmax agrees 5/5
  empty_block   max |diff| 0.0938   argmax agrees 5/5
  q_hook        max |diff| 0.0000   argmax agrees 5/5
transformer [fp32]: call-site logits vs one full pass, 3 def16 examples (logit scale: max |logit| about 10.2)
  seg3          max |diff| 0.0000   argmax agrees 3/3
  seg18         max |diff| 0.0000   argmax agrees 3/3
  snap_restore  max |diff| 0.0000   argmax agrees 3/3
  empty_block   max |diff| 0.0000   argmax agrees 3/3
  q_hook        max |diff| 0.0000   argmax agrees 3/3
gdn [fp32]: call-site logits vs one full pass, 3 def16 examples (logit scale: max |logit| about 10.7)
  seg3          max |diff| 0.0035   argmax agrees 3/3
  seg18         max |diff| 0.0046   argmax agrees 3/3
  snap_restore  max |diff| 0.0035   argmax agrees 3/3
  empty_block   max |diff| 0.0000   argmax agrees 3/3
  q_hook        max |diff| 0.0000   argmax agrees 3/3
gdn_h3 [fp32]: call-site logits vs one full pass, 3 def16 examples (logit scale: max |logit| about 10.1)
  seg3          max |diff| 0.0187   argmax agrees 3/3
  seg18         max |diff| 0.0088   argmax agrees 3/3
  snap_restore  max |diff| 0.0187   argmax agrees 3/3
  empty_block   max |diff| 0.0000   argmax agrees 3/3
  q_hook        max |diff| 0.0000   argmax agrees 3/3
```

## Table 4: call-site probe, 16 intervening definitions (test split by repo; chance 12.5%)

position 'call' = token before the name (candidates: whole-name embedding); 'first' = the first name token (candidates: embedding of the rest of the name)

| model | position | n test | model acc (prefix) | best layer (by val) | probe acc there | no-def control | shuffled | oldest-def control | last layer | right when model wrong (n) |
|---|---|---|---|---|---|---|---|---|---|---|
| Transformer | call | 125 | 70% | 24 | 18% | 17% | 10% | 13% | 18% | 11% (37) |
| GDN | call | 125 | 54% | 17 | 26% | 22% | 13% | 12% | 22% | 29% (58) |
| GDN hybrid 3:1 | call | 125 | 69% | 11 | 23% | 15% | 14% | 14% | 23% | 28% (39) |
| Transformer | first | 125 | 70% | 10 | 20% | 10% | 7% | 10% | 22% | 16% (37) |
| GDN | first | 125 | 54% | 22 | 34% | 25% | 15% | 14% | 26% | 31% (58) |
| GDN hybrid 3:1 | first | 125 | 69% | 19 | 39% | 20% | 14% | 14% | 38% | 33% (39) |

'right when model wrong' = probe picks the right name on test examples the model got wrong (prefix metric).

## Readout at the first name token through the model's own output layer (logit lens, no training)

8 candidates scored by the logit of the first token of the rest of each name; accuracy with the def and with the def removed (the gap is what the definition adds).

- Transformer (n=569): last layer 94% with def vs 73% without; the def first adds >= 5 points at layer 5 of 24
- GDN (n=569): last layer 94% with def vs 78% without; the def first adds >= 5 points at layer 11 of 24
- GDN hybrid 3:1 (n=569): last layer 94% with def vs 75% without; the def first adds >= 5 points at layer 18 of 24

## Table 5: which layers carry the name (accuracy, prefix metric; 4 defs → 32 defs)

| model | n | no masking | attention can't see the def | linear state reset after the def | both | attention can't see a random span (control) |
|---|---|---|---|---|---|---|
| GDN hybrid 3:1 | 300 | 74 → 56 | 17 → 17 | 67 → 54 | 17 → 16 | 74 → 56 |
| Transformer (reference) | 300 | 75 → 57 | 16 → 14 | 75 → 57 | 16 → 14 | 76 → 59 |
| GDN (reference) | 300 | 61 → 39 | 61 → 39 | 18 → 16 | 18 → 16 | 61 → 39 |

For the Transformer, 'linear state reset' does nothing (no linear layers); for GDN, 'attention can't see' does nothing.

## Figure A: can the call-site query still read the name from each linear layer's state?

- GDN, query of the token before the name (n=300): best layer at the call site = 20 with 25%; mean over layers 13% after def 7 → 14% at the call. Figure: results/figures/figA_state_gdn.png
- GDN, query of the first name token (n=400): best layer at the call site = 19 with 30%; mean over layers 21% after def 7 → 22% at the call. Figure: results/figures/figA_state_gdn_first.png
- GDN hybrid 3:1, query of the first name token (n=400): best layer at the call site = 18 with 28%; mean over layers 21% after def 7 → 20% at the call. Figure: results/figures/figA_state_gdn_h3_first.png

## Forget-gate decay over the inserted span (32 blocks' worth of tokens; no training)

log10 of how much the gates alone shrink what was stored right after the target def, slowest channel per layer (median over examples). 0 = kept, -1 = 10x smaller, -5 = gone.

**GLA** (n=200, span tokens: def32 1162, cmt32 1174, rep32 1166)

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| definitions | -0.8 | -1.2 | -0.0 | -0.1 | -0.0 | -0.0 | -1.2 | -0.6 | -0.7 | -0.2 | -0.0 | -0.2 | -0.1 | -0.1 | -0.2 | -0.0 | -0.0 | -0.1 | -0.0 | -0.0 | -0.0 | -0.0 | -0.3 | -0.1 |
| comments | -0.8 | -1.3 | -0.0 | -0.1 | -0.1 | -0.0 | -1.2 | -0.3 | -0.6 | -0.1 | -0.0 | -0.2 | -0.1 | -0.2 | -0.2 | -0.1 | -0.0 | -0.2 | -0.3 | -0.0 | -0.0 | -0.0 | -0.8 | -0.5 |
| repeated line | -0.0 | -0.8 | -0.0 | -0.1 | -0.0 | -0.0 | -0.7 | -0.6 | -0.7 | -0.5 | -0.0 | -0.1 | -0.0 | -0.1 | -0.1 | -0.1 | -0.1 | -0.2 | -0.1 | -0.0 | -0.0 | -0.0 | -0.2 | -0.1 |

**GDN** (n=200, span tokens: def32 1162, cmt32 1174, rep32 1166)

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| definitions | -62.6 | -62.0 | -307.6 | -71.0 | -0.3 | -0.2 | -2.3 | -0.2 | -0.0 | -39.4 | -0.0 | -1.3 | -0.4 | -0.8 | -0.3 | -0.1 | -0.8 | -0.0 | -0.0 | -0.2 | -0.1 | -0.1 | -0.2 | -0.7 |
| comments | -51.1 | -52.6 | -300.7 | -53.7 | -0.3 | -0.1 | -2.0 | -0.3 | -0.0 | -24.0 | -0.0 | -1.0 | -0.5 | -0.7 | -0.6 | -0.1 | -0.7 | -0.0 | -0.0 | -0.2 | -0.1 | -0.3 | -0.3 | -0.8 |
| repeated line | -65.3 | -96.5 | -255.2 | -102.5 | -0.4 | -0.2 | -1.4 | -0.1 | -0.0 | -16.5 | -0.0 | -0.3 | -0.1 | -0.0 | -0.1 | -0.0 | -0.1 | -0.0 | -0.0 | -0.1 | -0.1 | -0.6 | -0.2 | -0.8 |

**GDN hybrid 3:1 (linear layers)** (n=200, span tokens: def32 1162, cmt32 1174, rep32 1166)

| layer | 0 | 1 | 3 | 4 | 6 | 7 | 9 | 10 | 12 | 13 | 15 | 16 | 18 | 19 | 21 | 22 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| definitions | -212.9 | -26.1 | -66.6 | -30.8 | -0.8 | -79.0 | -14.1 | -29.5 | -0.2 | -10.0 | -0.2 | -0.7 | -0.5 | -20.8 | -0.7 | -0.3 |
| comments | -176.1 | -18.7 | -57.8 | -26.2 | -1.0 | -58.4 | -10.6 | -18.5 | -0.3 | -5.1 | -0.5 | -0.7 | -0.8 | -15.9 | -0.5 | -0.3 |
| repeated line | -286.6 | -42.8 | -55.1 | -26.4 | -0.5 | -33.2 | -14.7 | -11.4 | -0.1 | -1.7 | -0.1 | -1.2 | -0.1 | -9.2 | -0.1 | -0.1 |

