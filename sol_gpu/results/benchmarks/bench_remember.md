## Remembered vs forgot (CrossCodeEval, name only in the cross-file context, names of 2+ tokens)

gain = per-token log-prob of the rest of the name with context minus without context (nats). 'no trace' = failure with gain < 0.5.

| model | n | prefix acc | median gain, all | failures | of which no trace | median gain, failures |
|---|---|---|---|---|---|---|
| Transformer | 363 | 77.1 | 1.96 | 83 | 15 (18%) | 1.60 |
| GLA | 363 | 34.7 | 1.19 | 237 | 65 (27%) | 1.30 |
| DeltaNet | 363 | 59.5 | 1.77 | 147 | 18 (12%) | 1.85 |
| Transformer 8B | 358 | 93.9 | 0.88 | 22 | 4 (18%) | 1.32 |
| Mamba-2 8B | 358 | 89.9 | 0.91 | 36 | 8 (22%) | 1.23 |
| Mamba-2-Hybrid 8B | 358 | 92.5 | 0.91 | 27 | 4 (15%) | 1.23 |
