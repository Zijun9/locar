## Name fading on unmodified CrossCodeEval (name only in the cross-file context)

Call line moved to t% of the way from the context chunk mentioning the name to the real completion point; prefix metric (rest of the name given its first token).

363 examples; mean tokens between the mention chunk and the call: t0: 0, t25: 205, t50: 420, t75: 635, t100: 863

| model | t0 | t25 | t50 | t75 | t100 |
|---|---|---|---|---|---|
| Transformer | 82.6 | 76.9 | 72.7 | 71.6 | 77.4 |
| GLA | 69.7 | 55.4 | 43.0 | 36.9 | 34.7 |
| DeltaNet | 74.1 | 65.8 | 60.3 | 55.1 | 59.8 |
| GDN | 75.8 | 69.7 | 60.1 | 57.3 | 60.1 |
| GDN hybrid 3-1 | 82.6 | 76.0 | 72.2 | 70.8 | 78.5 |
| GDN hybrid 12-1 | 82.9 | 75.8 | 72.2 | 71.6 | 73.3 |

## Attention masking on unmodified CrossCodeEval (hybrids; name only in the cross-file context)

| model | n | no masking | attention cannot see the cross-file context |
|---|---|---|---|
| GDN hybrid 3-1 | 363 | 78.5 | 18.2 |
| GDN hybrid 12-1 | 363 | 73.6 | 22.0 |
| Mamba-2-Hybrid 8B | 358 | 92.5 | 38.5 |
