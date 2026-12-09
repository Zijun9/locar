# Retention-based layer rule: pre-registered check and fla-hub DeltaNet decision

| model | xfile n | retention pick vs plain (first-id) | retention pick − restore set | result |
|---|---|---|---|---|
| GDN | 363 | +20.1 [+15.7, +24.8] | -0.6 [-1.9, +0.6] | pass |
| DeltaNet | 363 | +9.4 [+6.1, +12.7] | -0.8 [-4.4, +2.5] | pass |

Decision: pass for both: run fla-hub DeltaNet 1.3B.

fla-hub DeltaNet 1.3B picks (md5 halves): half 0 [11, 15, 16, 17, 19], half 1 [11, 14, 15, 17, 19]; items of half h use the other half's pick.

