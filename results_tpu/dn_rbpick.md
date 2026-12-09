# DeltaNet RepoBench read-out with layers picked from the RepoBench retention

Picks (md5 halves): {'0': [15, 18, 19, 20, 21], '1': [1, 15, 18, 20, 21]}; restore sets from CCEval: {13,15,16,17,18} / {14,15,16,17,18}. Uncapped cache, same-path plain.

| metric | n | plain | RB-picked layers | CCEval restore sets | RB-picked − restore |
|---|---|---|---|---|---|
| teacher-forced prefix | 344 | 51.5 | -2.0 [-4.7, +0.3] | -3.8 [-7.3, -0.6] | +1.7 [-1.2, +4.7] |
| teacher-forced full | 344 | 6.4 | +0.3 [-0.9, +1.5] | +0.9 [-1.2, +3.2] | -0.6 [-2.6, +1.2] |
| generation first-id | 344 | 4.9 | -0.3 [-1.2, +0.6] | +0.9 [-1.2, +2.9] | -1.2 [-2.9, +0.6] |
| generation ES | 344 | 27.2 | -0.0 [-0.7, +0.6] | -1.4 [-2.7, -0.2] | +1.4 [+0.2, +2.7] |
