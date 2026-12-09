# RepoBench rbxfile (344): P1 / CAD / P1+CAD / combo, same code path (change vs plain)

Sol rbfix teacher-forced prefix references: T 61.6; GDN plain 49.1, CAD 52.6, combo 61.6; DN plain 50.9, combo 61.3.

## GDN

| metric | n | plain | P1 | CAD | P1+CAD | combo (gen only) |
|---|---|---|---|---|---|---|
| teacher-forced prefix | 344 | 49.1 | +7.0 [+3.2, +11.0] | +4.1 [+1.7, +6.7] | +9.3 [+4.9, +13.7] | – |
| teacher-forced full | 344 | 6.7 | +4.7 [+2.0, +7.3] | +1.7 [+0.0, +3.8] | +6.1 [+2.9, +9.3] | – |
| generation first-id | 344 | 4.9 | +1.7 [-0.3, +3.8] | +0.6 [-0.6, +1.7] | +1.7 [-0.6, +4.1] | +2.9 [+0.6, +5.2] |
| generation ES | 344 | 28.8 | +0.5 [-0.7, +1.6] | -0.1 [-1.1, +1.0] | -0.1 [-1.7, +1.4] | +0.8 [-0.7, +2.4] |

## DeltaNet

| metric | n | plain | P1 |
|---|---|---|---|
| teacher-forced prefix | 344 | 51.5 | -1.7 [-5.2, +1.5] |
| teacher-forced full | 344 | 6.4 | +0.3 [-2.0, +2.6] |
| generation first-id | 344 | 4.9 | +0.6 [-1.5, +2.6] |
| generation ES | 344 | 27.2 | -1.7 [-3.2, -0.5] |

