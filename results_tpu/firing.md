# Firing-conditioned breakdown of the cache read-out (fixed tau 0.5, uncapped; CCEval 1857; change vs same-path plain)

fired = the gate passed at least one cache entry during the first identifier (gold-free). Columns: share of the bucket that fired; plain accuracy and read-out change in the fired and not-fired groups.

## m-a-p GDN (n=1857)

| bucket | metric | fired share | plain, fired | plain, not fired | change, fired | change, not fired |
|---|---|---|---|---|---|---|
| ctx (363) | first-id | 88% (319) | 22.9 | 2.3 | +23.5 [+18.2, +28.5] | +0.0 [+0.0, +0.0] |
| ctx (363) | ES | 88% (319) | 44.7 | 35.1 | +5.8 [+3.8, +7.8] | +0.0 [+0.0, +0.0] |
| infile (204) | first-id | 66% (135) | 39.3 | 14.5 | -0.7 [-7.4, +5.9] | +0.0 [+0.0, +0.0] |
| infile (204) | ES | 66% (135) | 53.1 | 41.0 | +0.9 [-1.4, +3.3] | +0.0 [+0.0, +0.0] |
| absent (1290) | first-id | 52% (676) | 2.1 | 3.6 | -0.7 [-1.6, +0.1] | +0.0 [+0.0, +0.0] |
| absent (1290) | ES | 52% (676) | 39.3 | 36.9 | -0.7 [-1.6, +0.2] | +0.0 [+0.0, +0.0] |
| all (1857) | first-id | 61% (1130) | 12.4 | 4.5 | +6.1 [+4.3, +8.0] | +0.0 [+0.0, +0.0] |
| all (1857) | ES | 61% (1130) | 42.5 | 37.2 | +1.3 [+0.5, +2.1] | +0.0 [+0.0, +0.0] |

## m-a-p DeltaNet (n=1857)

| bucket | metric | fired share | plain, fired | plain, not fired | change, fired | change, not fired |
|---|---|---|---|---|---|---|
| ctx (363) | first-id | 99% (359) | 21.7 | 0.0 | +10.3 [+6.1, +14.5] | +0.0 [+0.0, +0.0] |
| ctx (363) | ES | 99% (359) | 44.3 | 34.8 | +3.3 [+1.7, +4.9] | +0.0 [+0.0, +0.0] |
| infile (204) | first-id | 98% (199) | 30.2 | 0.0 | -1.0 [-5.0, +3.5] | +0.0 [+0.0, +0.0] |
| infile (204) | ES | 98% (199) | 52.0 | 21.8 | -4.6 [-6.7, -2.4] | +0.0 [+0.0, +0.0] |
| absent (1290) | first-id | 97% (1245) | 2.6 | 0.0 | +0.2 [-0.4, +0.7] | +0.0 [+0.0, +0.0] |
| absent (1290) | ES | 97% (1245) | 38.1 | 28.9 | -1.4 [-2.1, -0.7] | +0.0 [+0.0, +0.0] |
| all (1857) | first-id | 97% (1803) | 9.4 | 0.0 | +2.1 [+1.1, +3.2] | +0.0 [+0.0, +0.0] |
| all (1857) | ES | 97% (1803) | 40.9 | 28.7 | -0.8 [-1.4, -0.2] | +0.0 [+0.0, +0.0] |

## fla-hub DeltaNet 1.3B (n=1857)

| bucket | metric | fired share | plain, fired | plain, not fired | change, fired | change, not fired |
|---|---|---|---|---|---|---|
| ctx (363) | first-id | 100% (363) | 39.7 | – | +2.5 [-1.9, +6.9] | – |
| ctx (363) | ES | 100% (363) | 56.4 | – | -1.8 [-4.0, +0.5] | – |
| infile (204) | first-id | 100% (204) | 52.0 | – | -15.2 [-22.1, -8.3] | – |
| infile (204) | ES | 100% (204) | 61.4 | – | -6.5 [-9.5, -3.5] | – |
| absent (1290) | first-id | 100% (1290) | 7.9 | – | -4.3 [-5.5, -3.1] | – |
| absent (1290) | ES | 100% (1290) | 45.8 | – | -5.4 [-6.5, -4.4] | – |
| all (1857) | first-id | 100% (1857) | 19.0 | – | -4.1 [-5.7, -2.7] | – |
| all (1857) | ES | 100% (1857) | 49.6 | – | -4.8 [-5.7, -4.0] | – |

## GDN 24-1 hybrid (n=1857)

| bucket | metric | fired share | plain, fired | plain, not fired | change, fired | change, not fired |
|---|---|---|---|---|---|---|
| ctx (363) | first-id | 21% (76) | 77.6 | 27.5 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| ctx (363) | ES | 21% (76) | 61.0 | 46.3 | +1.1 [-0.2, +2.7] | +0.0 [+0.0, +0.0] |
| infile (204) | first-id | 5% (10) | 50.0 | 35.1 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| infile (204) | ES | 5% (10) | 45.6 | 52.4 | +0.1 [-1.8, +2.1] | +0.0 [+0.0, +0.0] |
| absent (1290) | first-id | 5% (65) | 0.0 | 3.6 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| absent (1290) | ES | 5% (65) | 41.0 | 38.2 | -0.4 [-2.0, +1.2] | +0.0 [+0.0, +0.0] |
| all (1857) | first-id | 8% (151) | 42.4 | 11.2 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| all (1857) | ES | 8% (151) | 51.4 | 41.2 | +0.4 [-0.6, +1.4] | +0.0 [+0.0, +0.0] |

## Summary

- m-a-p GDN: fired on 88% of xfile items and 52% of absent items; 0 of 727 not-fired items have a different prediction from plain.
- m-a-p DeltaNet: fired on 99% of xfile items and 97% of absent items; 0 of 54 not-fired items have a different prediction from plain.
- fla-hub DeltaNet 1.3B: fired on 100% of xfile items and 100% of absent items; 0 of 0 not-fired items have a different prediction from plain.
- GDN 24-1 hybrid: fired on 21% of xfile items and 5% of absent items; 0 of 1706 not-fired items have a different prediction from plain.
