# GDN P1 (vwbb, tau 0.5): Transformer comparison and checks (generation, CrossCodeEval Python)

## 1. Absolute scores on the 1857 items covered by all runs

| bucket | n | metric | T | T + CAD (alpha 0.5 / 0.25) | GDN | GDN + combo | GDN + vwbb0.5 | combo closes | vwbb closes |
|---|---|---|---|---|---|---|---|---|---|
| ctx | 363 | first-id | 42.4 | 46.8 | 20.4 | 34.2 | 40.5 | 62% [45, 81] | 91% [71, 115] |
| ctx | 363 | ES | 53.1 | 54.8 | 43.6 | 48.1 | 48.6 | 47% [30, 65] | 52% [36, 73] |
| infile | 204 | first-id | 40.2 | 37.3 | 29.9 | 27.0 | 29.9 | -29% [-100, 8] | 0% [-58, 40] |
| infile | 204 | ES | 54.0 | 53.2 | 48.6 | 47.1 | 49.3 | -28% [-116, 10] | 13% [-18, 45] |
| absent | 1290 | first-id | 3.8 | 3.3 | 2.8 | 2.1 | 2.4 | -69% [-250, -16] | -38% [-73, -13] |
| absent | 1290 | ES | 39.9 | 39.3 | 38.3 | 36.9 | 37.8 | -87% [-234, -38] | -29% [-112, 5] |
| all | 1857 | first-id | 15.3 | 15.6 | 9.2 | 11.1 | 12.9 | 31% [14, 47] | 60% [44, 78] |
| all | 1857 | ES | 44.1 | 43.9 | 40.5 | 40.2 | 41.2 | -8% [-29, 8] | 20% [5, 35] |

Gap closure = (GDN + fix - GDN) / (T - GDN) on the same items; where T - GDN is small or negative (infile / absent) the ratio is not meaningful.

## 2. Firing (rerun with stats; identical predictions to the vwbb0.5 run on 1857/1857 items)

| bucket | n | items with any gated write | fired / on layer-steps |
|---|---|---|---|
| ctx | 363 | 87.9% | 18.6% |
| infile | 204 | 65.7% | 12.4% |
| absent | 1290 | 52.2% | 8.4% |
| all | 1857 | 60.7% | 11.0% |

## 3. Random head budget (same budget values, shuffled over layer x head)

| bucket | n | metric | readout budget vs plain | this vs plain | this - readout |
|---|---|---|---|---|---|
| ctx | 363 | first-id | +20.1 [+15.7, +24.8] | +8.3 [+5.2, +11.3] | -11.8 [-16.0, -8.0] |
| ctx | 363 | ES | +5.0 [+3.2, +6.8] | +2.7 [+1.3, +4.0] | -2.3 [-3.9, -0.9] |
| infile | 204 | first-id | +0.0 [-3.9, +3.9] | +1.5 [-0.5, +3.4] | +1.5 [-2.5, +5.4] |
| infile | 204 | ES | +0.7 [-0.7, +2.2] | +0.9 [-0.0, +1.8] | +0.2 [-1.4, +1.5] |
| absent | 1290 | first-id | -0.4 [-0.9, +0.1] | -0.1 [-0.2, +0.0] | +0.3 [-0.1, +0.8] |
| absent | 1290 | ES | -0.5 [-1.0, +0.0] | -0.2 [-0.5, +0.2] | +0.3 [-0.1, +0.8] |
| all | 1857 | first-id | +3.7 [+2.6, +4.8] | +1.7 [+1.1, +2.4] | -1.9 [-2.9, -1.0] |
| all | 1857 | ES | +0.7 [+0.2, +1.2] | +0.5 [+0.2, +0.9] | -0.2 [-0.6, +0.2] |

## 4. Fake-name control (DIAGNOSTIC: gold name renamed in the cached block only)

| bucket | n | metric | readout budget vs plain | this vs plain | this - readout |
|---|---|---|---|---|---|
| ctx | 363 | first-id | +20.1 [+15.7, +24.8] | -11.3 [-14.9, -8.0] | -31.4 [-36.4, -26.4] |
| ctx | 363 | ES | +5.0 [+3.2, +6.8] | -4.9 [-6.7, -3.3] | -9.9 [-11.9, -7.9] |
| infile | 204 | first-id | +0.0 [-3.9, +3.9] | -8.8 [-13.2, -4.9] | -8.8 [-12.7, -5.4] |
| infile | 204 | ES | +0.7 [-0.7, +2.2] | -2.5 [-4.2, -0.8] | -3.2 [-4.9, -1.6] |
| absent | 1290 | first-id | -0.4 [-0.9, +0.1] | -0.4 [-0.9, +0.1] | +0.0 [+0.0, +0.0] |
| absent | 1290 | ES | -0.5 [-1.0, +0.0] | -0.5 [-1.0, +0.0] | -0.0 [-0.2, +0.1] |
| all | 1857 | first-id | +3.7 [+2.6, +4.8] | -3.4 [-4.4, -2.5] | -7.1 [-8.3, -6.0] |
| all | 1857 | ES | +0.7 [+0.2, +1.2] | -1.6 [-2.1, -1.0] | -2.3 [-2.8, -1.8] |

ctx items with the name renamed (n=363): first identifier = the fake name in 0.3% (fake cache), 0.0% (real cache), 0.0% (plain).


