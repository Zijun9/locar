# fla-hub DeltaNet 1.3B: tau and budget by strict two-fold within fla-hub (generation, CCEval Python)

Each setting on all items (change vs same-path plain):

| tau | m | xfile first-id | all first-id | all ES |
|---|---|---|---|---|
| 0.5 | 64 | +2.5 [-1.9, +6.9] | -4.1 [-5.7, -2.7] | -4.8 [-5.7, -4.0] |
| 0.6 | 64 | -0.6 [-4.4, +3.0] | -3.3 [-4.7, -2.1] | -3.9 [-4.7, -3.1] |
| 0.6 | 32 | -1.1 [-4.7, +2.5] | -3.0 [-4.2, -1.8] | -3.3 [-4.0, -2.5] |
| 0.7 | 64 | -0.3 [-3.6, +2.8] | -2.2 [-3.3, -1.1] | -2.8 [-3.5, -2.1] |
| 0.7 | 32 | -1.9 [-5.2, +1.1] | -2.1 [-3.2, -1.0] | -2.0 [-2.7, -1.3] |

Strict two-fold: half 0 scored with ('0.7', '32'), half 1 with ('0.7', '64') (tau, m).

| bucket | n | metric | plain | two-fold − plain |
|---|---|---|---|---|
| ctx | 363 | first-id | 39.7 | -1.1 [-4.4, +1.9] |
| ctx | 363 | ES | 56.4 | -2.7 [-4.5, -1.2] |
| infile | 204 | first-id | 52.0 | -8.8 [-13.7, -3.9] |
| infile | 204 | ES | 61.4 | -4.4 [-6.9, -1.9] |
| absent | 1290 | first-id | 7.9 | -1.5 [-2.4, -0.5] |
| absent | 1290 | ES | 45.8 | -2.0 [-2.9, -1.1] |
| all | 1857 | first-id | 19.0 | -2.2 [-3.3, -1.1] |
| all | 1857 | ES | 49.6 | -2.4 [-3.1, -1.7] |

Gate firing during the first identifier (items with at least one gated write / fired share of on layer-steps):

| bucket | m-a-p DeltaNet, tau 0.5 | fla-hub tau 0.5 m 64 | fla-hub tau 0.6 m 64 | fla-hub tau 0.6 m 32 | fla-hub tau 0.7 m 64 | fla-hub tau 0.7 m 32 |
|---|---|---|---|---|---|---|
| ctx | 99% / 28.6% | 100% / 97.9% | 100% / 92.7% | 100% / 90.1% | 100% / 79.0% | 100% / 74.5% |
| infile | 98% / 25.7% | 100% / 98.5% | 100% / 93.3% | 100% / 91.3% | 100% / 80.9% | 100% / 76.9% |
| absent | 97% / 22.8% | 100% / 98.2% | 100% / 93.5% | 100% / 91.0% | 100% / 81.5% | 100% / 77.6% |
| all | 97% / 24.3% | 100% / 98.2% | 100% / 93.3% | 100% / 90.9% | 100% / 81.0% | 100% / 76.9% |
