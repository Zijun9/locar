# v3m main table (recomputed from per-item files; within-group references only)

## CrossCodeEval Python (xfile first-id, 363 items; all ES over 1857)

| model | plain | v3m | change [95% CI] | T plain | gap closed vs T plain | matched T + LoRA | gap closed vs matched (main) | all ES change |
|---|---|---|---|---|---|---|---|---|
| m-a-p GDN | 20.7 | 34.7 | +14.0 [+10.2, +17.6] | 42.4 | 65% | 43.5 | 61% | +1.1 [+0.4, +1.8] |
| m-a-p DN | 21.2 | 33.9 | +12.7 [+9.1, +16.3] | 42.4 | 60% | 43.5 | 57% | +0.6 [-0.1, +1.2] |
| fla-hub DN 1.3B | 39.4 | 51.2 | +11.8 [+8.3, +15.4] | 47.7 | 143% | 54.0 | 81% | -0.2 [-0.8, +0.4] |
| fla-hub DN 2.7B (held out) | 40.2 | 49.0 | +8.8 [+5.8, +12.1] | 52.6 | 71% | 56.7 | 53% | +0.1 [-0.6, +0.6] |

## RepoBench Python, cross-file-only (344 items)

| model | plain first-id | v3m first-id | change [95% CI] | prefix change (TF) | ES change | T plain first-id | matched T + LoRA first-id | gap closed (first-id) vs T plain / vs matched |
|---|---|---|---|---|---|---|---|---|
| m-a-p GDN | 4.9 | 7.8 | +2.9 [+0.6, +5.2] | +7.8 [+4.1, +11.3] | -0.2 [-2.0, +1.5] | 9.6 | 10.8 | 62% / 50% |
| m-a-p DN | 4.9 | 6.7 | +1.7 [+0.0, +3.8] | +3.2 [-0.6, +6.7] | +0.2 [-1.3, +1.6] | 9.6 | 10.8 | 38% / 30% |
| fla-hub DN 1.3B | 13.4 | 18.0 | +4.7 [+2.3, +7.0] | +5.2 [+2.3, +8.1] | +1.7 [+0.2, +3.2] | 20.6 | 20.6 | 64% / 64% |
| fla-hub DN 2.7B (held out) | 17.7 | 19.2 | +1.5 [-0.3, +3.5] | +0.3 [-1.5, +2.0] | +0.5 [-0.8, +1.8] | 24.1 | 25.0 | 23% / 20% |
