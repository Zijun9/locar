# Fix scoreboard (existing runs only; change vs the same model without fix)

| model | benchmark | arm | plain xfile first-id | xfile first-id | xfile prefix (TF) | all ES | infile ES | absent ES | pass | baseline / note |
|---|---|---|---|---|---|---|---|---|---|---|
| m-a-p GDN | CCEval | read-out | 20.4 | +20.7 [+16.0, +25.3] | – | +0.8 [+0.3, +1.3] | +0.6 [-0.9, +2.2] | -0.4 [-0.9, +0.1] | PASS | same-path |
| m-a-p GDN | CCEval | CAD | 20.4 | +7.4 [+4.4, +10.7] | – | +0.3 [-0.1, +0.7] | -0.6 [-2.4, +1.1] | -0.1 [-0.5, +0.3] | PASS | same-path |
| m-a-p GDN | CCEval | combo | 20.4 | +13.8 [+9.9, +17.6] | – | -0.2 [-0.8, +0.4] | -1.9 [-4.1, +0.2] | -1.3 [-2.0, -0.7] | PASS | same-path |
| m-a-p DN | CCEval | read-out | 21.5 | +10.2 [+6.3, +14.6] | – | -0.8 [-1.4, -0.2] | -4.4 [-6.6, -2.5] | -1.4 [-2.0, -0.7] | fail | same-path |
| m-a-p DN | CCEval | CAD | 21.5 | +8.0 [+4.7, +11.3] | – | -0.3 [-0.7, +0.2] | -1.1 [-2.6, +0.2] | -0.8 [-1.3, -0.3] | PASS | same-path |
| m-a-p DN | CCEval | combo | 21.5 | +15.7 [+11.0, +20.7] | – | -1.3 [-2.0, -0.6] | -4.7 [-6.8, -2.5] | -2.3 [-3.0, -1.5] | fail | same-path |
| m-a-p GLA | CCEval | read-out | 9.9 | -4.7 [-7.4, -1.9] | – | -6.5 [-7.3, -5.7] | -9.3 [-12.5, -6.0] | -5.7 [-6.6, -4.8] | fail | tf_eval; cap 256 (no uncapped GLA run) |
| m-a-p GLA | CCEval | CAD | 9.9 | +5.0 [+2.2, +8.0] | – | -0.2 [-0.6, +0.2] | -0.7 [-2.1, +0.7] | -0.4 [-0.9, +0.1] | PASS | tf_eval |
| m-a-p GLA | CCEval | combo | 9.9 | +11.6 [+7.2, +16.3] | – | -1.7 [-2.4, -0.9] | -3.0 [-5.4, -0.3] | -2.5 [-3.3, -1.7] | fail | tf_eval |
| fla-hub DN 1.3B | CCEval | read-out | 39.7 | +2.5 [-1.9, +6.9] | – | -4.8 [-5.7, -4.0] | -6.5 [-9.5, -3.5] | -5.4 [-6.5, -4.4] | fail | same-path |
| fla-hub DN 1.3B | CCEval | CAD | – | not run | – | – | – | – | – | |
| fla-hub DN 1.3B | CCEval | combo | – | not run | – | – | – | – | – | |
| fla-hub GLA 1.3B | CCEval | read-out | – | not run | – | – | – | – | – | |
| fla-hub GLA 1.3B | CCEval | CAD | – | not run | – | – | – | – | – | |
| fla-hub GLA 1.3B | CCEval | combo | – | not run | – | – | – | – | – | |
| m-a-p GDN | RB xfile | read-out | 4.9 | +2.6 [+0.9, +4.7] | +10.5 [+6.4, +14.8] | +0.2 [-1.1, +1.5] | – | – | PASS | same-path |
| m-a-p GDN | RB xfile | CAD | 4.9 | +0.6 [-0.6, +1.7] | +4.1 [+1.7, +6.7] | -0.1 [-1.1, +1.0] | – | – | fail | same-path |
| m-a-p GDN | RB xfile | combo | 4.9 | +2.9 [+0.6, +5.2] | – | +0.8 [-0.7, +2.4] | – | – | PASS | same-path; generation only |
| m-a-p DN | RB xfile | read-out | 4.9 | +0.9 [-1.2, +2.9] | -3.8 [-7.3, -0.6] | -1.4 [-2.7, -0.2] | – | – | fail | same-path |
| m-a-p DN | RB xfile | CAD | – | not run | – | – | – | – | – | |
| m-a-p DN | RB xfile | combo | – | not run | – | – | – | – | – | |
| m-a-p GLA | RB xfile | read-out | – | not run | – | – | – | – | – | |
| m-a-p GLA | RB xfile | CAD | – | not run | – | – | – | – | – | |
| m-a-p GLA | RB xfile | combo | – | not run | – | – | – | – | – | |
| fla-hub DN 1.3B | RB xfile | read-out | – | not run | – | – | – | – | – | |
| fla-hub DN 1.3B | RB xfile | CAD | – | not run | – | – | – | – | – | |
| fla-hub DN 1.3B | RB xfile | combo | – | not run | – | – | – | – | – | |
| fla-hub GLA 1.3B | RB xfile | read-out | – | not run | – | – | – | – | – | |
| fla-hub GLA 1.3B | RB xfile | CAD | – | not run | – | – | – | – | – | |
| fla-hub GLA 1.3B | RB xfile | combo | – | not run | – | – | – | – | – | |

RepoBench import-only (1147, harm check; name reachable in-file via the import):

| model | arm | first-id | prefix (TF) | ES |
|---|---|---|---|---|
| m-a-p GDN | read-out | -0.1 [-0.5, +0.3] | +2.2 [+0.3, +4.1] | +0.1 [-0.2, +0.4] |
| m-a-p DN | read-out | not run | – | – |
| m-a-p GLA | read-out | not run | – | – |
| fla-hub DN 1.3B | read-out | not run | – | – |
| fla-hub GLA 1.3B | read-out | not run | – | – |
