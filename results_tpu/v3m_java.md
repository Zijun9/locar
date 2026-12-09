# v3m on CCEval Java (Python-trained modules, no retraining, Python layer picks; vs same-path plain)

| model | n | xfile n | plain xfile first-id | xfile first-id change | all ES | infile ES | absent ES |
|---|---|---|---|---|---|---|---|
| m-a-p GDN | 1495 | 57 | 8.8 | +5.3 [+0.0, +12.3] | -0.2 [-1.1, +0.7] | -0.2 [-1.1, +0.8] | +0.2 [-2.2, +2.5] |
| m-a-p DN | 1495 | 57 | 7.0 | +5.3 [+0.0, +12.3] | +0.7 [-0.2, +1.5] | +0.9 [+0.0, +1.9] | -2.3 [-4.4, -0.4] |
| fla-hub DN 1.3B (buckets from the GDN run) | 1495 | 57 | 24.6 | +0.0 [+0.0, +0.0] | +0.6 [-0.1, +1.4] | +0.8 [+0.1, +1.7] | -0.4 [-2.1, +1.2] |

m-a-p Transformer on Java xfile (57 items): first-id 21.1 (tf_eval).
