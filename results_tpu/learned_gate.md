# Learned gate for the cache read-out (two-fold logistic regression on gold-free first-step features)

## m-a-p DN (xfile 81, infile 37, absent 82 subsampled)

AUROC xfile vs absent 0.736, xfile vs infile 0.617; gate open: xfile 59%, infile 65%, absent 52%

| bucket | metric | ungated read-out − plain | learned-gate read-out − plain |
|---|---|---|---|
| ctx | first-id | +12.3 [+2.5, +22.2] | +8.6 [+0.0, +17.3] |
| ctx | ES | +4.1 [+0.2, +8.2] | +2.2 [-1.0, +5.7] |
| infile | first-id | +2.7 [-8.1, +13.5] | +5.4 [-5.4, +16.2] |
| infile | ES | -4.5 [-10.6, +1.2] | -2.1 [-7.8, +3.2] |
| absent | first-id | +0.0 [-3.7, +3.7] | -1.2 [-3.7, +0.0] |
| absent | ES | -2.9 [-6.1, -0.0] | -2.1 [-4.4, -0.0] |
| all | first-id | +3.0 [+0.3, +5.8] | +1.6 [-0.5, +4.1] |
| all | ES | -1.5 [-3.1, +0.1] | -1.1 [-2.4, +0.1] |

## fla-hub DN 1.3B (xfile 81, infile 37, absent 82 subsampled)

AUROC xfile vs absent 0.822, xfile vs infile 0.690; gate open: xfile 32%, infile 11%, absent 7%

| bucket | metric | ungated read-out − plain | learned-gate read-out − plain |
|---|---|---|---|
| ctx | first-id | -3.7 [-14.8, +7.4] | -4.9 [-12.3, +1.2] |
| ctx | ES | -1.3 [-6.5, +4.0] | -0.3 [-3.2, +2.3] |
| infile | first-id | -8.1 [-24.3, +8.1] | -2.7 [-8.1, +0.0] |
| infile | ES | -3.9 [-10.2, +2.1] | +0.2 [-0.1, +0.7] |
| absent | first-id | -7.3 [-14.6, +0.0] | +0.0 [+0.0, +0.0] |
| absent | ES | -3.5 [-8.0, +0.7] | -0.1 [-0.7, +0.4] |
| all | first-id | -6.6 [-10.7, -2.5] | -1.4 [-3.0, +0.3] |
| all | ES | -3.1 [-5.2, -1.0] | -0.1 [-0.8, +0.5] |

## m-a-p GDN (xfile 81, infile 37, absent 82 subsampled)

AUROC xfile vs absent 0.736, xfile vs infile 0.647; gate open: xfile 86%, infile 57%, absent 52%

| bucket | metric | ungated read-out − plain | learned-gate read-out − plain |
|---|---|---|---|
| ctx | first-id | +19.8 [+9.9, +29.6] | +19.8 [+9.9, +29.6] |
| ctx | ES | +6.5 [+3.1, +10.2] | +6.0 [+2.7, +9.7] |
| infile | first-id | +0.0 [-10.8, +10.8] | +0.0 [-8.1, +8.1] |
| infile | ES | +2.6 [-1.0, +7.0] | +2.8 [+0.3, +6.6] |
| absent | first-id | -1.2 [-3.7, +0.0] | -1.2 [-3.7, +0.0] |
| absent | ES | +0.9 [-1.3, +3.0] | +0.1 [-2.0, +2.0] |
| all | first-id | +3.6 [+0.8, +6.3] | +3.6 [+1.1, +6.3] |
| all | ES | +2.3 [+1.1, +3.5] | +1.7 [+0.6, +2.9] |

## m-a-p GLA (xfile 81, infile 37, absent 82 subsampled)

AUROC xfile vs absent 0.656, xfile vs infile 0.571; gate open: xfile 4%, infile 3%, absent 1%

| bucket | metric | ungated read-out − plain | learned-gate read-out − plain |
|---|---|---|---|
| ctx | first-id | -3.7 [-8.6, +1.2] | -2.5 [-6.2, +0.0] |
| ctx | ES | -4.2 [-8.0, -0.7] | -0.7 [-2.2, +0.2] |
| infile | first-id | -13.5 [-24.3, -2.7] | +0.0 [+0.0, +0.0] |
| infile | ES | -14.9 [-22.3, -8.3] | -0.2 [-0.7, +0.0] |
| absent | first-id | -3.7 [-8.5, +0.0] | +0.0 [+0.0, +0.0] |
| absent | ES | -8.0 [-11.9, -4.3] | -0.1 [-0.3, +0.0] |
| all | first-id | -4.7 [-7.1, -2.5] | -0.5 [-1.4, +0.0] |
| all | ES | -7.9 [-9.7, -6.1] | -0.2 [-0.6, -0.0] |

