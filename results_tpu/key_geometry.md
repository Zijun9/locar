# Key geometry vs erasure and gate selectivity (Question 1)

Per (layer, head): mpc = mean pairwise cosine of keys; erank = effective rank of the key covariance; x_id_st = mean cosine between identifier keys and structural-token keys. Spearman ρ over heads.

## m-a-p GDN

| geometry | ρ with name loss (more negative log = more loss) | n | ρ with gate selectivity (AUROC) | n |
|---|---|---|---|---|
| mpc | +0.14 [+0.00, +0.28] | 192 | -0.26 | 40 |
| erank | +0.19 [+0.06, +0.33] | 192 | +0.15 | 40 |
| x_id_st | +0.22 [+0.07, +0.35] | 192 | -0.23 | 40 |
| mpc_id | +0.12 [-0.03, +0.26] | 192 | -0.23 | 40 |

## m-a-p DN

| geometry | ρ with name loss (more negative log = more loss) | n | ρ with gate selectivity (AUROC) | n |
|---|---|---|---|---|
| mpc | -0.00 [-0.16, +0.15] | 192 | -0.36 | 48 |
| erank | +0.83 [+0.76, +0.87] | 192 | +0.54 | 48 |
| x_id_st | +0.05 [-0.11, +0.20] | 192 | -0.29 | 48 |
| mpc_id | -0.11 [-0.26, +0.04] | 192 | -0.57 | 48 |

## m-a-p GLA

| geometry | ρ with name loss (more negative log = more loss) | n | ρ with gate selectivity (AUROC) | n |
|---|---|---|---|---|
| mpc | -0.05 [-0.22, +0.10] | 192 | -0.09 | 48 |
| erank | +0.07 [-0.08, +0.21] | 192 | +0.18 | 48 |
| x_id_st | -0.06 [-0.23, +0.11] | 192 | -0.10 | 48 |
| mpc_id | -0.21 [-0.37, -0.07] | 192 | -0.10 | 48 |

## fla-hub DN 1.3B

| geometry | ρ with name loss (more negative log = more loss) | n | ρ with gate selectivity (AUROC) | n |
|---|---|---|---|---|
| mpc | -0.34 [-0.44, -0.23] | 384 | -0.19 | 96 |
| erank | +0.49 [+0.41, +0.57] | 384 | +0.40 | 96 |
| x_id_st | -0.33 [-0.43, -0.22] | 384 | -0.18 | 96 |
| mpc_id | -0.40 [-0.49, -0.29] | 384 | -0.27 | 96 |

## fla-hub GLA 1.3B

| geometry | ρ with name loss (more negative log = more loss) | n | ρ with gate selectivity (AUROC) | n |
|---|---|---|---|---|
| mpc | -0.33 [-0.52, -0.09] | 96 | +nan | 0 |
| erank | +0.10 [-0.14, +0.32] | 96 | +nan | 0 |
| x_id_st | -0.31 [-0.52, -0.07] | 96 | +nan | 0 |
| mpc_id | -0.36 [-0.55, -0.15] | 96 | +nan | 0 |

## fla-hub DN 2.7B (held out)

| geometry | ρ with name loss (more negative log = more loss) | n | ρ with gate selectivity (AUROC) | n |
|---|---|---|---|---|
| mpc | -0.68 [-0.72, -0.62] | 640 | +nan | 0 |
| erank | +0.48 [+0.41, +0.53] | 640 | +nan | 0 |
| x_id_st | -0.68 [-0.72, -0.62] | 640 | +nan | 0 |
| mpc_id | -0.68 [-0.73, -0.63] | 640 | +nan | 0 |

## fla-hub GLA 2.7B (held out)

| geometry | ρ with name loss (more negative log = more loss) | n | ρ with gate selectivity (AUROC) | n |
|---|---|---|---|---|
| mpc | -0.09 [-0.27, +0.08] | 160 | +nan | 0 |
| erank | -0.01 [-0.19, +0.18] | 160 | +nan | 0 |
| x_id_st | -0.07 [-0.25, +0.10] | 160 | +nan | 0 |
| mpc_id | -0.12 [-0.30, +0.05] | 160 | +nan | 0 |

## m-a-p GDN 24-1 hybrid (held out)

| geometry | ρ with name loss (more negative log = more loss) | n | ρ with gate selectivity (AUROC) | n |
|---|---|---|---|---|
| mpc | +0.03 [-0.14, +0.17] | 184 | +nan | 0 |
| erank | +0.27 [+0.14, +0.43] | 184 | +nan | 0 |
| x_id_st | +0.11 [-0.05, +0.25] | 184 | +nan | 0 |
| mpc_id | +0.03 [-0.13, +0.17] | 184 | +nan | 0 |

## m-a-p GDN 12-1 hybrid

| geometry | ρ with name loss (more negative log = more loss) | n | ρ with gate selectivity (AUROC) | n |
|---|---|---|---|---|
| mpc | +nan | 0 | +nan | 0 |
| erank | +nan | 0 | +nan | 0 |
| x_id_st | +nan | 0 | +nan | 0 |
| mpc_id | +nan | 0 | +nan | 0 |

## m-a-p GDN 6-1 hybrid

| geometry | ρ with name loss (more negative log = more loss) | n | ρ with gate selectivity (AUROC) | n |
|---|---|---|---|---|
| mpc | +nan | 0 | +nan | 0 |
| erank | +nan | 0 | +nan | 0 |
| x_id_st | +nan | 0 | +nan | 0 |
| mpc_id | +nan | 0 | +nan | 0 |

## m-a-p GDN 3-1 hybrid

| geometry | ρ with name loss (more negative log = more loss) | n | ρ with gate selectivity (AUROC) | n |
|---|---|---|---|---|
| mpc | +nan | 0 | +nan | 0 |
| erank | +nan | 0 | +nan | 0 |
| x_id_st | +nan | 0 | +nan | 0 |
| mpc_id | +nan | 0 | +nan | 0 |

## Model level (key layers of each model's read-out)

| model | mean mpc | mean erank | mean x_id_st | mean head selectivity (AUROC) | cache read-out on CCEval xfile |
|---|---|---|---|---|---|
| m-a-p GDN | 0.279 | 60.7 | 0.249 | 0.539 | works (+20.7, ES +0.8) |
| m-a-p DN | 0.258 | 35.2 | 0.220 | 0.535 | partial (+10.2, ES −0.8) |
| m-a-p GLA | 0.474 | 34.3 | 0.431 | 0.512 | harmful (−4.7) |
| fla-hub DN 1.3B | 0.382 | 41.2 | 0.366 | 0.490 | fails (+2.5 n.s., ES −4.8) |
| fla-hub GLA 1.3B | 0.457 | 45.1 | 0.425 | nan | not run |
| fla-hub DN 2.7B (held out) | 0.436 | 44.3 | 0.426 | nan | pending (held-out test) |
| fla-hub GLA 2.7B (held out) | 0.492 | 44.6 | 0.461 | nan | not run |
| m-a-p GDN 24-1 hybrid (held out) | 0.189 | 69.5 | 0.157 | nan | no change (known before) |
| m-a-p GDN 12-1 hybrid | 0.207 | 66.6 | 0.173 | nan | not run |
| m-a-p GDN 6-1 hybrid | 0.192 | 67.9 | 0.158 | nan | not run |
| m-a-p GDN 3-1 hybrid | 0.221 | 63.3 | 0.186 | nan | not run |
