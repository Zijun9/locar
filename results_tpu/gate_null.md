# Gold-free gate selectivity pre-check (first decode step, CCEval subsample: all xfile and infile, 1/3 of absent)

## m-a-p DN (xfile 81, infile 37, absent 82)

| gate | fired xfile | fired infile | fired absent | AUROC xfile vs absent | AUROC xfile vs infile |
|---|---|---|---|---|---|
| fixed tau 0.5 (top-1 cos, budget-free) | 96% | 89% | 87% | 0.601 | 0.512 |
| null-calibrated, q 0.95 (two-fold) | 100% | 97% | 96% | 0.655 | 0.567 |
| null-calibrated, q 0.99 (two-fold) | 81% | 73% | 61% | 0.658 | 0.559 |
| block shift: KL(p || p0) | – | – | – | 0.728 | 0.644 |
| block shift: mass onto block identifier starts | – | – | – | 0.647 | 0.587 |

## fla-hub DN 1.3B (xfile 81, infile 37, absent 82)

| gate | fired xfile | fired infile | fired absent | AUROC xfile vs absent | AUROC xfile vs infile |
|---|---|---|---|---|---|
| fixed tau 0.5 (top-1 cos, budget-free) | 100% | 100% | 100% | 0.451 | 0.504 |
| null-calibrated, q 0.95 (two-fold) | 100% | 100% | 99% | 0.691 | 0.599 |
| null-calibrated, q 0.99 (two-fold) | 93% | 86% | 91% | 0.673 | 0.599 |
| block shift: KL(p || p0) | – | – | – | 0.805 | 0.711 |
| block shift: mass onto block identifier starts | – | – | – | 0.727 | 0.613 |

## m-a-p GDN (xfile 81, infile 37, absent 82)

| gate | fired xfile | fired infile | fired absent | AUROC xfile vs absent | AUROC xfile vs infile |
|---|---|---|---|---|---|
| fixed tau 0.5 (top-1 cos, budget-free) | 72% | 59% | 40% | 0.699 | 0.538 |
| null-calibrated, q 0.95 (two-fold) | 98% | 95% | 90% | 0.685 | 0.530 |
| null-calibrated, q 0.99 (two-fold) | 85% | 86% | 63% | 0.726 | 0.539 |
| block shift: KL(p || p0) | – | – | – | 0.724 | 0.635 |
| block shift: mass onto block identifier starts | – | – | – | 0.653 | 0.608 |

## m-a-p GLA (xfile 81, infile 37, absent 82)

| gate | fired xfile | fired infile | fired absent | AUROC xfile vs absent | AUROC xfile vs infile |
|---|---|---|---|---|---|
| fixed tau 0.5 (top-1 cos, budget-free) | 100% | 100% | 100% | 0.596 | 0.535 |
| null-calibrated, q 0.95 (two-fold) | 90% | 92% | 88% | 0.471 | 0.544 |
| null-calibrated, q 0.99 (two-fold) | 64% | 59% | 63% | 0.470 | 0.563 |
| block shift: KL(p || p0) | – | – | – | 0.666 | 0.610 |
| block shift: mass onto block identifier starts | – | – | – | 0.574 | 0.546 |

