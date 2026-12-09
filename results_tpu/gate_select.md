# Gate selectivity at the first decode step (gold-free gates; buckets only for reporting)

## m-a-p DN (ctx 363, infile 204, absent 1290, RB xfile 344)

| gate | fired ctx | fired infile | fired absent | fired RB xfile | entries passing / item (xfile, absent) |
|---|---|---|---|---|---|
| tau 0.5 | 78% | 65% | 55% | 49% | 3.3, 2.3 |
| tau 0.6 | 50% | 30% | 26% | 25% | 1.5, 0.8 |
| tau 0.7 | 25% | 15% | 9% | 8% | 0.5, 0.2 |
| z 2 | 100% | 100% | 100% | 100% | 60.3, 57.5 |
| z 2.5 | 100% | 100% | 100% | 100% | 22.9, 21.0 |
| z 3 | 100% | 100% | 100% | 99% | 10.0, 8.6 |
| z 4 | 86% | 80% | 76% | 74% | 2.7, 1.8 |
| z 2, floor 0.3 | 93% | 94% | 83% | 73% | 5.9, 3.4 |
| z 3, floor 0.3 | 87% | 84% | 72% | 56% | 3.4, 2.0 |

AUROC of the item score max-z (largest z-score of a head's top entry), xfile vs absent: 0.627; xfile vs infile: 0.561

| set | heads with mean cos ≥ 0.4 | heads with top-1 cos ≥ 0.5 | median top-1 cos | median std | cache entries (median) |
|---|---|---|---|---|---|
| ctx | 0.8% | 2.9% | 0.097 | 0.034 | 209 |
| infile | 0.6% | 2.4% | 0.103 | 0.035 | 202 |
| absent | 0.7% | 1.8% | 0.095 | 0.033 | 205 |
| RB xfile | 0.6% | 1.6% | 0.087 | 0.029 | 498 |

## fla-hub DN 1.3B (ctx 363, infile 204, absent 1290)

| gate | fired ctx | fired infile | fired absent | entries passing / item (xfile, absent) |
|---|---|---|---|---|
| tau 0.5 | 100% | 100% | 100% | 98.1, 102.8 |
| tau 0.6 | 100% | 100% | 100% | 63.8, 67.7 |
| tau 0.7 | 100% | 100% | 100% | 37.9, 40.3 |
| z 2 | 100% | 100% | 100% | 147.3, 138.0 |
| z 2.5 | 100% | 100% | 100% | 65.8, 58.7 |
| z 3 | 100% | 100% | 100% | 30.9, 25.6 |
| z 4 | 100% | 100% | 100% | 8.7, 6.2 |
| z 2, floor 0.3 | 100% | 100% | 100% | 63.6, 54.3 |
| z 3, floor 0.3 | 100% | 100% | 100% | 20.2, 14.7 |

AUROC of the item score max-z (largest z-score of a head's top entry), xfile vs absent: 0.580; xfile vs infile: 0.539

| set | heads with mean cos ≥ 0.4 | heads with top-1 cos ≥ 0.5 | median top-1 cos | median std | cache entries (median) |
|---|---|---|---|---|---|
| ctx | 8.2% | 26.1% | 0.336 | 0.094 | 209 |
| infile | 8.9% | 26.5% | 0.332 | 0.095 | 202 |
| absent | 9.1% | 25.7% | 0.326 | 0.093 | 205 |

## m-a-p GDN (ctx 363, infile 204, absent 1290, RB xfile 344)

| gate | fired ctx | fired infile | fired absent | fired RB xfile | entries passing / item (xfile, absent) |
|---|---|---|---|---|---|
| tau 0.5 | 71% | 49% | 35% | 44% | 2.2, 0.9 |
| tau 0.6 | 51% | 31% | 20% | 24% | 1.1, 0.4 |
| tau 0.7 | 29% | 11% | 7% | 9% | 0.4, 0.1 |
| z 2 | 100% | 100% | 100% | 100% | 64.4, 63.7 |
| z 2.5 | 100% | 100% | 100% | 100% | 36.5, 34.4 |
| z 3 | 100% | 100% | 100% | 100% | 21.2, 18.7 |
| z 4 | 100% | 100% | 99% | 97% | 8.1, 6.2 |
| z 2, floor 0.3 | 99% | 100% | 96% | 97% | 9.8, 6.5 |
| z 3, floor 0.3 | 98% | 96% | 86% | 86% | 7.3, 3.9 |

AUROC of the item score max-z (largest z-score of a head's top entry), xfile vs absent: 0.638; xfile vs infile: 0.627

| set | heads with mean cos ≥ 0.4 | heads with top-1 cos ≥ 0.5 | median top-1 cos | median std | cache entries (median) |
|---|---|---|---|---|---|
| ctx | 0.0% | 5.0% | 0.115 | 0.035 | 209 |
| infile | 0.0% | 2.9% | 0.115 | 0.035 | 202 |
| absent | 0.0% | 2.2% | 0.108 | 0.033 | 205 |
| RB xfile | 0.0% | 2.5% | 0.096 | 0.033 | 498 |

