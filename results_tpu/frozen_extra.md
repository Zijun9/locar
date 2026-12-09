# Seeds, training tokens, import-only harm, boundary (recomputed; `tpu/analyze_frozen_extra.py`)

## Seeds (CCEval Python: xfile first-id change / all-item ES change vs same-path plain)

| model | seed | n xfile / all | xfile first-id | all ES |
|---|---|---|---|---|
| m-a-p GDN | 0 | 363 / 1857 | +14.0 [+10.2, +17.6] | +1.1 [+0.4, +1.8] |
| m-a-p GDN | 1 | 363 / 1857 | +12.9 [+9.4, +16.5] | +0.6 [-0.1, +1.3] |
| m-a-p GDN | 2 | 363 / 1857 | +11.6 [+8.0, +15.2] | +1.0 [+0.3, +1.7] |
| m-a-p DN (fold-clean) | 0 | 363 / 1857 | +12.7 [+9.1, +16.3] | +0.6 [-0.1, +1.2] |
| m-a-p DN (fold-clean) | 1 | 363 / 1857 | +11.6 [+8.0, +15.2] | +0.1 [-0.6, +0.7] |

## Training tokens (GDN, five layers, seed 0)

| tokens | n xfile / all | xfile first-id | all ES |
|---|---|---|---|
| 2M | 363 / 1857 | +12.1 [+8.5, +15.7] | +1.0 [+0.3, +1.6] |
| 5M | 363 / 1857 | +13.5 [+9.9, +17.1] | +1.4 [+0.7, +2.0] |
| 10M | 363 / 1857 | +14.0 [+10.2, +17.6] | +1.1 [+0.4, +1.8] |

## Harm: RepoBench import-only (name reachable in-file through the imports)

| model | n | first-id change | ES change |
|---|---|---|---|
| m-a-p GDN | 1147 | +0.3 [-0.2, +0.9] | +0.4 [-0.3, +1.1] |
| m-a-p DN | 1147 | +0.0 [-0.6, +0.6] | +0.1 [-0.7, +0.8] |
| fla-hub DN 1.3B | 1148 | +0.7 [-0.3, +1.7] | +0.2 [-0.5, +1.0] |
| m-a-p GDN LoRA rank 64 | 1147 | +0.1 [-0.6, +0.7] | +1.0 [+0.1, +1.9] |

## Boundary (CCEval Python)

| model | n xfile / all | xfile first-id | all ES |
|---|---|---|---|
| m-a-p GLA | 363 / 1857 | +0.6 [+0.0, +1.4] | -0.0 [-0.4, +0.3] |
| fla-hub GLA 1.3B | 363 / 1857 | +0.6 [+0.0, +1.4] | +0.0 [-0.1, +0.2] |
| m-a-p GDN 24-1 hybrid | 363 / 1857 | -0.8 [-3.6, +1.9] | -0.2 [-0.9, +0.4] |
