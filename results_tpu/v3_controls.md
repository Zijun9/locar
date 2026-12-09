# v3m controls (CCEval 1857 generation; change vs the same model's plain one-chip run)

## GDN: capacity and placement

| run | xfile first-id vs plain | all ES vs plain | v3m(read-out layers) minus run, xfile first-id |
|---|---|---|---|
| v3m read-out layers {10,17,18,20,21} | +14.0 [+10.2, +17.6] | +1.1 [+0.4, +1.8] | – |
| LoRA rank 8, same layers (655k) | +3.9 [+0.8, +6.9] | -0.4 [-1.1, +0.3] | +10.2 [+6.1, +14.0] |
| v3m random {8,9,14,16,23} | +1.7 [-1.1, +4.1] | -1.0 [-1.6, -0.3] | +12.4 [+8.5, +16.3] |
| v3m low share {9,11,13,16,23} | -0.3 [-2.8, +2.2] | -0.7 [-1.4, -0.0] | +14.3 [+10.2, +18.2] |

## Transformer references (xfile first-id, absolute) and gap closed by v3m on five layers

| group | model + v3m | plain | T plain | T + LoRA L17 50M | T + LoRA 5 layers 10M (matched) |
|---|---|---|---|---|---|
| m-a-p | GDN 34.7 | 20.7 | 42.4 (65%) | 38.0 (81%) | 43.5 (61%) |
| m-a-p | DN 33.9 | 21.2 | 42.4 (60%) | 38.0 (75%) | 43.5 (57%) |
| fla-hub | DN 1.3B 51.2 | 39.4 | 47.7 (143%) | – | 54.0 (81%) |

## Irrelevant block and fake name (diagnostics)

| model | irrelevant block: v3m − plain xfile first-id / all ES | fake name: xfile items whose first identifier is the fake name, plain → v3m |
|---|---|---|
| GDN | -0.6 [-1.7, +0.6] / +0.3 [-0.3, +0.9] | 9.1% → 23.4% (n=363) |
| fla-hub DN 1.3B (half 0) | +0.6 [+0.0, +1.7] / -0.7 [-1.4, -0.1] | 17.3% → 29.5% (n=173) |

## GLA with v3m (fold-clean)

| model | xfile first-id vs plain | all ES vs plain |
|---|---|---|
| m-a-p GLA | +0.6 [+0.0, +1.4] | -0.0 [-0.4, +0.3] |
| fla-hub GLA 1.3B | +0.6 [+0.0, +1.4] | +0.0 [-0.1, +0.2] |
