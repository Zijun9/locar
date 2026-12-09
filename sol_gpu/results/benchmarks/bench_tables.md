# Unmodified benchmarks

### cceval — m-a-p 1.3B (same 100B FineWeb-Edu tokens): 2665 examples with context (same for every model)

| model | EM | ES | ID-EM | ID-F1 | name, full | name, prefix (first token given) | no-ctx EM | no-ctx ES | no-ctx name full |
|---|---|---|---|---|---|---|---|---|---|
| Transformer | 0.9 | 42.4 | 4.1 | 23.8 | 17.9 | 34.0 (n=1858) | 0.5 | 39.1 | 8.8 |
| GLA | 0.3 | 36.5 (-5.9 [-6.8, -5.1]) | 1.7 | 15.4 | 7.8 | 22.1 (n=1858) | 0.2 | 35.8 | 5.7 |
| DeltaNet | 0.5 | 39.4 (-3.0 [-3.8, -2.3]) | 2.3 | 18.6 | 12.5 | 29.3 (n=1858) | 0.4 | 37.3 | 6.8 |
| GDN | 0.4 | 39.5 (-2.8 [-3.7, -2.1]) | 2.4 | 18.9 | 12.3 | 29.2 (n=1858) | 0.3 | 38.3 | 7.5 |
| GDN hybrid 3-1 | 1.2 | 42.5 (+0.1 [-0.6, +0.8]) | 4.2 | 23.3 | 17.9 | 34.4 (n=1858) | 0.9 | 38.8 | 8.9 |
| GDN hybrid 12-1 | 0.6 | 41.4 (-1.0 [-1.7, -0.2]) | 3.3 | 22.0 | 15.9 | 32.1 (n=1858) | 0.5 | 38.7 | 8.0 |

Name copying (prefix metric, first token given) by distance from the last earlier mention of the name to the call; difference vs Transformer with paired bootstrap 95% CI:

| model | name not in the prompt | < 256 tokens | 256–1023 | ≥ 1024 |
|---|---|---|---|---|
| Transformer | 14.6 (n=1291) | 82.3 (n=164) | 79.5 (n=263) | 70.7 (n=140) |
| GLA | 12.5 (-2.1 [-3.6, -0.5]) | 65.9 (-16.5 [-23.8, -7.9]) | 40.7 (-38.8 [-45.6, -32.3]) | 23.6 (-47.1 [-55.7, -39.3]) |
| DeltaNet | 14.1 (-0.5 [-2.2, +1.1]) | 74.4 (-7.9 [-14.6, -1.2]) | 63.5 (-16.0 [-21.7, -10.6]) | 52.9 (-17.9 [-26.4, -10.0]) |
| GDN | 13.8 (-0.9 [-2.5, +0.9]) | 72.6 (-9.8 [-16.5, -3.0]) | 65.0 (-14.4 [-19.4, -9.1]) | 53.6 (-17.1 [-25.0, -9.3]) |
| GDN hybrid 3-1 | 14.6 (-0.1 [-1.7, +1.3]) | 84.1 (+1.8 [-3.7, +7.3]) | 80.2 (+0.8 [-3.4, +4.6]) | 72.9 (+2.1 [-2.9, +7.9]) |
| GDN hybrid 12-1 | 14.1 (-0.5 [-2.0, +1.0]) | 73.2 (-9.1 [-15.2, -3.7]) | 75.3 (-4.2 [-8.4, +0.0]) | 68.6 (-2.1 [-7.9, +2.9]) |

Line exact match by the same distance buckets (difference vs Transformer):

| model | name not in the prompt | < 256 tokens | 256–1023 | ≥ 1024 |
|---|---|---|---|---|
| Transformer | 0.3 | 2.0 | 2.5 | 0.5 |
| GLA | 0.2 (-0.1) | 0.6 (-1.4) | 0.2 (-2.3) | 0.5 (+0.0) |
| DeltaNet | 0.1 (-0.2) | 0.8 (-1.1) | 1.4 (-1.1) | 0.5 (+0.0) |
| GDN | 0.2 (-0.1) | 0.6 (-1.4) | 1.1 (-1.4) | 0.5 (+0.0) |
| GDN hybrid 3-1 | 0.4 (+0.1) | 2.8 (+0.8) | 2.5 (+0.0) | 2.6 (+2.1) |
| GDN hybrid 12-1 | 0.2 (-0.1) | 1.4 (-0.6) | 1.1 (-1.4) | 0.5 (+0.0) |

### cceval — NVIDIA 8B (same 3.5T tokens incl. code): 2665 examples with context (same for every model)

| model | EM | ES | ID-EM | ID-F1 | name, full | name, prefix (first token given) | no-ctx EM | no-ctx ES | no-ctx name full |
|---|---|---|---|---|---|---|---|---|---|
| Transformer 8B | 10.4 | 61.0 | 17.8 | 49.5 | 40.0 | 53.4 (n=1794) | 3.9 | 56.0 | 27.2 |
| Mamba-2 8B | 9.7 | 60.4 (-0.7 [-1.3, +0.0]) | 17.4 | 48.1 | 38.3 | 52.1 (n=1794) | 3.9 | 55.3 | 26.6 |
| Mamba-2-Hybrid 8B | 10.3 | 61.5 (+0.5 [-0.1, +1.1]) | 18.0 | 49.8 | 40.1 | 54.0 (n=1794) | 4.3 | 56.4 | 27.8 |

Name copying (prefix metric, first token given) by distance from the last earlier mention of the name to the call; difference vs Transformer 8B with paired bootstrap 95% CI:

| model | name not in the prompt | < 256 tokens | 256–1023 | ≥ 1024 |
|---|---|---|---|---|
| Transformer 8B | 35.7 (n=1242) | 92.3 (n=156) | 92.7 (n=260) | 94.9 (n=136) |
| Mamba-2 8B | 35.7 (-0.1 [-1.9, +1.7]) | 88.5 (-3.8 [-7.1, -1.3]) | 91.2 (-1.5 [-4.2, +0.8]) | 86.0 (-8.8 [-14.7, -3.7]) |
| Mamba-2-Hybrid 8B | 37.4 (+1.7 [-0.1, +3.4]) | 89.1 (-3.2 [-5.8, -0.6]) | 93.1 (+0.4 [-2.3, +3.5]) | 89.7 (-5.1 [-9.6, -0.7]) |

Line exact match by the same distance buckets (difference vs Transformer 8B):

| model | name not in the prompt | < 256 tokens | 256–1023 | ≥ 1024 |
|---|---|---|---|---|
| Transformer 8B | 4.1 | 17.1 | 19.8 | 29.6 |
| Mamba-2 8B | 4.0 (-0.1) | 18.2 (+1.1) | 19.1 (-0.7) | 20.9 (-8.7) |
| Mamba-2-Hybrid 8B | 4.0 (-0.1) | 16.0 (-1.1) | 22.2 (+2.5) | 25.5 (-4.1) |

### repobench — m-a-p 1.3B (same 100B FineWeb-Edu tokens): 1881 examples with context (same for every model)

| model | EM | ES | name, full | name, prefix (first token given) | no-ctx EM | no-ctx ES | no-ctx name full |
|---|---|---|---|---|---|---|---|
| Transformer | 1.5 | 30.6 | 11.8 | 73.3 (n=1676) | 1.2 | 30.4 | 10.4 |
| GLA | 0.2 | 29.5 (-1.1 [-1.9, -0.3]) | 4.9 | 45.5 (n=1676) | 0.4 | 29.1 | 4.9 |
| DeltaNet | 0.2 | 27.4 (-3.2 [-4.0, -2.4]) | 10.1 | 64.4 (n=1676) | 0.3 | 27.8 | 8.0 |
| GDN | 0.5 | 30.3 (-0.3 [-1.0, +0.5]) | 9.0 | 60.4 (n=1676) | 0.5 | 29.9 | 8.4 |
| GDN hybrid 3-1 | 1.2 | 30.0 (-0.6 [-1.2, +0.2]) | 15.5 | 75.4 (n=1676) | 1.4 | 29.7 | 13.7 |
| GDN hybrid 12-1 | 1.2 | 32.9 (+2.3 [+1.6, +3.2]) | 12.2 | 71.5 (n=1676) | 1.2 | 32.2 | 9.5 |

Name copying (prefix metric, first token given) by distance from the last earlier mention of the name to the call; difference vs Transformer with paired bootstrap 95% CI:

| model | name not in the prompt | < 256 tokens | 256–1023 | ≥ 1024 |
|---|---|---|---|---|
| Transformer | – | 83.6 (n=457) | 72.6 (n=777) | 63.8 (n=442) |
| GLA | – | 68.9 (-14.7 [-18.8, -10.5]) | 45.2 (-27.4 [-31.1, -23.7]) | 21.9 (-41.9 [-46.8, -36.9]) |
| DeltaNet | – | 78.1 (-5.5 [-9.4, -2.2]) | 62.9 (-9.7 [-13.3, -6.4]) | 52.7 (-11.1 [-15.4, -6.3]) |
| GDN | – | 73.5 (-10.1 [-14.0, -6.3]) | 58.2 (-14.4 [-17.5, -11.2]) | 50.7 (-13.1 [-17.4, -8.8]) |
| GDN hybrid 3-1 | – | 86.7 (+3.1 [-0.2, +6.3]) | 74.3 (+1.7 [-1.2, +4.5]) | 65.6 (+1.8 [-1.8, +5.4]) |
| GDN hybrid 12-1 | – | 80.3 (-3.3 [-6.3, -0.2]) | 70.8 (-1.8 [-4.6, +0.9]) | 63.6 (-0.2 [-4.5, +3.8]) |

Line exact match by the same distance buckets (difference vs Transformer):

| model | name not in the prompt | < 256 tokens | 256–1023 | ≥ 1024 |
|---|---|---|---|---|
| Transformer | – | 2.6 | 1.5 | 0.2 |
| GLA | – | 0.6 (-2.0) | 0.0 (-1.5) | 0.2 (+0.0) |
| DeltaNet | – | 0.4 (-2.2) | 0.1 (-1.4) | 0.0 (-0.2) |
| GDN | – | 0.9 (-1.7) | 0.3 (-1.2) | 0.4 (+0.2) |
| GDN hybrid 3-1 | – | 1.7 (-0.9) | 1.3 (-0.2) | 0.4 (+0.2) |
| GDN hybrid 12-1 | – | 1.5 (-1.1) | 1.0 (-0.5) | 1.0 (+0.8) |

### repobench — NVIDIA 8B (same 3.5T tokens incl. code): 1912 examples with context (same for every model)

| model | EM | ES | name, full | name, prefix (first token given) | no-ctx EM | no-ctx ES | no-ctx name full |
|---|---|---|---|---|---|---|---|
| Transformer 8B | 18.8 | 62.8 | 78.3 | 97.8 (n=1634) | 12.4 | 58.8 | 71.3 |
| Mamba-2 8B | 15.2 | 60.3 (-2.5 [-3.4, -1.7]) | 71.5 | 96.0 (n=1634) | 11.8 | 57.8 | 68.0 |
| Mamba-2-Hybrid 8B | 17.9 | 62.1 (-0.7 [-1.6, +0.2]) | 76.9 | 97.5 (n=1634) | 13.3 | 58.6 | 70.8 |

Name copying (prefix metric, first token given) by distance from the last earlier mention of the name to the call; difference vs Transformer 8B with paired bootstrap 95% CI:

| model | name not in the prompt | < 256 tokens | 256–1023 | ≥ 1024 |
|---|---|---|---|---|
| Transformer 8B | – | 99.6 (n=449) | 97.1 (n=749) | 97.2 (n=436) |
| Mamba-2 8B | – | 99.6 (+0.0 [-0.9, +0.9]) | 95.3 (-1.7 [-2.9, -0.4]) | 93.3 (-3.9 [-6.0, -2.1]) |
| Mamba-2-Hybrid 8B | – | 99.3 (-0.2 [-1.1, +0.7]) | 97.1 (+0.0 [-0.9, +0.9]) | 96.3 (-0.9 [-2.5, +0.7]) |

Line exact match by the same distance buckets (difference vs Transformer 8B):

| model | name not in the prompt | < 256 tokens | 256–1023 | ≥ 1024 |
|---|---|---|---|---|
| Transformer 8B | – | 23.3 | 19.0 | 12.9 |
| Mamba-2 8B | – | 21.2 (-2.1) | 14.5 (-4.5) | 9.2 (-3.8) |
| Mamba-2-Hybrid 8B | – | 22.1 (-1.2) | 18.3 (-0.7) | 12.3 (-0.6) |

