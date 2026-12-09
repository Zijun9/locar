# NVIDIA 8B, CCEval xfile at 4k context (teacher-forced prefix; generation first-id when available)

Items: 355 (xfile for all three at 4k).

| distance | n | T prefix | Mamba-2 − T | hybrid − T | T first-id | Mamba-2 − T (first-id) | hybrid − T (first-id) |
|---|---|---|---|---|---|---|---|
| all | 355 | 93.2 | -3.7 [-6.5, -1.1] | -0.3 [-3.1, +2.3] | 69.6 | -4.2 [-8.2, -0.6] | +0.6 [-3.1, +3.9] |
| < 1024 | 227 | 93.4 | -0.9 [-3.5, +1.8] | +0.4 [-2.6, +3.5] | 68.7 | -0.9 [-5.7, +4.0] | +3.5 [-0.9, +8.4] |
| 1024–2047 | 98 | 93.9 | -8.2 [-15.3, -3.1] | -2.0 [-7.1, +2.0] | 70.4 | -9.2 [-17.3, -2.0] | -5.1 [-10.2, +0.0] |
| ≥ 2048 | 30 | 90.0 | -10.0 [-20.0, +0.0] | +0.0 [-13.3, +13.3] | 73.3 | -13.3 [-26.7, -3.3] | -3.3 [-16.7, +10.0] | (n < 40: no conclusion)

2k reference on the 355 items present in both settings: Mamba-2 − T at 2k -4.5 [-7.3, -1.7], at 4k -3.7 [-6.5, -1.1]; hybrid − T at 2k -1.4 [-4.2, +1.1], at 4k -0.3 [-3.1, +2.3].
