# LoRA rank 64 vs v3m (GDN, CCEval Python, same path; `experiments/v3m_extensions.md` §6–7)

| bucket | n | arm | first-id change | ES change | predictions changed | v3m − LoRA-64 first-id | v3m − LoRA-64 ES |
|---|---|---|---|---|---|---|---|
| xfile | 363 | LoRA-64 | +10.2 [+6.3, +14.3] | +2.9 [+0.8, +5.0] | 278 (77%) |  |  |
| xfile | 363 | v3m | +14.0 [+10.2, +18.2] | +5.1 [+3.2, +7.1] | 258 (71%) | +3.9 [-0.3, +8.0] | +2.3 [+0.2, +4.4] |
| infile | 204 | LoRA-64 | +1.5 [-2.9, +5.9] | +1.8 [-0.5, +4.2] | 152 (75%) |  |  |
| infile | 204 | v3m | -2.0 [-5.9, +2.0] | +0.3 [-1.9, +2.6] | 139 (68%) | -3.4 [-8.8, +1.5] | -1.5 [-4.0, +0.9] |
| absent | 1290 | LoRA-64 | +0.8 [+0.1, +1.5] | -1.0 [-1.8, -0.2] | 980 (76%) |  |  |
| absent | 1290 | v3m | +0.2 [-0.4, +0.7] | +0.1 [-0.6, +0.8] | 879 (68%) | -0.6 [-1.4, +0.1] | +1.1 [+0.3, +2.0] |
| all | 1857 | LoRA-64 | +2.7 [+1.7, +3.8] | +0.0 [-0.7, +0.8] | 1410 (76%) |  |  |
| all | 1857 | v3m | +2.6 [+1.7, +3.7] | +1.1 [+0.4, +1.8] | 1276 (69%) | -0.1 [-1.2, +1.0] | +1.1 [+0.3, +1.8] |

## Random-layer LoRA-64 {8,9,14,16,23} (n xfile 363, all 1857)

- xfile first-id change vs plain: +5.8 [+2.2, +9.4]; all ES: +0.6 [-0.1, +1.4]
- picked LoRA-64 − random LoRA-64 (xfile first-id): +4.4 [+1.1, +7.7]
- v3m − random LoRA-64 (xfile first-id): +8.3 [+4.1, +12.7]

## RepoBench import-only (ES change vs same-path plain)

- v3m: n 1147, ES change +0.4 [-0.3, +1.2], predictions changed 505
- LoRA-64: n 1147, ES change +1.0 [+0.1, +2.0], predictions changed 725
