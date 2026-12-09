# Qwen3.5-0.8B-Base at long range (CPU, HF reference; 150 CCEval xfile items; unrelated blocks inserted)

| setting | n | median length (tokens) | plain prefix | repeat_filt − plain (headroom) | all attention blocked − plain | plain first-token | repeat_filt − plain (first-token) |
|---|---|---|---|---|---|---|---|
| original prompt | 130 | 884 | 82.3 | +2.3 [-3.1, +8.5] | -53.8 [-62.3, -45.4] | 63.1 | +6.2 [-0.8, +13.8] |
| 8192 | 130 | 8307 | 78.5 | +4.6 [-0.8, +10.0] | -50.8 [-59.2, -41.5] | 57.7 | +9.2 [+1.5, +16.9] |
| 16384 | 130 | 16523 | 75.4 | +7.7 [+2.3, +13.1] | -46.9 [-55.4, -37.7] | 56.9 | +12.3 [+5.4, +20.0] |
