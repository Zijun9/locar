# GDN P1 harm checks (CrossCodeEval Python, items with a cross-file block)

No cross-file block: cache empty, correction exactly 0; per-token NLLs bit-identical to the model without the P1 hook (test_harm.py). Such prompts are unchanged by construction.

## 1. Teacher-forced NLL of the gold line (nats / token)

| bucket | n | plain | P1 first-identifier − plain | P1 every token − plain | gate fires (first / every) |
|---|---|---|---|---|---|
| ctx | 363 | 1.626 | -0.107 [-0.130, -0.085] | -0.071 [-0.098, -0.043] | 21.7% / 52.0% of tokens |
| infile | 204 | 1.529 | +0.023 [+0.005, +0.042] | +0.073 [+0.050, +0.098] | 13.2% / 36.3% of tokens |
| absent | 1290 | 2.482 | +0.027 [+0.020, +0.034] | +0.065 [+0.056, +0.074] | 7.1% / 21.7% of tokens |
| all | 1857 | 2.210 | +0.000 [-0.007, +0.007] | +0.039 [+0.030, +0.048] | 10.8% / 29.5% of tokens |

(CI cells are in nats / token.)

## 2. Stress test: P1 at every generated token

| bucket | n | metric | plain | every token − plain | first-identifier − plain | every − first |
|---|---|---|---|---|---|---|
| ctx | 363 | first-id | 20.4 | +20.1 [+15.7, +24.8] | +20.1 [+15.7, +24.8] | +0.0 [+0.0, +0.0] |
| ctx | 363 | ES | 43.6 | +6.2 [+4.2, +8.1] | +5.0 [+3.2, +6.7] | +1.2 [+0.2, +2.3] |
| infile | 204 | first-id | 29.9 | +0.0 [-3.9, +3.4] | +0.0 [-3.9, +3.4] | +0.0 [+0.0, +0.0] |
| infile | 204 | ES | 48.6 | -1.2 [-3.1, +0.6] | +0.7 [-0.9, +2.3] | -1.9 [-3.1, -0.8] |
| absent | 1290 | first-id | 2.8 | -0.4 [-0.9, +0.1] | -0.4 [-0.9, +0.1] | +0.0 [+0.0, +0.0] |
| absent | 1290 | ES | 38.3 | -1.3 [-1.9, -0.6] | -0.5 [-1.0, +0.0] | -0.8 [-1.3, -0.3] |
| all | 1857 | first-id | 9.2 | +3.7 [+2.6, +4.8] | +3.7 [+2.6, +4.8] | +0.0 [+0.0, +0.0] |
| all | 1857 | ES | 40.5 | +0.2 [-0.4, +0.8] | +0.7 [+0.2, +1.3] | -0.5 [-0.9, -0.1] |

## 3. Irrelevant snippet (block from another repo)

| bucket (original prompt) | n | metric | plain, real block | plain, other block | P1 − plain (other block) |
|---|---|---|---|---|---|
| ctx | 363 | first-id | 20.4 | 7.2 | +0.0 [+0.0, +0.0] |
| ctx | 363 | ES | 43.6 | 39.0 | -0.0 [-0.4, +0.4] |
| infile | 204 | first-id | 29.9 | 22.5 | -1.0 [-2.5, +0.0] |
| infile | 204 | ES | 48.6 | 46.8 | -0.1 [-0.5, +0.3] |
| absent | 1290 | first-id | 2.8 | 2.8 | +0.0 [+0.0, +0.0] |
| absent | 1290 | ES | 38.3 | 38.1 | +0.1 [-0.1, +0.2] |
| all | 1857 | first-id | 9.2 | 5.8 | -0.1 [-0.3, +0.0] |
| all | 1857 | ES | 40.5 | 39.2 | +0.0 [-0.1, +0.2] |

Items where a gate fires during the first identifier: other block 14.8%, real block 60.7%.

## 4. P1 gated by the plain top-1 log-prob < tau_p (strict two-fold on Sol halves)

tau_p per half -0.099 / -0.065; P1 used on 94% of items.

| bucket | n | metric | plain | ungated P1 − plain | gated P1 − plain | gated − ungated |
|---|---|---|---|---|---|---|
| ctx | 363 | first-id | 20.4 | +20.1 [+15.7, +24.8] | +20.4 [+16.3, +24.8] | +0.3 [-0.8, +1.7] |
| ctx | 363 | ES | 43.6 | +5.0 [+3.2, +6.7] | +4.9 [+3.2, +6.5] | -0.1 [-0.5, +0.4] |
| infile | 204 | first-id | 29.9 | +0.0 [-3.9, +3.4] | +0.5 [-3.4, +3.9] | +0.5 [+0.0, +1.5] |
| infile | 204 | ES | 48.6 | +0.7 [-0.9, +2.3] | +0.6 [-0.8, +2.1] | -0.1 [-0.6, +0.4] |
| absent | 1290 | first-id | 2.8 | -0.4 [-0.9, +0.1] | -0.2 [-0.6, +0.2] | +0.2 [+0.0, +0.4] |
| absent | 1290 | ES | 38.3 | -0.5 [-1.0, +0.0] | -0.3 [-0.8, +0.1] | +0.1 [+0.0, +0.3] |
| all | 1857 | first-id | 9.2 | +3.7 [+2.6, +4.8] | +3.9 [+2.9, +5.0] | +0.2 [-0.1, +0.5] |
| all | 1857 | ES | 40.5 | +0.7 [+0.2, +1.3] | +0.8 [+0.3, +1.3] | +0.1 [-0.1, +0.2] |

