# Key crowding as a predictor of erasure and of read-out failure: held-out validation (pre-registration)

Written 2026-11-10 15:45 UTC, before any key geometry or read-out run on the models below.

## Claim under test

From the four models used to form it (`results_tpu/key_geometry.md`): in delta-rule models, heads whose keys are
crowded (high mean pairwise cosine, low effective rank of the key covariance) lose more of the name's write and give a
less selective read-out gate; at the model level the training-free cache read-out works where keys are least crowded
(m-a-p GDN 0.279 works, m-a-p DN 0.258 partly works; fla-hub DN 1.3B 0.382 fails, m-a-p GLA 0.474 harmful).
Four points only, so this is a hypothesis.

## Definitions (fixed now)

- Key geometry: `tpu/diag_key_geometry.py`, 48 calibration prompts (CCEval md5 half 0, official generation prompt, no
  target), keys at the op input of every linear layer. mpc = mean pairwise cosine of keys; erank = effective rank of
  the key covariance. Model-level mpc = mean over the heads of the read-out layers.
- Read-out layers for a new model: the retention-based rule already used for fla-hub DN 1.3B (top 5 layers by
  right-minus-wrong max-head readout share, picked on one md5 half, used on the other; `tpu/flahub_gate.py`).
- Read-out outcome on CCEval 1857 (vwbb, τ 0.5, read-out-share budget, uncapped cache, same-path plain):
  works = xfile first-id CI > 0 and all ES not significantly negative; partly = xfile CI > 0 and all ES significantly
  negative; fails = xfile CI includes 0 or is negative.

## Predictions

1. Model level: mpc ≥ 0.38 → the read-out fails; mpc ≤ 0.28 → it works or partly works; in between → no prediction.
2. Head level, within each model with a retention capture: Spearman ρ(erank, median log name loss of the head) > 0
   (higher-rank heads lose less), for delta-rule models.
3. Hybrids: the linear layers of the GDN hybrids (3-1, 12-1, 24-1) are compared with GDN-pure at matched depth;
   no direction is predicted (descriptive).

## Held-out tests

| model | test | outcome already known? |
|---|---|---|
| fla-hub DeltaNet 2.7B | 1 (read-out run, new) and 2 (retention capture exists) | no |
| fla-hub GLA 2.7B | 2 only (the delta-rule read-out is harmful on GLA by its form; model level is not discriminative) | – |
| m-a-p GDN 24-1 hybrid | 1 and 2 | read-out outcome known (no change, `p1_hybrid_gdn_h24.md`); reported but not counted |
| m-a-p GDN 3-1, 12-1 | 3 | – |
| Qwen3.5 0.8B / 2B Base (GDN layers) | 3, descriptive; a read-out run only if the port passes the logit check | no |

Pass for prediction 1: fla-hub DN 2.7B's outcome matches the rule (if its mpc falls between 0.28 and 0.38 the test is
reported as uninformative, not as a pass). Pass for prediction 2: ρ > 0 with a bootstrap CI over heads above 0 on
fla-hub DN 2.7B.

## Results (2026-11-10 18:40 UTC; `results_tpu/key_geometry.md`, `results_tpu/v3_5l.md`, `results_tpu/qwen_analysis.md`)

- Prediction 1 (model level), fla-hub DN 2.7B: read-out-layer mean key cosine 0.436 (≥ 0.38, predicted "fails").
  Training-free read-out (layers by the retention rule, md5 halves, uncapped cache, same-path plain): xfile first-id
  +0.8 [−1.7, +3.3] (40.2 → 41.0; T 2.7B 52.6), all ES −1.4 [−2.0, −0.8]: fails. **Pass.**
- Prediction 2 (head level), fla-hub DN 2.7B: ρ(erank, median log name loss) = +0.48 [+0.41, +0.53] over 640 heads;
  ρ(mean key cosine, loss) = −0.68 [−0.72, −0.62]. **Pass.** fla-hub GLA 2.7B: ρ ≈ 0 (decay, not key collision).
  GDN 24-1 hybrid: +0.27.
- GDN 24-1 (outcome known before, not counted): mean key cosine 0.189 would predict "works", but the read-out changes
  nothing there. The hybrid's attention layer already retrieves the name (its gap to T is −5.0 and the gate fires on
  21% of xfile items), so the rule says whether a cache read-out *can* work, not whether there is anything left to fix.
- Hybrids (prediction 3, descriptive): the linear layers of the GDN 3-1 / 6-1 / 12-1 / 24-1 hybrids have mean key
  cosine 0.19–0.22 and effective rank 63–70 averaged over all their linear layers (GDN-pure: 0.279 / 60.7 over its
  read-out layers; not the same layer set).
- Qwen3.5 (descriptive): the deep GDN layers have crowded keys (0.8B: layers 16–22 mean key cosine 0.45–0.71, layers
  0–14 0.17–0.37; same pattern at 2B), and the cross-file name is retrieved by the middle attention layers: blocking
  layer 15 or 19 from the block costs 18–20 prefix points at 0.8B (14.5 / 10.2 at 2B), blocking all attention layers
  falls to the no-context level (0.8B prefix 81.6 → 26.5; no context 30.6). Gold-free ranking by the last token's
  attention mass on the block puts layer 11 first and layer 15 second (rank agreement with the blocking effect +0.49 /
  +0.43). repeat_filt has no headroom (0.8B prefix −1.7 n.s.).

- Caveat (2026-11-11): the learned read-out (v3m) works on fla-hub DN 2.7B (read-out-layer key cosine 0.436, +8.8)
  and fails on GLA (0.46–0.47, +0.6). The interval between them is narrow, and GLA also differs in its write rule
  (per-dimension decay, no erase term) from DeltaNet, so the boundary of v3m cannot be attributed to key crowding
  alone. Key crowding predicts the training-free read-out (pre-registered, passed); it is not a validated predictor
  for v3m.
