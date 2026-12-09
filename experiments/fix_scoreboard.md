# Fix scoreboard: which (model, benchmark, fix) cells pass

Date: 2026-11-10. Built only from existing per-item outputs (no new runs) by `tpu/analyze_scoreboard.py`
(table: `results_tpu/fix_scoreboard.md`).

## Definition

- Models: m-a-p GDN, DN, GLA 1.3B; fla-hub DN 1.3B and GLA 1.3B. Each model is compared only with itself without the fix.
- Benchmarks: CCEval Python, the 1857 items with a cross-file block (xfile 363, infile 204, absent 1290); RepoBench
  Python cross_file_first, cross-file-only 344 (rbxfile; every item is xfile, so "all ES" = ES on the 344); RepoBench
  import-only 1147 as a harm check.
- Arms (all strict two-fold or fold-clean, gold-free at test time):
  - read-out = vwbb, τ 0.5, read-out-share head budget, first identifier only, uncapped cache (cap 2048) where it was
    run. Layers: GDN {10,17,18,20,21}; DN Sol pickA/pickB fold-clean; GLA Sol picks fold-clean (only a cap-256 run
    exists); fla-hub DN retention picks, md5 halves, each half uses the other half's pick.
  - CAD = name-only CAD (arXiv 2305.14739), α by two-fold. combo = refresh + name-only CAD, two-fold.
- Baseline: same-code-path plain (fix_eval, τ 2) where it exists; for m-a-p GLA the tf_eval plain run (no same-path
  run; on GDN/DN the two differ by ≤ 0.4 on every metric, `plainpath.md`).
- Pass = xfile first-id gain with 95% CI lower bound > 0 AND all-item ES gain with CI upper bound ≥ 0.
  Paired bootstrap 95% CI over items (2000 resamples).

## Scoreboard (change vs the same model without fix)

| model | benchmark | arm | plain xfile first-id | xfile first-id | xfile prefix (TF) | all ES | infile ES | absent ES | pass | baseline / note |
|---|---|---|---|---|---|---|---|---|---|---|
| m-a-p GDN | CCEval | read-out | 20.4 | +20.7 [+16.0, +25.3] | – | +0.8 [+0.3, +1.3] | +0.6 [-0.9, +2.2] | -0.4 [-0.9, +0.1] | PASS | same-path |
| m-a-p GDN | CCEval | CAD | 20.4 | +7.4 [+4.4, +10.7] | – | +0.3 [-0.1, +0.7] | -0.6 [-2.4, +1.1] | -0.1 [-0.5, +0.3] | PASS | same-path |
| m-a-p GDN | CCEval | combo | 20.4 | +13.8 [+9.9, +17.6] | – | -0.2 [-0.8, +0.4] | -1.9 [-4.1, +0.2] | -1.3 [-2.0, -0.7] | PASS | same-path |
| m-a-p DN | CCEval | read-out | 21.5 | +10.2 [+6.3, +14.6] | – | -0.8 [-1.4, -0.2] | -4.4 [-6.6, -2.5] | -1.4 [-2.0, -0.7] | fail | same-path |
| m-a-p DN | CCEval | CAD | 21.5 | +8.0 [+4.7, +11.3] | – | -0.3 [-0.7, +0.2] | -1.1 [-2.6, +0.2] | -0.8 [-1.3, -0.3] | PASS | same-path |
| m-a-p DN | CCEval | combo | 21.5 | +15.7 [+11.0, +20.7] | – | -1.3 [-2.0, -0.6] | -4.7 [-6.8, -2.5] | -2.3 [-3.0, -1.5] | fail | same-path |
| m-a-p GLA | CCEval | read-out | 9.9 | -4.7 [-7.4, -1.9] | – | -6.5 [-7.3, -5.7] | -9.3 [-12.5, -6.0] | -5.7 [-6.6, -4.8] | fail | tf_eval; cap 256 (no uncapped GLA run) |
| m-a-p GLA | CCEval | CAD | 9.9 | +5.0 [+2.2, +8.0] | – | -0.2 [-0.6, +0.2] | -0.7 [-2.1, +0.7] | -0.4 [-0.9, +0.1] | PASS | tf_eval |
| m-a-p GLA | CCEval | combo | 9.9 | +11.6 [+7.2, +16.3] | – | -1.7 [-2.4, -0.9] | -3.0 [-5.4, -0.3] | -2.5 [-3.3, -1.7] | fail | tf_eval |
| fla-hub DN 1.3B | CCEval | read-out | 39.7 | +2.5 [-1.9, +6.9] | – | -4.8 [-5.7, -4.0] | -6.5 [-9.5, -3.5] | -5.4 [-6.5, -4.4] | fail | same-path |
| fla-hub DN 1.3B | CCEval | CAD | – | not run | – | – | – | – | – | |
| fla-hub DN 1.3B | CCEval | combo | – | not run | – | – | – | – | – | |
| fla-hub GLA 1.3B | CCEval | read-out | – | not run | – | – | – | – | – | |
| fla-hub GLA 1.3B | CCEval | CAD | – | not run | – | – | – | – | – | |
| fla-hub GLA 1.3B | CCEval | combo | – | not run | – | – | – | – | – | |
| m-a-p GDN | RB xfile | read-out | 4.9 | +2.6 [+0.9, +4.7] | +10.5 [+6.4, +14.8] | +0.2 [-1.1, +1.5] | – | – | PASS | same-path |
| m-a-p GDN | RB xfile | CAD | 4.9 | +0.6 [-0.6, +1.7] | +4.1 [+1.7, +6.7] | -0.1 [-1.1, +1.0] | – | – | fail | same-path |
| m-a-p GDN | RB xfile | combo | 4.9 | +2.9 [+0.6, +5.2] | – | +0.8 [-0.7, +2.4] | – | – | PASS | same-path; generation only |
| m-a-p DN | RB xfile | read-out | 4.9 | +0.9 [-1.2, +2.9] | -3.8 [-7.3, -0.6] | -1.4 [-2.7, -0.2] | – | – | fail | same-path |
| m-a-p DN | RB xfile | CAD | – | not run | – | – | – | – | – | |
| m-a-p DN | RB xfile | combo | – | not run | – | – | – | – | – | |
| m-a-p GLA | RB xfile | read-out | – | not run | – | – | – | – | – | |
| m-a-p GLA | RB xfile | CAD | – | not run | – | – | – | – | – | |
| m-a-p GLA | RB xfile | combo | – | not run | – | – | – | – | – | |
| fla-hub DN 1.3B | RB xfile | read-out | – | not run | – | – | – | – | – | |
| fla-hub DN 1.3B | RB xfile | CAD | – | not run | – | – | – | – | – | |
| fla-hub DN 1.3B | RB xfile | combo | – | not run | – | – | – | – | – | |
| fla-hub GLA 1.3B | RB xfile | read-out | – | not run | – | – | – | – | – | |
| fla-hub GLA 1.3B | RB xfile | CAD | – | not run | – | – | – | – | – | |
| fla-hub GLA 1.3B | RB xfile | combo | – | not run | – | – | – | – | – | |

RepoBench import-only (1147, harm check; name reachable in-file via the import):

| model | arm | first-id | prefix (TF) | ES |
|---|---|---|---|---|
| m-a-p GDN | read-out | -0.1 [-0.5, +0.3] | +2.2 [+0.3, +4.1] | +0.1 [-0.2, +0.4] |
| m-a-p DN | read-out | not run | – | – |
| m-a-p GLA | read-out | not run | – | – |
| fla-hub DN 1.3B | read-out | not run | – | – |
| fla-hub GLA 1.3B | read-out | not run | – | – |

## Reading

- 14 of the 30 (model, benchmark, arm) cells exist; 7 pass: GDN CCEval read-out / CAD / combo, GDN RepoBench
  read-out and combo (RB combo is generation-only), DN CCEval CAD (+8.0) and GLA CCEval CAD (+5.0). No non-GDN fix
  that moves xfile by more than +8 passes.
- Failing existing cells and why:
  - DN CCEval read-out (+10.2 xfile, all ES −0.8 [−1.4, −0.2]) and DN combo (+15.7, all ES −1.3): the cost is on
    infile (ES −4.4 / −4.7) and absent (−1.4 / −2.3). The DN read-out gate fires on 97% of absent items (GDN 52%,
    `firing.md`), so the read-out acts where there is nothing to read.
  - GLA CCEval combo (+11.6, all ES −1.7) and GLA read-out (harmful everywhere; the delta-rule correction does not fit a
    decay-only model, `p1_gla.md`).
  - fla-hub DN CCEval read-out (+2.5 n.s., all ES −4.8): gate fires on 100% of items in every bucket; a fixed or
    rate-calibrated τ did not help (`p1_flahub_twofold.md`, `rate_gate.md`).
  - GDN RB CAD (prefix +4.1 but generation first-id +0.6 n.s.), DN RB read-out (prefix −3.8, ES −1.4).
- Missing cells (not run): fla-hub DN CAD/combo on CCEval; everything for fla-hub GLA; every RepoBench cell except
  GDN (3 arms) and DN read-out; the import-only harm check for all models except GDN read-out; there is no fla-hub
  RepoBench plain run either. CCEval teacher-forced prefix exists only for the plain models, not for any fix (the CCEval
  fix runs were generation-only), so the prefix column is filled only on RepoBench.

## Prompt-level arms (added 2026-11-10 04:40, from existing runs, CCEval only)

`tpu/analyze_prompt_arms.py` -> `results_tpu/prompt_arms.md`. repeat = the block's identifier list as a comment line
right before the call line (B1); repeat_filt = the same list filtered by consistency with the cursor (gold-free);
near = the block moved next to the call line (teacher-forced only); trim = control for repeat, the same in-file
tokens removed and no line inserted (GDN and T only). Same 1857 items, change vs the same model's official prompt.
The Transformer rows show what the prompt change does to a model that does not forget.

| model | arm | plain xfile first-id | xfile first-id | xfile prefix (TF) | all ES | infile ES | absent ES | pass |
|---|---|---|---|---|---|---|---|---|
| m-a-p T | repeat | 42.4 | +0.0 [-4.4, +4.7] | +2.2 [-1.4, +6.1] | -7.3 [-8.2, -6.3] | -9.8 [-13.3, -6.4] | -7.4 [-8.4, -6.4] | fail |
| m-a-p T | repeat_filt | 42.4 | +2.8 [-0.8, +6.3] | +2.2 [-1.1, +5.5] | -3.3 [-4.1, -2.5] | -4.3 [-6.6, -2.1] | -3.9 [-4.7, -3.0] | fail |
| m-a-p T | near | – | – | -3.9 [-8.5, +1.1] | – | – | – | – |
| m-a-p T | trim | 42.4 | -0.3 [-2.5, +2.2] | – | -0.3 [-0.8, +0.3] | -0.2 [-2.1, +1.6] | +0.0 [-0.5, +0.6] | fail |
| m-a-p GDN | repeat | 20.4 | +5.8 [+1.7, +9.9] | +10.7 [+6.3, +15.4] | -5.7 [-6.5, -4.9] | -7.6 [-10.6, -4.8] | -6.3 [-7.2, -5.3] | fail |
| m-a-p GDN | repeat_filt | 20.4 | +10.7 [+6.6, +14.9] | +9.4 [+5.2, +13.5] | -3.1 [-3.9, -2.4] | -2.7 [-5.2, -0.2] | -4.5 [-5.3, -3.6] | fail |
| m-a-p GDN | near | – | – | +3.0 [-1.9, +8.0] | – | – | – | – |
| m-a-p GDN | trim | 20.4 | +1.7 [-0.8, +4.4] | – | -0.3 [-0.8, +0.2] | -0.3 [-2.5, +1.8] | -0.3 [-0.9, +0.3] | fail |
| m-a-p DN | repeat | 21.8 | +4.1 [+0.3, +8.3] | +8.8 [+4.1, +13.5] | -5.0 [-5.9, -4.2] | -7.6 [-10.4, -5.0] | -4.9 [-5.8, -4.0] | fail |
| m-a-p DN | repeat_filt | 21.8 | +11.6 [+7.2, +16.3] | +8.5 [+4.1, +12.9] | -2.5 [-3.3, -1.7] | -4.5 [-6.9, -2.0] | -3.2 [-4.1, -2.3] | fail |
| m-a-p DN | near | – | – | +1.1 [-3.9, +6.3] | – | – | – | – |
| m-a-p GLA | repeat | 9.9 | +9.9 [+5.5, +14.3] | +22.6 [+17.1, +28.1] | -6.0 [-6.9, -5.1] | -8.2 [-11.3, -5.2] | -6.7 [-7.7, -5.6] | fail |
| m-a-p GLA | repeat_filt | 9.9 | +14.9 [+10.7, +19.3] | +22.0 [+16.8, +27.0] | -3.8 [-4.7, -3.1] | -3.9 [-6.5, -1.2] | -4.7 [-5.7, -3.8] | fail |
| m-a-p GLA | near | – | – | +15.2 [+9.9, +20.7] | – | – | – | – |
| fla-hub T 1.3B | repeat | 47.7 | +2.5 [-2.2, +7.2] | – | -6.3 [-7.2, -5.5] | -7.4 [-10.3, -4.5] | -6.8 [-7.8, -5.9] | fail |
| fla-hub T 1.3B | repeat_filt | – | – | +3.3 [+0.0, +6.9] | – | – | – | – |
| fla-hub DN 1.3B | repeat | 39.4 | +4.4 [+0.6, +8.3] | – | -6.6 [-7.5, -5.7] | -9.0 [-11.9, -6.0] | -6.8 [-7.8, -5.7] | fail |
| fla-hub DN 1.3B | repeat_filt | – | – | +6.6 [+2.5, +10.5] | – | – | – | – |
| fla-hub GLA 1.3B | repeat | 32.8 | +7.7 [+3.0, +12.7] | – | -6.0 [-6.9, -5.1] | -9.2 [-12.3, -6.0] | -6.0 [-7.0, -5.0] | fail |
| fla-hub GLA 1.3B | repeat_filt | – | – | +9.6 [+6.1, +13.2] | – | – | – | – |

RepoBench: no prompt-level arm has been run (all prompt-level runs are CCEval only).

Gated repeat_filt (m-a-p, two-fold gate, from `fix.md`; xfile first-id | all ES): readout gate GDN +6.6 | −0.6
[−1.1, −0.2], DN +4.7 | −1.0 [−1.6, −0.5], GLA +14.0 | −2.6 [−3.3, −1.9]; top-1 gate GDN +6.9 | −1.5, DN +11.0 |
−1.2, GLA +13.5 | −2.3. All fail on all ES.

Reading: no prompt-level arm passes on any model. repeat_filt gives the largest xfile gains on DN (+11.6) and GLA
(+14.9; prefix +22.0) but costs 2.5–3.8 all-item ES. The same insertion costs the Transformer 3.3 ES with no
significant xfile gain (+2.8 [−0.8, +6.3]), and the trim control costs nothing (GDN −0.3, T −0.3), so the ES cost is
caused by the inserted line itself, not by the forgetting it repairs. RepoBench has no prompt-level run, and fla-hub
has repeat_filt only teacher-forced.

## Decision

The failures cluster in one pattern: the fix acts on items whose name is not in the cross-file block (infile/absent),
because the read-out gate (cos ≥ 0.5) is not selective on DN-type models (97–100% firing on absent). Step 1 targets
that: a per-item relative gate (z-score of q·k_i within the item's own cached keys), gated CAD that only runs where
the gate fires, and a CPU diagnosis of DN's gate on RepoBench vs CCEval. GDN is kept as the regression check.
