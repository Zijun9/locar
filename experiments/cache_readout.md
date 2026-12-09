# Cache read-out (virtual write-back read-out)

Question. Retention attribution shows that in GDN and DeltaNet the name's write is erased from the state before the call. If the erased part is read back from a cache of the block's writes, does the model copy the name, and at what cost?

## Design

At each restore layer (GDN {10,17,18,20,21}; DeltaNet and GLA use the set picked on the other Sol half, see `state_restore_localization.md`), during the prefill keep the key and value (k_i, v_i) of every identifier token of the cross-file block. The state S is never changed. While the first identifier is generated, the layer output becomes

  o = Sᵀq + Σ_i g_i (k_iᵀq)(v_i − Sᵀk_i),  g_i = 1[cos(k_i, q) ≥ τ],

where v_i − Sᵀk_i is the part of write i that the current state no longer returns along k_i, so each term is what the read would gain if that write were restored. Only selected entries take part. The budget (vwbb) gives each (layer, head) a number of entries proportional to that head's gold-free readout share of the cross-file block at the last prompt token, 64 × heads in total, ranked by the residual norm ‖v_i − Sᵀk_i‖. τ = 0.5. Implementation: `tpu/fla_torch.py` (`_vwb`), `tpu/fix_eval.py --mode vwbb`. Other variants in the first grid: vwb (fixed m = 64 per head), vwbn (normalized sum), ls (ridge solve of the missing writes).

Selection. The variant and τ were picked by strict two-fold over all items (md5 halves): both folds picked vwbb, τ = 0.5. Layer sets are fold-clean with respect to Sol's halves (`results_tpu/p1_foldclean.md`). Fixes are compared with the plain model run through the same code path with τ = 2, so the gate never fires (`results_tpu/plainpath.md`; the original tf_eval baseline agrees to within 0.4 points).

## Results

CCEval Python, 1857 items with a cross-file block, generation, change vs same-path plain (paired 95% CI).

| model | xfile first-id | xfile ES | infile ES | absent ES | all-items ES |
|---|---|---|---|---|---|
| GDN | +20.1 [+15.7, +24.8] | +5.0 [+3.3, +6.8] | +0.3 [−1.2, +1.8] | −0.3 [−0.8, +0.2] | +0.8 [+0.2, +1.3] |
| DeltaNet | +11.0 [+6.9, +15.4] | +3.6 [+2.1, +5.3] | −5.0 [−7.0, −3.1] | −1.4 [−2.0, −0.7] | −0.8 [−1.4, −0.2] |
| GLA (vwbb) | −7.1 [−9.4, −4.7] | −6.7 | −6.6 | −5.0 | −5.6 |

Absolute levels, xfile first-id: Transformer 42.4, Transformer + CAD 46.8, GDN 20.4, GDN + combo 34.2, GDN + cache read-out 40.5. The read-out closes 91% [71, 115] of the GDN to Transformer gap on this bucket and 52% of the ES gap.

GLA. GLA keys and queries are not normalized and its write rule has no erase term, so v_i − Sᵀk_i is not the missing part of a write. Two GLA-consistent forms were tried: glaa, o += c Σ g_i (q·k_i) v_i, and glac, o += c ‖Sᵀq‖ Σ g_i cos(k_i, q) v_i / ‖v_i‖, with c ∈ {0.25, 0.5, 1}, τ ∈ {0.5, 0.6}, two-fold on Sol halves. Both picked τ 0.6, c 0.25: xfile first-id −0.3 [−1.4, +0.6] and −0.6 [−1.9, +0.8], all ES 0.0. No setting in the grid is positive, so by the stop rule agreed on 2026-11-08 the read-out is scoped to delta-rule models (`results_tpu/p1_gla.md`).

Cache read-out plus name-only CAD (CAD α from the other CAD half): GDN xfile first-id +25.1 [+20.1, +30.0] but infile ES −2.3 and all ES +0.3; DeltaNet all ES −3.1. The read-out alone has the better overall profile (`results_tpu/p1cad.md`).

## Controls

| check | result | file |
|---|---|---|
| random head budget (same budget values shuffled over layer × head) | xfile first-id +8.3, i.e. −11.8 [−16.0, −8.0] vs the readout-share budget | `p1_checks_gdn.md` |
| fake name in the cache only (diagnostic, uses the gold name to rename it) | xfile first-id −11.3 vs plain; the first identifier starts with the fake name's first 3 characters in 22.5% of xfile items (0% with the real cache or plain), e.g. `trarengr_fvzcyr` → `trarengr_fvzcyg` | `p1_checks_gdn.md` |
| firing | a gate fires during the first identifier on 87.9% of xfile, 65.7% of infile, 52.2% of absent items | `p1_checks_gdn.md` |
| teacher-forced NLL of the gold line | first-identifier rule, all items +0.000 [−0.007, +0.007] nats/token (xfile −0.107, infile +0.023, absent +0.027); at every token +0.039 | `p1_harm_gdn.md` |
| correction at every generated token | all ES +0.2 vs +0.7 for the first-identifier rule | `p1_harm_gdn.md` |
| irrelevant block (snippet from another repository, same length) | read-out minus plain is 0.0 on every bucket and metric, although a gate fires on 14.8% of items | `p1_harm_gdn.md` |
| no cross-file block | cache empty; per-token NLLs bit-identical to the model without the hook (`tpu/test_harm.py`) | |
| gated by the plain top-1 log-prob | no change (used on 94% of items) | `p1_harm_gdn.md` |
| batch size 32 / 64 instead of 16 | 6 to 10% of predictions change (bf16 tiling), so batch 16 is kept for every run | STATUS 2026-11-08 |

## RepoBench (held out: layers and settings from CCEval)

Sol's cross-file-only set (rbxfile, 344 items, rebuilt exactly by `tpu/rbxfile.py`), the prompt includes the gold line prefix, same-path plain.

| model | method | teacher-forced prefix | full | generation first-id | generation ES |
|---|---|---|---|---|---|
| GDN | read-out | +7.0 [+3.2, +11.0] | +4.7 | +1.7 [−0.3, +3.8] | +0.5 |
| GDN | CAD | +4.1 [+1.7, +6.7] | +1.7 | +0.6 | −0.1 |
| GDN | read-out + CAD | +9.3 [+4.9, +13.7] | +6.1 | +1.7 | −0.1 |
| GDN | combo | Sol: +12.5 | | +2.9 [+0.6, +5.2] | +0.8 |
| DeltaNet | read-out | −1.7 [−5.2, +1.5] | +0.3 | +0.6 | −1.7 [−3.2, −0.5] |

Import-only secondary set (1147, name in-file only on import lines), GDN read-out: prefix +2.2 [+0.3, +4.1], generation n.s.

Why RepoBench is weaker for GDN (2026-11-09, `tpu/diag_rb_vs_cc.py`, `results_tpu/diag_rb_vs_cc.md`; gold used only to locate the name): RepoBench blocks are 2.3 times longer (median 1028 vs 442 tokens), the cache keeps the last 256 identifier tokens, and the target is outside the cache in 29.7% of rbxfile items (0.8% on CCEval). Where the name is cached the prefix gain is +10.7 [+5.4, +16.1] (242 items); where it is not, −2.0 (102). GDN also gets the first subtoken right much less often on RepoBench (17.4% vs 37.2%), and the read-out acts mostly after the first subtoken. A cache-size check is queued (2026-11-09): rbxfile with caps 512, 1024 and all identifier tokens (2048), DN uncapped, and CCEval uncapped, proposed as a rule change ("cache every identifier token of the block").

## Cache size: cache every identifier token of the block (2026-11-09)

Rule change, reported as a sensitivity check (no re-pick): the cache holds every identifier token of the cross-file block instead of the last 256 (max_cache 2048 is larger than any block). Same-path plain. `results_tpu/cachecap.md`.

| set | model | metric | cap 256 | cap 512 | cap 1024 | all (2048) |
|---|---|---|---|---|---|---|
| RepoBench rbxfile (344) | GDN | teacher-forced prefix | +7.0 [+3.2, +11.0] | +8.1 [+4.1, +12.2] | +10.2 [+6.1, +14.2] | +10.5 [+6.4, +14.8] |
| RepoBench rbxfile (344) | GDN | generation first-id | +1.7 [−0.3, +3.8] | +2.6 [+0.9, +4.7] | +2.6 | +2.6 [+0.9, +4.7] |
| RepoBench rbxfile (344) | GDN | generation ES | +0.5 | +0.6 | +0.3 | +0.2 [−1.1, +1.5] |
| rbxfile, name not in the 256-slot cache (102) | GDN | teacher-forced prefix | −2.0 [−4.9, 0.0] | +4.9 | +7.8 | +8.8 [+2.0, +16.7] |
| RepoBench rbxfile (344) | DeltaNet | teacher-forced prefix | −1.7 [−5.2, +1.5] | | | −3.8 [−7.3, −0.6] |
| RepoBench rbxfile (344) | DeltaNet | generation ES | −1.7 [−3.2, −0.5] | | | −1.4 [−2.7, −0.2] |
| CCEval (1857), xfile | GDN | generation first-id | +20.1 [+15.7, +24.8] | | | +20.7 [+16.0, +25.3] |
| CCEval (1857), all | GDN | generation ES | +0.8 [+0.2, +1.3] | | | +0.8 [+0.3, +1.3] |

DeltaNet on CCEval (1857, fold-clean layers) with the uncapped cache: xfile first-id +10.2 [+6.3, +14.6] (cap 256: +11.0; difference −0.8 [−1.9, 0.0]), xfile ES +3.2, infile ES −4.4, absent ES −1.4, all ES −0.8 [−1.4, −0.2], so unchanged by the rule. Against combo on the same items: xfile first-id −5.5 [−9.9, −1.1], all ES +0.5 [−0.3, +1.3], absent ES +0.9 [+0.1, +1.8]. For DeltaNet, combo recovers more names, and the read-out costs less on items without a cross-file name.

Caching every identifier token fixes most of the RepoBench gap for GDN: the prefix gain goes from +7.0 to +10.5 (Sol's combo: +12.5), the items whose name was cut off go from −2.0 to +8.8, and the generation first-id gain becomes CI-clear. On CCEval nothing changes (blocks are short). DeltaNet still does not transfer to RepoBench, so its failure there is not the cap. Device memory peak on a chip rises from 12.4 GB (cap 512) to 16.5 GB (all). From now on the rule is "cache every identifier token of the block".

## Layer ablation (2026-11-09)

GDN, CCEval 1857 items, uncapped cache, same total budget (64 × 5 × heads; a single layer gets m = 320), same-path plain. `results_tpu/layer_ablation.md`, sets in `results_tpu/layer_ablation_sets.json`.

| arm | xfile first-id vs plain | vs the restore set | all-items ES vs plain |
|---|---|---|---|
| restore set {10,17,18,20,21} | +20.7 [+16.0, +25.3] | – | +0.8 [+0.3, +1.3] |
| layer 17 alone | +16.0 [+12.1, +20.1] | −4.7 [−8.0, −1.4] | +0.6 |
| layer 20 alone | +6.9 [+3.9, +9.9] | −13.8 | +0.4 |
| layer 10, 18 or 21 alone | +0.3 to +0.6 | about −20 | 0.0 |
| 10 random 5-layer sets | min +0.0, median +7.2, max +16.5 | all CI-clear below | ≤ +0.7 |
| lowest readout share {0,1,2,3,9} | +0.3 [+0.0, +0.8] | −20.4 | +0.1 |

The restore set is above all 10 random sets. The gain is concentrated in layer 17: every random set that contains 17 reaches +15.7 to +16.5, sets with 20 but not 17 reach about +7, and the rest give nothing. Layer 17 is also where restoring the state alone rescued the most wrong items on Sol (17 only: net +24.7 of the 146 wrong items), so the read-out and the state-restore localization point at the same layer. The other restore layers add +4.7 over layer 17 alone.

## RepoBench with the uncapped cache plus CAD (2026-11-09)

GDN rbxfile (344), CAD α 0.25 (Sol's rb_fix setting), same-path plain: teacher-forced prefix +10.8 [+6.4, +15.4] (read-out alone +10.5), generation first-id +2.9 [+0.9, +5.2], ES +0.1. With the full cache, CAD adds almost nothing on RepoBench (`results_tpu/cachecap.md`).

## Layer rule from retention attribution (2026-11-09, pre-registered)

Criterion written down before the runs: the retention-picked layers must give a CI-clear xfile first-id gain and a difference from the restore-set read-out whose CI includes 0 or is positive. GDN (picks {17,18,20,21,22} / {10,17,18,20,22}, fold-clean): +20.1 [+15.7, +24.8], difference −0.6 [−1.9, +0.6], pass. DeltaNet ({16,...,20}): +9.4 [+6.1, +12.7], difference −0.8 [−4.4, +2.5], pass. The localization can be taken from the attribution alone, without state-restore runs. fla-hub DeltaNet 1.3B was started with the same rule (picks {11,15,16,17,19} / {11,14,15,17,19}) (`results_tpu/flahub_gate.md`).

## Sensitivity to τ and m (2026-11-09)

GDN, CCEval 1857 items, uncapped cache, restore layers, same-path plain; not a re-pick (`results_tpu/sensitivity.md`).

| setting | xfile first-id | xfile ES | infile ES | absent ES | all ES |
|---|---|---|---|---|---|
| τ 0.5, m 64 (used) | +20.7 [+16.0, +25.3] | +5.1 | +0.6 | −0.4 | +0.8 [+0.3, +1.3] |
| τ 0.4 | +23.7 [+19.3, +28.4] | +5.8 | −0.9 | −0.7 [−1.4, −0.1] | +0.5 [−0.1, +1.2] |
| τ 0.6 | +19.6 [+15.7, +24.0] | +4.8 | +0.1 | −0.5 | +0.6 [+0.1, +1.0] |
| m 32 | +13.5 [+9.6, +17.6] | +4.1 | 0.0 | −0.2 | +0.7 [+0.2, +1.2] |
| m 128 | +20.4 [+16.0, +24.8] | +4.9 | +0.3 | −0.4 | +0.7 [+0.1, +1.2] |

The result is stable over τ 0.4 to 0.6 and saturates at m 64; halving the budget costs a third of the gain. A looser gate (τ 0.4) recovers more names at a small cost on the absent bucket.

## Attention over the cache instead of the read-out (2026-11-09)

Same cache, layers, budget and first-identifier window; the read-out term is replaced by c Σ_i softmax_i(q·k_i/√d_k) v_i over the budgeted entries (attn) or over the entries passing the cos gate (attng); c ∈ {0.25, 0.5, 1} by two-fold on Sol halves (both halves picked 0.25). GDN, 1857 items, change vs same-path plain. `results_tpu/attn_baseline.md`.

| bucket | metric | read-out | attn | attng | read-out − attng |
|---|---|---|---|---|---|
| xfile (363) | first-id | +20.1 [+15.7, +24.8] | −16.3 [−20.7, −11.8] | +16.5 [+12.1, +20.9] | +3.6 [+0.8, +6.3] |
| xfile | ES | +5.0 | −7.1 | +4.3 | +0.7 [−0.6, +2.1] |
| infile (204) | first-id | −1.0 | −25.5 [−31.9, −19.1] | −1.0 | 0.0 |
| absent (1290) | ES | −0.3 | −3.8 | −0.2 | −0.1 |
| all (1857) | ES | +0.8 [+0.2, +1.3] | −5.2 [−6.1, −4.4] | +0.7 [+0.2, +1.2] | +0.1 [−0.3, +0.4] |

Ungated attention over the cached tokens is harmful everywhere. The cos gate does most of the work; with the same gate, the delta-rule form (writing back only v_i − Sᵀk_i, the part of the write the state has lost) adds +3.6 [+0.8, +6.3] xfile first-id over a softmax read of v_i, with the same side effects.

## Cost (2026-11-09)

GDN 1.3B, one TPU v4 chip, bf16, batch 1, 48 CCEval items (median prompt 1240 tokens, median 209 cached tokens). `results_tpu/cost_readout.md`.

| quantity | median |
|---|---|
| cache (5 layers, fp32 k and v of the cached entries) | 17.1 MB (21.0 MB as allocated with 256 slots) |
| recurrent state, all 24 layers (fp32) | 50.3 MB |
| Transformer KV cache for the same prompt (24 layers, hidden 2048, bf16) | 243.8 MB |
| prefill, read-out off / on | 920.3 / 921.1 ms |
| decode per token, read-out off / on | 78.2 / 82.7 ms (+5.7%) |

The per-token times include a host round trip per step in our evaluation loop, so the absolute numbers are upper bounds; the read-out adds about 4.5 ms per step while it is active (first identifier only). The cache is a third of the recurrent state and 7% of a Transformer's KV cache for the same prompt.

## CCEval Java (2026-11-09, Python settings, no re-pick)

Same-path plain; first-id and ES of the first generated line (the CCEval statement extraction is Python-only). `results_tpu/p1_java.md`. Only 21 Java items have the name solely in the cross-file block, so the xfile test is underpowered: GDN xfile first-id +14.3 [0.0, +33.3], DeltaNet +9.5 [0.0, +23.8]. On the other 759 items nothing moves (GDN all ES +0.3 [−0.4, +0.9], DeltaNet −0.1 [−0.8, +0.5]; DeltaNet absent ES −1.9 [−3.9, −0.2]).

Transfer to the fla-hub DeltaNet models: plan only, `experiments/flahub_deltanet_transfer_plan.md`.

## DeltaNet on RepoBench with RepoBench-picked layers (2026-11-09)

Test of the layer-shift explanation: layers picked from the RepoBench retention ({15,18,19,20,21} / {1,15,18,20,21}, md5 halves, fold-clean), uncapped cache, same-path plain (`results_tpu/dn_rbpick.md`). Teacher-forced prefix −2.0 [−4.7, +0.3] (CCEval restore sets: −3.8 [−7.3, −0.6]); generation first-id −0.3 [−1.2, +0.6]; generation ES 0.0 (restore sets −1.4; difference +1.4 [+0.2, +2.7]). Moving the read-out to the layers where DeltaNet reads the name on RepoBench removes its ES cost but does not create a gain, so the layer shift is not the reason DeltaNet does not transfer. The remaining difference to GDN is the erase pattern: DeltaNet erases the name across all token types and more strongly on RepoBench (median log erase −0.75), and the read-out does not recover it.

## Second training-data group: fla-hub DeltaNet 1.3B (2026-11-09)

Layers from the retention rule, GDN settings, no re-pick: xfile first-id +2.5 [−1.9, +6.9], all ES −4.8 [−5.7, −4.0], infile first-id −15.2. Negative; details in `experiments/flahub_deltanet_transfer_plan.md`.

## Rate-calibrated gate (2026-11-09, pre-registered, not adopted)

Rule: per read-out layer and head, the threshold is set at the first decode step so that a fraction f of the head's budgeted entries pass (gold-free), then kept for the first identifier. f in {0.15, 0.25, 0.4}, picked by strict two-fold; CCEval 1857, uncapped, same-path plain (`results_tpu/rate_gate.md`). Two-fold picked f 0.15 in every fold.

| model | arm | xfile first-id | all ES |
|---|---|---|---|
| GDN | fixed τ 0.5 | +20.7 [+16.0, +25.3] | +0.8 [+0.3, +1.3] |
| GDN | rate gate, two-fold f 0.15 | +1.7 [−3.6, +6.9] | −5.4 [−6.4, −4.5] |
| DeltaNet | fixed τ 0.5 | +10.2 [+6.3, +14.6] | −0.8 [−1.4, −0.2] |
| DeltaNet | rate gate, f 0.15 | −14.9 [−19.6, −10.5] | −17.1 [−18.1, −16.2] |
| fla-hub DeltaNet 1.3B | fixed τ 0.5 | +2.5 [−1.9, +6.9] | −4.8 [−5.7, −4.0] |
| fla-hub DeltaNet 1.3B | rate gate, f 0.15 | −7.2 [−12.9, −1.1] | −10.7 [−11.8, −9.7] |

Adoption criterion (difference to fixed τ with a CI that includes 0 or is positive, xfile first-id and all ES, on GDN and DeltaNet): not met on either model (GDN −19.0 [−24.2, −13.5] and −6.3 [−7.2, −5.4]), so the fixed τ 0.5 stays. Larger f is worse in every bucket.

Why. By construction at least one entry passes in every head at every read-out step, so the rate gate always fires; with fixed τ 0.5 the GDN read-out (retention-picked layers) fires in 1059 / 1104 of 1857 items (57 to 59%) and stays off on the rest. The gain comes from the gate deciding whether to fire, not only how many entries to add. A fixed number of entries per head cannot fix fla-hub's over-firing either, because forcing a correction where none is needed is the same failure.

## GDN 24-1 hybrid (2026-11-09)

m-a-p GDN hybrid 24-1 (layer 23 is softmax attention; the other 23 are GDN). Layers from the retention rule on md5 halves, both halves {8,16,18,20,22}; gate shares from `run_gate.py`; GDN settings, uncapped, same-path plain (`results_tpu/p1_hybrid_gdn_h24.md`).

The plain hybrid is already close to the Transformer on xfile (first-id 38.0 vs pure GDN 20.4 and T 42.4). The read-out changes nothing: xfile first-id +0.0 [+0.0, +0.0], xfile ES +0.2 [−0.0, +0.6], all ES +0.0. At τ 0.5 the gate fires in only 151 of 1857 items (pure GDN with the same rule: 1059 / 1104), and 25 predictions change. With one attention layer the GDN layers' keys at the cached names rarely align with the query (cos ≥ 0.5), consistent with the attention layer doing the cross-file lookup. Reported as: one attention layer closes most of the gap, and the read-out then has nothing to add.

## When does the gate fire? (2026-11-09, CPU only, from existing runs)

Each item is split by whether the gate passed at least one cache entry during the first identifier (gold-free; fixed τ 0.5, uncapped, same-path plain; `results_tpu/firing.md`, `tpu/analyze_firing.py`). This is per item; the 24% / 98% figures for DeltaNet and fla-hub above are per read-out layer-step.

| model | fired, xfile | fired, absent | xfile first-id change, fired | infile / absent ES change, fired |
|---|---|---|---|---|
| m-a-p GDN | 88% | 52% | +23.5 [+18.2, +28.5] | +0.9 / −0.7 |
| m-a-p DeltaNet | 99% | 97% | +10.3 [+6.1, +14.5] | −4.6 / −1.4 |
| fla-hub DeltaNet 1.3B | 100% | 100% | +2.5 [−1.9, +6.9] | −6.5 / −5.4 |
| GDN 24-1 hybrid | 21% | 5% | +0.0 | +0.1 / −0.4 |

1. When the gate stays closed the output is identical to plain on every model: no not-fired prediction changed (727 GDN items, 1706 hybrid items). So all costs and gains come from the items where the gate opens.
2. The gate is selective only on GDN: it opens much more often when the name is in the cross-file block (88%) than when it is absent (52%). On m-a-p DeltaNet and fla-hub it opens on nearly every item, and those are the models with side costs. How well the read-out transfers follows how selective its gate is.
3. On GDN the 44 xfile items where the gate stays closed have plain accuracy 2.3%; these are missed cases, not protected ones.
4. In the hybrid the gate opens mostly on xfile items the plain model already gets right (plain first-id 77.6% where it fires vs 27.5% where it does not), so there is nothing to recover.

## Status and decision

Settled on GDN: CCEval xfile first-id +20.1, RepoBench prefix +10.5 with the uncapped cache, no measurable cost on the other buckets, Java consistent but underpowered. The delta-rule form beats gated softmax attention over the same cache by +3.6 xfile first-id. DeltaNet: helps on CCEval with larger side costs, does not transfer to RepoBench (not because of the cap). GLA: negative. fla-hub DeltaNet: negative (over-firing). A rate-calibrated gate is worse everywhere (not adopted). GDN 24-1 hybrid: no change (gate rarely fires; one attention layer already closes most of the gap). Paper direction (2026-11-09): analysis first; the read-out is the intervention that confirms the mechanism.
