| model | params (non-emb) | tied emb | layers | attention layers | conv | state per linear layer | position |
|---|---|---|---|---|---|---|---|
| Transformer | 1.15B (1.08B) | yes | 24 (d=2048) | all | - | - | RoPE (θ=10000.0) in attention layers |
| GLA | 1.30B (1.23B) | yes | 24 (d=2048) | none | - | 8×128×256 | none |
| DeltaNet | 1.30B (1.23B) | yes | 24 (d=2048) | none | [4] | 8×256×256 | none |
| GDN | 1.47B (1.34B) | no | 24 (d=2048) | none | [4] | 8×256×256 | none |
| GDN hybrid 3:1 | 1.40B (1.27B) | no | 24 (d=2048) | [2, 5, 8, 11, 14, 17, 20, 23] | [4] | 8×256×256 | RoPE (θ=10000.0) in attention layers |
| GDN hybrid 12:1 | 1.45B (1.31B) | no | 24 (d=2048) | [11, 23] | [4] | 8×256×256 | RoPE (θ=10000.0) in attention layers |
| Granite 1B dense | 1.63B (1.43B) | yes | 40 (d=2048) | all | - | - | RoPE (θ=10000000) in attention layers |
| Granite 1B hybrid | 1.46B (1.31B) | yes | 40 (d=1536) | [5, 15, 25, 35] | [4] | 48×64×128 | none (NoPE attention) |

## Third group: fla-hub SlimPajama models (added 2026-11-06, TPU port; facts from the HF configs and model cards)

| model (fla-hub/) | layers × d | heads (head dim K / V) | conv | output gate / norm | tied emb | weights |
|---|---|---|---|---|---|---|
| transformer-1.3B-100B | 24 × 2048 | 32 (64) MHA, RoPE θ=10000 | - | - | no | bf16, 2.7 GB |
| gla-1.3B-100B | 24 × 2048 | 4 (K 256 / V 512) | none | swish gate + RMSNorm | no | bf16, 2.7 GB |
| delta_net-1.3B-100B | 24 × 2048 | 16 (128 / 128), silu + L2 q/k, β | 4 | RMSNorm, no gate | no | bf16, 2.7 GB |
| transformer-2.7B-100B | 32 × 2560 | 20 (128) MHA, RoPE θ=10000 | - | - | no | bf16, 5.4 GB |
| gla-2.7B-100B | 32 × 2560 | 5 (K 256 / V 512) | none | swish gate + RMSNorm | no | bf16, 5.4 GB |
| delta_net-2.7B-100B | 32 × 2560 | 20 (128 / 128), silu + L2 q/k, β | 4 | RMSNorm, no gate | no | bf16, 5.4 GB |

All six: Llama tokenizer (vocab 32000), max positions 2048, "100B" tokens in the name, saved with transformers 4.48.2.
What is and is not confirmed:
- SlimPajama-627B is stated in the model cards of transformer-1.3B, gla-1.3B and transformer-2.7B (that card is tagged
  "retnet", i.e. copied). The cards of gla-2.7B, delta_net-1.3B and delta_net-2.7B are empty templates. The GLA paper
  (2312.06635) and the DeltaNet paper (2406.06484) report 1.3B models trained on 100B SlimPajama tokens with the same
  setup as their Transformer++ baselines; that these checkpoints are exactly those runs, and the 2.7B training details,
  are not confirmed from the cards. Treat the group as same-data by name until checked against the papers.
- Unlike m-a-p, SlimPajama contains code (the GitHub subset, about 5% of tokens), so this group sits between m-a-p (almost
  no code) and NVIDIA (about 15% code).
- Ported path checked on CPU fp32 against fla's naive recurrences (max logit diff <= 1.1e-4, top-1 agreement 1.0) and
  static generation against HF generate (identical tokens). No Sol reference run exists for these models.
