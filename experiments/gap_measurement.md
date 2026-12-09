# Gap measurement: cross-file name copying, linear models vs Transformer

Question. When the name to complete appears only in a retrieved snippet from another file, how much worse are linear-attention and SSM models than a Transformer trained on the same data, and does the gap depend on where the name is?

Design. Unmodified benchmarks, greedy decoding, prompts at most 2048 tokens. CrossCodeEval Python (arXiv 2310.11248), rg1_bm25 retrieval, cross-file block at most 512 tokens, 2665 items; RepoBench v1.1 cross_file_first, levels 2k+4k (arXiv 2306.03091). Each item is put in one bucket by where the target name occurs: only in the cross-file block (xfile, 363 items with a 2+ token name), in the in-file prompt (infile, 204), or not in the prompt (absent, 1291). The main metric is the teacher-forced prefix accuracy: given the first subtoken of the name, does the model copy the rest. Full-name accuracy, EM and ES are also reported. Every model is also run without the cross-file block.

Comparisons are made only inside a group trained on the same data:

| group | models | data |
|---|---|---|
| m-a-p 1.3B (arXiv 2507.06457) | Transformer, GLA, DeltaNet, GDN, GDN hybrids 3-1 / 6-1 / 12-1 / 24-1 | 100B FineWeb-Edu |
| fla-hub SlimPajama | Transformer, GLA, DeltaNet at 1.3B and 2.7B | 100B SlimPajama |
| NVIDIA 8B (arXiv 2406.07887) | Transformer, Mamba-2, Mamba-2 hybrid | 3.5T tokens, about 15% code |

Status. Done on the TPU for CCEval Python (all three groups) and RepoBench Python (m-a-p). CCEval Java and RepoBench Java runs are finishing (2026-11-09).

Results, CCEval Python, xfile bucket, prefix accuracy, change vs the group's Transformer (paired 95% CI):

| model | xfile | infile | absent |
|---|---|---|---|
| m-a-p Transformer | 77.1 | 79.4 | 14.7 |
| m-a-p GLA | −41.6 [−47.1, −36.4] | −19.1 [−26.5, −12.3] | −2.0 [−3.7, −0.4] |
| m-a-p DeltaNet | −17.6 [−22.3, −12.7] | −7.4 [−14.2, −1.0] | −0.9 [−2.6, +0.9] |
| m-a-p GDN | −17.4 [−21.8, −12.9] | −7.4 [−13.7, −1.0] | −0.9 [−2.6, +0.8] |
| GDN hybrid 3-1 | +0.8 [−2.2, +3.9] | +2.5 [−3.4, +7.8] | +0.0 [−1.5, +1.5] |
| GDN hybrid 6-1 | −3.9 [−7.4, −0.6] | −2.0 [−8.3, +3.9] | −0.1 [−1.7, +1.5] |
| GDN hybrid 12-1 | −3.3 [−6.6, +0.0] | −6.9 [−12.3, −1.5] | −0.6 [−2.2, +0.9] |
| GDN hybrid 24-1 | −5.0 [−8.8, −1.1] | −3.4 [−9.3, +2.5] | −0.9 [−2.6, +0.8] |
| fla-hub GLA 1.3B | −13.5 [−17.9, −9.1] | −4.9 [−9.8, +0.0] | −0.4 |
| fla-hub DeltaNet 1.3B | −7.2 [−11.3, −3.0] | +2.0 | −0.3 |
| fla-hub GLA 2.7B | −10.5 [−14.6, −6.3] | −3.9 | −0.8 |
| fla-hub DeltaNet 2.7B | −8.5 [−12.7, −4.4] | −2.5 | −0.3 |

The NVIDIA 8B acceptance run on the TPU matches Sol on the cross-file-only set (Transformer 93.9, Mamba-2 −3.9, hybrid −1.4). RepoBench Python raw prefix: Transformer 73.4, GDN 60.4, GLA 45.4, the same as Sol.

Files: `results_tpu/buckets_map.md`, `results_tpu/buckets_flahub.md`; Sol tables in `sol_gpu/results/benchmarks/`.

What it decided. The gap is specific to names that sit only in the retrieved snippet; it shrinks with more attention layers and almost disappears for the 3-1 hybrid. All later experiments target the xfile bucket and report infile and absent as side-effect buckets.
