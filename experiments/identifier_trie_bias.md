# Identifier trie bias during decoding

Question. Without touching the model, can decoding be pushed toward names that exist in the prompt?

Design (`tpu/trie_bias.py`, `tpu/tf_eval.py --trie_lam / --trie_hard`). A trie of every identifier in the prompt (both BPE forms, with and without the leading-space marker). Let f be the identifier fragment at the end of the text so far. If f is empty and the unbiased argmax starts an identifier, add λ to every token that starts a trie path (the bonus chooses which identifier, it does not decide whether one is written). If f is on a trie path, add λ to tokens that continue it, and to tokens that end the identifier when f is a complete trie word. Hard version: the same rule as a mask, over prompt identifiers plus Python keywords and builtins. λ ∈ {1, 2, 4} and hard, picked by strict two-fold. GDN, generation, all items.

Status. Done (2026-11-07).

Results (GDN, two-fold pick λ = 1 in both folds, change vs plain).

| bucket | first-id | ES |
|---|---|---|
| xfile (574) | +1.2 [+0.5, +2.3] | +0.1 |
| infile (420) | +2.6 [+1.0, +4.5] | +0.6 |
| absent (1671) | −0.8 [−1.3, −0.3] | −0.2 |
| all (2665) | +0.2 [−0.2, +0.6] | 0.0 |

The absent bucket gets worse as λ grows (hard: first-id −2.9, ES −2.0). The teacher-forced prefix gain is much larger (xfile +4.1 to +11.8), because in free generation the model rarely starts the right identifier for the bonus to act on.

Files: `results_tpu/trie_gdn.md`.

What it decided. Not competitive with combo or the cache read-out; dropped.
