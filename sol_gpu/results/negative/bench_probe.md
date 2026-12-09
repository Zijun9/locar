## Candidate-ranking probe (rank-32 bilinear, per layer)

Train: 2700 RepoBench examples (cross_file_first + cross_file_random, all levels; target = first in-file identifier that occurs only in the cross-file context; no CrossCodeEval repo overlap found), 300 held out for early stopping. Test: 367 CrossCodeEval cross-file-only examples (candidate sets = identifiers of 2+ tokens in the context; chance 4.9%). Selection: name in the cross-file block and not in the in-file prompt (same as the 363), plus the name must be 2+ tokens when tokenized on its own and there must be 2+ candidates; the 363 instead require 2+ name tokens in context and a clean token boundary. Overlap: 355 shared, 12 only here, 8 only in the 363. Accuracy %.

| layer | T val | T test ctx | T test no-ctx | GDN val | GDN test ctx | GDN test no-ctx |
|---|---|---|---|---|---|---|
| 0 | 36.3 | 8.4 | 8.7 | 38.3 | 5.4 | 5.4 |
| 1 | 42.3 | 6.3 | 6.5 | 38.7 | 6.5 | 6.5 |
| 2 | 43.7 | 10.6 | 10.9 | 41.3 | 6.3 | 6.3 |
| 3 | 43.3 | 8.4 | 8.7 | 41.3 | 6.3 | 6.3 |
| 4 | 42.3 | 9.0 | 9.0 | 38.7 | 6.5 | 6.5 |
| 5 | 43.3 | 10.1 | 9.5 | 42.3 | 7.1 | 7.4 |
| 6 | 42.0 | 9.3 | 9.8 | 39.3 | 8.7 | 8.7 |
| 7 | 42.0 | 10.6 | 10.6 | 42.3 | 10.6 | 10.1 |
| 8 | 41.0 | 7.6 | 9.3 | 42.7 | 9.5 | 10.1 |
| 9 | 43.0 | 7.9 | 7.9 | 40.7 | 10.1 | 9.8 |
| 10 | 42.0 | 10.1 | 8.7 | 42.0 | 10.6 | 9.3 |
| 11 | 44.0 | 9.8 | 9.0 | 42.7 | 9.5 | 9.0 |
| 12 | 42.7 | 12.0 | 8.2 | 43.3 | 9.8 | 9.0 |
| 13 | 43.3 | 9.3 | 9.0 | 43.0 | 12.8 | 12.0 |
| 14 | 44.0 | 11.7 | 9.3 | 42.3 | 12.8 | 12.8 |
| 15 | 42.0 | 9.3 | 9.8 | 43.0 | 14.7 | 14.2 |
| 16 | 42.7 | 11.4 | 9.8 | 43.3 | 12.0 | 11.7 |
| 17 | 42.3 | 10.9 | 9.0 | 42.7 | 14.2 | 12.8 |
| 18 | 42.3 | 12.5 | 7.4 | 43.0 | 12.5 | 10.4 |
| 19 | 42.7 | 12.3 | 11.4 | 44.0 | 12.8 | 12.5 |
| 20 | 44.0 | 10.4 | 9.0 | 44.0 | 13.6 | 9.8 |
| 21 | 42.3 | 9.5 | 5.7 | 42.3 | 13.1 | 12.5 |
| 22 | 39.0 | 13.4 | 12.0 | 43.3 | 13.1 | 10.1 |
| 23 | 41.3 | 15.0 | 15.3 | 44.0 | 14.2 | 14.2 |

Reading: held-out RepoBench accuracy is 36–38% already at layer 0 and 39–44% at later layers (this looks like a candidate prior the probe learns without using the context), training accuracy is 69–99% (most layers 90–99%; overfitting), and on CrossCodeEval with-context features beat no-context features by at most about 5 points at any layer (T layer 18: 12.5 vs 7.4; no CIs), for both models. The probe fails the with-context-beats-no-context rule, so it is not used as evidence; the causal restore and the tuned lens stand on their own.
