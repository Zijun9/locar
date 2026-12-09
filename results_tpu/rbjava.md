# RepoBench Java cross-file-only (883 items): v3m (Python-trained, no retraining) vs same-path plain

| model | set | n | T plain first-id / prefix | plain first-id | first-id change | plain prefix | prefix change (TF) | ES change |
|---|---|---|---|---|---|---|---|---|
| m-a-p GDN | cross_file_first | 568 | 12.0 / 56.0 | 9.2 | +1.4 [+0.0, +3.0] | 43.8 | +5.1 [+2.5, +7.9] | +0.0 [-1.5, +1.6] |
| m-a-p GDN | cross_file_random | 313 | 13.4 / 56.2 | 8.3 | +1.0 [-1.0, +3.2] | 44.7 | +7.3 [+3.5, +11.2] | -1.1 [-3.2, +0.8] |
| m-a-p GDN | pooled | 881 | 12.5 / 56.1 | 8.9 | +1.2 [+0.1, +2.5] | 44.2 | +5.9 [+3.9, +8.1] | -0.4 [-1.6, +0.8] |
| m-a-p DN | cross_file_first | 568 | 12.0 / 56.0 | 7.7 | +1.1 [-0.5, +2.6] | 42.8 | +6.0 [+3.2, +8.8] | -0.0 [-1.5, +1.6] |
| m-a-p DN | cross_file_random | 313 | 13.4 / 56.2 | 8.6 | +1.9 [-0.6, +4.5] | 46.0 | +8.0 [+4.2, +11.8] | +0.2 [-2.0, +2.3] |
| m-a-p DN | pooled | 881 | 12.5 / 56.1 | 8.1 | +1.4 [+0.0, +2.8] | 43.9 | +6.7 [+4.7, +9.0] | +0.1 [-1.1, +1.3] |
| fla-hub DN 1.3B | cross_file_first | 569 | 42.4 / 73.2 | 35.1 | +3.2 [+1.1, +5.4] | 66.6 | +5.6 [+3.2, +8.3] | -0.3 [-1.3, +0.7] |
| fla-hub DN 1.3B | cross_file_random | 314 | 44.1 / 75.7 | 39.2 | +3.8 [+1.3, +6.7] | 71.3 | +4.5 [+1.3, +7.6] | +0.8 [-0.6, +2.1] |
| fla-hub DN 1.3B | pooled | 883 | 43.0 / 74.1 | 36.6 | +3.4 [+1.8, +5.1] | 68.3 | +5.2 [+3.4, +7.4] | +0.0 [-0.8, +0.9] |

## Pooled: gap closed vs T plain and vs matched T + LoRA (rank 8, same path)

| model | metric | plain | v3m | T plain | T + LoRA | closed vs T plain | closed vs T + LoRA |
|---|---|---|---|---|---|---|---|
| m-a-p GDN | first-id (n 881) | 8.9 | 10.1 | 12.5 | 15.6 | 34% | 19% |
| m-a-p GDN | prefix (n 881) | 44.2 | 50.1 | 56.1 | 55.4 | 50% | 53% |
| m-a-p DN | first-id (n 881) | 8.1 | 9.4 | 12.5 | 15.6 | 31% | 18% |
| m-a-p DN | prefix (n 881) | 43.9 | 50.6 | 56.1 | 55.4 | 55% | 58% |
| fla-hub DN 1.3B | first-id (n 881) | 36.7 | 40.1 | 43.0 | 42.3 | 54% | 60% |
| fla-hub DN 1.3B | prefix (n 881) | 68.4 | 73.6 | 74.1 | 72.5 | 90% | 125% |
