# GDN P1 (vwbb, tau 0.5) on RepoBench Python (cross_file_first, 2k+4k)

Sol references on rbxfile (teacher-forced prefix): Transformer 61.6, GDN plain 49.1, GDN combo 61.6.

## rbxfile (Sol cross-file-only)

| metric | n | plain | vwbb0.5 | change [95% CI] |
|---|---|---|---|---|
| teacher-forced prefix | 344 | 49.1 | 56.1 | +7.0 [+3.2, +11.0] |
| teacher-forced full | 344 | 6.7 | 11.3 | +4.7 [+2.0, +7.3] |
| generation first-id | 344 | 4.9 | 6.7 | +1.7 [-0.3, +3.8] |
| generation ES (rest of line) | 344 | 28.8 | 29.3 | +0.5 [-0.7, +1.6] |
| generation EM (rest of line) | 344 | 1.5 | 0.9 | -0.6 [-1.5, +0.0] |

## rbimport (secondary set)

| metric | n | plain | vwbb0.5 | change [95% CI] |
|---|---|---|---|---|
| teacher-forced prefix | 1147 | 64.2 | 66.3 | +2.2 [+0.3, +4.1] |
| teacher-forced full | 1147 | 8.7 | 9.2 | +0.5 [-0.5, +1.6] |
| generation first-id | 1147 | 2.3 | 2.2 | -0.1 [-0.5, +0.3] |
| generation ES (rest of line) | 1147 | 11.4 | 11.5 | +0.1 [-0.2, +0.4] |
| generation EM (rest of line) | 1147 | 0.8 | 0.8 | +0.0 [-0.3, +0.3] |

