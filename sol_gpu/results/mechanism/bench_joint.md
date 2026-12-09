## Joint layer restore (CrossCodeEval, name only in the cross-file context; layers from 0; upper bound for a refresh fix)

Among examples wrong as is. Chosen 5 layers picked by single-layer net rescue on half A (even-indexed) and scored on half B (odd), and vice versa. Random = 20 random 5-layer sets on all wrong examples.

**gdn**: 146 wrong (half A 79, half B 67)

| restored | n | rescue, real | rescue, control | net [95% CI] |
|---|---|---|---|---|
| all linear layers | 146 | 56.8 | 2.7 | +54.1 [+45.9, +62.3] |
| chosen on A (top5), scored on B | 67 | 58.2 | 4.5 | +53.7 [+41.8, +65.7] |
| chosen on B (top5), scored on A | 79 | 65.8 | 6.3 | +59.5 [+48.1, +69.6] |
| 17–21 | 146 | 59.6 | 4.1 | +55.5 [+47.9, +63.0] |
| 17 only | 146 | 28.8 | 4.1 | +24.7 [+17.8, +31.5] |

Random 5-layer sets (20): net rescue min 0.7, median 26.7, max 40.4; chosen set (split-half, pooled) 56.8, above 20/20 random sets.

**deltanet**: 147 wrong (half A 75, half B 72)

| restored | n | rescue, real | rescue, control | net [95% CI] |
|---|---|---|---|---|
| all linear layers | 147 | 53.7 | 3.4 | +50.3 [+42.2, +58.5] |
| chosen on A (topA), scored on B | 72 | 56.9 | 4.2 | +52.8 [+41.7, +63.9] |
| chosen on B (topB), scored on A | 75 | 48.0 | 0.0 | +48.0 [+37.3, +60.0] |

Random 5-layer sets (20): net rescue min 2.0, median 15.0, max 45.6; chosen set (split-half, pooled) 50.3, above 20/20 random sets.

**gla**: 237 wrong (half A 122, half B 115)

| restored | n | rescue, real | rescue, control | net [95% CI] |
|---|---|---|---|---|
| all linear layers | 237 | 58.6 | 0.4 | +58.2 [+51.5, +65.4] |
| chosen on A (topA), scored on B | 115 | 55.7 | 1.7 | +53.9 [+44.3, +62.6] |
| chosen on B (topB), scored on A | 122 | 59.8 | 0.8 | +59.0 [+50.8, +68.0] |

Random 5-layer sets (20): net rescue min -1.3, median 7.6, max 42.6; chosen set (split-half, pooled) 56.5, above 20/20 random sets.

