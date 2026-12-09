## Layer-set restore on RepoBench cross-file-only (layer sets picked on CrossCodeEval, not re-picked)

Examples each model gets wrong as is (prefix metric). Net = rescue(real donor) − rescue(dummy-name donor). Layers from 0.

| model | n wrong | all layers net [CI] | picked set(s) net [CI] | random 5-layer sets (20): median / max net | control (all layers) |
|---|---|---|---|---|---|
| gdn | 173 | +45.7 [+38.7, +53.2] | pick +43.9 [+36.4, +51.4] (above 20/20 random) | 9.8 / 23.1 | 5.2 |
| deltanet | 167 | +43.7 [+35.9, +51.5] | pickA +33.5 [+26.3, +40.7]; pickB +38.9 [+31.7, +46.1] (above 20, 20/20 random) | 11.4 / 32.9 | 7.8 |
| gla | 231 | +48.1 [+41.6, +54.5] | pickA +39.4 [+32.9, +45.9]; pickB +42.4 [+35.9, +48.9] (above 20, 20/20 random) | 1.7 / 33.8 | 6.5 |

## Hybrid attention masking on RepoBench cross-file-only (344; prefix metric; attention blocked from the cross-file block)

- GDN 3-1 (attention layers 2,5,8,11,14,17,20,23): none 61.6; all blocked 14.0 (no-context 14.0); block one layer: L2 61.9, L5 62.5, L8 62.2, L11 37.2, L14 59.0, L17 16.3, L20 54.4, L23 61.3; only L17 open 26.7; only L11+L17 open 48.5.
- GDN 12-1 (attention layers 11, 23): none 66.0; all blocked 16.3 (no-context 14.5); block L11 17.2; block L23 54.9 (= only L11 open).
Same pattern as CrossCodeEval: 3-1 retrieves mainly with layer 17 helped by layer 11; 12-1 with layer 11.

## Decay vs overwrite on RepoBench cross-file-only (same examples for all three models)

n = 343. Span = end of the last snippet naming the target → gold line prefix. Cells: accuracy (change vs natural [paired 95% CI]).

| model | metric | natural | decay_only | span_removed | span_removed − decay_only |
|---|---|---|---|---|---|
| transformer | prefix | 61.5 | – | 74.9 (+13.4 [+8.2, +18.4]) | – |
| transformer | full | 13.4 | – | 21.6 (+8.2 [+3.8, +12.8]) | – |
| gdn | prefix | 49.3 | 68.8 (+19.5 [+14.3, +24.5]) | 71.1 (+21.9 [+16.0, +27.1]) | +2.3 [-0.9, +5.8] |
| gdn | full | 6.7 | 18.4 (+11.7 [+7.9, +15.7]) | 20.7 (+14.0 [+9.9, +18.1]) | +2.3 [-0.6, +5.5] |
| gla | prefix | 32.1 | 42.0 (+9.9 [+4.7, +15.5]) | 65.6 (+33.5 [+28.0, +39.4]) | +23.6 [+18.1, +29.2] |
| gla | full | 2.9 | 4.4 (+1.5 [-0.9, +3.8]) | 18.7 (+15.7 [+11.4, +19.8]) | +14.3 [+10.2, +18.4] |
