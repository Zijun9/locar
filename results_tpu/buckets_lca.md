# Long Code Arena (CrossCodeEval format): name copying by bucket, m-a-p 1.3B group

## Prefix metric by bucket (difference vs the Transformer on the same items, paired 95% CI over items)

| model | name only cross-file (n=604) | name in file (n=3075) | name not in prompt (n=756) |
|---|---|---|---|
| Transformer | 81.3 | 89.1 | 16.0 |
| GLA | 25.2 (-56.1 [-60.1, -52.0]) | – | – |
| DeltaNet | 57.9 (-23.3 [-27.5, -19.2]) | 82.5 (-6.6 [-7.8, -5.3]) | 16.7 (+0.7 [-1.7, +3.2]) |
| GDN | 55.6 (-25.7 [-29.8, -21.9]) | 81.6 (-7.5 [-8.8, -6.2]) | 18.1 (+2.1 [-0.1, +4.2]) |
| GDN 3-1 | 79.5 (-1.8 [-4.6, +1.2]) | – | – |
| GDN 6-1 | 80.8 (-0.5 [-3.5, +2.5]) | – | – |
| GDN 12-1 | 77.3 (-4.0 [-7.3, -0.7]) | – | – |
| GDN 24-1 | 76.0 (-5.3 [-8.4, -2.2]) | – | – |

## Cross-file-only names: gap to the Transformer, CI over items and over repositories; no-context baseline

| model | n | repos | with block | gap, CI over items | gap, CI over repositories | without block |
|---|---|---|---|---|---|---|
| Transformer | 604 | 141 | 81.3 | | | 21.5 |
| GLA | 604 | 141 | 25.2 | -56.1 [-60.1, -52.0] | -56.1 [-60.8, -51.4] | 16.6 |
| DeltaNet | 604 | 141 | 57.9 | -23.3 [-27.5, -19.2] | -23.3 [-27.3, -19.1] | 20.2 |
| GDN | 604 | 141 | 55.6 | -25.7 [-29.8, -21.9] | -25.7 [-30.1, -21.3] | 21.4 |
| GDN 3-1 | 604 | 141 | 79.5 | -1.8 [-4.6, +1.2] | -1.8 [-4.8, +1.0] | 24.2 |
| GDN 6-1 | 604 | 141 | 80.8 | -0.5 [-3.5, +2.5] | -0.5 [-3.0, +1.8] | 23.7 |
| GDN 12-1 | 604 | 141 | 77.3 | -4.0 [-7.3, -0.7] | -4.0 [-6.8, -1.1] | 22.5 |
| GDN 24-1 | 604 | 141 | 76.0 | -5.3 [-8.4, -2.2] | -5.3 [-9.2, -1.7] | 20.2 |

## Cache read-out, gdn (n=2360): first identifier, change vs the same-path plain

| bucket | n | plain | read-out − plain | plain ES | ES change |
|---|---|---|---|---|---|
| xfile | 604 | 17.7 | +17.2 [+13.9, +20.7] | 35.6 | +5.2 [+3.8, +6.8] |
| infile | 1000 | 26.6 | -0.5 [-2.4, +1.3] | 27.1 | +0.4 [-0.3, +1.2] |
| none | 756 | 4.8 | -0.4 [-1.1, +0.1] | 28.4 | -0.6 [-1.2, +0.1] |
| all | 2360 | 17.3 | +4.1 [+2.9, +5.3] | 29.7 | +1.3 [+0.8, +1.9] |
| xfile, prompt ends in a space | 203 | 3.4 | +2.0 [+0.5, +3.9] | 13.4 | +0.2 [-0.6, +1.1] |
| xfile, other prompts | 401 | 24.9 | +24.9 [+20.2, +29.7] | 46.8 | +7.8 [+5.7, +10.0] |

Pass (scoreboard rule: xfile first-id CI low > 0 and all-item ES CI high >= 0): PASS

## Cache read-out, deltanet (n=2360): first identifier, change vs the same-path plain

| bucket | n | plain | read-out − plain | plain ES | ES change |
|---|---|---|---|---|---|
| xfile | 604 | 18.9 | +16.1 [+12.7, +19.5] | 34.4 | +4.3 [+2.8, +5.8] |
| infile | 1000 | 29.0 | -0.6 [-2.4, +1.3] | 27.9 | -0.4 [-1.3, +0.5] |
| none | 756 | 4.2 | -1.5 [-2.5, -0.5] | 28.0 | -1.2 [-2.0, -0.5] |
| all | 2360 | 18.5 | +3.4 [+2.1, +4.7] | 29.6 | +0.5 [-0.1, +1.1] |
| xfile, prompt ends in a space | 203 | 4.4 | +2.0 [+0.5, +3.9] | 12.9 | +0.7 [-0.5, +1.9] |
| xfile, other prompts | 401 | 26.2 | +23.2 [+18.2, +28.2] | 45.2 | +6.1 [+4.0, +8.3] |

Pass (scoreboard rule: xfile first-id CI low > 0 and all-item ES CI high >= 0): PASS
