# GDN P1: CrossCodeEval xfile vs RepoBench rbxfile (diagnostic; gold used only to locate the name)

| quantity | CCEval xfile | RepoBench rbxfile |
|---|---|---|
| items | 363 | 344 |
| gate fired during the first identifier (items, TPU run) | 87.9% | 52.6% |
| fired / on layer-steps | 18.6% | 6.7% |
| gold name token cached (in the 256 identifier slots) | 99.2% | 70.3% |
| gold name token selected within budget (any key layer / head) | 99.2% | 70.3% |
| cache size (median identifier tokens) | 209 | 256 |
| cross-file block length (median tokens) | 442 | 1028 |
| distance last mention → call (median tokens) | 799 | 998 |
| plain first-subtoken correct | 37.2% | 17.4% |
| P1 first-subtoken correct | 54.8% | 21.5% |

RepoBench rbxfile, P1 teacher-forced prefix gain by whether the gold name was selected in the cache:

| subset | n | plain prefix | P1 − plain |
|---|---|---|---|
| name selected | 242 | 51.7 | +10.7 [+5.4, +16.1] |
| name not cached | 102 | 43.1 | -2.0 [-4.9, +0.0] |

