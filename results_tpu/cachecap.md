# Cache-size sensitivity of the cache read-out (rule: cache every identifier token of the block)

## GDN, RepoBench rbxfile (344), change vs plain

| metric | subset | n | plain | cap 256 | cap 512 | cap 1024 | cap 2048 | all + CAD 0.25 |
|---|---|---|---|---|---|---|---|---|
| teacher-forced prefix | all | 344 | 49.1 | +7.0 [+3.2, +11.0] | +8.1 [+4.1, +12.2] | +10.2 [+6.1, +14.2] | +10.5 [+6.4, +14.8] | +10.8 [+6.4, +15.4] |
| generation first-id | all | 344 | 4.9 | +1.7 [-0.3, +3.8] | +2.6 [+0.9, +4.7] | +2.6 [+0.9, +4.7] | +2.6 [+0.9, +4.7] | +2.9 [+0.9, +5.2] |
| generation ES | all | 344 | 28.8 | +0.5 [-0.7, +1.6] | +0.6 [-0.7, +1.9] | +0.3 [-1.1, +1.6] | +0.2 [-1.1, +1.5] | +0.1 [-1.6, +1.7] |
| teacher-forced prefix | name cached at 256 | 242 | 51.7 | +10.7 [+5.4, +16.5] | +9.5 [+4.5, +14.9] | +11.2 [+6.2, +16.5] | +11.2 [+6.2, +16.5] | +11.2 [+5.4, +16.5] |
| generation first-id | name cached at 256 | 242 | 4.5 | +3.3 [+0.8, +5.8] | +3.3 [+0.8, +5.8] | +3.3 [+0.8, +5.8] | +3.3 [+0.8, +5.8] | +3.7 [+1.2, +6.6] |
| generation ES | name cached at 256 | 242 | 28.8 | +0.9 [-0.6, +2.5] | +1.1 [-0.6, +2.8] | +0.8 [-1.0, +2.6] | +0.8 [-1.0, +2.6] | +0.7 [-1.3, +2.8] |
| teacher-forced prefix | name not cached at 256 | 102 | 43.1 | -2.0 [-4.9, +0.0] | +4.9 [-2.0, +11.8] | +7.8 [+1.0, +15.7] | +8.8 [+2.0, +16.7] | +9.8 [+1.0, +18.6] |
| generation first-id | name not cached at 256 | 102 | 5.9 | -2.0 [-4.9, +0.0] | +1.0 [+0.0, +2.9] | +1.0 [+0.0, +2.9] | +1.0 [+0.0, +2.9] | +1.0 [-2.0, +3.9] |
| generation ES | name not cached at 256 | 102 | 29.1 | -0.6 [-2.4, +0.7] | -0.6 [-2.3, +1.2] | -0.9 [-2.5, +0.4] | -1.1 [-2.8, +0.3] | -1.1 [-3.4, +1.2] |

## DeltaNet, RepoBench rbxfile (344), change vs plain

| metric | subset | n | plain | cap 256 | cap 2048 |
|---|---|---|---|---|---|
| teacher-forced prefix | all | 344 | 51.5 | -1.7 [-5.2, +1.5] | -3.8 [-7.3, -0.6] |
| generation first-id | all | 344 | 4.9 | +0.6 [-1.5, +2.6] | +0.9 [-1.2, +2.9] |
| generation ES | all | 344 | 27.2 | -1.7 [-3.2, -0.5] | -1.4 [-2.7, -0.2] |
| teacher-forced prefix | name cached at 256 | 242 | 55.8 | -1.2 [-5.4, +2.9] | -3.7 [-7.9, +0.0] |
| generation first-id | name cached at 256 | 242 | 5.0 | +1.2 [-1.2, +3.7] | +1.2 [-0.8, +3.3] |
| generation ES | name cached at 256 | 242 | 27.1 | -1.3 [-2.9, +0.2] | -1.0 [-2.5, +0.4] |
| teacher-forced prefix | name not cached at 256 | 102 | 41.2 | -2.9 [-8.8, +2.9] | -3.9 [-10.8, +2.9] |
| generation first-id | name not cached at 256 | 102 | 4.9 | -1.0 [-4.9, +2.0] | +0.0 [-4.9, +4.9] |
| generation ES | name not cached at 256 | 102 | 27.7 | -2.6 [-5.2, -0.3] | -2.4 [-4.5, -0.4] |

## GDN, CrossCodeEval (1857), change vs same-path plain

| bucket | n | metric | plain | cap 256 | cap 2048 | 2048 − 256 |
|---|---|---|---|---|---|---|
| ctx | 363 | first-id | 20.4 | +20.1 [+15.7, +24.8] | +20.7 [+16.0, +25.3] | +0.6 [+0.0, +1.4] |
| ctx | 363 | ES | 43.6 | +5.0 [+3.3, +6.8] | +5.1 [+3.4, +7.0] | +0.1 [+0.0, +0.3] |
| infile | 204 | first-id | 30.9 | -1.0 [-4.9, +2.9] | -0.5 [-4.4, +3.4] | +0.5 [+0.0, +1.5] |
| infile | 204 | ES | 49.0 | +0.3 [-1.2, +1.8] | +0.6 [-0.9, +2.2] | +0.3 [+0.0, +0.8] |
| absent | 1290 | first-id | 2.8 | -0.4 [-0.9, +0.0] | -0.4 [-0.9, +0.0] | +0.0 [+0.0, +0.0] |
| absent | 1290 | ES | 38.2 | -0.3 [-0.8, +0.2] | -0.4 [-0.9, +0.1] | -0.0 [-0.1, +0.0] |
| all | 1857 | first-id | 9.3 | +3.6 [+2.5, +4.7] | +3.7 [+2.6, +4.8] | +0.2 [+0.0, +0.4] |
| all | 1857 | ES | 40.4 | +0.8 [+0.2, +1.3] | +0.8 [+0.3, +1.3] | +0.0 [-0.0, +0.1] |

## DeltaNet, CrossCodeEval (1857), fold-clean layers, change vs same-path plain

| bucket | n | metric | plain | cap 256 | cap 2048 | 2048 − 256 |
|---|---|---|---|---|---|---|
| ctx | 363 | first-id | 21.5 | +11.0 [+6.9, +15.4] | +10.2 [+6.3, +14.6] | -0.8 [-1.9, +0.0] |
| ctx | 363 | ES | 44.2 | +3.6 [+2.1, +5.3] | +3.2 [+1.6, +4.8] | -0.4 [-0.9, -0.0] |
| infile | 204 | first-id | 29.4 | -2.0 [-6.4, +2.5] | -1.0 [-4.9, +3.4] | +1.0 [+0.0, +2.5] |
| infile | 204 | ES | 51.3 | -5.0 [-7.0, -3.1] | -4.4 [-6.6, -2.5] | +0.5 [-0.2, +1.6] |
| absent | 1290 | first-id | 2.5 | +0.2 [-0.4, +0.7] | +0.2 [-0.4, +0.7] | +0.0 [+0.0, +0.0] |
| absent | 1290 | ES | 37.8 | -1.4 [-2.0, -0.7] | -1.4 [-2.0, -0.7] | +0.0 [-0.1, +0.1] |
| all | 1857 | first-id | 9.2 | +2.0 [+1.0, +3.1] | +2.0 [+1.0, +3.0] | -0.1 [-0.3, +0.2] |
| all | 1857 | ES | 40.6 | -0.8 [-1.4, -0.2] | -0.8 [-1.4, -0.2] | -0.0 [-0.1, +0.1] |

## Wall time and device memory per job

| job | wall time (s) | items | s / item | rank-0 memory |
|---|---|---|---|---|
| deltanet vwbb0.5 | 541 (rank 0) | 2664 | 0.81 | – |
| deltanet rbxfile_vwbb0.5_pickA_cap2048 | 354 (rank 0) | 344 | 4.12 | {'bytes_used': 7390473216, 'bytes_limit': 34088157184, 'peak_bytes_used': 15906312704} |
| deltanet rbxfile_vwbb0.5_pickA_cap2048_tf | 321 (rank 0) | 344 | 3.73 | {'bytes_used': 7390431232, 'bytes_limit': 34088157184, 'peak_bytes_used': 15906270720} |
| deltanet rbxfile_vwbb0.5_pickB_cap2048 | 342 (rank 0) | 344 | 3.98 | {'bytes_used': 7390458880, 'bytes_limit': 34088157184, 'peak_bytes_used': 15906298368} |
| deltanet rbxfile_vwbb0.5_pickB_cap2048_tf | 335 (rank 0) | 344 | 3.90 | {'bytes_used': 7390416896, 'bytes_limit': 34088157184, 'peak_bytes_used': 15906256384} |
| deltanet vwbb0.5_pickA_cap2048 | 559 (rank 0) | 1857 | 1.20 | {'bytes_used': 7802194944, 'bytes_limit': 34088157184, 'peak_bytes_used': 16318034432} |
| deltanet vwbb0.5_pickB_cap2048 | 575 (rank 0) | 1857 | 1.24 | {'bytes_used': 7802177024, 'bytes_limit': 34088157184, 'peak_bytes_used': 16318016512} |
| gdn vwbb0.5 | 676 (rank 0) | 2664 | 1.02 | – |
| gdn rbxfile_vwbb0.5 | 441 (rank 0) | 344 | 5.13 | – |
| gdn rbxfile_vwbb0.5_tf | 444 (rank 0) | 344 | 5.16 | – |
| gdn rbxfile_vwbb0.5_cap512 | 480 (rank 0) | 344 | 5.58 | {'bytes_used': 5105466368, 'bytes_limit': 34088157184, 'peak_bytes_used': 12409119232} |
| gdn rbxfile_vwbb0.5_cap512_tf | 451 (rank 0) | 344 | 5.24 | {'bytes_used': 5105424384, 'bytes_limit': 34088157184, 'peak_bytes_used': 12409077248} |
| gdn rbxfile_vwbb0.5_cap1024 | 477 (rank 0) | 344 | 5.55 | {'bytes_used': 5801754112, 'bytes_limit': 34088157184, 'peak_bytes_used': 13777904640} |
| gdn rbxfile_vwbb0.5_cap1024_tf | 432 (rank 0) | 344 | 5.02 | {'bytes_used': 5801712128, 'bytes_limit': 34088157184, 'peak_bytes_used': 13777862656} |
| gdn rbxfile_vwbb0.5_cap2048 | 490 (rank 0) | 344 | 5.70 | {'bytes_used': 7138221568, 'bytes_limit': 34088157184, 'peak_bytes_used': 16459367424} |
| gdn rbxfile_vwbb0.5_cap2048_tf | 474 (rank 0) | 344 | 5.51 | {'bytes_used': 7138179584, 'bytes_limit': 34088157184, 'peak_bytes_used': 16459325440} |
| gdn vwbb0.5_cap2048 | 710 (rank 0) | 1857 | 1.53 | {'bytes_used': 7599707648, 'bytes_limit': 34088157184, 'peak_bytes_used': 16920853504} |
| gdn rbxfile_p1cad_cap2048 | 1125 (rank 0) | 344 | 13.08 | {'bytes_used': 8556002816, 'bytes_limit': 34088157184, 'peak_bytes_used': 20320136192} |
| gdn rbxfile_p1cad_cap2048_tf | 1074 (rank 0) | 344 | 12.49 | {'bytes_used': 8514489344, 'bytes_limit': 34088157184, 'peak_bytes_used': 20272478720} |
