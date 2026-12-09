# Cost of the cache read-out (GDN 1.3B, one TPU v4 chip, bf16, batch 1)

48 CCEval items with a cross-file block; median prompt 1240 tokens; median cached tokens 209.

| quantity | median |
|---|---|
| cache, cached entries only (5 layers, fp32 k and v) | 17.12 MB |
| cache as allocated (256 slots, static shape) | 20.97 MB |
| recurrent state, all 24 layers (fp32) | 50.33 MB |
| Transformer KV cache for the same prompt (24 layers, hidden 2048, bf16) | 243.79 MB |
| prefill, read-out off | 920.3 ms |
| prefill, read-out on (cache capture) | 921.1 ms |
| decode per token, read-out off | 78.20 ms |
| decode per token, read-out on | 82.65 ms |

Latency includes a host round trip per step (the evaluation loop's argmax on the host), so it is an upper bound on the absolute per-token time; the on/off difference is the read-out's cost.
