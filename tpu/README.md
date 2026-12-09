# TPU port (course v4-8 VM, torch_xla)

Runs the m-a-p 1.3B fla models on TPU with no Triton: `fla_torch.py` swaps fla 0.5.2's Triton kernels for
pure-PyTorch ones at the op level (gated delta rule, delta rule, GLA, short conv, RMSNorm, gated RMSNorm, SwiGLU,
RoPE). fla's own layer / block / cache code stays, so `past_key_values.layers[i].state["recurrent_state"]` and the
forward hooks used in `sol_gpu/mechanism/` and `sol_gpu/fixes/` work as on Sol. Attention uses `../lib/shims/flash_attn` (SDPA).

## Setup on the VM

```bash
python3 -m venv ~/.venvs/txla
~/.venvs/txla/bin/pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
~/.venvs/txla/bin/pip install "torch_xla[tpu]==2.9.0" "transformers==4.55.4" einops safetensors sentencepiece \
    tokenizers accelerate huggingface_hub pandas pyarrow triton==3.5.0
~/.venvs/txla/bin/pip install --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2
source tpu/env_tpu.sh        # venv, HF_HOME=~/hf, PYTHONPATH, data / results paths
```

Exact versions: `requirements-txla.txt`. triton is only there so that `import fla` works; no Triton kernel runs.
fla 0.5.2 is the newest fla that accepts transformers < 4.56 (0.6.0 wants transformers >= 5.6); the fla version used
on Sol was not pinned in `sol_gpu/setup/make_env.sh`.

Data: CrossCodeEval tarball (github amazon-science/cceval `data/crosscodeeval_data.tar.xz`) extracted to
`~/data/cceval/extracted/<lang>/`; RepoBench v1.1 (`tianyang/repobench_{python,java}_v1.1`) in
`~/data/repobench/<lang>/data/*.parquet`.

## Files

| file | what |
|---|---|
| `fla_torch.py` | the patch (`patch_fla()`), chunked delta rule / GLA, static-decoding hooks (`CTX`) |
| `tf_eval.py` | `bench_eval.py` on TPU: teacher-forced name scoring (+ `--gen` greedy generation), same jsonl rows, 4 chips data-parallel, prompts right-padded to length buckets |
| `static_gen.py` | greedy generation with static shapes (padded prefill that keeps padding out of the states, fixed KV buffers) |
| `run_queue.sh` | unattended job queue for tmux (`tpu/queues/*.txt`, one command per line) |
| `acceptance.py` | TPU vs Sol on the 363 cross-file-only CrossCodeEval items (prefix metric) |
| `test_fla_torch.py` | op tests vs fla's naive torch references + full-model tests (chunked vs naive recurrence, prefill+continue) |
| `test_tf_eval.py` | padded TPU scoring vs unpadded CPU fp32 |
| `test_static_gen.py` | static generation vs HF `generate` |
| `xla_feasibility.py`, `feasibility_*.json` | first logits / timing check (Transformer, GDN) |


## Numerics notes

* Delta rule: within a 64-token chunk the WY inverse (I + N)^-1 is computed by recursive 2x2 block doubling.
  `torch.linalg.solve_triangular` has no XLA lowering (CPU fallback), and the power-series product cancels huge
  intermediate terms (fp32 logit errors of ~4, NaN in bf16 on real GDN activations).
* On TPU, fp32 matmuls run at bf16 precision unless `precision=highest`; bf16 weights are what Sol used.
* The GDN checkpoints carry an `attn.D` tensor that fla 0.5.2 does not load; it is exactly 0 in every layer.
