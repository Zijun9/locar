"""Greedy generation with static shapes, for torch_xla.

The prompt is right-padded to a bucket length and prefilled in one pass; fla_torch.CTX["valid_len"] keeps the padding
out of recurrent and conv states, attention layers write into fixed-size KV buffers. Each decode step is then the
same graph (one token, tensor position), so XLA compiles one prefill graph per bucket plus one step graph.
Families:
  fla      : m-a-p models (fla_torch); recurrent states in fla's past_key_values, attention in CTX["kv"]
  ctx      : NVIDIA Mamba-2 / Mamba-2-Hybrid (mamba2_torch, nv_models); all states in CTX["ssm"] / CTX["kv"]
  nemotron : NVIDIA Transformer 8B (HF Nemotron) with transformers' StaticCache and cache_position
Matches HF model.generate(do_sample=False) with the bench_eval stopping rule (test_static_gen.py).
"""
import torch

import fla_torch as FT


def _sync():
    try:
        import torch_xla.core.xla_model as xm
        xm.mark_step()
    except ImportError:
        pass


def generate(model, ids, stop, max_new=50, bucket=None, eos_id=2, device="cpu", family="fla"):
    """ids: prompt token ids (list). stop(new_ids) -> bool, checked after every new token (as a StoppingCriteria).
    Returns the list of generated ids (including a final eos, as HF generate does)."""
    n = len(ids)
    L = bucket or n
    assert L >= n
    x = torch.full((1, L), eos_id, dtype=torch.long)
    x[0, :n] = torch.tensor(ids)
    FT.CTX.clear()
    if family != "nemotron":
        FT.CTX.update(valid_len=torch.tensor([n], device=device), positions=torch.arange(L, device=device), kv={},
                      kv_len=L + max_new)
        if family == "ctx":
            FT.CTX["ssm"] = {}
    cache = None
    if family == "nemotron":
        from transformers import StaticCache
        cache = StaticCache(config=model.config, max_batch_size=1, max_cache_len=L + max_new, device=device,
                            dtype=next(model.parameters()).dtype)

    def call(inp, pos, pkv):
        if family == "fla":
            out = model(inp, past_key_values=pkv, use_cache=True)
            return out.logits, out.past_key_values
        if family == "ctx":
            return model(inp, use_cache=False).logits, None
        return model(inp, past_key_values=cache, cache_position=pos, use_cache=True).logits, None

    new = []
    try:
        with torch.no_grad():
            logits, pkv = call(x.to(device), torch.arange(L, device=device), None)
            nxt = logits[0].index_select(0, torch.tensor([n - 1], device=device)).argmax(-1)   # [1]
            del logits
            _sync()
            FT.CTX.pop("valid_len", None)
            for s in range(max_new):
                t = int(nxt.cpu()[0])
                new.append(t)
                if t == eos_id or stop(new) or s == max_new - 1:
                    break
                pos = torch.tensor([n + s], device=device)
                if family != "nemotron":
                    FT.CTX["positions"] = pos
                logits, pkv = call(nxt.view(1, 1), pos, pkv)
                nxt = logits[0, -1:].argmax(-1)
                del logits
                _sync()
    finally:
        FT.CTX.clear()
    return new


def generate_batch(model, ids_list, stop, max_new=50, bucket=None, eos_id=2, device="cpu", pick=None):
    """Batched version of generate (fla family): all prompts right-padded to one bucket, each with its own valid length
    and decode positions, so a decode step costs one trace for the whole batch. Each sequence stops on its own (eos or
    stop rule); the batch runs until all have stopped. Returns one list of new ids per prompt, as generate would.
    pick(rows [B, V] float cpu, new) -> list of B token ids replaces the device argmax (trie_bias.py); None = argmax."""
    B = len(ids_list)
    ns = [len(x) for x in ids_list]
    L = bucket or max(ns)
    assert L >= max(ns)
    x = torch.full((B, L), eos_id, dtype=torch.long)
    for b, ids in enumerate(ids_list):
        x[b, : ns[b]] = torch.tensor(ids)
    n_t = torch.tensor(ns, device=device)
    FT.CTX.clear()
    FT.CTX.update(valid_len=n_t, positions=torch.arange(L, device=device), kv={}, kv_len=L + max_new)
    new = [[] for _ in range(B)]
    done = [False] * B
    try:
        with torch.no_grad():
            out = model(x.to(device), use_cache=True)
            last = (n_t - 1)[:, None, None].expand(-1, 1, out.logits.shape[-1])
            nxt = _choose(out.logits.gather(1, last)[:, 0], new, pick, device)   # [B]
            pkv = out.past_key_values
            del out
            _sync()
            FT.CTX.pop("valid_len")
            for s in range(max_new):
                toks = nxt.cpu().tolist()
                for b in range(B):
                    if not done[b]:
                        new[b].append(toks[b])
                        if toks[b] == eos_id or stop(new[b]) or s == max_new - 1:
                            done[b] = True
                if all(done):
                    break
                FT.CTX["positions"] = (n_t + s)[:, None]                             # [B, 1]
                out = model(nxt[:, None], past_key_values=pkv, use_cache=True)
                nxt = _choose(out.logits[:, -1], new, pick, device)
                pkv = out.past_key_values
                del out
                _sync()
    finally:
        FT.CTX.clear()
    return new


def _choose(logits, new, pick, device):
    if pick is None:
        return logits.argmax(-1)
    rows = logits.float().cpu()
    return torch.tensor(pick(rows, new), dtype=torch.long, device=device)
