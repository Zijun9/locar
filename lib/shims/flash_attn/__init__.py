"""Minimal stand-in for flash-attn, built on torch SDPA.

The prebuilt flash-attn wheels need glibc >= 2.32 and Sol has 2.28, so fla's
Attention layer imports these two functions from here instead (put ../shims on PYTHONPATH).
Layout follows flash-attn: q [B, Tq, H, D], k/v [B, Tk, Hkv, D]; causal mask is
bottom-right aligned (query i sees keys up to i + Tk - Tq), same as flash-attn.
"""
import torch
import torch.nn.functional as F

__version__ = "0.0-sdpa-shim"

# Optional key blocking for masking experiments (table 5): absolute key positions [start, end)
# that queries at or after `end` may not attend to (tokens inside the span still see each other). Set by mask_hybrid.py; None = normal attention.
BLOCK = None


def _attn(q, k, v, causal, window_size):
    # q [B,Tq,H,D] -> [B,H,Tq,D]
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    h, hkv = q.shape[1], k.shape[1]
    if hkv != h:
        k = k.repeat_interleave(h // hkv, dim=1)
        v = v.repeat_interleave(h // hkv, dim=1)
    tq, tk = q.shape[2], k.shape[2]
    mask = None
    if causal or (window_size is not None and window_size[0] >= 0):
        qi = torch.arange(tq, device=q.device)[:, None] + (tk - tq)
        kj = torch.arange(tk, device=q.device)[None, :]
        mask = kj <= qi
        if window_size is not None and window_size[0] >= 0:
            mask = mask & (kj >= qi - window_size[0])
        if BLOCK is not None:
            mask = mask & ~((kj >= BLOCK[0]) & (kj < BLOCK[1]) & (qi >= BLOCK[1]))
    if mask is not None and BLOCK is None and tq == tk and (window_size is None or window_size[0] < 0):
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return o.transpose(1, 2)


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), **kw):
    return _attn(q, k, v, causal, window_size)


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None,
                           dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), **kw):
    outs = []
    for i in range(len(cu_seqlens_q) - 1):
        qs, qe = int(cu_seqlens_q[i]), int(cu_seqlens_q[i + 1])
        ks, ke = int(cu_seqlens_k[i]), int(cu_seqlens_k[i + 1])
        outs.append(_attn(q[None, qs:qe], k[None, ks:ke], v[None, ks:ke], causal, window_size)[0])
    return torch.cat(outs, 0)
