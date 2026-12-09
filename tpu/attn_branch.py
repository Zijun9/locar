"""Light-training fix: a small causal softmax-attention branch added to one layer's token mixer of a frozen model,
o = o_mixer(x) + Attn(x), and the parameter-matched LoRA control.

AttnBranch: 4 heads x 64 dims, RoPE (theta 10000), q/k/v projections hidden -> 256 and an output projection 256 ->
hidden that is initialised to zero, so the model with the branch is identical to the base model at step 0 (the
spec's scalar gate a = 0 would leave every other branch weight without gradient at step 0; a zero output projection
gives the same identity with a non-zero gradient). Works in training (full causal attention) and in the static
prefill / decode of tf_eval / fix_eval / static_gen (fixed-size KV buffers in fla_torch.CTX["kv"], like the patched
fla Attention).
LoRA control: rank-r adapters (B initialised to zero) on the q/k/v/o projections of the same layer's mixer, r chosen so
the trainable parameter count matches the branch.
  attach(model, layer, kind="branch"|"lora", state=None) -> list of trainable parameters
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import fla_torch as FT


def _rope(x, pos, theta=10000.0):
    d = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    f = pos.float()[..., None] * inv                                         # [B, T, d/2]
    cos, sin = f.cos()[:, :, None, :], f.sin()[:, :, None, :]
    x1, x2 = x.float().chunk(2, -1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(x.dtype)


class AttnBranch(nn.Module):
    """restrict=True (v2): keys/values only at the cross-file block's identifier tokens (FT.CTX["bkm"], [B, T or Lmax]
    bool, gold-free: the same positions the cache read-out uses) plus one learnable null key with a zero value, so the
    branch can only read names from the block, or nothing."""
    def __init__(self, hidden, layer, heads=4, dim=64, restrict=False):
        super().__init__()
        self.h, self.d, self.layer, self.restrict = heads, dim, layer, restrict
        if restrict:
            self.sink = nn.Parameter(torch.zeros(heads, dim))
        self.q = nn.Linear(hidden, heads * dim, bias=False)
        self.k = nn.Linear(hidden, heads * dim, bias=False)
        self.v = nn.Linear(hidden, heads * dim, bias=False)
        self.o = nn.Linear(heads * dim, hidden, bias=False)
        nn.init.zeros_(self.o.weight)

    def forward(self, x):
        x = x.to(self.q.weight.dtype)
        B, T, _ = x.shape
        q, k, v = (p(x).view(B, T, self.h, self.d) for p in (self.q, self.k, self.v))
        if "kv" in FT.CTX:                                    # static prefill / decode (positions per sequence)
            pos = FT.CTX["positions"]
            pos = pos[None].expand(B, -1) if pos.dim() == 1 else pos
            q, k = _rope(q, pos), _rope(k, pos)
            key = ("branch", self.layer)
            Kb, Vb = FT.CTX["kv"].get(key, (None, None))
            if Kb is None:
                Lmax = FT.CTX["kv_len"]
                Kb = k.new_zeros(B, Lmax, self.h, self.d); Vb = v.new_zeros(B, Lmax, self.h, self.d)
            idx = pos[:, :, None, None].expand(-1, -1, self.h, self.d)
            Kb = Kb.scatter(1, idx, k); Vb = Vb.scatter(1, idx, v)
            FT.CTX["kv"][key] = (Kb, Vb)
            mask = torch.arange(Kb.shape[1], device=x.device)[None, None, :] <= pos[:, :, None]
            if self.restrict:
                o = self._restricted(q, Kb, Vb, mask & FT.CTX["bkm"][:, None, : Kb.shape[1]].to(x.device))
            else:
                o = F.scaled_dot_product_attention(q.transpose(1, 2), Kb.transpose(1, 2), Vb.transpose(1, 2), attn_mask=mask[:, None])
        else:
            pos = torch.arange(T, device=x.device)[None].expand(B, -1)
            q, k = _rope(q, pos), _rope(k, pos)
            if self.restrict:
                causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()[None]
                o = self._restricted(q, k, v, causal & FT.CTX["bkm"][:, None, :T].to(x.device))
            else:
                o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.o(o.transpose(1, 2).reshape(B, T, -1))

    def _restricted(self, q, K, V, mask):
        """q [B, T, H, D], K/V [B, S, H, D], mask [B, T, S]; softmax over the allowed keys and the null key (value 0)."""
        sc = torch.einsum("bthd,bshd->bhts", q.float(), K.float()) / self.d ** 0.5
        sc = sc.masked_fill(~mask[:, None], float("-inf"))
        sink = torch.einsum("bthd,hd->bht", q.float(), self.sink.float())[..., None] / self.d ** 0.5
        w = torch.softmax(torch.cat([sink, sc], -1), -1)[..., 1:]                 # drop the null column (value 0)
        return torch.einsum("bhts,bshd->bhtd", w, V.float()).to(q.dtype)


class LoRA(nn.Module):
    def __init__(self, base, r):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))


def _blocks(model):
    return model.model.layers


def mixer_attr(block):
    return "attn" if hasattr(block, "attn") else "mixer"


def attach(model, layer, kind="branch", state=None, heads=4, dim=64, restrict=False, rank=None):
    blk = _blocks(model)[layer]
    mix = getattr(blk, mixer_attr(blk))
    hidden = model.config.hidden_size
    target = 4 * hidden * heads * dim                      # branch size: q, k, v (hidden -> 256) and o (256 -> hidden)
    if kind == "branch":
        br = AttnBranch(hidden, layer, heads, dim, restrict).to(next(model.parameters()).device)
        orig = mix.forward

        def fwd(hidden_states, *a, **kw):
            out = orig(hidden_states, *a, **kw)
            o = out[0] + br(hidden_states).to(out[0].dtype)
            return (o,) + tuple(out[1:])
        mix.forward = fwd
        mix.branch = br
        mod = br
    else:
        projs = [n for n in ("q_proj", "k_proj", "v_proj", "o_proj") if isinstance(getattr(mix, n, None), nn.Linear)]
        per_r = sum(getattr(mix, n).in_features + getattr(mix, n).out_features for n in projs)
        r = rank or max(1, round(target / per_r))
        mod = nn.ModuleDict()
        for n in projs:
            lo = LoRA(getattr(mix, n), r).to(next(model.parameters()).device)
            setattr(mix, n, lo)
            mod[n] = lo
        mix.lora = mod
    if state is not None:
        mod.load_state_dict(state)
    return mod, [p for n, p in mod.named_parameters() if ".base." not in f".{n}"]


class LRO(nn.Module):
    """v3 learned read-out parameters: per (layer, head) temperature beta, null logit bias, output scale c (= 0)."""
    def __init__(self, layers, heads, kdim=None, rank=0):
        super().__init__()
        self.layers = list(layers)
        self.beta = nn.Parameter(torch.full((len(layers), heads), 10.0))
        self.bias = nn.Parameter(torch.zeros(len(layers), heads))
        self.c = nn.Parameter(torch.zeros(len(layers), heads))
        self.rank = rank
        if rank:   # v3m learned metric, A = I + U V^T on q and on k (U = 0: identity at init)
            n = (len(layers), heads, kdim, rank)
            self.Uq = nn.Parameter(torch.zeros(n)); self.Uk = nn.Parameter(torch.zeros(n))
            self.Vq = nn.Parameter(torch.randn(n) / kdim ** 0.5); self.Vk = nn.Parameter(torch.randn(n) / kdim ** 0.5)

    def ctx(self):
        P = {"beta": self.beta, "bias": self.bias, "c": self.c}
        if self.rank:
            P.update(Uq=self.Uq, Uk=self.Uk, Vq=self.Vq, Vk=self.Vk)
        return {"layers": {l: j for j, l in enumerate(self.layers)}, "params": P}


def attach_lora_layers(model, layers, rank, state=None):
    """LoRA of the given rank on the q/k/v/o projections of several layers; returns (ModuleDict, params)."""
    mods, params = nn.ModuleDict(), []
    for l in layers:
        m, p = attach(model, l, "lora", rank=rank)
        mods[str(l)] = m; params += p
    if state is not None:
        mods.load_state_dict(state)
    return mods, params
