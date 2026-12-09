"""NVIDIA Mamba-2-Hybrid 8B (nvidia/mamba2-hybrid-8b-3t-4k) in plain PyTorch, loaded straight from the Megatron checkpoint.

Layer pattern from the checkpoint (56 layers): M = Mamba-2 mixer, * = self-attention, - = MLP, each with its own pre-norm
(RMSNorm) and a residual:  M-M-M--M-M*-M-M-M-M--M*-M-M-M-M-M*--M-M-M-M-M*-M--M-M-M-
 - Mamba-2 layers use transformers' Mamba2Mixer (same parameter names as Megatron: in_proj [z, xBC, dt], conv1d,
   dt_bias, A_log, D, norm, out_proj) with the group-wise gated norm patch (mamba2_patch.py).
 - Attention: 32 query heads, 8 KV groups, head dim 128, no position encoding (NoPE), no biases; Megatron packs qkv per
   KV group as [4 q heads, k, v].
 - MLP: fc1 (4096 -> 16384), activation, fc2. The args have squared_relu=False and swiglu=False, i.e. Megatron's default
   GELU; ACT can be switched to check which one gives the expected loss.
The forward returns an object with .logits and .hidden_states (input of every layer + final normed output), which is
what eval_controlled.py uses; output_hidden_states / use_cache are accepted. No KV cache (teacher forcing only).
"""
import os
import sys
import types

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Mamba2Config
from transformers.models.mamba2.modeling_mamba2 import Mamba2Mixer

sys.path.insert(0, os.path.expanduser("~") + "/project/lib")
import mamba2_patch  # noqa: E402
from inspect_megatron import P  # noqa: E402

PATTERN = "M-M-M--M-M*-M-M-M-M--M*-M-M-M-M-M*--M-M-M-M-M*-M--M-M-M-"
ACT = os.environ.get("NV_MLP_ACT", "gelu")


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d)); self.eps = eps

    def forward(self, x):
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * h.to(x.dtype))


class Attn(nn.Module):
    def __init__(self, d=4096, nh=32, ng=8, hd=128):
        super().__init__()
        self.nh, self.ng, self.hd = nh, ng, hd
        self.qkv = nn.Linear(d, (nh + 2 * ng) * hd, bias=False)
        self.proj = nn.Linear(nh * hd, d, bias=False)

    def forward(self, x):
        b, t, _ = x.shape
        qkv = self.qkv(x).view(b, t, self.ng, (self.nh // self.ng + 2) * self.hd)
        q = qkv[..., : self.nh // self.ng * self.hd].reshape(b, t, self.nh, self.hd)
        k = qkv[..., self.nh // self.ng * self.hd: (self.nh // self.ng + 1) * self.hd]
        v = qkv[..., (self.nh // self.ng + 1) * self.hd:]
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        k = k.repeat_interleave(self.nh // self.ng, 1); v = v.repeat_interleave(self.nh // self.ng, 1)
        blk = getattr(self, "block", None)  # (s, e): keys s..e-1 hidden from queries at positions >= e (masking runs)
        if blk is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            i = torch.arange(t, device=x.device)
            m = (i[None, :] <= i[:, None]) & ~((i[None, :] >= blk[0]) & (i[None, :] < blk[1]) & (i[:, None] >= blk[1]))
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        return self.proj(o.transpose(1, 2).reshape(b, t, -1))


class MLP(nn.Module):
    def __init__(self, d=4096, f=16384):
        super().__init__()
        self.fc1 = nn.Linear(d, f, bias=False); self.fc2 = nn.Linear(f, d, bias=False)

    def forward(self, x):
        h = self.fc1(x)
        h = F.relu(h).square() if ACT == "relu2" else F.gelu(h)
        return self.fc2(h)


class Block(nn.Module):
    def __init__(self, kind, cfg, idx):
        super().__init__()
        self.kind = kind
        self.norm = RMSNorm(cfg.hidden_size)
        self.mixer = Mamba2Mixer(cfg, idx) if kind == "M" else (Attn() if kind == "*" else MLP())

    def forward(self, x):
        h = self.norm(x)
        return x + (self.mixer(h) if self.kind != "M" else self.mixer(h))


class NVHybrid(nn.Module):
    def __init__(self, pattern=PATTERN):
        super().__init__()
        self.mcfg = Mamba2Config(hidden_size=4096, num_heads=128, head_dim=64, n_groups=8, state_size=128, expand=2,
                                 conv_kernel=4, use_conv_bias=True, use_bias=False, chunk_size=128,
                                 layer_norm_epsilon=1e-5, num_hidden_layers=len(pattern), vocab_size=256000)
        self.config = types.SimpleNamespace(model_type="nv_hybrid", tie_word_embeddings=False, hidden_size=4096)
        self.embed = nn.Embedding(256000, 4096)
        self.layers = nn.ModuleList([Block(k, self.mcfg, i) for i, k in enumerate(pattern)])
        self.final_norm = RMSNorm(4096)
        self.lm_head = nn.Linear(4096, 256000, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, output_hidden_states=False, use_cache=False, labels=None, **kw):
        x = self.embed(input_ids)
        hs = [x] if output_hidden_states else None
        for layer in self.layers:
            x = layer(x)
            if output_hidden_states:
                hs.append(x)
        x = self.final_norm(x)
        if output_hidden_states:
            hs[-1] = x
        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))
        return types.SimpleNamespace(logits=logits, hidden_states=hs, loss=loss)


class _KV:
    """Per-attention-layer KV cache for greedy generation (keys/values before the GQA repeat)."""
    def __init__(self):
        self.k = {}; self.v = {}


def _attn_step(attn, x, kv, i):
    b, t, _ = x.shape
    qkv = attn.qkv(x).view(b, t, attn.ng, (attn.nh // attn.ng + 2) * attn.hd)
    q = qkv[..., : attn.nh // attn.ng * attn.hd].reshape(b, t, attn.nh, attn.hd).transpose(1, 2)
    k = qkv[..., attn.nh // attn.ng * attn.hd: (attn.nh // attn.ng + 1) * attn.hd].transpose(1, 2)
    v = qkv[..., (attn.nh // attn.ng + 1) * attn.hd:].transpose(1, 2)
    first = i not in kv.k
    if not first:
        k = torch.cat([kv.k[i], k], 2); v = torch.cat([kv.v[i], v], 2)
    kv.k[i], kv.v[i] = k, v
    r = attn.nh // attn.ng
    o = F.scaled_dot_product_attention(q, k.repeat_interleave(r, 1), v.repeat_interleave(r, 1), is_causal=first)
    return attn.proj(o.transpose(1, 2).reshape(b, t, -1))


@torch.inference_mode()
def generate(model, input_ids, max_new_tokens=50, stop=None):
    """Greedy decoding with caches (Mamba2Cache for the SSM layers, KV for attention). stop(new_ids) -> bool."""
    from transformers.models.mamba2.modeling_mamba2 import Mamba2Cache
    cache = Mamba2Cache(model.mcfg, input_ids.shape[0], dtype=torch.bfloat16, device=input_ids.device)
    kv = _KV()
    ids, new, pos = input_ids, [], 0
    for step in range(max_new_tokens):
        t = ids.shape[1]
        cpos = torch.arange(pos, pos + t, device=ids.device)
        x = model.embed(ids)
        for i, layer in enumerate(model.layers):
            h = layer.norm(x)
            if layer.kind == "M":
                x = x + layer.mixer(h, cache_params=cache, cache_position=cpos)
            elif layer.kind == "*":
                x = x + _attn_step(layer.mixer, h, kv, i)
            else:
                x = x + layer.mixer(h)
        logits = model.lm_head(model.final_norm(x[:, -1:]))
        nxt = int(logits[0, -1].argmax())
        new.append(nxt)
        pos += t
        ids = torch.tensor([[nxt]], device=input_ids.device)
        if stop is not None and stop(new):
            break
    return new


def load(path=None, device="cuda", pattern=PATTERN):
    if path is None:
        import glob
        path = glob.glob(os.path.expandvars("/scratch/$USER") + "/hf_cache/hub/models--nvidia--mamba2-hybrid-8b-3t-4k/snapshots/*/release/mp_rank_00/model_optim_rng.pt")[0]
    m = torch.load(path, map_location="cpu", pickle_module=P, weights_only=False, mmap=True)["model"]
    with torch.device("meta"):
        model = NVHybrid(pattern)
    sd = {"embed.weight": m["embedding.word_embeddings.weight"], "final_norm.weight": m["decoder.final_norm.weight"],
          "lm_head.weight": m["output_layer.weight"]}
    for i, k in enumerate(pattern):
        p = f"decoder.layers.{i}."
        if k == "M":
            sd[f"layers.{i}.norm.weight"] = m[p + "norm.weight"]
            for n in ("in_proj.weight", "conv1d.weight", "conv1d.bias", "dt_bias", "A_log", "D", "norm.weight", "out_proj.weight"):
                sd[f"layers.{i}.mixer.{n}"] = m[p + "mixer." + n]
        elif k == "*":
            sd[f"layers.{i}.norm.weight"] = m[p + "self_attention.linear_qkv.layer_norm_weight"]
            sd[f"layers.{i}.mixer.qkv.weight"] = m[p + "self_attention.linear_qkv.weight"]
            sd[f"layers.{i}.mixer.proj.weight"] = m[p + "self_attention.linear_proj.weight"]
        else:
            sd[f"layers.{i}.norm.weight"] = m[p + "mlp.linear_fc1.layer_norm_weight"]
            sd[f"layers.{i}.mixer.fc1.weight"] = m[p + "mlp.linear_fc1.weight"]
            sd[f"layers.{i}.mixer.fc2.weight"] = m[p + "mlp.linear_fc2.weight"]
    model.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()}, assign=True, strict=True)
    model = model.to(device).eval()
    mamba2_patch.apply(types.SimpleNamespace(modules=model.modules, config=types.SimpleNamespace(
        expand=2, hidden_size=4096, n_groups=8)))
    return model
