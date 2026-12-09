"""NVIDIA 8B models (Transformer, Mamba-2, Mamba-2-Hybrid; same 3.5T tokens) on TPU.

Weights live in /dev/shm/$USER (RAM; the shared root disk is too small), set NV_DIR to change:
  nv_transformer : NV_DIR/nv_hf/gpt3-8b                       (sol_gpu/setup/convert_nv_gpt3.py, HF Nemotron)
  nv_mamba2      : NV_DIR/hf/hub/models--ib-ssm--mamba2-8b-3t-4k-hf/snapshots/*       (HF Mamba2)
  nv_hybrid      : NV_DIR/hf/hub/models--nvidia--mamba2-hybrid-8b-3t-4k/snapshots/*/release/mp_rank_00/model_optim_rng.pt
                   (lib/nv_hybrid.py, Megatron checkpoint)
All three use the ib-ssm tokenizer (the same SentencePiece model). Mamba-2 layers run mamba2_torch.mixer_forward;
attention layers of the hybrid get fixed-size KV buffers for static decoding (fla_torch.CTX), as in fla_torch.
"""
import glob
import os

import torch
import torch.nn.functional as F

import fla_torch as FT
import mamba2_torch

NV_DIR = os.environ.get("NV_DIR", os.path.join("/dev/shm", __import__("getpass").getuser()))
NV_TAGS = ("nv_transformer", "nv_mamba2", "nv_hybrid")


def _one(pattern):
    hits = sorted(glob.glob(os.path.join(NV_DIR, pattern)))
    assert hits, f"not found under {NV_DIR}: {pattern}"
    return hits[0]


def tokenizer_path():
    return _one("hf/hub/models--ib-ssm--mamba2-8b-3t-4k-hf/snapshots/*/")


def is_nv(name):
    return name in NV_TAGS


def _hybrid_attn_forward(self, x):
    """lib/nv_hybrid.Attn with static KV buffers when fla_torch.CTX["kv"] is set (NoPE: no rotary)."""
    if "kv" not in FT.CTX:
        return _hybrid_attn_orig(self, x)
    assert getattr(self, "block", None) is None
    b, t, _ = x.shape
    r = self.nh // self.ng
    qkv = self.qkv(x).view(b, t, self.ng, (r + 2) * self.hd)
    q = qkv[..., : r * self.hd].reshape(b, t, self.nh, self.hd)
    k = qkv[..., r * self.hd:(r + 1) * self.hd]
    v = qkv[..., (r + 1) * self.hd:]
    pos = FT.CTX["positions"]
    key = id(self)
    Kb, Vb = FT.CTX["kv"].get(key, (None, None))
    if Kb is None:
        Kb = k.new_zeros(b, FT.CTX["kv_len"], self.ng, self.hd); Vb = v.new_zeros(b, FT.CTX["kv_len"], self.ng, self.hd)
    Kb, Vb = Kb.index_copy(1, pos, k), Vb.index_copy(1, pos, v)
    FT.CTX["kv"][key] = (Kb, Vb)
    kk, vv = (z.repeat_interleave(r, dim=2).transpose(1, 2) for z in (Kb, Vb))
    mask = torch.arange(Kb.shape[1], device=x.device)[None, :] <= pos[:, None]
    o = F.scaled_dot_product_attention(q.transpose(1, 2), kk, vv, attn_mask=mask[None, None])
    return self.proj(o.transpose(1, 2).reshape(b, t, -1))


_hybrid_attn_orig = None


def load(tag, dtype=torch.bfloat16, device="cpu"):
    """-> (tokenizer, model, family) with family in {"nemotron", "ctx"} (see static_gen.generate)."""
    global _hybrid_attn_orig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mamba2_torch.patch_mamba2()
    tok = AutoTokenizer.from_pretrained(tokenizer_path())
    if tag == "nv_transformer":
        model = AutoModelForCausalLM.from_pretrained(os.path.join(NV_DIR, "nv_hf/gpt3-8b"), torch_dtype=dtype)
        family = "nemotron"
    elif tag == "nv_mamba2":
        # transformers' class explicitly: importing fla registers fla's own Mamba-2 (Triton) for model_type "mamba2"
        # (on Sol these runs used NO_FLA=1 for the same reason)
        from transformers import Mamba2ForCausalLM
        model = Mamba2ForCausalLM.from_pretrained(_one("hf/hub/models--ib-ssm--mamba2-8b-3t-4k-hf/snapshots/*/"),
                                                  torch_dtype=dtype)
        family = "ctx"
    elif tag == "nv_hybrid":
        import nv_hybrid
        if _hybrid_attn_orig is None:
            _hybrid_attn_orig = nv_hybrid.Attn.forward
            nv_hybrid.Attn.forward = _hybrid_attn_forward
        model = nv_hybrid.load(_one("hf/hub/models--nvidia--mamba2-hybrid-8b-3t-4k/snapshots/*/release/mp_rank_00/"
                                    "model_optim_rng.pt"), device="cpu")
        model = model.to(dtype)
        family = "ctx"
    else:
        raise ValueError(tag)
    return tok, model.eval().to(device), family
