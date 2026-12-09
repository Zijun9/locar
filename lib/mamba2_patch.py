"""Group-wise gated RMSNorm for HF Mamba2 (transformers 4.55), as in mamba-ssm / Megatron and transformers PR #40861.

transformers 4.55's MambaRMSNormGated normalizes over all intermediate channels; NVIDIA's Mamba-2 8B (n_groups=8)
was trained with the norm computed per group (group_size = intermediate_size / n_groups). Without this the converted
8B model runs but its outputs are silently wrong.
"""
import torch
from torch import nn
from transformers.models.mamba2 import modeling_mamba2 as m


def _forward(self, hidden_states, gate=None):
    dtype = hidden_states.dtype
    h = hidden_states.to(torch.float32)
    if gate is not None:
        h = h * nn.functional.silu(gate.to(torch.float32))
    g = getattr(self, "group_size", h.shape[-1])
    shp = h.shape
    h = h.view(*shp[:-1], shp[-1] // g, g)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
    return self.weight * h.view(shp).to(dtype)


def apply(model):
    m.MambaRMSNormGated.forward = _forward
    cfg = model.config
    inter = int(cfg.expand * cfg.hidden_size)
    n = 0
    for mod in model.modules():
        if isinstance(mod, m.MambaRMSNormGated):
            mod.group_size = inter // cfg.n_groups
            n += 1
    return n
