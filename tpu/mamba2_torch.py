"""Pure-PyTorch Mamba-2 mixer for the NVIDIA 8B models on TPU (torch_xla): replaces transformers' Mamba2Mixer.forward.

transformers' own torch fallback (Mamba2Mixer.torch_forward) materializes a (batch, chunks, l, s, heads, d_state)
tensor -- about 17 GB of fp32 per layer for the 8B model at 2048 tokens -- so it does not fit a v4 chip. Here the SSD
scan is done chunk by chunk with matmuls (as fla_torch.delta_rule, minus the delta-rule inverse):
    S_t = exp(dt_t A) S_{t-1} + B_t (dt_t x_t)^T,   y_t = S_t^T C_t + D x_t     (S: [d_state, head_dim] per head)
then the group-wise gated RMSNorm of mamba-ssm / Megatron (same as lib/mamba2_patch.py) and out_proj.

States: without fla_torch.CTX["ssm"] the mixer runs from a zero state and keeps nothing (teacher forcing).
In static decoding (static_gen_nv.py) CTX["ssm"][layer] = (conv cache [B, conv_dim, K], ssm state [B, H, head_dim,
d_state]) -- the layouts of transformers' Mamba2Cache -- and CTX["valid_len"] keeps right-padding out of both
(dt = 0 on padded tokens: no decay and no write).
"""
import torch
import torch.nn.functional as F

import fla_torch as FT

CHUNK = 64


def ssd(x, dt, A, B, C, initial_state=None, output_final_state=False, chunk_size=CHUNK):
    """x [b,t,h,p], dt [b,t,h] (>= 0), A [h] (< 0), B, C [b,t,h,n] -> y [b,t,h,p] (fp32), state [b,h,n,p]."""
    b, T, h, p = x.shape
    n = B.shape[-1]
    BT = chunk_size
    g = (dt * A[None, None, :]).float()                     # log decay per token and head, <= 0
    v = (x.float() * dt[..., None].float())
    if T == 1:   # single decode step
        S = x.new_zeros(b, h, n, p, dtype=torch.float32) if initial_state is None else initial_state.float()
        S = S * g[:, 0].exp()[..., None, None] + B[:, 0].float()[..., None] * v[:, 0][..., None, :]
        y = (C[:, 0].float()[..., None] * S).sum(-2)[:, None]
        return y, (S if output_final_state else None)
    q, k = C.float(), B.float()
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))        # [b,h,t,*]
    g = g.transpose(1, 2)                                   # [b,h,t]
    pad = (BT - T % BT) % BT
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        g = F.pad(g, (0, pad))
    N = q.shape[2] // BT
    q, k, v = (t.reshape(b, h, N, BT, t.shape[-1]) for t in (q, k, v))
    cum = g.reshape(b, h, N, BT).cumsum(-1)                 # [b,h,N,c]
    L = (cum[..., :, None] - cum[..., None, :]).tril().exp().tril()   # [b,h,N,c,c], 1 on the diagonal
    S = q.new_zeros(b, h, n, p) if initial_state is None else initial_state.float()
    outs = []
    for i in range(N):
        q_i, k_i, v_i, c_i = q[:, :, i], k[:, :, i], v[:, :, i], cum[:, :, i]
        outs.append(((q_i @ k_i.transpose(-1, -2)) * L[:, :, i]) @ v_i + (q_i * c_i[..., None].exp()) @ S)
        S = S * c_i[..., -1, None, None].exp() + (k_i * (c_i[..., -1:] - c_i).exp()[..., None]).transpose(-1, -2) @ v_i
    y = torch.stack(outs, 2).reshape(b, h, N * BT, p)[:, :, :T].transpose(1, 2)
    return y, (S if output_final_state else None)


def mixer_forward(self, hidden_states, cache_params=None, cache_position=None, attention_mask=None, **kw):
    assert attention_mask is None or bool(attention_mask.all()), "padding masks not supported (use CTX['valid_len'])"
    bsz, T, _ = hidden_states.shape
    dtype = hidden_states.dtype
    proj = self.in_proj(hidden_states)
    d_mlp = (proj.shape[-1] - 2 * self.intermediate_size - 2 * self.n_groups * self.ssm_state_size - self.num_heads) // 2
    _, _, gate, xBC, dt = proj.split([d_mlp, d_mlp, self.intermediate_size, self.conv_dim, self.num_heads], dim=-1)
    st = FT.CTX.get("ssm")
    conv_prev, ssm_prev = st.get(self.layer_idx, (None, None)) if st is not None else (None, None)
    act = "silu" if self.activation in ("silu", "swish") else self.activation
    xBC, conv_new = FT.causal_conv(xBC, self.conv1d.weight, self.conv1d.bias if self.use_conv_bias else None, act,
                                   conv_prev, st is not None)
    x, B, C = torch.split(xBC, [self.intermediate_size, self.n_groups * self.ssm_state_size,
                                self.n_groups * self.ssm_state_size], dim=-1)
    dt = F.softplus(dt.float() + self.dt_bias.float())
    dt = torch.clamp(dt, self.time_step_limit[0], self.time_step_limit[1])
    m = FT._valid_mask(T, hidden_states.device)
    if m is not None:
        dt = dt * m[..., None]                                # padded tokens: no decay, no write
    A = -torch.exp(self.A_log.float())
    rep = self.num_heads // self.n_groups
    x = x.reshape(bsz, T, self.num_heads, self.head_dim)
    B = B.reshape(bsz, T, self.n_groups, self.ssm_state_size).repeat_interleave(rep, dim=2)
    C = C.reshape(bsz, T, self.n_groups, self.ssm_state_size).repeat_interleave(rep, dim=2)
    h0 = ssm_prev.transpose(-1, -2) if ssm_prev is not None else None        # [b,h,p,n] -> [b,h,n,p]
    y, S = ssd(x, dt, A, B, C, h0, st is not None)
    if FT.CTX.get("capture") is not None:      # experiment A: SSD = GLA form with a scalar per-head decay, no erase
        g = (dt * A[None, None, :]).float()
        FT._capture("gla", C.float(), B.float(), x.float() * dt[..., None].float(), None, None,
                    g[..., None].expand(-1, -1, -1, B.shape[-1]), y, 1.0)
    y = y + self.D.float()[None, None, :, None] * x.float()
    if st is not None:
        st[self.layer_idx] = (conv_new, S.transpose(-1, -2).contiguous())
    y = y.reshape(bsz, T, -1)
    # gated RMSNorm, normalized per group (mamba-ssm / Megatron; lib/mamba2_patch.py)
    hgate = y * F.silu(gate.float())
    G = self.n_groups
    hg = hgate.view(bsz, T, G, -1)
    hg = hg * torch.rsqrt(hg.pow(2).mean(-1, keepdim=True) + self.norm.variance_epsilon)
    out = self.norm.weight.float() * hg.view(bsz, T, -1)
    return self.out_proj(out.to(dtype))


_patched = False


def patch_mamba2():
    global _patched
    if _patched:
        return
    from transformers.models.mamba2 import modeling_mamba2 as mm
    mm.Mamba2Mixer.forward = mixer_forward
    _patched = True
