"""Pure-PyTorch stand-ins for the Triton kernels of fla 0.5.2, so the m-a-p fla models run on CPU and TPU (torch_xla).

Call patch_fla() once, before the model's forward runs (before or after from_pretrained). The patch works at the
op level: fla's own layer, block and cache code is left as is, so
  * past_key_values (FLACache) keeps fla's layout: layers[i].state["recurrent_state"] is
      GatedDeltaNet / GLA : [B, H, V, K]  (fla calls these ops with state_v_first=True)
      DeltaNet            : [B, H, K, V]
    and state["conv_state"] is a tuple of [B, D, W] short-conv caches (last W inputs);
  * forward hooks on a_proj / gk_proj / b_proj / q_proj ... still fire, so sol_gpu/mechanism/ and sol_gpu/fixes/ run unchanged.

Replaced: chunk / fused_recurrent ops for gated delta rule, GLA and delta rule (one chunked implementation serves
both; prefill, continuation from an initial state and single-token steps all go through it), ShortConvolution and
causal_conv1d, RMSNorm (incl. the fused residual "prenorm" form), FusedRMSNormGated, GatedMLP (SwiGLU) and
RotaryEmbedding. Attention uses ../lib/shims/flash_attn (SDPA), which must be on PYTHONPATH.
Not supported (asserts): cu_seqlens / varlen, padding attention masks, allow_neg_eigval, GVA, rotary with
per-sequence offsets.
"""
import torch
import torch.nn.functional as F
from einops import rearrange

CHUNK = 64      # delta-rule chunk length (power of 2)
GLA_SUB = 16    # GLA intra-chunk sub-block length

# Static-shape decoding context, set by static_gen.py (empty = ordinary behaviour):
#   valid_len : LongTensor [B] -- the prefill input is right-padded; tokens at positions >= valid_len must leave the
#               recurrent / conv states untouched (beta, g, k, gk zeroed there; conv cache gathered at valid_len)
#   positions : LongTensor [T] -- absolute positions of the current tokens (rotary + static KV buffers)
#   kv        : dict layer_idx -> (K buffer, V buffer) [B, Lmax, Hkv, D] for attention layers
CTX = {}


def _one_seq(cu_seqlens):
    """fla passes cu_seqlens = [0, T] when an all-ones attention_mask comes in (e.g. from HF generate): one sequence,
    nothing to split. Anything else (real packing / padding) is not supported."""
    assert cu_seqlens is None or (cu_seqlens.numel() == 2 and int(cu_seqlens[0]) == 0), "varlen not supported"
    return None


def _protect(kind, beta, g, gk):
    """Experiment B3: CTX["protect"] = {"layers": set of linear-layer indices (call order within one forward, counted
    in CTX["layer_i"]), "mask": [B, T] float (1 = protected token), "s": kept fraction}. In those layers and tokens,
    GDN / DeltaNet: beta *= s (erase, and that token's own write, scaled down); GLA: gk *= s (decay scaled down)."""
    pr = CTX.get("protect")
    if pr is None:
        return beta, g, gk
    i = CTX.get("layer_i", 0)
    CTX["layer_i"] = i + 1
    if i not in pr["layers"]:
        return beta, g, gk
    m = pr["mask"].to(beta.device if beta is not None else gk.device)
    f = 1 - (1 - pr["s"]) * m                                              # [B, T]
    if kind == "gla":
        return beta, g, gk * f[..., None, None].to(gk.dtype)
    if pr.get("erase_only"):                   # B3 v2: scale only the erase term, keep the write (see delta_rule)
        CTX["_beta_erase"] = beta.float() * f[..., None]
        return beta, g, gk
    return beta.float() * f[..., None], g, gk


def _spd_inverse(A, iters=24):
    """Inverse of symmetric positive-definite A [..., n, n] by Newton-Schulz iterations (matmuls only, XLA-friendly)."""
    n = A.shape[-1]
    I = torch.eye(n, dtype=A.dtype, device=A.device)
    X = I / A.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]          # 1/trace: ||I - XA|| < 1 for SPD A
    for _ in range(iters):
        X = X @ (2 * I - A @ X)
    return X


LRO_SMAX = 768   # block identifier tokens attended per sequence (static; blocks are <= 512 tokens)


def _lro(li, q, k, v, o):
    """v3: o += c_h * sum_i w_i v_i with w = softmax over {null (logit b_h), beta_h * cos(q_t, k_i)} for the cross-file
    block's identifier tokens i <= t (CTX["bkm"]); q, k, v are the layer's own (frozen) projections, so the addition
    lives in the layer's value space and goes through its own norm / output projection. Applied at every position
    (prefill and decode), as in training. Parameters per (layer, head): beta, b, c (c = 0 at init: identity)."""
    L = CTX["lro"]
    j = L["layers"][li]
    beta, bias, c = (L["params"][n][j].float() for n in ("beta", "bias", "c"))           # [H]
    B, T = q.shape[:2]
    if T > 1:
        bk = CTX["bkm"][:, :T].to(q.device)
        order = torch.sort(bk.int(), dim=1, descending=True, stable=True).indices[:, :LRO_SMAX]   # block ids first
        valid = bk.gather(1, order)                                                        # [B, S]
        g = lambda x: x.gather(1, order[..., None, None].expand(-1, -1, x.shape[2], x.shape[3]))
        Kc, Vc, Pc = g(k).float(), g(v).float(), order
        if "kv" in CTX:      # static prefill: keep the block keys for the decode steps
            L.setdefault("cache", {})[li] = (Kc, Vc, valid, Pc)
        tpos = torch.arange(T, device=q.device)
        allow = valid[:, None, :] & (Pc[:, None, :] <= tpos[None, :, None])               # [B, T, S]
    else:
        Kc, Vc, valid, Pc = L["cache"][li]
        allow = valid[:, None, :]
    qf = q.float()
    if "Uq" in L["params"]:   # v3m: learned metric A = I + U V^T on q and k per head (U = 0 at init: plain cos)
        P = L["params"]
        qf = qf + torch.einsum("bthd,hdr,her->bthe", qf, P["Vq"][j].float(), P["Uq"][j].float())
        Kc = Kc + torch.einsum("bshd,hdr,her->bshe", Kc, P["Vk"][j].float(), P["Uk"][j].float())
    qn = qf / qf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    kn = Kc / Kc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cos = torch.einsum("bthd,bshd->bhts", qn, kn)                                          # [B, H, T, S]
    lg = (beta[None, :, None, None] * cos).masked_fill(~allow[:, None], float("-inf"))
    nul = bias[None, :, None, None].expand(B, -1, T, 1)
    w_all = torch.softmax(torch.cat([nul, lg], -1), -1)
    w = w_all[..., 1:]
    if CTX.get("lro_cap") is not None:   # diagnostics: weights of the last position, item 0 ([H, 1 + S]) and key order
        CTX["lro_cap"][li] = (w_all[0, :, -1].detach().cpu(), Pc[0].detach().cpu(), valid[0].detach().cpu())
    add = torch.einsum("bhts,bshd->bthd", w, Vc) * c[None, None, :, None]
    return o + add.to(o.dtype)


def _vwb(kind, q, k, v, o, S, scale):
    """P1 virtual write-back read-out (fix_eval modes vwb / ls). CTX["vwb"] = {"layers", "pos" [B,P] long, "pmask"
    [B,P], "mode", "tau", "lam", "m", and per layer caches}. Prefill (T > 1, at the chosen layers): cache (k_i, v_i)
    at the block identifier positions. Decode steps (T = 1) while CTX["vwb"]["on"] [B] is set: add to the op output
    sum_i g_i (k_i.q)(v_i - S^T k_i) (vwb; g_i = 1[cos(k_i, q) >= tau], the m largest residuals per head chosen at
    the first step) or Delta S^T q with Delta S = K^T (K K^T + lam I)^-1 (V - K S) over the same m (ls). The state
    is not changed. S: [B, H, K, V] after this step."""
    if CTX.get("lro") is not None:       # v3 learned read-out over the layer's own block keys (train_branch --kind lro)
        lli = CTX.get("lli", 0)
        CTX["lli"] = lli + 1
        if lli in CTX["lro"]["layers"]:
            o = _lro(lli, q, k, v, o)
    if CTX.get("kcap") is not None:      # key-geometry capture (diag_key_geometry.py): every linear layer's q, k
        kl = CTX.get("kli", 0)
        CTX["kli"] = kl + 1
        CTX["kcap"](kl, q, k)
    cfg = CTX.get("vwb")
    if cfg is None:
        return o
    li = CTX.get("li", 0)
    CTX["li"] = li + 1
    if li not in cfg["layers"]:
        return o
    T = q.shape[1]
    if T > 1 and cfg.get("capture_blk"):
        # keyed state restore (ksr): this prefill stops at the end of the cross-file block; keep that state
        if S is not None:
            cfg.setdefault("S_blk", {})[li] = S.float()
        return o
    if T > 1:
        if cfg.get("freeze"):     # fake-name control: keep the cache taken from the other (renamed) prefill
            return o
        pos = cfg["pos"].to(k.device)                                                 # [B, P]
        gi = lambda x: x.gather(1, pos[..., None, None].expand(-1, -1, x.shape[2], x.shape[3]))
        cfg.setdefault("cache", {})[li] = (gi(k).float(), gi(v).float())              # [B, P, H, K/V]
        return o
    if S is None or li not in cfg.get("cache", {}):
        return o
    on = cfg["on"].to(o.device).float()                                               # [B]
    Kc, Vc = cfg["cache"][li]
    pm = cfg["pmask"].to(o.device).float()                                            # [B, P]
    q1 = q[:, 0].float()                                                              # [B, H, K]
    if cfg["mode"] == "ksr":
        # keyed state restore: what the state returned for k_i right after the block minus what it returns now, i.e.
        # the part of the block's content along k_i lost by erasure or decay since the block (any linear model)
        R = torch.einsum("bhkv,bphk->bphv", cfg["S_blk"][li], Kc) - torch.einsum("bhkv,bphk->bphv", S.float(), Kc)
    else:
        R = Vc - torch.einsum("bhkv,bphk->bphv", S, Kc)                               # [B, P, H, V]
    if li not in cfg.setdefault("sel_by_layer", {}):
        rn = R.norm(dim=-1) * pm[..., None] - (1 - pm[..., None]) * 1e9               # [B, P, H]
        rank = rn.argsort(dim=1, descending=True).argsort(dim=1)                      # 0 = largest residual
        mh = cfg["mbudget"][li].to(rn.device)[:, None, :] if cfg.get("mbudget") else cfg["m"]   # [B,1,H] or int
        cfg["sel_by_layer"][li] = ((rank < mh) & (pm[..., None] > 0)).float()
    sel = cfg["sel_by_layer"][li]                                                     # [B, P, H]
    qs = q1 * (q1.shape[-1] ** -0.5 if scale is None else scale)
    dot = torch.einsum("bphk,bhk->bph", Kc, qs)
    if cfg["mode"] in ("attn", "attng"):
        # baseline: plain attention over the cached (k, v) of the budgeted entries, o += c sum_i softmax_i(q.k_i / sqrt(d)) v_i;
        # attng restricts the softmax to entries passing the cos gate (no entry -> no correction)
        cos = torch.einsum("bphk,bhk->bph", Kc, q1) / (Kc.norm(dim=-1) * q1.norm(dim=-1)[:, None]).clamp_min(1e-9)
        mask = sel * ((cos >= cfg["tau"]).float() if cfg["mode"] == "attng" else 1.0)          # [B, P, H]
        logit = torch.einsum("bphk,bhk->bph", Kc, q1) / q1.shape[-1] ** 0.5
        logit = logit.masked_fill(mask <= 0, -1e9)
        w = torch.softmax(logit, dim=1) * (mask.sum(1, keepdim=True) > 0).float()               # [B, P, H]
        fired = ((mask.sum((1, 2)) > 0).float() * on)
        cfg["fired"] = cfg.get("fired", 0) + fired
        cfg["on_steps"] = cfg.get("on_steps", 0) + on
        corr = cfg["c"] * torch.einsum("bph,bphv->bhv", w, Vc)
        return o + (corr * on[:, None, None])[:, None].to(o.dtype)
    if cfg["mode"] in ("glaa", "glac"):
        # GLA-consistent read-out of the cached writes (no delta-rule residual): glaa adds c sum_i g_i (q.k_i) v_i;
        # glac adds c ||S^T q|| sum_i g_i cos(k_i, q) v_i / ||v_i||; g_i = 1[cos(k_i, q) >= tau] on the budgeted entries
        cos = torch.einsum("bphk,bhk->bph", Kc, q1) / (Kc.norm(dim=-1) * q1.norm(dim=-1)[:, None]).clamp_min(1e-9)
        gate = (cos >= cfg["tau"]).float() * sel
        fired = ((gate.sum((1, 2)) > 0).float() * on)
        cfg["fired"] = cfg.get("fired", 0) + fired
        cfg["on_steps"] = cfg.get("on_steps", 0) + on
        if cfg["mode"] == "glaa":
            corr = cfg["c"] * torch.einsum("bph,bphv->bhv", gate * dot, Vc)
        else:
            vn = Vc / Vc.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            corr = cfg["c"] * o[:, 0].float().norm(dim=-1)[..., None] * torch.einsum("bph,bphv->bhv", gate * cos, vn)
        return o + (corr * on[:, None, None])[:, None].to(o.dtype)
    if cfg["mode"] in ("vwb", "vwbb", "vwbn", "ksr"):
        cos = torch.einsum("bphk,bhk->bph", Kc, q1) / (Kc.norm(dim=-1) * q1.norm(dim=-1)[:, None]).clamp_min(1e-9)
        thr = cfg["tau"]
        if cfg.get("dump") is not None and li not in cfg["dump"]:
            # diagnostics (diag_gate_select.py): per (item, head) cos statistics of the budgeted entries at the first
            # decode step: n, mean, std and the 8 largest cos values (-2 = no entry)
            n_ = sel.sum(1)
            mu_ = (sel * cos).sum(1) / n_.clamp_min(1)
            sd_ = ((sel * (cos - mu_[:, None]) ** 2).sum(1) / n_.clamp_min(1)).sqrt()
            top_ = cos.masked_fill(sel <= 0, -2.0).topk(min(8, cos.shape[1]), dim=1).values
            pm_ = pm[..., None].expand_as(cos)
            top_all_ = cos.masked_fill(pm_ <= 0, -2.0).topk(min(8, cos.shape[1]), dim=1).values   # budget-free
            cfg["dump"][li] = {"n": n_.cpu(), "mu": mu_.cpu(), "sd": sd_.cpu(), "top": top_.cpu(), "top_all": top_all_.cpu()}
            if cfg.get("whiten") is not None and li in cfg["whiten"]:
                # whitened cos: keys centred by the calibration key mean, q and k mapped by W = Sigma_k^-1/2 per head
                Wm, mk = cfg["whiten"][li]                                         # [H, K, K], [H, K]
                kw = torch.einsum("hij,bphj->bphi", Wm, Kc - mk[None, None])
                qw = torch.einsum("hij,bhj->bhi", Wm, q1)
                cw = torch.einsum("bphk,bhk->bph", kw, qw) / (kw.norm(dim=-1) * qw.norm(dim=-1)[:, None]).clamp_min(1e-9)
                cfg["dump"][li]["top_w"] = cw.masked_fill(pm_ <= 0, -2.0).topk(min(8, cw.shape[1]), dim=1).values.cpu()
        if cfg.get("zgate"):
            # relative gate: an entry passes if its cos is an outlier among the item's own budgeted entries for that
            # head at this step, cos >= mean + z * std (and >= tau as a floor; tau <= -1 disables the floor)
            n_ = sel.sum(1).clamp_min(1)
            mu_ = (sel * cos).sum(1) / n_
            sd_ = ((sel * (cos - mu_[:, None]) ** 2).sum(1) / n_).sqrt()
            thr = torch.maximum(mu_ + cfg["zgate"] * sd_, torch.full_like(mu_, cfg["tau"]))[:, None, :]
        elif cfg.get("gate_rate"):
            # rate-calibrated gate: per (item, head) threshold set at the first decode step so that a fraction
            # gate_rate of the budgeted entries pass (from the prompt's own cos values); fixed afterwards
            if li not in cfg.setdefault("thr_by_layer", {}):
                sc = cos.masked_fill(sel <= 0, -2.0)                                   # [B, P, H]
                srt = sc.sort(dim=1, descending=True).values
                n_sel = sel.sum(1)                                                     # [B, H]
                k = (n_sel * cfg["gate_rate"]).ceil().clamp(min=1).long() - 1          # index of the k-th largest
                t = srt.gather(1, k[:, None, :]).squeeze(1)                            # [B, H]
                cfg["thr_by_layer"][li] = torch.where(n_sel > 0, t, torch.full_like(t, 2.0))
            thr = cfg["thr_by_layer"][li][:, None, :]
        gate = (cos >= thr).float() * sel
        if cfg["mode"] == "vwbn":   # normalized: (S^T q + sum g (k.q) v) / (1 + sum g |k.q|)
            num = o[:, 0].float() + torch.einsum("bph,bphv->bhv", gate * dot, Vc)
            den = 1 + (gate * dot.abs()).sum(1)                                       # [B, H]
            new = num / den[..., None]
            on3 = on[:, None, None]
            return (on3 * new + (1 - on3) * o[:, 0].float())[:, None].to(o.dtype)
        # diagnostics: layer-steps (while on) with at least one cached write passing the gate, per item
        fired = ((gate.sum((1, 2)) > 0).float() * on)
        cfg["fired"] = cfg.get("fired", 0) + fired
        cfg["on_steps"] = cfg.get("on_steps", 0) + on
        if cfg.get("no_readout"):   # gate only (gated CAD): record firing, leave the output unchanged
            return o
        corr = torch.einsum("bph,bphv->bhv", gate * dot, R)
    else:
        Km = Kc * sel[..., None]                                                      # unselected rows -> 0
        Kb, Rb = Km.permute(0, 2, 1, 3), (R * sel[..., None]).permute(0, 2, 1, 3)    # [B, H, P, *]
        A = Kb @ Kb.transpose(-1, -2) + cfg["lam"] * torch.eye(Kb.shape[2], device=Kb.device)
        X = _spd_inverse(A) @ Rb                                                      # [B, H, P, V]
        corr = torch.einsum("bhp,bhpv->bhv", (Kb * qs[:, :, None]).sum(-1), X)
    return o + (corr * on[:, None, None])[:, None].to(o.dtype)


def _capture(kind, q, k, v, beta, g, gk, o, scale):
    """Experiment A (retention.py): record one linear layer call (batch 0, fp32, CPU) when CTX["capture"] is a list."""
    cap = CTX.get("capture")
    if cap is None:
        return
    f = lambda x: None if x is None else x[0].detach().float().cpu()
    sc = q.shape[-1] ** -0.5 if scale is None else scale
    cap.append({"kind": kind, "q": f(q) * sc, "k": f(k), "v": f(v), "beta": f(beta), "g": f(g), "gk": f(gk), "o": f(o)})


def _valid_mask(T, device):
    """[B, T] float mask of real (non-padding) prefill positions, or None outside static prefill."""
    n = CTX.get("valid_len")
    if n is None or T == 1:
        return None
    return (torch.arange(T, device=device)[None, :] < n[:, None]).float()


# ------------------------------------------------------------------------------------------------ small helpers
def l2norm(x, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(-1, keepdim=True) + eps)).to(x.dtype)


def _rms(x, weight, bias, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    if bias is not None:
        y = y + bias.float()
    return y


def _pad_time(x, n):  # x [B, H, T, ...] -> pad T to a multiple of n
    pad = (n - x.shape[2] % n) % n
    if not pad:
        return x
    cfg = [0, 0] * (x.dim() - 3) + [0, pad]
    return F.pad(x, cfg)


def unit_lower_inverse(N):
    """(I + N)^-1 for strictly lower-triangular N [..., n, n], n a power of 2.

    Recursive 2x2 block doubling, inv([[A, 0], [C, B]]) = [[A^-1, 0], [-B^-1 C A^-1, B^-1]]: log2(n) levels of
    batched matmuls. (torch.linalg.solve_triangular has no XLA lowering and falls back to CPU; the power series
    prod_j (I + (-N)^(2^j)) cancels huge intermediate entries and blew up in fp32/bf16 on real GDN activations.)
    """
    n = N.shape[-1]
    assert n & (n - 1) == 0, n
    A = N + torch.eye(n, dtype=N.dtype, device=N.device)
    X = torch.ones(*N.shape[:-2], n, 1, 1, dtype=N.dtype, device=N.device)
    s = 1
    while s < n:
        m = n // (2 * s)
        blk = A.reshape(*A.shape[:-2], m, 2 * s, m, 2 * s).diagonal(dim1=-4, dim2=-2)   # [..., 2s, 2s, m]
        C = blk.movedim(-1, -3)[..., s:, :s]                                          # [..., m, s, s]
        X1, X2 = X[..., 0::2, :, :], X[..., 1::2, :, :]
        top = torch.cat([X1, torch.zeros_like(X1)], -1)
        bot = torch.cat([-(X2 @ C @ X1), X2], -1)
        X = torch.cat([top, bot], -2)
        s *= 2
    return X[..., 0, :, :]


# ------------------------------------------------------------------------------------------------ delta rule
def delta_rule(q, k, v, beta, g=None, scale=None, initial_state=None, output_final_state=False, chunk_size=CHUNK,
               beta_erase=None):
    """(Gated) delta rule, chunked. q,k [B,T,H,K], v [B,T,H,V], beta [B,T,H], g log-decay [B,T,H] or None.
    S_t = a_t S_{t-1} + beta_t k_t (v_t - S_{t-1}^T a_t k_t)^T, o_t = S_t^T q_t * scale, a_t = exp(g_t).
    beta_erase (B3 v2): S_t = a_t (I - be_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T, i.e. the erase strength separate
    from the write strength (default: the same). State [B,H,K,V], fp32. Returns o (dtype of v), final state or None."""
    if beta_erase is None:
        beta_erase = beta
    BT = chunk_size
    B, T, H, K = q.shape
    dt = v.dtype
    if scale is None:
        scale = K ** -0.5
    if g is None:
        g = torch.zeros_like(beta, dtype=torch.float32)
    if T == 1:   # single decode step: the recurrence itself (no chunk padding / inverse)
        S = q.new_zeros(B, H, K, v.shape[-1], dtype=torch.float32) if initial_state is None else initial_state.float()
        q1, k1, v1 = q[:, 0].float() * scale, k[:, 0].float(), v[:, 0].float()           # [B,H,*]
        S = S * g[:, 0].float().exp()[..., None, None]
        v_new = v1 * beta[:, 0].float()[..., None] - (S * k1[..., None]).sum(-2) * beta_erase[:, 0].float()[..., None]
        S = S + k1[..., None] * v_new[..., None, :]
        o = (q1[..., None] * S).sum(-2)[:, None]
        return o.to(dt), (S if output_final_state else None)
    q, k, v = (x.transpose(1, 2).float() for x in (q, k, v))
    beta, g, be = (x.transpose(1, 2).float()[..., None] for x in (beta, g, beta_erase))   # [B,H,T,1]
    q, k, v, beta, g, be = (_pad_time(x, BT) for x in (q, k, v, beta, g, be))      # pads: beta=0, g=0 -> no-ops
    q = q * scale
    k_beta, v = k * be, v * beta                       # erase strength in the WY inverse / decayed keys, write in v
    q, k, v, k_beta = (rearrange(x, "b h (n c) d -> b h n c d", c=BT) for x in (q, k, v, k_beta))
    decay = rearrange(g[..., 0], "b h (n c) -> b h n c", c=BT).cumsum(-1)           # [b h n c]
    L = (decay[..., :, None] - decay[..., None, :]).tril().exp().tril()              # [b h n c c]
    Tinv = unit_lower_inverse(((k_beta @ k.transpose(-1, -2)) * L).tril(-1))
    u = Tinv @ v
    w = Tinv @ (k_beta * decay.exp()[..., None])
    strict_upper = torch.ones(BT, BT, dtype=torch.bool, device=q.device).triu(1)
    S = q.new_zeros(B, H, K, v.shape[-1]) if initial_state is None else initial_state.float()
    outs = []
    for i in range(q.shape[2]):
        q_i, k_i, d_i = q[:, :, i], k[:, :, i], decay[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * L[:, :, i]).masked_fill(strict_upper, 0)
        v_new = u[:, :, i] - w[:, :, i] @ S
        outs.append((q_i * d_i[..., None].exp()) @ S + attn @ v_new)
        S = S * d_i[..., -1, None, None].exp() + (k_i * (d_i[..., -1, None] - d_i).exp()[..., None]).transpose(-1, -2) @ v_new
    o = rearrange(torch.stack(outs, 2), "b h n c d -> b h (n c) d")[:, :, :T].transpose(1, 2)
    return o.to(dt), (S if output_final_state else None)


def _gdn_op(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False,
            use_gate_in_kernel=False, A_log=None, dt_bias=None, use_beta_sigmoid_in_kernel=False,
            allow_neg_eigval=False, state_v_first=False, cu_seqlens=None, gk=None, gv=None, **kw):
    cu_seqlens = _one_seq(cu_seqlens)
    assert gk is None and gv is None and not allow_neg_eigval
    assert q.shape[2] == v.shape[2], "GVA not supported"
    if use_qk_l2norm_in_kernel:
        q, k = l2norm(q), l2norm(k)
    if use_gate_in_kernel:
        g = -A_log.float().exp() * F.softplus(g.float() + (0 if dt_bias is None else dt_bias.float()))
    if use_beta_sigmoid_in_kernel:
        beta = beta.float().sigmoid()
    m = _valid_mask(q.shape[1], q.device)
    if m is not None:
        beta, g = beta.float() * m[..., None], g.float() * m[..., None]
    beta, g, _ = _protect("gdn", beta, g, None)
    be = CTX.pop("_beta_erase", None)
    h0 = initial_state.transpose(-1, -2) if (initial_state is not None and state_v_first) else initial_state
    o, S = delta_rule(q, k, v, beta, g, scale, h0, output_final_state, beta_erase=be)
    o = _vwb("gdn", q, k, v, o, S, scale)
    _capture("gdn", q, k, v, beta, g, None, o, scale)
    if S is not None and state_v_first:
        S = S.transpose(-1, -2).contiguous()
    return o, S


def _dn_op(q, k, v, beta, scale=None, initial_state=None, output_final_state=False, cu_seqlens=None,
           use_qk_l2norm_in_kernel=False, **kw):
    cu_seqlens = _one_seq(cu_seqlens)
    if use_qk_l2norm_in_kernel:
        q, k = l2norm(q), l2norm(k)
    if beta is None:
        beta = torch.ones_like(q[..., 0])
    m = _valid_mask(q.shape[1], q.device)
    if m is not None:
        beta = beta.float() * m[..., None]
    beta, _, _ = _protect("dn", beta, None, None)
    be = CTX.pop("_beta_erase", None)
    o, S = delta_rule(q, k, v, beta, None, scale, initial_state, output_final_state, beta_erase=be)
    o = _vwb("dn", q, k, v, o, S, scale)
    _capture("dn", q, k, v, beta, None, None, o, scale)
    return o, S


# ------------------------------------------------------------------------------------------------ GLA
def gla(q, k, v, gk, scale=None, initial_state=None, output_final_state=False, chunk_size=CHUNK, sub=GLA_SUB):
    """Gated linear attention with per-key log decay gk [B,T,H,K] (<= 0). State [B,H,K,V] fp32.
    S_t = diag(exp(gk_t)) S_{t-1} + k_t v_t^T, o_t = S_t^T q_t * scale."""
    BT, BS = chunk_size, sub
    B, T, H, K = q.shape
    dt = v.dtype
    if scale is None:
        scale = K ** -0.5
    if T == 1:   # single decode step
        S = q.new_zeros(B, H, K, v.shape[-1], dtype=torch.float32) if initial_state is None else initial_state.float()
        q1, k1, v1, g1 = q[:, 0].float() * scale, k[:, 0].float(), v[:, 0].float(), gk[:, 0].float()
        S = S * g1.exp()[..., None] + k1[..., None] * v1[..., None, :]
        o = (q1[..., None] * S).sum(-2)[:, None]
        return o.to(dt), (S if output_final_state else None)
    q, k, v, gk = (x.transpose(1, 2).float() for x in (q, k, v, gk))
    q, k, v, gk = (_pad_time(x, BT) for x in (q, k, v, gk))   # padded k=0 writes nothing, gk=0 keeps the state
    q = q * scale
    q, k, v, gk = (rearrange(x, "b h (n c) d -> b h n c d", c=BT) for x in (q, k, v, gk))
    bcum = gk.cumsum(-2)                                                   # [b h n c K], decreasing along c
    ns = BT // BS
    pos = torch.arange(BT, device=q.device)
    # off-diagonal sub-blocks: reference point r = first position of the query sub-block; q side exp(b_i - b_r) <= 1,
    # k side exp(b_r - b_j) <= 1 for j < r (masked before exp, so nothing overflows)
    r_idx = torch.arange(ns, device=q.device) * BS                          # [ns]
    b_r = bcum[..., r_idx, :]                                              # [b h n ns K]
    qs = rearrange(q, "b h n (s c) d -> b h n s c d", c=BS)
    bs_ = rearrange(bcum, "b h n (s c) d -> b h n s c d", c=BS)
    q_t = qs * (bs_ - b_r[..., None, :]).exp()                             # [b h n s BS K]
    before = pos[None, :] < r_idx[:, None]                                 # [ns, BT]  key j before sub-block start
    kexp = torch.where(before[..., None], b_r[..., :, None, :] - bcum[..., None, :, :], torch.full_like(bcum[..., None, :, :], -float("inf")))
    k_t = k[..., None, :, :] * kexp.exp()                                  # [b h n s BT K]
    A_off = q_t @ k_t.transpose(-1, -2)                                    # [b h n s BS BT]
    A = rearrange(A_off, "b h n s c j -> b h n (s c) j")
    # diagonal sub-blocks, exact: sum_k q_ik k_jk exp(b_ik - b_jk) for j <= i in the same sub-block
    ks = rearrange(k, "b h n (s c) d -> b h n s c d", c=BS)
    diff = bs_[..., :, None, :] - bs_[..., None, :, :]                     # [b h n s i j K]
    tri = torch.ones(BS, BS, dtype=torch.bool, device=q.device).tril()
    D = torch.where(tri[..., None], diff, torch.full_like(diff, -float("inf"))).exp()
    A_diag = (qs[..., :, None, :] * ks[..., None, :, :] * D).sum(-1)      # [b h n s BS BS]
    blockdiag = torch.block_diag(*[torch.ones(BS, BS, device=q.device)] * ns).bool()
    A = A * (~blockdiag) + _place_diag(A_diag, ns, BS)
    S = q.new_zeros(B, H, K, v.shape[-1]) if initial_state is None else initial_state.float()
    outs = []
    for i in range(q.shape[2]):
        b_i = bcum[:, :, i]                                                # [b h c K]
        outs.append((q[:, :, i] * b_i.exp()) @ S + A[:, :, i] @ v[:, :, i])
        b_last = b_i[..., -1:, :]                                          # [b h 1 K]
        S = S * b_last.transpose(-1, -2).exp() + (k[:, :, i] * (b_last - b_i).exp()).transpose(-1, -2) @ v[:, :, i]
    o = rearrange(torch.stack(outs, 2), "b h n c d -> b h (n c) d")[:, :, :T].transpose(1, 2)
    return o.to(dt), (S if output_final_state else None)


def _place_diag(A_diag, ns, BS):
    """[..., ns, BS, BS] diagonal blocks -> [..., ns*BS, ns*BS] block-diagonal matrix."""
    eye = torch.eye(ns, dtype=A_diag.dtype, device=A_diag.device)        # [ns, ns]
    full = A_diag[..., :, None, :, :] * eye[:, :, None, None]             # [..., ns, ns, BS, BS]
    return rearrange(full, "... s t i j -> ... (s i) (t j)")


def _gla_op(q, k, v, g=None, gk=None, gv=None, scale=None, initial_state=None, output_final_state=False,
            state_v_first=False, cu_seqlens=None, reverse=False, **kw):
    cu_seqlens = _one_seq(cu_seqlens)
    assert gv is None and not reverse
    gk = gk if gk is not None else g
    m = _valid_mask(q.shape[1], q.device)
    if m is not None:
        k, gk = k * m[..., None, None].to(k.dtype), gk * m[..., None, None].to(gk.dtype)
    _, _, gk = _protect("gla", None, None, gk)
    h0 = initial_state.transpose(-1, -2) if (initial_state is not None and state_v_first) else initial_state
    o, S = gla(q, k, v, gk, scale, h0, output_final_state)
    o = _vwb("gla", q, k, v, o, S, scale)
    _capture("gla", q, k, v, None, None, gk, o, scale)
    if S is not None and state_v_first:
        S = S.transpose(-1, -2).contiguous()
    return o, S


# ------------------------------------------------------------------------------------------------ conv / norms / mlp / rope
def causal_conv(x, weight, bias=None, activation=None, cache=None, output_final_state=False):
    """x [B,T,D], weight [D,W] or [D,1,W], cache [B,D,W] = last W inputs (fla layout). Returns y, new cache."""
    w = weight.reshape(weight.shape[0], -1)
    W = w.shape[-1]
    xt = x.transpose(1, 2)                                                # [B,D,T]
    prev = cache.to(x.dtype) if cache is not None else xt.new_zeros(xt.shape[0], xt.shape[1], W)
    xx = torch.cat([prev, xt], -1)                                        # [B,D,W+T]
    y = F.conv1d(xx[..., 1:], w[:, None, :].to(x.dtype), None if bias is None else bias.to(x.dtype), groups=xt.shape[1])
    if activation in ("silu", "swish"):
        y = F.silu(y)
    elif activation is not None:
        raise ValueError(activation)
    new_cache = None
    if output_final_state:
        n = CTX.get("valid_len")
        if n is not None and xt.shape[-1] > 1:   # padded prefill: last W *real* inputs = xx[..., n : n + W]
            idx = (n[:, None] + torch.arange(W, device=x.device)[None, :])[:, None, :].expand(-1, xx.shape[1], -1)
            new_cache = torch.gather(xx, 2, idx)
        else:
            new_cache = xx[..., -W:].contiguous()
    return y.transpose(1, 2), new_cache


def _shortconv_forward(self, x, residual=None, mask=None, cache=None, output_final_state=False, cu_seqlens=None, **kw):
    _one_seq(cu_seqlens)
    assert residual is None and mask is None
    y, c = causal_conv(x, self.weight, self.bias, self.activation, cache, output_final_state)
    if cache is not None and c is not None:          # fla updates the cache in place during decoding
        cache.copy_(c)
        c = cache
    return y, c


def _causal_conv1d_fn(x, weight, bias=None, residual=None, initial_state=None, output_final_state=False,
                      activation=None, backend=None, cu_seqlens=None, **kw):
    _one_seq(cu_seqlens)
    assert residual is None
    return causal_conv(x, weight, bias, activation, initial_state, output_final_state)


def _rmsnorm_forward(self, x, residual=None, prenorm=False, residual_in_fp32=False):
    dt = x.dtype
    if residual is not None:
        x = (x.float() + residual.float()) if residual_in_fp32 else (x + residual)
    y = _rms(x, self.weight, self.bias, self.eps).to(dt)
    return (y, x) if prenorm else y


def _norm_gated_forward(self, x, g, residual=None, prenorm=False, residual_in_fp32=False):
    assert residual is None and not prenorm
    y = _rms(x, self.weight, self.bias, self.eps)
    y = y * (F.silu(g.float()) if self.activation in ("swish", "silu") else g.float().sigmoid())
    return y.to(x.dtype)


def _mlp_forward(self, x, **kw):
    assert self.hidden_act in ("swish", "silu"), self.hidden_act
    return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _rotary_forward(self, q, k, seqlen_offset=0, max_seqlen=None, cu_seqlens=None):
    _one_seq(cu_seqlens)
    if torch.is_tensor(seqlen_offset):              # per-sequence offsets from an attention mask; one sequence only
        assert seqlen_offset.numel() == 1
        seqlen_offset = int(seqlen_offset)
    assert not self.interleaved and self.scale is None
    T = q.shape[1]
    inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, device=q.device, dtype=torch.float32) / self.dim))
    if CTX.get("positions") is not None:
        t = CTX["positions"].float()                 # [T] (shared) or [B, T] (batched static decoding)
    else:
        t = torch.arange(seqlen_offset, seqlen_offset + T, device=q.device, dtype=torch.float32)
    t = t if t.dim() == 2 else t[None]
    freqs = t[..., None] * inv_freq                  # [B or 1, T, dim/2]
    cos, sin = freqs.cos()[:, :, None, :], freqs.sin()[:, :, None, :]

    def rot(x):
        xr, xp = x[..., : self.dim].float(), x[..., self.dim:]
        x1, x2 = xr.chunk(2, -1)
        y = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(x.dtype)
        return torch.cat([y, xp], -1) if xp.shape[-1] else y

    return rot(q), rot(k)


def _attn_forward_static(self, hidden_states, attention_mask=None, past_key_values=None, output_attentions=False,
                         use_cache=False, **kwargs):
    """fla Attention with fixed-size KV buffers (CTX["kv"]) and tensor positions (CTX["positions"]), so prefill and
    every decode step keep static shapes under XLA. Falls back to fla's own forward outside static decoding."""
    if "kv" not in CTX:
        return _attn_forward_orig(self, hidden_states, attention_mask, past_key_values, output_attentions, use_cache, **kwargs)
    assert attention_mask is None and self.window_size is None and not getattr(self, "qk_norm", False)
    B, T, _ = hidden_states.shape
    q = rearrange(self.q_proj(hidden_states), "... (h d) -> ... h d", d=self.head_dim)
    k = rearrange(self.k_proj(hidden_states), "... (h d) -> ... h d", d=self.head_dim)
    v = rearrange(self.v_proj(hidden_states), "... (h d) -> ... h d", d=self.head_dim)
    q, k = self.rotary(q, k)
    pos = CTX["positions"]                                                  # [T] or [B, T]
    pos = pos[None].expand(B, -1) if pos.dim() == 1 else pos
    Kb, Vb = CTX["kv"].get(self.layer_idx, (None, None))
    if Kb is None:
        Lmax = CTX["kv_len"]
        Kb = k.new_zeros(B, Lmax, k.shape[2], k.shape[3]); Vb = v.new_zeros(B, Lmax, v.shape[2], v.shape[3])
    idx = pos[:, :, None, None].expand(-1, -1, k.shape[2], k.shape[3])
    Kb = Kb.scatter(1, idx, k); Vb = Vb.scatter(1, idx, v)                  # each sequence writes at its own positions
    CTX["kv"][self.layer_idx] = (Kb, Vb)
    rep_ = q.shape[2] // Kb.shape[2]
    kk, vv = (x.repeat_interleave(rep_, dim=2).transpose(1, 2) for x in (Kb, Vb))   # [B, H, Lmax, D]
    mask = torch.arange(Kb.shape[1], device=q.device)[None, None, :] <= pos[:, :, None]   # [B, T, Lmax]
    o = F.scaled_dot_product_attention(q.transpose(1, 2), kk, vv, attn_mask=mask[:, None])
    o = self.o_proj(o.transpose(1, 2).reshape(B, T, -1))
    return o, None, past_key_values


_attn_forward_orig = None


# ------------------------------------------------------------------------------------------------ patch
_patched = False


def patch_fla():
    global _patched
    if _patched:
        return
    import fla  # noqa: F401  (registers model classes with transformers)
    import fla.layers.delta_net as L_dn
    import fla.layers.gated_deltanet as L_gdn
    import fla.layers.gla as L_gla
    from fla.modules import FusedRMSNormGated, GatedMLP, RMSNorm, RotaryEmbedding, ShortConvolution
    L_gdn.chunk_gated_delta_rule = L_gdn.fused_recurrent_gated_delta_rule = _gdn_op
    L_gdn.causal_conv1d = _causal_conv1d_fn
    L_dn.chunk_delta_rule = L_dn.fused_recurrent_delta_rule = _dn_op
    L_gla.chunk_gla = L_gla.fused_recurrent_gla = L_gla.fused_chunk_gla = _gla_op
    ShortConvolution.forward = _shortconv_forward
    RMSNorm.forward = _rmsnorm_forward
    FusedRMSNormGated.forward = _norm_gated_forward
    GatedMLP.forward = _mlp_forward
    RotaryEmbedding.forward = _rotary_forward
    global _attn_forward_orig
    from fla.layers.attn import Attention
    _attn_forward_orig = Attention.forward
    Attention.forward = _attn_forward_static
    _patched = True


def load(name, dtype=torch.float32, device="cpu"):
    """Tokenizer + eval-mode model with the patch applied (config untouched)."""
    patch_fla()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).eval().to(device)
    return tok, model
