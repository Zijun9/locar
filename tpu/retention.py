"""Experiment A: exact retention of the target name's writes in each linear-attention layer (no training, no probe).

Per head, with keys normalized as in the model, the state update of all three families is
    S_t = A_t S_{t-1} + k_t u_t^T          (S: [K, V]; u_t = what token t writes)
    GDN       : A_t = a_t (I - b_t k_t k_t^T),  u_t = b_t v_t                               (a_t = exp(g_t))
    DeltaNet  : same with a_t = 1
    (the delta rule's S_t = a_t S_{t-1} + k_t b_t (v_t - a_t S_{t-1}^T k_t)^T rearranged: later tokens erase earlier
     writes through (I - b k k^T); this is the split in which a name's write can be lost after it is made)
    GLA       : A_t = diag(exp(gk_t)),          u_t = v_t
so S_T = sum_s Phi(T, s) k_s u_s^T with Phi(T, s) = A_T ... A_{s+1}, and the output at T is o_T = S_T^T q_T
(q scaled, as in the kernels). For a name token s the write k_s u_s^T is rank one, so everything reduces to vectors:
  retention(s)      = ||Phi(T, s) k_s|| / ||k_s||                       how much of the written key direction is left
  readout(s)        = (k_s . r_s) u_s,  r_s = Phi(T, s)^T q_T           what the call query reads from that write
  share             = || sum_{s in name} readout(s) || / ||o_T||
  per-token loss    : log retention = sum_{u=s+1..T} [ log a_u  +  log ||(I - b_u k_u k_u^T) y_{u-1}|| / ||y_{u-1}|| ]
                      (y_u = Phi(u, s) k_s / prod a), an exact additive split into decay and erase per token
fla_torch.CTX["capture"] (a list) makes the patched ops record, per linear layer call, the normalized q / k, v,
beta, g / gk and the layer output; layer order = call order.
"""
import math

import torch
import torch.nn.functional as F

import fla_torch as FT


def capture_forward(model, ids):
    """Run the model once (CPU, no cache) and return the per-layer records of the linear-attention ops."""
    FT.CTX.clear()
    FT.CTX["capture"] = []
    try:
        with torch.no_grad():
            logits = model(torch.tensor([ids]), use_cache=False).logits[0].float()
        recs = FT.CTX["capture"]
    finally:
        FT.CTX.clear()
    return logits, recs


def _written_values(rec):
    """u_t for every token: b_t v_t (delta rule), v_t (GLA)."""
    return rec["v"] if rec["kind"] == "gla" else rec["beta"][..., None] * rec["v"]


def replay_state(rec):
    """The recurrence replayed token by token (slow; tests only): final state [H, K, V]."""
    k, v, beta, g, gk = rec["k"], rec["v"], rec["beta"], rec.get("g"), rec.get("gk")
    T, H, K = k.shape
    S = torch.zeros(H, K, v.shape[-1])
    for t in range(T):
        if rec["kind"] == "gla":
            S = S * gk[t].exp()[..., None] + k[t][:, :, None] * v[t][:, None, :]
            continue
        a = g[t].exp() if g is not None else torch.ones(H)
        S = S * a[:, None, None]
        u = beta[t][:, None] * (v[t] - torch.einsum("hk,hkv->hv", k[t], S))
        S = S + k[t][:, :, None] * u[:, None, :]
    return S


def layer_attribution(rec, name_pos, T):
    """Per head: retention of each name token's key direction at position T (log), its decay / erase split, the
    readout share of the name writes in o_T, and per-token log-loss contributions (summed over name tokens, heads).
    name_pos: token positions (< T) of the name in the context. Returns a dict of tensors."""
    k, q, beta, g, gk = rec["k"], rec["q"], rec["beta"], rec.get("g"), rec.get("gk")
    U = rec.setdefault("U", _written_values(rec))
    H = k.shape[1]
    kind = rec["kind"]
    # backward pass of the call query: r_s = Phi(T, s)^T q_T for every s <= T
    r = q[T].clone()                                             # [H, K]
    R = {}
    s_min = min(name_pos)
    for u in range(T, s_min, -1):                                # r_{u-1} = A_u^T r_u
        if kind == "gla":
            r = r * gk[u].exp()
        else:
            a = g[u].exp() if g is not None else torch.ones(H)
            r = a[:, None] * (r - beta[u][:, None] * (k[u] * r).sum(-1, keepdim=True) * k[u])
        if u - 1 in name_pos:
            R[u - 1] = r.clone()
    # readout share from the name writes (o_T = S_T^T q_T, the exact output of the op at T)
    o_T = rec["o"][T]                                            # [H, V]
    read = sum((k[s] * R[s]).sum(-1, keepdim=True) * U[s] for s in name_pos)
    share = read.norm(dim=-1) / o_T.norm(dim=-1).clamp_min(1e-12)        # [H]
    # forward pass of each name token's key direction, all name tokens at once (inactive until u > s):
    # retention and its exact per-token decay / erase split
    P = torch.tensor(name_pos)
    N = len(name_pos)
    y = k[P].clone()                                             # [N, H, K]
    ld = torch.zeros(N, H); le = torch.zeros(N, H)
    tok_loss = torch.zeros(T + 1)
    if kind == "gla":
        # diagonal decay: tracked in log space (fp64) so nothing underflows; the per-token loss of a key direction is
        # log ||y * exp(gk)|| - log ||y|| = (lse(2 (log|y| + gk)) - lse(2 log|y|)) / 2, exactly log a_t for a scalar decay
        ly = k[P].double().abs().clamp_min(1e-300).log()         # [N, H, K]
        ld64 = torch.zeros(N, H, dtype=torch.float64)
        tl64 = torch.zeros(T + 1, dtype=torch.float64)
        for u in range(int(P.min()) + 1, T + 1):
            act = (P < u).double()[:, None]                      # [N, 1]
            ly_new = ly + gk[u].double()[None] * act[..., None]
            d = 0.5 * (torch.logsumexp(2 * ly_new, -1) - torch.logsumexp(2 * ly, -1)) * act
            ld64 += d; tl64[u] += d.sum(); ly = ly_new
        ld, tok_loss = ld64.float(), tl64
    for u in range(int(P.min()) + 1, T + 1) if kind != "gla" else ():
        act = (P < u).float()[:, None]                           # [N, 1]
        a_log = (g[u] if g is not None else torch.zeros(H))[None, :] * act
        y_new = y - beta[u][None, :, None] * (k[u][None] * y).sum(-1, keepdim=True) * k[u][None]
        e = (y_new.norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-30)).log() * act
        ld += a_log; le += e; tok_loss[u] += (a_log + e).sum()
        y = torch.where(act[..., None] > 0, y_new, y)
    log_ret, log_decay, log_erase = ld + le, ld, le
    return {"share": share, "log_ret": log_ret, "log_decay": log_decay, "log_erase": log_erase, "tok_loss": tok_loss,
            "read": read, "o_T": o_T}


def check_decomposition(rec, T):
    """Exactness check: sum over ALL tokens s <= T of (k_s . r_s) u_s must equal the op's output o_T, and the
    recurrence's final state must equal the op's final state. Returns (max |o diff|, |o_T| max)."""
    k, q, beta, g, gk = rec["k"], rec["q"], rec["beta"], rec.get("g"), rec.get("gk")
    U = rec.setdefault("U", _written_values(rec))
    H = k.shape[1]
    r = q[T].clone()
    total = (k[T] * r).sum(-1, keepdim=True) * U[T]
    for u in range(T, 0, -1):
        if rec["kind"] == "gla":
            r = r * gk[u].exp()
        else:
            a = g[u].exp() if g is not None else torch.ones(H)
            r = a[:, None] * (r - beta[u][:, None] * (k[u] * r).sum(-1, keepdim=True) * k[u])
        total = total + (k[u - 1] * r).sum(-1, keepdim=True) * U[u - 1]
    return (total - rec["o"][T]).abs().max().item(), rec["o"][T].abs().max().item()


def block_readout(rec, block_pos, T):
    """Gold-free gate quantity: per head, the share of the output at T that the call query reads from the writes of
    the tokens in block_pos (e.g. the whole cross-file block): || sum_{s in block} (k_s . r_s) u_s || / ||o_T||.
    One backward pass of r from T down to the block start."""
    k, q, beta, g, gk = rec["k"], rec["q"], rec["beta"], rec.get("g"), rec.get("gk")
    U = _written_values(rec)
    H = k.shape[1]
    lo, hi = min(block_pos), max(block_pos)
    r = q[T].clone()
    read = torch.zeros(H, U.shape[-1])
    if T <= hi:
        read += (k[T] * r).sum(-1, keepdim=True) * U[T]
    for u in range(T, lo, -1):
        if rec["kind"] == "gla":
            r = r * gk[u].exp()
        else:
            a = g[u].exp() if g is not None else torch.ones(H)
            r = a[:, None] * (r - beta[u][:, None] * (k[u] * r).sum(-1, keepdim=True) * k[u])
        if lo <= u - 1 <= hi:
            read += (k[u - 1] * r).sum(-1, keepdim=True) * U[u - 1]
    return read.norm(dim=-1) / rec["o"][T].norm(dim=-1).clamp_min(1e-12)
