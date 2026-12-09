"""Key geometry per (linear layer, head), gold-free, CPU fp32. Calibration prompts: CCEval items with a cross-file block
from md5 half 0 (the official generation prompt; no target used). Every linear layer's keys and queries are captured
at the op input (fla_torch CTX["kcap"]). Per (layer, head):
  mpc        mean pairwise cosine of the keys (= (n |mean unit key|^2 - 1) / (n - 1))
  erank      effective rank of the key covariance (exp of the entropy of the normalized eigenvalues)
  mpc_id     mean pairwise cosine among identifier-token keys
  x_id_st    mean cosine between identifier keys and structural-token keys (newline / whitespace / punctuation /
             keyword): high values mean structural tokens write along identifier directions (key collision)
Also saves the whitening map W = (Sigma_k + eps I)^-1/2 and the key mean per (layer, head) for the whitened gate.
  PJRT_DEVICE=CPU python tpu/diag_key_geometry.py --tag deltanet --n 48   ->  $RESULTS/key_geom/{tag}.pt
"""
import argparse
import hashlib
import keyword
import math
import os
import re

import torch

import bench_eval
import fla_torch as FT
import tf_eval
from run_retention import MODELS

R = os.environ.get("RESULTS", "results_tpu")
KW = set(keyword.kwlist)


def kind(piece):
    w = piece.replace("▁", "").replace("Ġ", "")
    if re.fullmatch(r"[A-Za-z_]\w*", w) and w not in KW:
        return "id"
    if w in KW or not re.search(r"\w", w):
        return "st"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--threads", type=int, default=48)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tf_eval.env_paths("python")
    FT.patch_fla()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[a.tag])
    model = AutoModelForCausalLM.from_pretrained(MODELS[a.tag], torch_dtype=torch.float32).eval()
    keep = set(open(os.path.join(R, "p1cad_ids", "sol1857.txt")).read().split())
    acc = {}
    state = {}

    def cap(li, q, k):
        k = k[0].double(); q = q[0].double()                                   # [T, H, K]
        u = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        d = acc.setdefault(li, {"n": 0, "su": 0, "sk": 0, "skk": 0, "su_id": 0, "n_id": 0, "su_st": 0, "n_st": 0,
                                "ssq_id": 0})
        m_id, m_st = state["id"][: k.shape[0]], state["st"][: k.shape[0]]
        d["n"] += k.shape[0]; d["su"] = d["su"] + u.sum(0); d["sk"] = d["sk"] + k.sum(0)
        d["skk"] = d["skk"] + torch.einsum("thi,thj->hij", k, k)
        d["su_id"] = d["su_id"] + u[m_id].sum(0); d["n_id"] += int(m_id.sum())
        d["su_st"] = d["su_st"] + u[m_st].sum(0); d["n_st"] += int(m_st.sum())

    FT.CTX.clear()
    used = 0
    for it in bench_eval.cceval_items(tok, "ctx", 2048, "rg1_bm25"):
        if it["id"] not in keep or int(hashlib.md5(it["id"].encode()).hexdigest(), 16) % 2:
            continue
        ids = tok(it["text"]).input_ids
        pieces = tok.convert_ids_to_tokens(ids)
        kinds = [kind(p) for p in pieces]
        state["id"] = torch.tensor([x == "id" for x in kinds]); state["st"] = torch.tensor([x == "st" for x in kinds])
        FT.CTX.clear(); FT.CTX.update(kcap=cap, kli=0)
        with torch.no_grad():
            model(torch.tensor([ids]))
        used += 1
        if used >= a.n:
            break
    FT.CTX.clear()
    out = {"layers": {}, "n_prompts": used}
    for li, d in sorted(acc.items()):
        n = d["n"]
        mpc = (n * (d["su"] / n).pow(2).sum(-1) - 1) / (n - 1)                   # [H]
        mu = d["sk"] / n
        cov = d["skk"] / n - torch.einsum("hi,hj->hij", mu, mu)
        ev = torch.linalg.eigvalsh(cov).clamp_min(0)
        p = ev / ev.sum(-1, keepdim=True).clamp_min(1e-12)
        erank = torch.exp(-(p * p.clamp_min(1e-12).log()).sum(-1))
        ni = max(d["n_id"], 2)
        mpc_id = (ni * (d["su_id"] / ni).pow(2).sum(-1) - 1) / (ni - 1)
        x = ((d["su_id"] / ni) * (d["su_st"] / max(d["n_st"], 1))).sum(-1)
        evals, evecs = torch.linalg.eigh(cov + 1e-4 * ev.mean(-1)[:, None, None] * torch.eye(cov.shape[-1], dtype=cov.dtype))
        W = evecs @ torch.diag_embed(evals.clamp_min(1e-12).rsqrt()) @ evecs.transpose(-1, -2)
        out["layers"][li] = {"mpc": mpc.float(), "erank": erank.float(), "mpc_id": mpc_id.float(), "x_id_st": x.float(),
                             "W": W.float(), "mu": mu.float()}
    os.makedirs(os.path.join(R, "key_geom"), exist_ok=True)
    torch.save(out, os.path.join(R, "key_geom", f"{a.tag}.pt"))
    for li, v in out["layers"].items():
        print(a.tag, li, f"mpc {v['mpc'].mean():.3f} erank {v['erank'].mean():.1f} mpc_id {v['mpc_id'].mean():.3f} x_id_st {v['x_id_st'].mean():.3f}")


if __name__ == "__main__":
    main()
