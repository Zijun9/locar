"""Where does the v2 branch look? DIAGNOSTIC (uses the gold name to locate its block positions). CCEval xfile items,
generation prompt, CPU fp32, training-path forward with the restricted branch; at the last prompt position (the step
that predicts the first identifier) per head: attention mass on the null key, on block tokens of the gold name, on
other block identifier tokens; whether the top key is a gold-name token; the gold-name share of block identifier
tokens (chance level).
  PJRT_DEVICE=CPU python tpu/diag_branch_attn.py --ckpt results_tpu/branch_ckpt/gdn_v2b_L17/ckpt_10M.pt --layer 17 --n 60
"""
import argparse
import json
import os

import numpy as np
import torch

import attn_branch
import bench_eval
import build_train_masks
import fla_torch as FT
import tf_eval
from bench_eval import word_re

R = os.environ.get("RESULTS", "results_tpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="m-a-p/1.3B-100B-GatedDeltaNet-pure")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--layer", type=int, default=17)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--threads", type=int, default=48)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tf_eval.env_paths("python")
    FT.patch_fla()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval()
    mod, _ = attn_branch.attach(model, a.layer, "branch", torch.load(a.ckpt, map_location="cpu"), restrict=True)
    cap = {}
    orig = mod._restricted

    def hooked(q, K, V, mask):
        sc = torch.einsum("bthd,bshd->bhts", q.float(), K.float()) / mod.d ** 0.5
        sc = sc.masked_fill(~mask[:, None], float("-inf"))
        sink = torch.einsum("bthd,hd->bht", q.float(), mod.sink.float())[..., None] / mod.d ** 0.5
        cap["w"] = torch.softmax(torch.cat([sink, sc], -1), -1)[0, :, -1]       # [H, 1 + S] at the last position
        return orig(q, K, V, mask)
    mod._restricted = hooked
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    rows = []
    for it in bench_eval.cceval_items(tok, "ctx", 2048, "rg1_bm25"):
        if it["id"] not in halves or not it["ctx_len"]:
            continue
        text, cl, name = it["text"], it["ctx_len"], it["name"]
        enc = tok(text, return_offsets_mapping=True)
        cb = next((j for j, (x, y) in enumerate(enc.offset_mapping) if x >= cl and j > 0), None)
        if cb is None:
            continue
        pieces = tok.convert_ids_to_tokens(enc.input_ids)
        bkm = build_train_masks.block_mask(pieces, cb)
        spans = [(m.start(), m.end()) for m in word_re(name).finditer(text[:cl])]
        gold = np.array([any(x < e and y > s for s, e in spans) for (x, y) in enc.offset_mapping], bool) & (bkm > 0)
        if not gold.any():
            continue
        x = torch.tensor([enc.input_ids])
        FT.CTX.clear(); FT.CTX["bkm"] = torch.tensor(bkm, dtype=torch.bool)[None]
        with torch.no_grad():
            model(x)
        w = cap["w"]                                                          # [H, 1 + S]
        g = torch.tensor(gold)
        o = torch.tensor(bkm > 0) & ~g
        rows.append({"null": w[:, 0].tolist(), "gold": w[:, 1:][:, g].sum(-1).tolist(), "other": w[:, 1:][:, o].sum(-1).tolist(),
                     "top_gold": [bool(g[int(w[h, 1:].argmax())]) for h in range(w.shape[0])], "chance": float(g.sum() / max(1, bkm.sum()))})
        if len(rows) >= a.n:
            break
    H = len(rows[0]["null"])
    mean = lambda k, h: sum(r[k][h] for r in rows) / len(rows)
    print(f"{a.ckpt}: n={len(rows)} xfile items; gold share of block identifier tokens (chance) {sum(r['chance'] for r in rows) / len(rows):.3f}")
    for h in range(H):
        print(f"head {h}: null {mean('null', h):.3f}  gold {mean('gold', h):.3f}  other {mean('other', h):.3f}  "
              f"top key is gold {sum(r['top_gold'][h] for r in rows) / len(rows):.2f}")


if __name__ == "__main__":
    main()
