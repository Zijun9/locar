"""Where does the v3 learned read-out look? DIAGNOSTIC (gold used only to locate the name). CCEval xfile items,
generation prompt, CPU fp32, at the last prompt position per (layer, head): attention mass on the null key, on the
gold name's block tokens, on other block identifier tokens; whether the top key is a gold token; chance level.
Also the learned c, beta, bias per layer/head.
  PJRT_DEVICE=CPU python tpu/diag_lro_attn.py --ckpt results_tpu/branch_ckpt/gdn_v3m_L17/ckpt_10M.pt --layers 17 --n 50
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
    ap.add_argument("--layers", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--threads", type=int, default=48)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tf_eval.env_paths("python")
    FT.patch_fla()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval()
    st = torch.load(a.ckpt, map_location="cpu")
    c_ = model.config
    kdim = getattr(c_, "head_dim", None) or int(c_.hidden_size * getattr(c_, "expand_k", 1)) // c_.num_heads
    lro = attn_branch.LRO([int(x) for x in a.layers.split(",")], c_.num_heads, kdim, st["Uq"].shape[-1] if "Uq" in st else 0)
    lro.load_state_dict(st)
    for j, l in enumerate(lro.layers):
        print(f"layer {l}: c {[round(float(x), 3) for x in lro.c[j]]}  beta {[round(float(x), 1) for x in lro.beta[j]]}  "
              f"bias {[round(float(x), 2) for x in lro.bias[j]]}")
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    acc = {}
    n = 0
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
        FT.CTX.clear(); FT.CTX.update(bkm=torch.tensor(bkm, dtype=torch.bool)[None], lro=lro.ctx(), lro_cap={})
        with torch.no_grad():
            model(torch.tensor([enc.input_ids]))
        for li, (w, order, valid) in FT.CTX["lro_cap"].items():
            g = torch.tensor(gold)[order] & valid
            o = valid & ~g
            for h in range(w.shape[0]):
                d = acc.setdefault((li, h), {"null": 0, "gold": 0, "other": 0, "top": 0, "chance": 0})
                ww = w[h, 1:]
                d["null"] += float(w[h, 0]); d["gold"] += float(ww[g].sum()); d["other"] += float(ww[o].sum())
                d["top"] += float(bool(g[int(ww.masked_fill(~valid, -1).argmax())]))
                d["chance"] += float(g.sum() / valid.sum().clamp_min(1))
        n += 1
        if n >= a.n:
            break
    print(f"n={n} xfile items")
    for (li, h), d in sorted(acc.items()):
        print(f"layer {li} head {h}: null {d['null'] / n:.3f} gold {d['gold'] / n:.3f} other {d['other'] / n:.3f} "
              f"top key is gold {d['top'] / n:.2f} (chance {d['chance'] / n:.3f})")


if __name__ == "__main__":
    main()
