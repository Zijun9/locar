"""Per-attention-layer masking for the GDN hybrids on RepoBench cross-file-only (same 344 targets as rb_xfile.py):
attention layers in the blocked set cannot attend to the cross-file block (queries after it). Conditions: none, all,
block_L for each attention layer, only_L, and only the layers in --open. Prefix metric.
Usage: python rb_mask_layers.py --model m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1 --tag gdn_h3 --open 11,17"""
import os
import argparse
import json
import re

import torch

import fla  # noqa: F401
import flash_attn as shim
from bench_eval import load_model, repobench_items, word_re
from raw_mech import score

OUT = os.path.expanduser("~") + "/project/results/bench_mech"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--open", default="")
    args = ap.parse_args()
    tok, model = load_model(args.model)
    attn = [i for i, l in enumerate(model.model.layers) if not hasattr(l.attn, "A_log")]
    st = {"blocked": set(), "span": None}

    def pre(i):
        def f(mod, a, kw=None):
            shim.BLOCK = st["span"] if i in st["blocked"] else None
        return f

    def post(mod, a, o):
        shim.BLOCK = None
    for i in attn:
        model.model.layers[i].attn.register_forward_pre_hook(pre(i))
        model.model.layers[i].attn.register_forward_hook(post)
    conds = {"none": set(), "all": set(attn)}
    for L in attn:
        conds[f"block_{L}"] = {L}; conds[f"only_{L}"] = set(attn) - {L}
    if args.open:
        conds["only_" + args.open.replace(",", "_")] = set(attn) - {int(x) for x in args.open.split(",")}
    fout = open(f"{OUT}/{args.tag}_rbmasklayers.jsonl", "w")
    n = 0
    with torch.inference_mode():
        for it in repobench_items(tok, "ctx", 2048, ["2k", "4k"]):
            cf, inf, gt = it["text"][:it["ctx_len"]], it["text"][it["ctx_len"]:], it["gt"]
            tgt = None
            for m in re.finditer(r"[A-Za-z_]\w*", gt):
                w = m.group(0)
                if word_re(w).search(cf) and not word_re(w).search(inf + gt[:m.start()]) and \
                        len(tok(w, add_special_tokens=False).input_ids) >= 2:
                    tgt = (w, m.start()); break
            if tgt is None:
                continue
            w, s = tgt
            text = cf + inf + gt[:s]
            enc = tok(text, return_offsets_mapping=True)
            st["span"] = (1, next(j for j, (a, b) in enumerate(enc.offset_mapping) if a >= len(cf) and j > 0))
            row = {"id": it["id"]}
            for c, bl in conds.items():
                st["blocked"] = bl
                r = score(model, tok, text, w)
                if r is None:
                    break
                row[c] = int(r["prefix"])
            st["blocked"] = set()
            if len(row) == len(conds) + 1:
                fout.write(json.dumps(row) + "\n"); fout.flush(); n += 1
    print(f"[{args.tag} rbmask] done {n} attn {attn}", flush=True)


if __name__ == "__main__":
    main()
