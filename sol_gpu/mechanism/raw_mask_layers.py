"""Which attention layer of the GDN 3:1 hybrid fetches the name on unmodified CrossCodeEval (name only in the cross-file
context)? Conditions: none, all attention layers blocked from the cross-file block, block_L (only layer L blocked),
only_L (all but L blocked). Same examples and prefix metric as raw_mech.py --mode mask.
Usage: python raw_mask_layers.py --model m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1 --tag gdn_h3"""
import os
import argparse
import json

import torch

import fla  # noqa: F401
import flash_attn as shim
from bench_eval import cceval_items, load_model, word_re
from raw_mech import score

OUT = os.path.expanduser("~") + "/project/results/bench_mech"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--open", default="", help="extra condition: only these attention layers see the context, e.g. 11,17")
    args = ap.parse_args()
    tok, model = load_model(args.model)
    attn_layers = [i for i, l in enumerate(model.model.layers) if not hasattr(l.attn, "A_log")]
    state = {"blocked": set(), "span": None}

    def pre(i):
        def f(mod, args_, kwargs=None):
            shim.BLOCK = state["span"] if i in state["blocked"] else None
        return f

    def post(mod, args_, out):
        shim.BLOCK = None

    for i in attn_layers:
        model.model.layers[i].attn.register_forward_pre_hook(pre(i))
        model.model.layers[i].attn.register_forward_hook(post)
    conds = {"none": set(), "all": set(attn_layers)}
    for L in attn_layers:
        conds[f"block_{L}"] = {L}
        conds[f"only_{L}"] = set(attn_layers) - {L}
    if args.open:
        keep = {int(x) for x in args.open.split(",")}
        conds = {"none": set(), "all": set(attn_layers), f"only_{args.open.replace(',', '_')}": set(attn_layers) - keep}
    fout = open(f"{OUT}/{args.tag}_masklayers{'_open' + args.open.replace(',', '_') if args.open else ''}.jsonl", "w")
    n = 0
    with torch.inference_mode():
        for it in cceval_items(tok, "ctx", 2048, "rg1_bm25"):
            text, name, cl = it["text"], it["name"], it["ctx_len"]
            w = word_re(name)
            if not w.search(text[:cl]) or w.search(text[cl:]):
                continue
            enc = tok(text, return_offsets_mapping=True)
            state["span"] = (1, next(j for j, (a, b) in enumerate(enc.offset_mapping) if a >= cl and j > 0))
            row = {"id": it["id"]}
            for c, bl in conds.items():
                state["blocked"] = bl
                r = score(model, tok, text, name)
                if r is None:
                    break
                row[c] = int(r["prefix"])
            state["blocked"] = set()
            if len(row) < len(conds) + 1:
                continue
            fout.write(json.dumps(row) + "\n"); fout.flush()
            n += 1
    print(f"[{args.tag} masklayers] done {n} attn layers {attn_layers}", flush=True)


if __name__ == "__main__":
    main()
