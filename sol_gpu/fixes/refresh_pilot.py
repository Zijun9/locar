"""No-oracle state refresh pilot on unmodified CrossCodeEval (examples with a cross-file block, names of 2+ tokens).
Cache each linear layer's recurrent state right after the whole cross-file block (a fixed, known position). At the end
of the prompt, mix it into a set of layers: S = (1-b)*S_end + b*S_block, then score the name (prefix / full metric).
Layer sets: the localized set (--layers) and all linear layers; b in BETAS. Name location recorded so harm shows.
Usage: python refresh_pilot.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --layers 10,17,18,20,21"""
import os
import argparse
import copy
import json

import torch

import fla  # noqa: F401
from bench_eval import cceval_items, load_model, word_re
from eval_controlled import continues_identifier
from mask_hybrid import _clone

BETAS = [0.25, 0.5, 0.75, 1.0]
OUT = os.path.expanduser("~") + "/project/results/bench_fix"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--layers2", default="", help="second localized set (the other half's pick), configs loc2_*")
    ap.add_argument("--betas", default="0.25,0.5,0.75,1", help="betas for the localized / random sets")
    ap.add_argument("--all_betas", default="", help="betas for all layers (default: same as --betas)")
    ap.add_argument("--n_random", type=int, default=0, help="random layer sets of the same size")
    ap.add_argument("--absent_every", type=int, default=1, help="keep 1 in N examples whose name is not in the prompt")
    ap.add_argument("--out", default="refresh")
    args = ap.parse_args()
    tok, model = load_model(args.model)
    loc_layers = [int(x) for x in args.layers.split(",")]
    betas = [float(x) for x in args.betas.split(",")]
    all_betas = [float(x) for x in args.all_betas.split(",")] if args.all_betas else betas
    import random
    rng = random.Random(0)
    nl = len(model.model.layers)
    rand_sets = [sorted(rng.sample(range(nl), len(loc_layers))) for _ in range(args.n_random)]
    print("random sets", rand_sets, flush=True)
    fout = open(f"{OUT}/{args.tag}_{args.out}.jsonl", "w")
    n_abs = 0
    n = 0
    with torch.inference_mode():
        for it in cceval_items(tok, "ctx", 2048, "rg1_bm25"):
            text, name, cl = it["text"], it["name"], it["ctx_len"]
            if cl == 0:
                continue
            w = word_re(name)
            loc = "infile" if w.search(text[cl:]) else ("ctx" if w.search(text[:cl]) else "absent")
            if loc == "absent":
                n_abs += 1
                if n_abs % args.absent_every:
                    continue
            enc = tok(text + name, return_offsets_mapping=True)
            offs = enc.offset_mapping
            span = [j for j, (a, b) in enumerate(offs) if b > len(text)]
            if len(span) < 2 or offs[span[-1]][1] != len(text) + len(name):
                continue
            first = span[0]
            cb = next(j for j, (a, b) in enumerate(offs) if a >= cl and j > 0)
            if not cb < first - 1:
                continue
            ids = torch.tensor([enc.input_ids], device="cuda")
            gold = enc.input_ids[first:]
            pkv = model(ids[:, :cb], use_cache=True).past_key_values
            lin = [i for i, l in enumerate(pkv.layers) if getattr(l, "state", None) and l.state.get("recurrent_state") is not None]
            sb = {i: _clone(pkv.layers[i].state["recurrent_state"]) for i in lin}
            pkv = model(ids[:, cb:first - 1], past_key_values=pkv, use_cache=True).past_key_values
            configs = {"none": ([], 0.0)}
            for b in betas:
                configs[f"loc_b{b:g}"] = (loc_layers, b)
                if args.layers2:
                    configs[f"loc2_b{b:g}"] = ([int(x) for x in args.layers2.split(",")], b)
                for k, rs in enumerate(rand_sets):
                    configs[f"rand{k}_b{b:g}"] = ([i for i in rs if i in lin], b)
            for b in all_betas:
                configs[f"all_b{b:g}"] = (lin, b)
            row = {"id": it["id"], "loc": loc, "ntok": len(gold)}
            for c, (layers, b) in configs.items():
                kv = copy.deepcopy(pkv)
                for i in layers:
                    S = kv.layers[i].state["recurrent_state"]
                    kv.layers[i].state["recurrent_state"] = ((1 - b) * S.float() + b * sb[i].float()).to(S.dtype)
                lg = model(ids[:, first - 1:], past_key_values=kv, use_cache=True).logits[0]
                pred = lg.argmax(-1).tolist()
                if c == "none":  # gate signals available at inference: plain top-1 prob and entropy at the name's first token
                    pr = torch.softmax(lg[0].float(), -1)
                    row["pmax"] = float(pr.max()); row["ent"] = float(-(pr * pr.clamp_min(1e-12).log()).sum())
                match = [p == g for p, g in zip(pred[: len(gold)], gold)]
                ended = not continues_identifier(tok.convert_ids_to_tokens(pred[len(gold)]))
                row[c] = {"prefix": int(all(match[1:]) and ended), "full": int(all(match) and ended)}
            fout.write(json.dumps(row) + "\n"); fout.flush()
            n += 1
            if n % 200 == 0:
                print(f"[{args.tag} refresh] {n}", flush=True)
    print(f"[{args.tag} refresh] done {n}", flush=True)


if __name__ == "__main__":
    main()
