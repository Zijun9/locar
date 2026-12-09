"""CAD with real greedy generation on CrossCodeEval (examples with a cross-file block): each step scores
(1+a)*logp(next | with context) - a*logp(next | same in-file prompt without the cross-file block), both with caches.
Same stopping rule as bench_eval; output rows compatible with bench_metrics.score_rows.
Usage: python cad_gen.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --alpha 0.25"""
import argparse
import json
import os
import re

import torch

if not os.environ.get("NO_FLA"):
    import fla  # noqa: F401

from bench_eval import cceval_items, load_model, stop_fn_factory

OUT = os.path.expanduser("~") + "/project/results/bench_fix"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--only_ids", default="")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--name_only", action="store_true", help="contrast only while the first identifier is generated")
    args = ap.parse_args()
    tok, model = load_model(args.model)
    stop = stop_fn_factory(tok, "cceval")
    path = f"{OUT}/{args.tag}_cadgen{'name' if args.name_only else ''}_a{args.alpha:g}{args.suffix}.jsonl"
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["id"] for l in open(path)}
    fout = open(path, "a")
    only = {l.strip() for l in open(args.only_ids)} if args.only_ids else None
    n = 0
    with torch.inference_mode():
        for it in cceval_items(tok, "ctx", 2048, "rg1_bm25"):
            if it["ctx_len"] == 0 or it["id"] in done or (only and it["id"] not in only):
                continue
            text = it["text"]
            a_ids = tok(text, return_tensors="pt").input_ids.cuda()
            b_ids = tok(text[it["ctx_len"]:], return_tensors="pt").input_ids.cuda()
            oa = model(a_ids, use_cache=True); ob = model(b_ids, use_cache=True)
            ka, kb = oa.past_key_values, ob.past_key_values
            la, lb = oa.logits[0, -1].float(), ob.logits[0, -1].float()
            new = []
            for _ in range(50):
                a = args.alpha
                if args.name_only and new and not re.fullmatch(r"\s*\w*", tok.decode(new, skip_special_tokens=True)):
                    a = 0.0
                s = (1 + a) * torch.log_softmax(la, -1) - a * torch.log_softmax(lb, -1)
                t = int(s.argmax())
                new.append(t)
                if t == tok.eos_token_id or stop(new):
                    break
                x = torch.tensor([[t]], device="cuda")
                oa = model(x, past_key_values=ka, use_cache=True); ob = model(x, past_key_values=kb, use_cache=True)
                ka, kb = oa.past_key_values, ob.past_key_values
                la, lb = oa.logits[0, -1].float(), ob.logits[0, -1].float()
            p_ids = a_ids[0].tolist()
            full = tok.decode(p_ids + new, skip_special_tokens=True)
            row = {"id": it["id"], "gt": it["gt"], "pred": full[len(tok.decode(p_ids, skip_special_tokens=True)):]}
            fout.write(json.dumps(row) + "\n"); fout.flush()
            n += 1
            if n % 200 == 0:
                print(f"[{args.tag} cadgen] {n}", flush=True)
    print(f"[{args.tag} cadgen] done", flush=True)


if __name__ == "__main__":
    main()
