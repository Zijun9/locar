"""Fix transfer to RepoBench cross-file-only identifiers (same 344 targets as rb_xfile.py; official prompt + gold line
prefix fed, teacher-forced). Picks from CrossCodeEval only, no tuning here. Scores the name with: plain, refresh
(localized layers' state at the end of the line prefix mixed with the state right after the cross-file block, weight b),
CAD (contrast with the in-file-only prompt, strength a), and both. Prefix and full metrics.
Usage: python rb_fix.py --model ... --tag gdn --layers 10,17,18,20,21 --beta 0.25 --alpha 0.25"""
import os
import argparse
import json
import re

import torch

import fla  # noqa: F401
from bench_eval import load_model, repobench_items, word_re
from eval_controlled import continues_identifier

OUT = os.path.expanduser("~") + "/project/results/bench_fix"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layers", default="", help="empty for a Transformer (refresh = plain)")
    ap.add_argument("--beta", type=float, required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--set", choices=["xfile", "raw"], default="xfile",
                    help="raw = the gold snippet identifier as in bench_eval (also in-file), 2+ tokens")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    tok, model = load_model(args.model)
    layers = [int(x) for x in args.layers.split(",")] if args.layers else []
    fout = open(f"{OUT}/{args.tag}_rbfix{'raw' if args.set == 'raw' else ''}{args.suffix}.jsonl", "w")
    n = 0
    with torch.inference_mode():
        for it in repobench_items(tok, "ctx", 2048, ["2k", "4k"]):
            cf, inf, gt = it["text"][:it["ctx_len"]], it["text"][it["ctx_len"]:], it["gt"]
            tgt = None
            if args.set == "raw":
                if len(tok(it["name"], add_special_tokens=False).input_ids) >= 2:
                    tgt = (it["name"], it["name_start"])
            for m in ([] if args.set == "raw" else re.finditer(r"[A-Za-z_]\w*", gt)):
                w = m.group(0)
                if word_re(w).search(cf) and not word_re(w).search(inf + gt[:m.start()]) and \
                        len(tok(w, add_special_tokens=False).input_ids) >= 2:
                    tgt = (w, m.start()); break
            if tgt is None:
                continue
            w, s = tgt
            text = cf + inf + gt[:s]
            enc = tok(text + w, return_offsets_mapping=True)
            offs = enc.offset_mapping
            span = [j for j, (a, b) in enumerate(offs) if b > len(text)]
            if len(span) < 2 or offs[span[-1]][1] != len(text) + len(w):
                continue
            first = span[0]
            cb = next(j for j, (a, b) in enumerate(offs) if a >= len(cf) and j > 0)
            encb = tok(inf + gt[:s] + w, return_offsets_mapping=True)
            spb = [j for j, (a, b) in enumerate(encb.offset_mapping) if b > len(inf + gt[:s])]
            if len(spb) < 2 or encb.input_ids[spb[0]:] != enc.input_ids[first:]:
                continue
            ids = torch.tensor([enc.input_ids], device="cuda")
            gold = enc.input_ids[first:]
            kv = model(ids[:, :cb], use_cache=True).past_key_values
            sb = {i: kv.layers[i].state["recurrent_state"].clone() for i in layers}
            kv = model(ids[:, cb:first - 1], past_key_values=kv, use_cache=True).past_key_values
            import copy
            kv2 = copy.deepcopy(kv)
            lp_plain = torch.log_softmax(model(ids[:, first - 1:], past_key_values=kv, use_cache=True).logits[0].float(), -1)
            for i in layers:
                S = kv2.layers[i].state["recurrent_state"]
                kv2.layers[i].state["recurrent_state"] = ((1 - args.beta) * S.float() + args.beta * sb[i].float()).to(S.dtype)
            lp_ref = torch.log_softmax(model(ids[:, first - 1:], past_key_values=kv2, use_cache=True).logits[0].float(), -1)
            idb = torch.tensor([encb.input_ids], device="cuda")
            lp_b = torch.log_softmax(model(idb).logits[0, spb[0] - 1:].float(), -1)
            a = args.alpha
            row = {"id": it["id"], "name": w}
            for c, sc in (("plain", lp_plain), ("refresh", lp_ref), ("cad", (1 + a) * lp_plain - a * lp_b),
                          ("combo", (1 + a) * lp_ref - a * lp_b)):
                pred = sc.argmax(-1).tolist()
                match = [p == g for p, g in zip(pred[: len(gold)], gold)]
                ended = not continues_identifier(tok.convert_ids_to_tokens(pred[len(gold)]))
                row[c] = {"prefix": int(all(match[1:]) and ended), "full": int(all(match) and ended)}
            fout.write(json.dumps(row) + "\n"); fout.flush()
            n += 1
    print(f"[{args.tag} rbfix] done {n}", flush=True)


if __name__ == "__main__":
    main()
