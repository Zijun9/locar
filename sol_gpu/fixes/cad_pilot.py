"""Small pilot of a plug-and-play inference fix: context-contrast scoring of the name on unmodified CrossCodeEval.
For each example, teacher-force the name after (a) the official prompt with cross-file context and (b) the same in-file
prompt without the cross-file block. Contrast log-probs: s = (1+a)*lp_ctx - a*lp_noctx, a in ALPHAS (a=0 = plain).
Prefix / full metrics as in bench_eval. Grouped by where the name occurs (ctx only / in-file / absent) so harm shows up.
Usage: python cad_pilot.py --model m-a-p/1.3B-100B-GLA-pure --tag gla"""
import argparse
import json
import os

import torch

if not os.environ.get("NO_FLA"):
    import fla  # noqa: F401

from bench_eval import cceval_items, load_model, word_re
from eval_controlled import continues_identifier

ALPHAS = [0.0, 0.25, 0.5, 1.0, 2.0]
OUT = os.path.expanduser("~") + "/project/results/bench_fix"


def name_lp(model, tok, text, name):
    enc = tok(text + name, return_offsets_mapping=True)
    offs = enc.offset_mapping
    span = [j for j, (a, b) in enumerate(offs) if b > len(text)]
    if not span or offs[span[-1]][1] != len(text) + len(name):
        return None, None
    first = span[0]
    ids = torch.tensor([enc.input_ids], device="cuda")
    lp = torch.log_softmax(model(ids).logits[0, first - 1:].float(), -1)  # positions predicting name tokens + 1 after
    return lp, enc.input_ids[first:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tok, model = load_model(args.model)
    fout = open(f"{OUT}/{args.tag}_cad.jsonl", "w")
    n = 0
    with torch.inference_mode():
        for it in cceval_items(tok, "ctx", 2048, "rg1_bm25"):
            text, name, cl = it["text"], it["name"], it["ctx_len"]
            if cl == 0:
                continue
            w = word_re(name)
            loc = "infile" if w.search(text[cl:]) else ("ctx" if w.search(text[:cl]) else "absent")
            a, ga = name_lp(model, tok, text, name)
            b, gb = name_lp(model, tok, text[cl:], name)
            if a is None or b is None or ga != gb or len(ga) < 2:
                continue
            row = {"id": it["id"], "loc": loc, "ntok": len(ga)}
            for al in ALPHAS:
                s = (1 + al) * a - al * b
                pred = s.argmax(-1).tolist()
                match = [p == g for p, g in zip(pred[: len(ga)], ga)]
                ended = not continues_identifier(tok.convert_ids_to_tokens(pred[len(ga)]))
                row[f"a{al}"] = {"prefix": all(match[1:]) and ended, "full": all(match) and ended}
            fout.write(json.dumps(row) + "\n"); fout.flush()
            n += 1
            if n % 200 == 0:
                print(f"[{args.tag} cad] {n}", flush=True)
    print(f"[{args.tag} cad] done {n}", flush=True)


if __name__ == "__main__":
    main()
