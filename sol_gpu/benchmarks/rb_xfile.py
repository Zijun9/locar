"""Second cross-file-only test on unmodified RepoBench (cross_file_first, levels 2k+4k, official prompt and truncation as in
bench_eval). Target = first identifier in the gold next line that occurs in the cross-file context but not in the in-file
prompt nor earlier in the line (2+ tokens). Input = official prompt + gold line prefix up to that identifier (teacher-forced,
unlike CrossCodeEval where the prompt itself stops before the name). Scored with and without the cross-file block
(no-context = same in-file text). Prefix / full metrics as everywhere else.
Usage: python rb_xfile.py --model m-a-p/1.3B-100B-GLA-pure --tag gla --max_len 2048"""
import argparse
import json
import os
import re

import torch

if not os.environ.get("NO_FLA"):
    import fla  # noqa: F401

from bench_eval import load_model, repobench_items, word_re
from eval_controlled import continues_identifier

OUT = os.path.expanduser("~") + "/project/results/bench"


def score(model, tok, text, name):
    enc = tok(text + name, return_offsets_mapping=True)
    offs = enc.offset_mapping
    span = [j for j, (a, b) in enumerate(offs) if b > len(text)]
    if len(span) < 2 or offs[span[-1]][1] != len(text) + len(name):
        return None
    first = span[0]
    ids = torch.tensor([enc.input_ids], device="cuda")
    pred = model(ids).logits[0, first - 1:].argmax(-1).tolist()
    gold = enc.input_ids[first:]
    match = [p == g for p, g in zip(pred[: len(gold)], gold)]
    ended = not continues_identifier(tok.convert_ids_to_tokens(pred[len(gold)]))
    return {"prefix": all(match[1:]) and ended, "full": all(match) and ended, "ntok": len(gold)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max_len", type=int, default=2048)
    args = ap.parse_args()
    tok, model = load_model(args.model)
    fout = open(f"{OUT}/{args.tag}_rbxfile.jsonl", "w")
    n = 0
    with torch.inference_mode():
        for it in repobench_items(tok, "ctx", args.max_len, ["2k", "4k"]):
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
            a = score(model, tok, cf + inf + gt[:s], w)
            b = score(model, tok, inf + gt[:s], w)
            if a is None or b is None:
                continue
            # distance in tokens from the last mention in the context to the target
            last = [m.end() for m in word_re(w).finditer(cf)][-1]
            d = len(tok(it["text"][last:] + gt[:s], add_special_tokens=False).input_ids)
            fout.write(json.dumps({"id": it["id"], "name": w, "ctx": a, "noctx": b, "d_last": d}) + "\n"); fout.flush()
            n += 1
    print(f"[{args.tag} rbxfile] done {n}", flush=True)


if __name__ == "__main__":
    main()
