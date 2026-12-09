"""CAD scoring on RepoBench (teacher-forced, as rb_xfile.py): cross-file-only targets ('xfile') and the raw set where the
scored gold identifier also occurs in-file ('raw'). Full forward passes with and without the cross-file block;
s = (1+a) lp_ctx - a lp_noctx for a in ALPHAS. Any model load_model handles (incl. NVIDIA 8B with NO_FLA=1).
Usage: NO_FLA=1 python rb_cad.py --model ib-ssm/mamba2-8b-3t-4k-hf --tag nv_mamba2 --max_len 4096 --set xfile"""
import argparse
import json
import os
import re

import torch

if not os.environ.get("NO_FLA"):
    import fla  # noqa: F401
from bench_eval import load_model, repobench_items, word_re
from eval_controlled import continues_identifier

ALPHAS = [0.0, 0.25, 0.5, 1.0, 2.0]
OUT = os.path.expanduser("~") + "/project/results/bench_fix"


def lp(model, tok, text, name):
    enc = tok(text + name, return_offsets_mapping=True)
    span = [j for j, (a, b) in enumerate(enc.offset_mapping) if b > len(text)]
    if len(span) < 2 or enc.offset_mapping[span[-1]][1] != len(text) + len(name):
        return None, None
    ids = torch.tensor([enc.input_ids], device="cuda")
    return torch.log_softmax(model(ids).logits[0, span[0] - 1:].float(), -1), enc.input_ids[span[0]:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--set", choices=["xfile", "raw"], default="xfile")
    args = ap.parse_args()
    tok, model = load_model(args.model)
    fout = open(f"{OUT}/{args.tag}_rbcad_{args.set}.jsonl", "w")
    n = 0
    with torch.inference_mode():
        for it in repobench_items(tok, "ctx", args.max_len, ["2k", "4k"]):
            cf, inf, gt = it["text"][:it["ctx_len"]], it["text"][it["ctx_len"]:], it["gt"]
            tgt = None
            if args.set == "raw":
                if len(tok(it["name"], add_special_tokens=False).input_ids) >= 2:
                    tgt = (it["name"], it["name_start"])
            else:
                for m in re.finditer(r"[A-Za-z_]\w*", gt):
                    w = m.group(0)
                    if word_re(w).search(cf) and not word_re(w).search(inf + gt[:m.start()]) and \
                            len(tok(w, add_special_tokens=False).input_ids) >= 2:
                        tgt = (w, m.start()); break
            if tgt is None:
                continue
            w, s = tgt
            a, ga = lp(model, tok, cf + inf + gt[:s], w)
            b, gb = lp(model, tok, inf + gt[:s], w)
            if a is None or b is None or ga != gb:
                continue
            row = {"id": it["id"]}
            for al in ALPHAS:
                pred = ((1 + al) * a - al * b).argmax(-1).tolist()
                match = [p == g for p, g in zip(pred[: len(ga)], ga)]
                ended = not continues_identifier(tok.convert_ids_to_tokens(pred[len(ga)]))
                row[f"a{al}"] = {"prefix": int(all(match[1:]) and ended), "full": int(all(match) and ended)}
            fout.write(json.dumps(row) + "\n"); fout.flush()
            n += 1
    print(f"[{args.tag} rbcad {args.set}] done {n}", flush=True)


if __name__ == "__main__":
    main()
