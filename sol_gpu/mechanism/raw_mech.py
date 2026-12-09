"""Mechanism analyses on unmodified CrossCodeEval examples (rg1 BM25 context, official prompt as in bench_eval.py).

Only examples where the target name appears in the cross-file context but nowhere in the in-file prompt are used,
so the only place to copy it from is the retrieved context.

--mode time   : "when does it fade". For a cut point t between the end of the context chunk that mentions the name
                and the completion point, keep the prompt up to t, append a newline and the original call line
                (up to the name) and score the name (prefix metric = rest given its first token; full). t = 0%, 25%,
                50%, 75% of the way, plus 100% = the unmodified prompt. Natural text only; the model reads its own
                state with its real call-site query.
--mode mask   : hybrids only. Attention layers cannot attend to the cross-file context tokens (queries after it),
                vs no masking; prefix/full on the same examples. (shim BLOCK for fla hybrids; nv_hybrid block attr.)
Usage: python raw_mech.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --mode time
"""
import argparse
import json
import os

import torch

if not os.environ.get("NO_FLA"):
    import fla  # noqa: F401

from bench_eval import cceval_items, load_model, word_re
from eval_controlled import continues_identifier

OUT = os.path.expanduser("~") + "/project/results/bench_mech"


def score(model, tok, text, name):
    enc = tok(text + name, return_offsets_mapping=True)
    offs = enc.offset_mapping
    span = [j for j, (a, b) in enumerate(offs) if b > len(text)]
    if not span or offs[span[-1]][1] != len(text) + len(name) or len(span) < 2:
        return None
    first = span[0]
    ids = torch.tensor([enc.input_ids], device="cuda")
    pred = model(ids).logits[0, first - 1:].argmax(-1).tolist()
    gold = enc.input_ids[first:]
    match = [p == g for p, g in zip(pred[: len(gold)], gold)]
    ended = not continues_identifier(tok.convert_ids_to_tokens(pred[len(gold)]))
    return {"prefix": all(match[1:]) and ended, "full": all(match) and ended}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", choices=["time", "mask"], required=True)
    ap.add_argument("--limit", type=int, default=600)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tok, model = load_model(args.model)
    fout = open(f"{OUT}/{args.tag}_{args.mode}.jsonl", "w")
    n = 0
    with torch.inference_mode():
        for it in cceval_items(tok, "ctx", 2048, "rg1_bm25"):
            if n >= args.limit:
                break
            text, name, cl = it["text"], it["name"], it["ctx_len"]
            w = word_re(name)
            if not w.search(text[:cl]) or w.search(text[cl:]):
                continue
            # end of the last context chunk that mentions the name
            ends = [b for a, b in it["chunks"] if w.search(text[a:b])]
            if not ends:
                continue
            m_end = ends[-1]
            line_start = text.rfind("\n") + 1
            call = text[line_start:]
            row = {"id": it["id"], "name": name}
            if args.mode == "time":
                row["dist_chars"] = line_start - m_end
                for f in (0.0, 0.25, 0.5, 0.75):
                    cut = m_end + int(f * (line_start - m_end))
                    cut = text.rfind("\n", 0, cut) + 1 if cut > m_end else m_end  # cut at a line boundary
                    t_text = text[:cut] + ("\n" if not text[:cut].endswith("\n") else "") + call
                    r = score(model, tok, t_text, name)
                    if r is None:
                        break
                    row[f"t{int(f*100)}"] = r
                    row[f"t{int(f*100)}_tokens"] = len(tok(text[m_end:cut], add_special_tokens=False).input_ids)
                r = score(model, tok, text, name)
                if r is None or len(row) < 3:
                    continue
                row["t100"] = r
                row["t100_tokens"] = len(tok(text[m_end:line_start], add_special_tokens=False).input_ids)
            else:
                r0 = score(model, tok, text, name)
                if r0 is None:
                    continue
                enc = tok(text, return_offsets_mapping=True)
                cut_tok = next(j for j, (a, b) in enumerate(enc.offset_mapping) if a >= cl and j > 0)
                if args.model == "nv_hybrid":
                    for l in model.layers:
                        if l.kind == "*":
                            l.mixer.block = (1, cut_tok)
                    r1 = score(model, tok, text, name)
                    for l in model.layers:
                        if l.kind == "*":
                            l.mixer.block = None
                else:
                    import flash_attn as shim
                    shim.BLOCK = (1, cut_tok)
                    try:
                        r1 = score(model, tok, text, name)
                    finally:
                        shim.BLOCK = None
                row.update(none=r0, attn_no_ctx=r1)
            fout.write(json.dumps(row) + "\n"); fout.flush()
            n += 1
            if n % 100 == 0:
                print(f"[{args.tag} {args.mode}] {n}", flush=True)
    print(f"[{args.tag} {args.mode}] done {n}", flush=True)


if __name__ == "__main__":
    main()
