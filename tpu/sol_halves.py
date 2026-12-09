"""Sol's split halves for the layer picks (sol_gpu/mechanism/raw_swap.py + analyze_joint.py): the CrossCodeEval items raw_swap
kept (name only in the cross-file block, a chunk mentions it, clean 2+ token span, c1 < c2 < first; first 400 in
cceval_items order; tokenizer-only filters, so the same list for every m-a-p model), half = index % 2 (A = even).
Writes $RESULTS/sol_halves.json {id: 0 (A) / 1 (B)} and compares with the md5 halves P1's two-fold uses.
  python tpu/sol_halves.py
"""
import hashlib
import json
import os

import tf_eval
from bench_eval import cceval_items, word_re

R = os.environ.get("RESULTS", "results_tpu")


def main():
    tf_eval.env_paths("python")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("m-a-p/1.3B-100B-GatedDeltaNet-pure")
    ids = []
    for it in cceval_items(tok, "ctx", 2048, "rg1_bm25"):
        if len(ids) >= 400:
            break
        text, name, cl = it["text"], it["name"], it["ctx_len"]
        w = word_re(name)
        if not w.search(text[:cl]) or w.search(text[cl:]):
            continue
        ends = [b for a, b in it["chunks"] if w.search(text[a:b])]
        if not ends:
            continue
        m_end, line_start = ends[-1], text.rfind("\n") + 1
        offs = tok(text + name, return_offsets_mapping=True).offset_mapping
        span = [j for j, (a, b) in enumerate(offs) if b > len(text)]
        if len(span) < 2 or offs[span[-1]][1] != len(text) + len(name):
            continue
        first = span[0]
        c1 = next(j for j, (a, b) in enumerate(offs) if a >= m_end and j > 0)
        c2 = next(j for j, (a, b) in enumerate(offs) if a >= line_start and j > 0)
        if not c1 < c2 < first:
            continue
        ids.append(it["id"])
    halves = {i: k % 2 for k, i in enumerate(ids)}
    json.dump(halves, open(os.path.join(R, "sol_halves.json"), "w"))
    md5 = {i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2 for i in ids}
    print(f"{len(ids)} items; md5 half == Sol half on {sum(md5[i] == halves[i] for i in ids)}/{len(ids)}")
    for tag, sol in (("gdn", (79, 67)), ("deltanet", (75, 72)), ("gla", (122, 115))):
        rows = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(R, "bench", f"{tag}_cceval_ctx_full.jsonl"))}
        wr = [i for i in ids if rows.get(i, {}).get("prefix") is False]
        print(f"{tag}: wrong (TPU teacher-forced) A {sum(halves[i] == 0 for i in wr)}, B {sum(halves[i] == 1 for i in wr)}; "
              f"Sol A {sol[0]}, B {sol[1]}")


if __name__ == "__main__":
    main()
