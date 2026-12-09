"""Bucket counts and id lists for Long Code Arena in the CrossCodeEval format (build_lca_cceval.py). CPU, tokenizer
only, no model. The prompts come from bench_eval.cceval_items and the per-item fields (name_in_ctx, name_in_infile,
name_ntok) are computed as in bench_eval.main / tf_eval.py; buckets are labelled as analyze_buckets.bucket.

Writes $RESULTS/lca_ids/:
  xfile.txt   name only in the cross-file block, 2+ name tokens (the items tf_eval --subset xfile scores)
  eval.txt    xfile + a fixed md5-ordered sample of --controls infile and --controls none items, for
              fix_eval.py / run_gate.py --only_ids (the read-out and its harm check without scoring every item)
and prints the counts by split and by the dataset's own line category.
  python tpu/lca_ids.py [--controls 1000]
"""
import argparse
import collections
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "lib")]

import bench_eval  # noqa: E402
from bench_eval import word_re  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="m-a-p/transformer_1.3B_baseline", help="tokenizer (the m-a-p group shares one)")
    ap.add_argument("--controls", type=int, default=1000)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    bench_eval.CCEVAL = os.path.join(os.environ.get("CCEVAL_DIR", os.path.expanduser("~/data/cceval/extracted")), "lca")
    meta = {}
    for l in open(os.path.join(bench_eval.CCEVAL, "line_completion.jsonl")):
        m = json.loads(l)["metadata"]
        meta[m["task_id"]] = m
    B = collections.defaultdict(list)
    by_split, by_cat, lens = collections.Counter(), collections.Counter(), collections.Counter()
    for it in bench_eval.cceval_items(tok, "ctx", 2048, "rg1_bm25"):
        text, name = it["text"], it["name"]
        enc = tok(text + name, return_offsets_mapping=True)
        offs = enc.offset_mapping
        span = [j for j, (x, y) in enumerate(offs) if y > len(text)]
        ok = bool(span) and offs[span[-1]][1] == len(text) + len(name) and offs[span[0]][0] >= len(text) - 1
        in_ctx = bool(word_re(name).search(text[: it["ctx_len"]]))
        in_inf = bool(word_re(name).search(text[it["ctx_len"]:]))
        if not name or not ok:
            b = "not_scored"
        elif len(span) < 2:
            b = "one_token_name"
        elif in_inf:
            b = "infile"
        elif in_ctx:
            b = "xfile"
        else:
            b = "none"
        B[b].append(it["id"])
        m = meta[it["id"]]
        by_split[(m["split"], b)] += 1
        by_cat[(m["category"], b)] += 1
        lens[min(2048, 512 * (1 + (len(enc.input_ids) - 1) // 512))] += 1
    out = os.path.join(os.environ.get("RESULTS", os.path.join(HERE, "..", "results_tpu")), "lca_ids")
    os.makedirs(out, exist_ok=True)
    md5 = lambda i: hashlib.md5(i.encode()).hexdigest()
    ev = sorted(B["xfile"]) + sorted(B["infile"], key=md5)[: a.controls] + sorted(B["none"], key=md5)[: a.controls]
    open(os.path.join(out, "xfile.txt"), "w").write("\n".join(sorted(B["xfile"])) + "\n")
    open(os.path.join(out, "eval.txt"), "w").write("\n".join(ev) + "\n")
    cols = ["xfile", "infile", "none", "one_token_name", "not_scored"]
    print(f"items: {sum(map(len, B.values()))}")
    print("| | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
    print("| all | " + " | ".join(str(len(B[c])) for c in cols) + " |")
    for s in sorted({k[0] for k in by_split}):
        print(f"| {s} | " + " | ".join(str(by_split[(s, c)]) for c in cols) + " |")
    for s in sorted({k[0] for k in by_cat}):
        print(f"| category {s} | " + " | ".join(str(by_cat[(s, c)]) for c in cols) + " |")
    rc = collections.Counter(meta[i]["repository"] for i in B["xfile"])
    fc = collections.Counter((meta[i]["repository"], meta[i]["file"]) for i in B["xfile"])
    top = sum(v for _, v in rc.most_common(3))
    print(f"xfile: {len(B['xfile'])} items, {len(rc)} repositories, {len(fc)} files; the 3 largest repositories hold "
          f"{top} ({100 * top / max(1, len(B['xfile'])):.0f}%), the largest file {max(fc.values()) if fc else 0}")
    print("prompt + name length buckets (tokens):", dict(sorted(lens.items())))
    print(f"wrote {out}/xfile.txt ({len(B['xfile'])}) and eval.txt ({len(ev)})")


if __name__ == "__main__":
    main()
