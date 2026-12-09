"""RepoBench v1.1 Java cross-file-only items, built with the rule of tpu/rbxfile.py (Python xfile): official
construct_prompt with `//` comments, 2048-token budget, levels 2k and 4k; the target is the first identifier of the
gold next line that occurs in the cross-file context but not in the in-file prompt nor earlier in the line, has 2+
tokens and is not a Java keyword / literal; the prompt is the official prompt plus the gold line prefix up to that
identifier; kept only if the identifier is a clean token span with and without the cross-file block.
Sets: cross_file_first (default) and optionally cross_file_random (ids get a set prefix).
  python tpu/rbxfile_java.py --count      # CPU, item counts per set
"""
import argparse
import glob
import os
import re

import bench_eval
from bench_eval import word_re

JAVA_KW = set("""abstract assert boolean break byte case catch char class const continue default do double else enum
extends final finally float for goto if implements import instanceof int interface long native new package private
protected public return short static strictfp super switch synchronized this throw throws transient try void volatile
while true false null var record yield String Override""".split())
JAVA_DIR = os.path.expanduser(os.environ.get("REPOBENCH_JAVA_DIR", "~/data/repobench/java/data"))


def items(tok, sets=("cross_file_first",)):
    for st in sets:
        bench_eval.REPOBENCH_GLOB = os.path.join(JAVA_DIR, f"{st}-*.parquet")
        for it in bench_eval.repobench_items(tok, "ctx", 2048, ["2k", "4k"], comment="//"):
            cf, inf, gt = it["text"][:it["ctx_len"]], it["text"][it["ctx_len"]:], it["gt"]
            tgt = None
            for m in re.finditer(r"[A-Za-z_]\w*", gt):
                w = m.group(0)
                if w in JAVA_KW:
                    continue
                if word_re(w).search(cf) and not word_re(w).search(inf + gt[:m.start()]) and \
                        len(tok(w, add_special_tokens=False).input_ids) >= 2:
                    tgt = (w, m.start()); break
            if tgt is None:
                continue
            w, s = tgt
            text = cf + inf + gt[:s]
            enc = tok(text + w, return_offsets_mapping=True)
            span = [j for j, (a, b) in enumerate(enc.offset_mapping) if b > len(text)]
            if len(span) < 2 or enc.offset_mapping[span[-1]][1] != len(text) + len(w):
                continue
            encb = tok(inf + gt[:s] + w, return_offsets_mapping=True)
            spb = [j for j, (a, b) in enumerate(encb.offset_mapping) if b > len(inf + gt[:s])]
            if len(spb) < 2 or encb.input_ids[spb[0]:] != enc.input_ids[span[0]:]:
                continue
            pid = it["id"] if st == "cross_file_first" else f"rand_{it['id']}"
            yield {"id": pid, "name": w, "text": text, "ctx_len": len(cf), "gt": gt[s:], "ids": enc.input_ids,
                   "first": span[0], "b_text": inf + gt[:s]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--tok", default="m-a-p/transformer_1.3B_baseline")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    for st in ("cross_file_first", "cross_file_random"):
        print(st, sum(1 for _ in items(tok, (st,))), flush=True)
