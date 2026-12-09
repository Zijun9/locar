"""Extra fillers for the distance-vs-content question (same examples as controlled.jsonl, 8 and 32 inserted blocks).

For each example, the span between the target definition and the current file is filled with
  defK   K real definitions                                  (already in controlled.jsonl)
  cmtK   real comment lines from RepoBench code, same token count as defK
  repK   one fixed comment line repeated to the same token count (almost no new content to store)
plus the matching no-definition versions. Output: /scratch/$USER/cs239/data/filler.jsonl
"""
import os

import json

from transformers import AutoTokenizer

DATA = os.path.expandvars("/scratch/$USER") + "/cs239/data/controlled.jsonl"
OUT = os.path.expandvars("/scratch/$USER") + "/cs239/data/filler.jsonl"
REPEAT_LINE = "# --------------------------------------------------------------\n"


def ntok(tok, s):
    return len(tok(s, add_special_tokens=False).input_ids)


def fill_to(tok, lines, n):
    out, k = [], 0
    for line in lines:
        if k >= n:
            break
        out.append(line)
        k += ntok(tok, line)
    return "".join(out)


def main():
    tok = AutoTokenizer.from_pretrained("m-a-p/transformer_1.3B_baseline")
    with open(OUT, "w") as fout:
        for l in open(DATA):
            r = json.loads(l)
            p = r["prompts"]
            infile = p["nodef0"]
            tgt = p["def0"][: len(p["def0"]) - len(infile)]
            cmt32 = p["cmt32"][len(tgt): len(p["cmt32"]) - len(infile)]
            cm_lines = cmt32.rstrip("\n").split("\n")
            cm_lines = [x + "\n" for x in cm_lines]
            new = {}
            for k in (8, 32):
                mid = p[f"nodef{k}"][: len(p[f"nodef{k}"]) - len(infile)]
                n = ntok(tok, mid)
                rep = fill_to(tok, [REPEAT_LINE] * 2000, n) + "\n"
                new[f"rep{k}"] = tgt + rep + infile
                new[f"nodef_rep{k}"] = rep + infile
                if k == 8:
                    cm = fill_to(tok, cm_lines, n) + "\n"
                    new["cmt8"] = tgt + cm + infile
                    new["nodef_cmt8"] = cm + infile
            fout.write(json.dumps({"id": r["id"], "repo": r["repo"], "name": r["name"], "sim_names": r["sim_names"],
                                   "distractor_names": r["distractor_names"], "prompts": new}) + "\n")


if __name__ == "__main__":
    main()
