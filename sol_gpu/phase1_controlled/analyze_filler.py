"""Distance vs content: what fills the span between the target def and the call (8 or 32 blocks' worth of tokens).

  def   real definitions        (results/controlled/<tag>.jsonl)
  cmt   real comment lines      (cmt32 from controlled, cmt8 from <tag>_filler)
  rep   one comment line repeated, same token count (<tag>_filler): almost no new content
Cells: gap = acc(with target def) − acc(without), prefix metric, points ± paired SE, on the same examples.
Writes sol_gpu/results/phase1_controlled/filler.md.
"""
import os

import json
import math

RES = os.path.expanduser("~") + "/project/results/controlled"
MODELS = [("transformer", "Transformer"), ("gdn_h12", "GDN hybrid 12:1"), ("gdn_h3", "GDN hybrid 3:1"),
          ("gdn", "GDN"), ("deltanet", "DeltaNet"), ("gla", "GLA")]


def load(path):
    rows = {}
    try:
        for l in open(path):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                break
            rows[r["id"]] = r
    except FileNotFoundError:
        pass
    return rows


def gap(rows, a, b, metric="prefix"):
    d = [100 * (r[a][metric] - r[b][metric]) for r in rows if a in r and b in r]
    if not d:
        return float("nan"), float("nan"), 0
    m = sum(d) / len(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1))
    return m, sd / math.sqrt(len(d)), len(d)


def main():
    L = ["| model | n | 0 defs | 8 defs | 8 comments | 8 repeated line | 32 defs | 32 comments | 32 repeated line |",
         "|---|---|---|---|---|---|---|---|---|"]
    for t, lab in MODELS:
        a, b = load(f"{RES}/{t}.jsonl"), load(f"{RES}/{t}_filler.jsonl")
        ids = [i for i in b if i in a]
        if not ids:
            L.append(f"| {lab} | 0 | not run yet |||||||")
            continue
        rows = [{**a[i], **{k: v for k, v in b[i].items() if isinstance(v, dict) and "prefix" in v}} for i in ids]
        cells = [("def0", "nodef0"), ("def8", "nodef8"), ("cmt8", "nodef_cmt8"), ("rep8", "nodef_rep8"),
                 ("def32", "nodef32"), ("cmt32", "nodef_cmt32"), ("rep32", "nodef_rep32")]
        vals = [gap(rows, x, y) for x, y in cells]
        L.append(f"| {lab} | {len(ids)} | " + " | ".join(f"{m:+.1f} ± {se:.1f}" for m, se, _ in vals) + " |")
    out = "\n".join(L)
    open(os.path.expanduser("~") + "/project/sol_gpu/results/phase1_controlled/filler.md", "w").write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
