"""Print items for hand checking: where the name occurs in the cross-file block, and the completion site.
  python benchmark/show_items.py benchmark/data/xfile_names_v1.jsonl --category constant --n 20 [--seed 0] [--full ID]"""
import argparse
import json
import random
import re


def word_re(name):
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--category")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full", help="print the whole prompt of this id")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.path)]
    if a.full:
        r = next(r for r in rows if r["id"] == a.full)
        print(r["prompt"] + r["trailing_ws"] + "⟨" + r["target"] + "⟩" + r["line_rest"])
        return
    if a.category:
        rows = [r for r in rows if r["category"] == a.category]
    random.Random(a.seed).shuffle(rows)
    for r in rows[:a.n]:
        p, name = r["prompt"], r["target"]
        block = p[:r["block_chars"]]
        hits = [l.strip() for l in block.split("\n") if word_re(name).search(l)][:2]
        site = (p + r["trailing_ws"]).split("\n")[-1]
        print(f"--- {r['id']}  [{r['category']} | block: {r['block_kind']} | {r['source']} {r['level']} | "
              f"import masked: {r['import_masked']} | dist {r['distance_tokens']}]")
        for h in hits:
            print(f"    block: {h[:110]}")
        print(f"    site : {(site + '⟨' + name + '⟩' + r['line_rest'])[:130].strip()}")


if __name__ == "__main__":
    main()
