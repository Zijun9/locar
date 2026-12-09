"""P1 + name-only CAD vs P1 alone (fold-clean layers) vs combo (refresh + CAD, Sol two-fold picks), on the CrossCodeEval
Python items with a cross-file block (1857), by bucket; change vs plain greedy, paired bootstrap 95% CI.
P1+CAD: fix_eval vwbb tau 0.5, layers picked on the other Sol half (outside Sol's 363: md5), CAD alpha picked on the
other CAD half (runs _p1cad_g*). P1 alone: GDN vwbb0.5 (same layers on both halves); DN / GLA the fold-clean composite
of analyze_p1_foldclean.py.
  python tpu/analyze_p1cad.py   ->  $RESULTS/p1cad.md
"""
import glob
import hashlib
import json
import os

from analyze_fix import R, bucket, ci, first, rows

P1 = {"gdn": {"A": "vwbb_vwbb0.5", "B": "vwbb_vwbb0.5"},
      "deltanet": {"A": "vwbb_vwbb0.5_pickA", "B": "vwbb_vwbb0.5_pickB"},
      "gla": {"A": "vwbb_vwbb0.5", "B": "vwbb_vwbb0.5_pickB"}}


def main():
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    out = ["# P1 + CAD vs P1 vs combo (generation, CrossCodeEval Python, items with a cross-file block)\n"]
    for t, pr in P1.items():
        plain = rows(os.path.join(R, "bench", f"{t}_cceval_ctx_full.jsonl"))
        combo = {}
        for sfx in ("_devpick", "_testpick"):
            combo.update(rows(os.path.join(R, "bench_fix", f"{t}_combo{sfx}.jsonl")))
        pc = {}
        for f in glob.glob(os.path.join(R, "bench_fix", f"{t}_vwbb_p1cad_g*.jsonl")):
            pc.update(rows(f))
        a, b = rows(os.path.join(R, "bench_fix", f"{t}_{pr['A']}.jsonl")), rows(os.path.join(R, "bench_fix", f"{t}_{pr['B']}.jsonl"))
        if not (plain and combo and pc and a and b):
            out.append(f"## {t}: not finished\n"); continue
        p1 = {}
        for i in set(a) & set(b):
            h = halves.get(i, int(hashlib.md5(i.encode()).hexdigest(), 16) % 2)
            p1[i] = b[i] if h == 0 else a[i]
        ids = [i for i in combo if i in plain and "es" in plain[i] and plain[i].get("name") and i in pc and i in p1]
        cols = {"combo": combo, "P1": p1, "P1 + CAD": pc}
        fi = lambda r, i: first(r[i]["pred"], plain[i]["name"])
        es = lambda r, i: r[i]["es"]
        out.append(f"## {t} (n={len(ids)})\n")
        out.append("| bucket | n | metric | plain | combo | P1 | P1 + CAD | P1 + CAD − combo | P1 + CAD − P1 |\n"
                   "|---|---|---|---|---|---|---|---|---|")
        for bk in ("ctx", "infile", "absent", "all"):
            s = [i for i in ids if bk == "all" or bucket(plain[i]) == bk]
            for mname, f in (("first-id", fi), ("ES", es)):
                cells = [ci([f(v, i) - f(plain, i) for i in s]) for v in cols.values()]
                cells += [ci([f(pc, i) - f(combo, i) for i in s]), ci([f(pc, i) - f(p1, i) for i in s])]
                out.append(f"| {bk} | {len(s)} | {mname} | {sum(f(plain, i) for i in s) / len(s):.1f} | " + " | ".join(cells) + " |")
        out.append("")
    p = os.path.join(R, "p1cad.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
