"""P1 (vwbb, tau 0.5) with fold-clean layer sets. The layer sets were picked on Sol by state restore with gold labels on
half A / half B of the cross-file-only items (sol_halves.json). Fold-clean: half-A items use the set picked on B and
half-B items the set picked on A; items outside the 363 never informed a pick (either set is clean; md5 half 0 -> pickB,
1 -> pickA). GDN picked the same set on both halves, so its runs are already fold-clean. Old = the runs reported before
(DN: union 13-18, GLA: pickA for all items). Change vs plain greedy, paired bootstrap 95% CI.
  python tpu/analyze_p1_foldclean.py   ->  $RESULTS/p1_foldclean.md
"""
import hashlib
import json
import os

from analyze_fix import R, bucket, ci, first, rows

RUNS = {"deltanet": {"old": "vwbb_vwbb0.5", "A": "vwbb_vwbb0.5_pickA", "B": "vwbb_vwbb0.5_pickB"},
        "gla": {"old": "vwbb_vwbb0.5", "A": "vwbb_vwbb0.5", "B": "vwbb_vwbb0.5_pickB"}}


def main():
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    out = ["# P1 vwbb0.5 with fold-clean layer sets (generation, CrossCodeEval Python)\n"]
    for t, rr in RUNS.items():
        plain = rows(os.path.join(R, "bench", f"{t}_cceval_ctx_full.jsonl"))
        d = {k: rows(os.path.join(R, "bench_fix", f"{t}_{v}.jsonl")) for k, v in rr.items()}
        if not all(d.values()):
            out.append(f"## {t}: not finished\n"); continue
        ids = [i for i in plain if "es" in plain[i] and plain[i].get("name") and all(i in v for v in d.values())]
        clean = {}
        for i in ids:
            h = halves.get(i)
            if h is None:
                h = int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
            clean[i] = d["B"][i] if h == 0 else d["A"][i]
        fi = lambda r, i: first(r[i]["pred"], plain[i]["name"])
        es = lambda r, i: r[i]["es"]
        out.append(f"## {t} (n={len(ids)})\n")
        out.append("| bucket | n | metric | plain | old | fold-clean | fold-clean - old |\n|---|---|---|---|---|---|---|")
        for bk in ("ctx", "infile", "absent", "all"):
            s = [i for i in ids if bk == "all" or bucket(plain[i]) == bk]
            for mname, f in (("first-id", fi), ("ES", es)):
                out.append(f"| {bk} | {len(s)} | {mname} | {sum(f(plain, i) for i in s) / len(s):.1f} | "
                           f"{ci([f(d['old'], i) - f(plain, i) for i in s])} | {ci([f(clean, i) - f(plain, i) for i in s])} | "
                           f"{ci([f(clean, i) - f(d['old'], i) for i in s])} |")
        s = [i for i in ids if i in halves]
        out.append(f"\nOn the {len(s)} items that informed the layer picks only: first-id old "
                   f"{ci([fi(d['old'], i) - fi(plain, i) for i in s])}, fold-clean {ci([fi(clean, i) - fi(plain, i) for i in s])}\n")
    p = os.path.join(R, "p1_foldclean.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
