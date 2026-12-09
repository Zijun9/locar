"""Attention over the cache vs the cache read-out (GDN, CCEval, 1857 items with a cross-file block). Same cache, layers,
budget and first-identifier window; the baseline adds c * sum_i softmax_i(q.k_i / sqrt(d_k)) v_i over the budgeted
entries (attn) or over those passing the cos gate (attng). c in {0.25, 0.5, 1} by strict two-fold on Sol halves (md5
outside the 363), picked by first-id over the training half. Change vs the same-path plain, paired 95% CI.
  python tpu/analyze_attn_baseline.py   ->  $RESULTS/attn_baseline.md
"""
import hashlib
import json
import os

from analyze_fix import R, bucket, ci, first, rows

CS = ("0.25", "0.5", "1.0")


def main():
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    tf = rows(os.path.join(R, "bench", "gdn_cceval_ctx_full.jsonl"))
    pp = rows(os.path.join(R, "bench_fix", "gdn_vwbb_plainpath.jsonl"))
    ro = rows(os.path.join(R, "bench_fix", "gdn_vwbb_vwbb0.5.jsonl"))
    out = ["# Attention over the cache vs the cache read-out (GDN, CCEval Python, 1857 items)\n"]
    cols = {"read-out (vwbb, tau 0.5)": ro}
    for mode in ("attn", "attng"):
        runs = {c: rows(os.path.join(R, "bench_fix", f"gdn_{mode}_c{c}.jsonl")) for c in CS}
        if not all(runs.values()):
            out.append(f"({mode}: not finished)\n"); continue
        ids = [i for i in pp if i in tf and tf[i].get("name") and all(i in v for v in runs.values())]
        fi = lambda r, i: first(r[i]["pred"], tf[i]["name"])
        half = {i: halves.get(i, int(hashlib.md5(i.encode()).hexdigest(), 16) % 2) for i in ids}
        use, picks = {}, []
        for h in (0, 1):
            train = [i for i in ids if half[i] != h]
            c = max(CS, key=lambda c: sum(fi(runs[c], i) for i in train))
            picks.append(c)
            for i in ids:
                if half[i] == h:
                    use[i] = runs[c][i]
        cols[f"{mode} (c {picks[0]} / {picks[1]})"] = use
    ids = [i for i in pp if i in tf and tf[i].get("name") and all(i in v for v in cols.values())]
    fi = lambda r, i: first(r[i]["pred"], tf[i]["name"])
    out.append(f"n = {len(ids)}; change vs same-path plain.\n")
    out.append("| bucket | n | metric | plain | " + " | ".join(cols) + " |\n|---|---|---|---|" + "---|" * len(cols))
    for bk in ("ctx", "infile", "absent", "all"):
        s = [i for i in ids if bk == "all" or bucket(tf[i]) == bk]
        for mname, f in (("first-id", fi), ("ES", lambda r, i: r[i]["es"])):
            out.append(f"| {bk} | {len(s)} | {mname} | {sum(f(pp, i) for i in s) / len(s):.1f} | "
                       + " | ".join(ci([f(v, i) - f(pp, i) for i in s]) for v in cols.values()) + " |")
    p = os.path.join(R, "attn_baseline.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
