"""Firing-conditioned breakdown of the cache read-out (fixed tau 0.5, uncapped cache, CCEval 1857, same-path plain).
Each item is put in one of two groups by whether the read-out's gate passed at least one cache entry while the first
identifier was generated (vwb_fired > 0 in the read-out run; gold-free, decided by the model's own cos values).
Per model and bucket: share of items that fired, plain accuracy in each group, and the change vs plain in each group.
Items where the gate never fired should not change (sanity check of the "off = identity" property).
Models: m-a-p GDN (restore set), m-a-p DeltaNet (fold-clean restore sets, Sol halves), fla-hub DeltaNet 1.3B
(retention picks, md5 halves), GDN 24-1 hybrid (retention picks, same set in both halves).
  python tpu/analyze_firing.py   ->  $RESULTS/firing.md
"""
import hashlib
import json
import os

from analyze_fix import R, bucket, ci, first, rows


def main():
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
    sol = lambda i: halves.get(i, md5(i))
    L = lambda t, s: rows(os.path.join(R, "bench_fix", f"{t}_vwbb_{s}.jsonl"))
    comp = lambda a, b, h: {i: (b[i] if h(i) == 0 else a[i]) for i in set(a) & set(b)}
    models = {
        "m-a-p GDN": ("gdn", lambda: L("gdn", "vwbb0.5_cap2048")),
        "m-a-p DeltaNet": ("deltanet", lambda: comp(L("deltanet", "vwbb0.5_pickA_cap2048"), L("deltanet", "vwbb0.5_pickB_cap2048"), sol)),
        "fla-hub DeltaNet 1.3B": ("fh_deltanet_1.3b", lambda: comp(L("fh_deltanet_1.3b", "retpick_h0"), L("fh_deltanet_1.3b", "retpick_h1"), md5)),
        "GDN 24-1 hybrid": ("gdn_h24", lambda: comp(L("gdn_h24", "retpick_h0"), L("gdn_h24", "retpick_h1"), md5)),
    }
    out = ["# Firing-conditioned breakdown of the cache read-out (fixed tau 0.5, uncapped; CCEval 1857; change vs same-path plain)\n",
           "fired = the gate passed at least one cache entry during the first identifier (gold-free). "
           "Columns: share of the bucket that fired; plain accuracy and read-out change in the fired and not-fired groups.\n"]
    summary = []
    for name, (t, get) in models.items():
        ro, pp = get(), L(t, "plainpath")
        tf = rows(os.path.join(R, "bench", f"{t}_cceval_ctx_full.jsonl"))
        ids = [i for i in pp if i in ro and i in tf and tf[i].get("name")]
        if not ids:
            out.append(f"## {name}: missing\n"); continue
        fired = {i: ro[i].get("vwb_fired", 0) > 0 for i in ids}
        fi = lambda r, i: first(r[i]["pred"], tf[i]["name"])
        es = lambda r, i: r[i]["es"]
        out.append(f"## {name} (n={len(ids)})\n")
        out.append("| bucket | metric | fired share | plain, fired | plain, not fired | change, fired | change, not fired |\n|---|---|---|---|---|---|---|")
        for bk in ("ctx", "infile", "absent", "all"):
            s = [i for i in ids if bk == "all" or bucket(tf[i]) == bk]
            a = [i for i in s if fired[i]]; b = [i for i in s if not fired[i]]
            for mname, fn in (("first-id", fi), ("ES", es)):
                m = lambda g: f"{sum(fn(pp, i) for i in g) / len(g):.1f}" if g else "–"
                c = lambda g: ci([fn(ro, i) - fn(pp, i) for i in g]) if len(g) > 1 else "–"
                out.append(f"| {bk} ({len(s)}) | {mname} | {100 * len(a) / len(s):.0f}% ({len(a)}) | {m(a)} | {m(b)} | {c(a)} | {c(b)} |")
        xf = [i for i in ids if bucket(tf[i]) == "ctx"]
        changed_off = sum(ro[i]["pred"] != pp[i]["pred"] for i in ids if not fired[i])
        summary.append(f"- {name}: fired on {100 * sum(fired[i] for i in xf) / len(xf):.0f}% of xfile items and "
                       f"{100 * sum(fired[i] for i in ids if bucket(tf[i]) == 'absent') / max(1, sum(bucket(tf[i]) == 'absent' for i in ids)):.0f}% of absent items; "
                       f"{changed_off} of {sum(not fired[i] for i in ids)} not-fired items have a different prediction from plain.")
        out.append("")
    out.append("## Summary\n")
    out += summary
    open(os.path.join(R, "firing.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
