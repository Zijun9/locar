"""fla-hub DeltaNet 1.3B read-out with tau in {0.5, 0.6, 0.7} and budget m in {64, 32} (32 = half the total), layers
from the retention rule (items of md5 half h use the pick from the other half). The setting is chosen by strict two-fold
on md5 halves within fla-hub (picked by first-id over all items of one half, reported on the other, swapped, pooled).
Also the gate firing rate during the first identifier by bucket, against m-a-p DeltaNet (uncapped, tau 0.5), to test
whether the read-out over-fires on fla-hub.
  python tpu/analyze_flahub_twofold.py   ->  $RESULTS/p1_flahub_twofold.md
"""
import hashlib
import json
import os

from analyze_fix import R, bucket, ci, first, rows

CFG = [("0.5", "64", ""), ("0.6", "64", "_t0.6_m64"), ("0.6", "32", "_t0.6_m32"), ("0.7", "64", "_t0.7_m64"), ("0.7", "32", "_t0.7_m32")]


def raw(name):
    p = os.path.join(R, "bench_fix", f"{name}.jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def main():
    md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
    t = "fh_deltanet_1.3b"
    tf = rows(os.path.join(R, "bench", f"{t}_cceval_ctx_full.jsonl"))
    pp = rows(os.path.join(R, "bench_fix", f"{t}_vwbb_plainpath.jsonl"))
    runs, rawr = {}, {}
    for tau, m, sfx in CFG:
        h0, h1 = rows(os.path.join(R, "bench_fix", f"{t}_vwbb_retpick_h0{sfx}.jsonl")), rows(os.path.join(R, "bench_fix", f"{t}_vwbb_retpick_h1{sfx}.jsonl"))
        r0, r1 = raw(f"{t}_vwbb_retpick_h0{sfx}"), raw(f"{t}_vwbb_retpick_h1{sfx}")
        if h0 and h1:
            runs[(tau, m)] = {i: (h1[i] if md5(i) == 0 else h0[i]) for i in set(h0) & set(h1)}
            rawr[(tau, m)] = {i: (r1[i] if md5(i) == 0 else r0[i]) for i in set(r0) & set(r1)}
    out = ["# fla-hub DeltaNet 1.3B: tau and budget by strict two-fold within fla-hub (generation, CCEval Python)\n"]
    ids = [i for i in pp if i in tf and tf[i].get("name") and all(i in v for v in runs.values())]
    fi = lambda r, i: first(r[i]["pred"], tf[i]["name"])
    es = lambda r, i: r[i]["es"]
    out.append("Each setting on all items (change vs same-path plain):\n")
    out.append("| tau | m | xfile first-id | all first-id | all ES |\n|---|---|---|---|---|")
    xf = [i for i in ids if bucket(tf[i]) == "ctx"]
    for (tau, m), v in runs.items():
        out.append(f"| {tau} | {m} | {ci([fi(v, i) - fi(pp, i) for i in xf])} | {ci([fi(v, i) - fi(pp, i) for i in ids])} | {ci([es(v, i) - es(pp, i) for i in ids])} |")
    use, picks = {}, []
    for h in (0, 1):
        train = [i for i in ids if md5(i) != h]
        best = max(runs, key=lambda k: sum(fi(runs[k], i) for i in train))
        picks.append(best)
        for i in ids:
            if md5(i) == h:
                use[i] = runs[best][i]
    out.append(f"\nStrict two-fold: half 0 scored with {picks[0]}, half 1 with {picks[1]} (tau, m).\n")
    out.append("| bucket | n | metric | plain | two-fold − plain |\n|---|---|---|---|---|")
    for bk in ("ctx", "infile", "absent", "all"):
        s = [i for i in ids if bk == "all" or bucket(tf[i]) == bk]
        for mname, f in (("first-id", fi), ("ES", es)):
            out.append(f"| {bk} | {len(s)} | {mname} | {sum(f(pp, i) for i in s) / len(s):.1f} | {ci([f(use, i) - f(pp, i) for i in s])} |")
    # firing vs m-a-p DeltaNet
    dtf = rows(os.path.join(R, "bench", "deltanet_cceval_ctx_full.jsonl"))
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    A, B = raw("deltanet_vwbb_vwbb0.5_pickA_cap2048"), raw("deltanet_vwbb_vwbb0.5_pickB_cap2048")
    dn = {i: (B[i] if halves.get(i, md5(i)) == 0 else A[i]) for i in set(A) & set(B)}
    out.append("\nGate firing during the first identifier (items with at least one gated write / fired share of on layer-steps):\n")
    out.append("| bucket | m-a-p DeltaNet, tau 0.5 | " + " | ".join(f"fla-hub tau {k[0]} m {k[1]}" for k in rawr) + " |\n|---|---|" + "---|" * len(rawr))
    for bk in ("ctx", "infile", "absent", "all"):
        def fr(d, tfr):
            s = [i for i in d if i in tfr and tfr[i].get("name") and (bk == "all" or bucket(tfr[i]) == bk)]
            a = 100 * sum(d[i].get("vwb_fired", 0) > 0 for i in s) / max(1, len(s))
            b = 100 * sum(d[i].get("vwb_fired", 0) for i in s) / max(1e-9, sum(d[i].get("vwb_on", 0) for i in s))
            return f"{a:.0f}% / {b:.1f}%"
        out.append(f"| {bk} | {fr(dn, dtf)} | " + " | ".join(fr(v, tf) for v in rawr.values()) + " |")
    p = os.path.join(R, "p1_flahub_twofold.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
