"""Rate-calibrated gate (pre-registered 2026-11-09 19:10): per head, the threshold lets a fraction f of the budgeted
entries pass, set at the first decode step from the prompt's own cos values. f in {0.15, 0.25, 0.4} by strict two-fold
(m-a-p: Sol halves, md5 outside the 363; fla-hub: md5 halves), picked by first-id over all items of the training half.
Compared with the same-path plain and with the fixed-tau (0.5) read-out; the adoption criterion is checked for GDN and
DeltaNet (difference to fixed tau: 95% CI includes 0 or is positive for xfile first-id and all-items ES).
  python tpu/analyze_rate_gate.py   ->  $RESULTS/rate_gate.md
"""
import hashlib
import json
import os

from analyze_fix import R, bucket, ci, first, rows

FS = ("0.15", "0.25", "0.4")


def lo(d):
    import random
    rng = random.Random(0)
    v = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
    return v[50]


def main():
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
    sol = lambda i: halves.get(i, md5(i))
    L = lambda t, s: rows(os.path.join(R, "bench_fix", f"{t}_vwbb_{s}.jsonl"))
    models = {
        "GDN": ("gdn", sol, {f: L("gdn", f"rate{f}") for f in FS}, L("gdn", "vwbb0.5_cap2048")),
        "DeltaNet": ("deltanet", sol, None, None),
        "fla-hub DeltaNet 1.3B": ("fh_deltanet_1.3b", md5, None, None)}
    out = ["# Rate-calibrated gate (f of the budgeted entries pass per head; CCEval 1857, uncapped; change vs same-path plain)\n"]
    verdict = {}
    for name, (t, half, runs, fixed) in models.items():
        if t == "deltanet":
            comp = lambda a, b, h=half: {i: (b[i] if h(i) == 0 else a[i]) for i in set(a) & set(b)}
            runs = {f: comp(L(t, f"pickA_rate{f}"), L(t, f"pickB_rate{f}")) for f in FS}
            fixed = comp(L(t, "vwbb0.5_pickA_cap2048"), L(t, "vwbb0.5_pickB_cap2048"))
        if t.startswith("fh_"):
            comp = lambda a, b: {i: (b[i] if md5(i) == 0 else a[i]) for i in set(a) & set(b)}
            runs = {f: comp(L(t, f"retpick_h0_rate{f}"), L(t, f"retpick_h1_rate{f}")) for f in FS}
            fixed = comp(L(t, "retpick_h0"), L(t, "retpick_h1"))
        if not all(runs.values()) or not fixed:
            out.append(f"## {name}: not finished\n"); continue
        tf = rows(os.path.join(R, "bench", f"{t}_cceval_ctx_full.jsonl"))
        pp = L(t, "plainpath")
        ids = [i for i in pp if i in tf and tf[i].get("name") and i in fixed and all(i in v for v in runs.values())]
        fi = lambda r, i: first(r[i]["pred"], tf[i]["name"])
        es = lambda r, i: r[i]["es"]
        use, picks = {}, []
        for h in (0, 1):
            train = [i for i in ids if half(i) != h]
            f = max(FS, key=lambda f: sum(fi(runs[f], i) for i in train))
            picks.append(f)
            for i in ids:
                if half(i) == h:
                    use[i] = runs[f][i]
        out.append(f"## {name} (n={len(ids)}; two-fold f {picks[0]} / {picks[1]})\n")
        out.append("| bucket | metric | plain | fixed tau 0.5 | " + " | ".join(f"f {f}" for f in FS) + " | two-fold f | two-fold − fixed |\n|---|---|---|---|" + "---|" * (len(FS) + 2))
        for bk in ("ctx", "infile", "absent", "all"):
            s = [i for i in ids if bk == "all" or bucket(tf[i]) == bk]
            for mname, fn in (("first-id", fi), ("ES", es)):
                cells = [ci([fn(fixed, i) - fn(pp, i) for i in s])] + [ci([fn(runs[f], i) - fn(pp, i) for i in s]) for f in FS]
                cells += [ci([fn(use, i) - fn(pp, i) for i in s]), ci([fn(use, i) - fn(fixed, i) for i in s])]
                out.append(f"| {bk} ({len(s)}) | {mname} | {sum(fn(pp, i) for i in s) / len(s):.1f} | " + " | ".join(cells) + " |")
        xf = [i for i in ids if bucket(tf[i]) == "ctx"]
        ok = lo([fi(use, i) - fi(fixed, i) for i in xf]) <= 0 <= 1e9 and True
        d1 = [fi(use, i) - fi(fixed, i) for i in xf]; d2 = [es(use, i) - es(fixed, i) for i in ids]
        import random
        def hi(d):
            rng = random.Random(0)
            v = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
            return v[1949]
        verdict[name] = hi(d1) >= 0 and hi(d2) >= 0
        out.append("")
    if "GDN" in verdict and "DeltaNet" in verdict:
        adopt = verdict["GDN"] and verdict["DeltaNet"]
        out.append(f"Adoption criterion (difference to fixed tau: CI includes 0 or is positive, xfile first-id and all ES, GDN and DeltaNet): "
                   f"GDN {'met' if verdict['GDN'] else 'not met'}, DeltaNet {'met' if verdict['DeltaNet'] else 'not met'} -> "
                   f"{'adopt the rate-calibrated gate as the general rule' if adopt else 'keep the fixed tau 0.5'}.\n")
    p = os.path.join(R, "rate_gate.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
