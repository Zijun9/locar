"""GDN P1 (vwbb, tau 0.5) checks, generation, CrossCodeEval Python, items with a cross-file block.
1. Like-for-like with the Transformer: absolute first-id / ES per bucket for T, T + CAD (alpha by strict two-fold over
   0.25 / 0.5, picked by first-id over all items), GDN, GDN + combo (Sol picks, pooled), GDN + vwbb0.5; gap closure
   (GDN + fix - GDN) / (T - GDN) with a paired bootstrap 95% CI.
2. How often the correction fires (rerun _vwbb0.5s with stats): share of items with at least one gated cached write
   while the first identifier is generated, and fired / on layer-steps, per bucket.
3. Random head budget (_vwbb0.5rand) vs the readout-share budget.
4. Fake-name control (_vwbb0.5fake; DIAGNOSTIC, uses the gold name to rename it in the cached block): first-id vs
   plain and the share of predictions whose first identifier is the renamed (fake) name.
  python tpu/analyze_p1_checks.py   ->  $RESULTS/p1_checks_gdn.md
"""
import hashlib
import os
import random
import re

from analyze_fix import R, bucket, ci, first, rows

BK = ("ctx", "infile", "absent", "all")


def pooled(t, mode):
    d = {}
    for sfx in ("_devpick", "_testpick"):
        d.update(rows(os.path.join(R, "bench_fix", f"{t}_{mode}{sfx}.jsonl")))
    return d


def main():
    out = ["# GDN P1 (vwbb, tau 0.5): Transformer comparison and checks (generation, CrossCodeEval Python)\n"]
    g_plain = rows(os.path.join(R, "bench", "gdn_cceval_ctx_full.jsonl"))
    t_plain = rows(os.path.join(R, "bench", "transformer_cceval_ctx_full.jsonl"))
    vwbb = rows(os.path.join(R, "bench_fix", "gdn_vwbb_vwbb0.5.jsonl"))
    combo = pooled("gdn", "combo")
    tc = {a: rows(os.path.join(R, "bench_fix", f"transformer_cad_a{a}.jsonl")) for a in ("0.25", "0.5")}
    ids = [i for i in combo if i in g_plain and "es" in g_plain[i] and g_plain[i].get("name") and i in t_plain
           and i in vwbb]
    fi = lambda r, i: first(r[i]["pred"], g_plain[i]["name"])
    es = lambda r, i: r[i]["es"]
    cols = {"T": t_plain}
    if all(tc.values()) and all(i in v for v in tc.values() for i in ids):
        half = {i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2 for i in ids}
        use = {}
        picks = []
        for fold in (0, 1):
            dev = [i for i in ids if half[i] == fold]
            a = max(tc, key=lambda a: sum(fi(tc[a], i) for i in dev))
            picks.append(a)
            for i in ids:
                if half[i] != fold:
                    use[i] = tc[a][i]
        cols[f"T + CAD (alpha {picks[0]} / {picks[1]})"] = use
    else:
        out.append("(T + CAD not finished)\n")
    cols.update({"GDN": g_plain, "GDN + combo": combo, "GDN + vwbb0.5": vwbb})
    out.append(f"## 1. Absolute scores on the {len(ids)} items covered by all runs\n")
    out.append("| bucket | n | metric | " + " | ".join(cols) + " | combo closes | vwbb closes |\n|---|---|---|" +
               "---|" * (len(cols) + 2))
    rng = random.Random(0)
    for bk in BK:
        s = [i for i in ids if bk == "all" or bucket(g_plain[i]) == bk]
        if not s:
            continue
        for mname, f in (("first-id", fi), ("ES", es)):
            vals = [sum(f(v, i) for i in s) / len(s) for v in cols.values()]
            closes = []
            for fx in (combo, vwbb):
                def ratio(smp):
                    gap = sum(f(t_plain, i) - f(g_plain, i) for i in smp)
                    return sum(f(fx, i) - f(g_plain, i) for i in smp) / gap if gap else float("nan")
                bs = sorted(ratio([rng.choice(s) for _ in s]) for _ in range(1000))
                bs = [b for b in bs if b == b]
                r = ratio(s)
                closes.append(f"{100 * r:.0f}% [{100 * bs[int(0.025 * len(bs))]:.0f}, {100 * bs[int(0.975 * len(bs)) - 1]:.0f}]"
                              if bs and r == r else "n/a")
            out.append(f"| {bk} | {len(s)} | {mname} | " + " | ".join(f"{v:.1f}" for v in vals) + " | " +
                       " | ".join(closes) + " |")
    out.append("\nGap closure = (GDN + fix - GDN) / (T - GDN) on the same items; where T - GDN is small or negative "
               "(infile / absent) the ratio is not meaningful.\n")
    vs = rows(os.path.join(R, "bench_fix", "gdn_vwbb_vwbb0.5s.jsonl"))
    rnd = rows(os.path.join(R, "bench_fix", "gdn_vwbb_vwbb0.5rand.jsonl"))
    fake = rows(os.path.join(R, "bench_fix", "gdn_vwbb_vwbb0.5fake.jsonl"))
    if vs:
        raw = {}
        for l in open(os.path.join(R, "bench_fix", "gdn_vwbb_vwbb0.5s.jsonl")):
            import json
            r = json.loads(l); raw[r["id"]] = r
        s_all = [i for i in ids if i in raw]
        same = sum(vs[i]["pred"] == vwbb[i]["pred"] for i in s_all)
        out.append(f"## 2. Firing (rerun with stats; identical predictions to the vwbb0.5 run on {same}/{len(s_all)} items)\n")
        out.append("| bucket | n | items with any gated write | fired / on layer-steps |\n|---|---|---|---|")
        for bk in BK:
            s = [i for i in s_all if bk == "all" or bucket(g_plain[i]) == bk]
            if s:
                anyf = 100 * sum(raw[i].get("vwb_fired", 0) > 0 for i in s) / len(s)
                fr = sum(raw[i].get("vwb_fired", 0) for i in s) / max(1e-9, sum(raw[i].get("vwb_on", 0) for i in s))
                out.append(f"| {bk} | {len(s)} | {anyf:.1f}% | {100 * fr:.1f}% |")
        out.append("")
    for name, d in (("3. Random head budget (same budget values, shuffled over layer x head)", rnd),
                    ("4. Fake-name control (DIAGNOSTIC: gold name renamed in the cached block only)", fake)):
        if not d:
            out.append(f"## {name}: not finished\n"); continue
        s_all = [i for i in ids if i in d]
        out.append(f"## {name}\n")
        out.append("| bucket | n | metric | readout budget vs plain | this vs plain | this - readout |\n|---|---|---|---|---|---|")
        for bk in BK:
            s = [i for i in s_all if bk == "all" or bucket(g_plain[i]) == bk]
            for mname, f in (("first-id", fi), ("ES", es)):
                if s:
                    out.append(f"| {bk} | {len(s)} | {mname} | {ci([f(vwbb, i) - f(g_plain, i) for i in s])} | "
                               f"{ci([f(d, i) - f(g_plain, i) for i in s])} | {ci([f(d, i) - f(vwbb, i) for i in s])} |")
        if d is fake:
            raw = {}
            import json
            for l in open(os.path.join(R, "bench_fix", "gdn_vwbb_vwbb0.5fake.jsonl")):
                r = json.loads(l); raw[r["id"]] = r
            s = [i for i in s_all if bucket(g_plain[i]) == "ctx" and raw.get(i, {}).get("fake")]
            fk = lambda r, i: first(r[i]["pred"], raw[i]["fake"])
            out.append(f"\nctx items with the name renamed (n={len(s)}): first identifier = the fake name in "
                       f"{sum(fk(fake, i) for i in s) / max(1, len(s)):.1f}% (fake cache), "
                       f"{sum(fk(vwbb, i) for i in s) / max(1, len(s)):.1f}% (real cache), "
                       f"{sum(fk(g_plain, i) for i in s) / max(1, len(s)):.1f}% (plain).\n")
        out.append("")
    p = os.path.join(R, "p1_checks_gdn.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
