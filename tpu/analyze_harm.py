"""GDN P1 (vwbb, tau 0.5, layers 10,17,18,20,21: the same set on both Sol halves, so fold-clean) harm checks on the
1857 CrossCodeEval Python items with a cross-file block. Change vs plain, paired bootstrap 95% CI over items.
1. Teacher-forced NLL of the whole gold line (gold used only for scoring): per-item mean per-token NLL, P1 with the
   first-identifier rule / at every token vs plain (gate never firing); share of tokens where a gate fires.
2. Stress test: P1 at every generated token (_stress_all) vs plain and vs the first-identifier-only run.
3. Irrelevant snippet: block from another repo (closest token length); plain and P1 on those prompts; buckets from
   the original prompt; gate firing rate vs the real block.
4. P1 gated by the plain model's top-1 log-prob at the last prompt token (< tau_p): tau_p by strict two-fold on Sol
   halves (md5 outside the 363), picked by first-id over the training half.
No cross-file block: the cache is empty and the correction is exactly 0 (test_harm.py: NLLs bit-identical to the run
without the P1 hook); fix_eval does not run such items.
  python tpu/analyze_harm.py   ->  $RESULTS/p1_harm_gdn.md
"""
import hashlib
import json
import os

import bench_metrics as BM
import random

from analyze_fix import R, bucket, ci, first, rows


def ci3(d, n=2000, seed=0):
    """ci() with three decimals (NLL differences in nats / token)."""
    rng = random.Random(seed)
    v = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return f"{sum(d) / len(d):+.3f} [{v[int(0.025 * n)]:+.3f}, {v[int(0.975 * n) - 1]:+.3f}]"

BK = ("ctx", "infile", "absent", "all")


def raw(name):
    p = os.path.join(R, "bench_fix", f"gdn_vwbb_{name}.jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def main():
    plain = rows(os.path.join(R, "bench", "gdn_cceval_ctx_full.jsonl"))
    ids0 = [l.strip() for l in open(os.path.join(R, "p1cad_ids", "sol1857.txt"))]
    ids0 = [i for i in ids0 if i in plain and "es" in plain[i] and plain[i].get("name")]
    fi = lambda r, i: first(r[i]["pred"], plain[i]["name"])
    es = lambda r, i: r[i]["es"]
    p1 = rows(os.path.join(R, "bench_fix", "gdn_vwbb_vwbb0.5.jsonl"))
    out = ["# GDN P1 harm checks (CrossCodeEval Python, items with a cross-file block)\n",
           "No cross-file block: cache empty, correction exactly 0; per-token NLLs bit-identical to the model without the "
           "P1 hook (test_harm.py). Such prompts are unchanged by construction.\n"]
    # 1
    lp, lf, la = raw("line_plain"), raw("line_first"), raw("line_all")
    out.append("## 1. Teacher-forced NLL of the gold line (nats / token)\n")
    if lp and lf and la:
        ids = [i for i in ids0 if i in lp and i in lf and i in la and lp[i]["nll"]]
        m = lambda r, i: sum(r[i]["nll"]) / len(r[i]["nll"])
        out.append("| bucket | n | plain | P1 first-identifier − plain | P1 every token − plain | gate fires (first / every) |\n"
                   "|---|---|---|---|---|---|")
        for bk in BK:
            s = [i for i in ids if bk == "all" or bucket(plain[i]) == bk]
            fr = lambda r: 100 * sum(sum(r[i]["fired"]) for i in s) / max(1, sum(len(r[i]["fired"]) for i in s))
            out.append(f"| {bk} | {len(s)} | {sum(m(lp, i) for i in s) / len(s):.3f} | "
                       f"{ci3([m(lf, i) - m(lp, i) for i in s])} | {ci3([m(la, i) - m(lp, i) for i in s])} | "
                       f"{fr(lf):.1f}% / {fr(la):.1f}% of tokens |")
        out.append("\n(CI cells are in nats / token.)\n")
    else:
        out.append("not finished\n")
    # 2
    st = rows(os.path.join(R, "bench_fix", "gdn_vwbb_stress_all.jsonl"))
    out.append("## 2. Stress test: P1 at every generated token\n")
    if st and p1:
        ids = [i for i in ids0 if i in st and i in p1]
        out.append("| bucket | n | metric | plain | every token − plain | first-identifier − plain | every − first |\n"
                   "|---|---|---|---|---|---|---|")
        for bk in BK:
            s = [i for i in ids if bk == "all" or bucket(plain[i]) == bk]
            for mname, f in (("first-id", fi), ("ES", es)):
                out.append(f"| {bk} | {len(s)} | {mname} | {sum(f(plain, i) for i in s) / len(s):.1f} | "
                           f"{ci([f(st, i) - f(plain, i) for i in s])} | {ci([f(p1, i) - f(plain, i) for i in s])} | "
                           f"{ci([f(st, i) - f(p1, i) for i in s])} |")
        out.append("")
    else:
        out.append("not finished\n")
    # 3
    sp, s1 = rows(os.path.join(R, "bench_fix", "gdn_vwbb_swap_plain.jsonl")), rows(os.path.join(R, "bench_fix", "gdn_vwbb_swap_p1.jsonl"))
    rs1, rs = raw("swap_p1"), raw("vwbb0.5s")
    out.append("## 3. Irrelevant snippet (block from another repo)\n")
    if sp and s1:
        ids = [i for i in ids0 if i in sp and i in s1]
        out.append("| bucket (original prompt) | n | metric | plain, real block | plain, other block | P1 − plain (other block) |\n"
                   "|---|---|---|---|---|---|")
        for bk in BK:
            s = [i for i in ids if bk == "all" or bucket(plain[i]) == bk]
            for mname, f in (("first-id", fi), ("ES", es)):
                out.append(f"| {bk} | {len(s)} | {mname} | {sum(f(plain, i) for i in s) / len(s):.1f} | "
                           f"{sum(f(sp, i) for i in s) / len(s):.1f} | {ci([f(s1, i) - f(sp, i) for i in s])} |")
        fire = lambda r, s: 100 * sum(r[i].get("vwb_fired", 0) > 0 for i in s) / max(1, len(s))
        out.append(f"\nItems where a gate fires during the first identifier: other block {fire(rs1, ids):.1f}%"
                   + (f", real block {fire(rs, [i for i in ids if i in rs]):.1f}%" if rs else "") + ".\n")
    else:
        out.append("not finished\n")
    # 4
    t1 = BM.load(os.path.join(R, "bench", "gdn_cceval_ctx_top1.jsonl"))
    feat = {i: r["top1_lp_call"] for i, r in t1.items() if "top1_lp_call" in r}
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    out.append("## 4. P1 gated by the plain top-1 log-prob < tau_p (strict two-fold on Sol halves)\n")
    if p1 and feat:
        ids = [i for i in ids0 if i in p1 and i in feat]
        half = {i: halves.get(i, int(hashlib.md5(i.encode()).hexdigest(), 16) % 2) for i in ids}
        taus = sorted(set(round(feat[i], 3) for i in ids))
        taus = [-1e9] + taus[:: max(1, len(taus) // 150)] + [1e9]
        use, picks = {}, []
        for h in (0, 1):
            train = [i for i in ids if half[i] != h]
            tp = max(taus, key=lambda t: sum(fi(p1 if feat[i] < t else plain, i) for i in train))
            picks.append(tp)
            for i in ids:
                if half[i] == h:
                    use[i] = p1 if feat[i] < tp else plain
        g = {i: use[i][i] for i in ids}
        out.append(f"tau_p per half {picks[0]:.3f} / {picks[1]:.3f}; P1 used on {100 * sum(use[i] is p1 for i in ids) / len(ids):.0f}% of items.\n")
        out.append("| bucket | n | metric | plain | ungated P1 − plain | gated P1 − plain | gated − ungated |\n|---|---|---|---|---|---|---|")
        for bk in BK:
            s = [i for i in ids if bk == "all" or bucket(plain[i]) == bk]
            for mname, f in (("first-id", fi), ("ES", es)):
                out.append(f"| {bk} | {len(s)} | {mname} | {sum(f(plain, i) for i in s) / len(s):.1f} | "
                           f"{ci([f(p1, i) - f(plain, i) for i in s])} | {ci([f(g, i) - f(plain, i) for i in s])} | "
                           f"{ci([f(g, i) - f(p1, i) for i in s])} |")
        out.append("")
    p = os.path.join(R, "p1_harm_gdn.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
