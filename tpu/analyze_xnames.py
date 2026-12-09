"""xfile-names v1 results (experiments/xfile_names_v1_eval.md). All runs through fix_eval (vwbb, tau 2 = plain).
  - gap table: each m-a-p model minus T (with the cross-file part), teacher-forced prefix and generation first-id,
    overall and by category x distance bin; with-block minus without-block per model
  - v3m: GDN, DN (picks A/B composed by md5 of the item id), fla-hub DN (h0/h1 by md5), vs the same-path plain, with
    the gap to the group's T plain closed
Paired bootstrap 95% CI over items.
  python tpu/analyze_xnames.py   ->  $RESULTS/xnames.md
"""
import hashlib
import json
import os
import re

import numpy as np

from analyze_scoreboard import fmt


def ci3(d, n=2000, seed=0):
    """paired bootstrap 95% CI of the mean (numpy; same resampling scheme as analyze_scoreboard.ci3)"""
    a = np.sort(np.asarray(d, dtype=float))   # order-independent (item lists come from sets)
    if a.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = a[rng.integers(0, a.size, size=(n, a.size))].mean(1)
    m.sort()
    return float(a.mean()), float(m[int(0.025 * n)]), float(m[int(0.975 * n) - 1])

R = os.environ.get("RESULTS", "results_tpu")
XN = os.environ.get("XNAMES", os.path.expanduser("~/xfile_bench/out/xfile_names_v1.jsonl"))
md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
CATS = ["method_call", "attribute", "constant", "keyword_argument", "class_name", "function_call"]


def load(tag, name, tf=False):
    p = os.path.join(R, "bench_fix", f"{tag}_vwbb_xn_{name}{'_tf' if tf else ''}.jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def fid(r):
    m = re.match(r"\s*(\w+)", r.get("pred") or "")
    return 100.0 * (m is not None and m.group(1) == r["name"])


def pre(r):
    return 100.0 * bool(r["prefix"])


def comp(a, b):
    return {i: (b[i] if md5(i) == 0 else a[i]) for i in set(a) & set(b)} if a and b else {}


def main():
    meta = {r["id"]: r for r in map(json.loads, open(XN))}
    bins = sorted({r["distance_bin"] for r in meta.values()}, key=lambda s: {"<800": 0, "800-1299": 1, ">=1300": 2}.get(s, 9))
    out = ["# xfile-names v1 (3852 items; Feiyang's benchmark, rebuilt and checked; fix_eval same path)\n"]
    models = [("transformer", "T"), ("gla", "GLA"), ("deltanet", "DN"), ("gdn", "GDN"), ("gdn_h3", "GDN 3-1"),
              ("gdn_h6", "GDN 6-1"), ("gdn_h12", "GDN 12-1"), ("gdn_h24", "GDN 24-1")]
    G = {t: load(t, f"{t}_plain") for t, _ in models}
    TF = {t: load(t, f"{t}_plain", True) for t, _ in models}
    N = {t: load(t, f"{t}_noctx", True) for t, _ in models}
    out.append("## m-a-p group: absolute and gap to T (with the cross-file part)\n")
    out.append("| model | n | prefix | − T [95% CI] | first-id | − T [95% CI] | prefix without block | with − without block |")
    out.append("|---|---|---|---|---|---|---|---|")
    T, Tg = TF["transformer"], G["transformer"]
    for t, nm in models:
        if not TF[t]:
            out.append(f"| {nm} | not run |" + " – |" * 6); continue
        ids = [i for i in TF[t] if i in T]
        gi = [i for i in G[t] if i in Tg]
        ni = [i for i in TF[t] if i in N[t]]
        out.append(f"| {nm} | {len(ids)} | {sum(pre(TF[t][i]) for i in ids) / len(ids):.1f} | "
                   f"{fmt(ci3([pre(TF[t][i]) - pre(T[i]) for i in ids])) if t != 'transformer' else '–'} | "
                   f"{(sum(fid(G[t][i]) for i in gi) / len(gi)) if gi else float('nan'):.1f} | "
                   f"{fmt(ci3([fid(G[t][i]) - fid(Tg[i]) for i in gi])) if gi and t != 'transformer' else '–'} | "
                   f"{(sum(pre(N[t][i]) for i in ni) / len(ni)) if ni else float('nan'):.1f} | "
                   f"{fmt(ci3([pre(TF[t][i]) - pre(N[t][i]) for i in ni])) if ni else '–'} |")
    out.append("\n## Gap to T by distance bin (all models): prefix − T / first-id − T, paired 95% CI\n")
    out.append("| model | " + " | ".join(bins) + " |\n|---|" + "---|" * len(bins))
    for t, nm in models[1:]:
        if not TF[t]:
            continue
        cells = []
        for b in bins:
            s = [i for i in TF[t] if i in T and meta[i]["distance_bin"] == b]
            g = [i for i in G[t] if i in Tg and meta[i]["distance_bin"] == b]
            cells.append(f"{fmt(ci3([pre(TF[t][i]) - pre(T[i]) for i in s]))} / {fmt(ci3([fid(G[t][i]) - fid(Tg[i]) for i in g]))}")
        out.append(f"| {nm} | " + " | ".join(cells) + " |")
    out.append("\n## Without the cross-file part: teacher-forced prefix / generation first-id by category × distance bin\n")
    out.append("Guessable categories show high scores here; the gap analysis then also uses with − without block.\n")
    for t, nm in models:
        NG = load(t, f"{t}_noctx")
        if not N[t]:
            continue
        out.append(f"### {nm}, no block\n")
        out.append("| category | " + " | ".join(bins) + " | all |\n|---|" + "---|" * (len(bins) + 1))
        for c in CATS + [None]:
            cells = []
            for b in bins + [None]:
                s = [i for i in N[t] if (c is None or meta[i]["category"] == c) and (b is None or meta[i]["distance_bin"] == b)]
                g = [i for i in NG if (c is None or meta[i]["category"] == c) and (b is None or meta[i]["distance_bin"] == b)]
                cells.append(f"{sum(pre(N[t][i]) for i in s) / max(1, len(s)):.1f} / {sum(fid(NG[i]) for i in g) / max(1, len(g)):.1f}")
            out.append(f"| {c or 'all'} | " + " | ".join(cells) + " |")
        out.append("")
    for t, nm in models[1:4]:
        if not TF[t] or not T:
            continue
        out.append(f"\n### {nm} − T, teacher-forced prefix, by category × distance bin\n")
        out.append("| category | " + " | ".join(bins) + " |\n|---|" + "---|" * len(bins))
        for c in CATS:
            cells = []
            for b in bins:
                s = [i for i in TF[t] if i in T and meta[i]["category"] == c and meta[i]["distance_bin"] == b]
                cells.append(fmt(ci3([pre(TF[t][i]) - pre(T[i]) for i in s])) if s else "–")
            out.append(f"| {c} | " + " | ".join(cells) + " |")
        cells = []
        for b in bins:
            s = [i for i in TF[t] if i in T and meta[i]["distance_bin"] == b]
            cells.append(fmt(ci3([pre(TF[t][i]) - pre(T[i]) for i in s])) if s else "–")
        out.append("| all | " + " | ".join(cells) + " |")
    out.append("\n## v3m (no retraining, Python-picked layers) vs the same-path plain\n")
    out.append("| model | n | prefix plain → v3m | change [95% CI] | first-id plain → v3m | change [95% CI] | closed vs T plain (first-id) | closed vs matched T + LoRA (first-id) |")
    out.append("|---|---|---|---|---|---|---|---|")
    LR = {"gdn": load("transformer", "transformer_lora5L"), "deltanet": load("transformer", "transformer_lora5L"),
          "fh_deltanet_1.3b": load("fh_transformer_1.3b", "fh_transformer_lora5L")}
    LRt = {"gdn": load("transformer", "transformer_lora5L", True), "deltanet": load("transformer", "transformer_lora5L", True),
           "fh_deltanet_1.3b": load("fh_transformer_1.3b", "fh_transformer_lora5L", True)}
    pc = []
    fhT, fhTg = load("fh_transformer_1.3b", "fh_transformer_1.3b_plain", True), load("fh_transformer_1.3b", "fh_transformer_1.3b_plain")
    fh2T, fh2Tg = load("fh_transformer_2.7b", "fh_transformer_2.7b_plain", True), load("fh_transformer_2.7b", "fh_transformer_2.7b_plain")
    TTt = {"gdn": T, "deltanet": T, "fh_deltanet_1.3b": fhT, "fh_deltanet_2.7b": fh2T, "gdn_s1": T, "gdn_s2": T, "gla": T}
    TTt["deltanet_s1"] = T
    for k in ("gdn_s1", "gdn_s2", "gla", "deltanet_s1"):
        LR[k], LRt[k] = LR["gdn"], LRt["gdn"]
    LR["fh_deltanet_2.7b"] = load("fh_transformer_2.7b", "fh_transformer_2.7b_lora5L")
    LRt["fh_deltanet_2.7b"] = load("fh_transformer_2.7b", "fh_transformer_2.7b_lora5L", True)
    V = [("m-a-p GDN", "gdn", load("gdn", "gdn_plain"), load("gdn", "gdn_plain", True), load("gdn", "gdn_v3m"), load("gdn", "gdn_v3m", True), Tg),
         ("m-a-p DN", "deltanet", load("deltanet", "deltanet_plain"), load("deltanet", "deltanet_plain", True),
          comp(load("deltanet", "deltanet_v3mA"), load("deltanet", "deltanet_v3mB")),
          comp(load("deltanet", "deltanet_v3mA", True), load("deltanet", "deltanet_v3mB", True)), Tg),
         ("fla-hub DN 1.3B", "fh_deltanet_1.3b", load("fh_deltanet_1.3b", "fh_deltanet_1.3b_plain"), load("fh_deltanet_1.3b", "fh_deltanet_1.3b_plain", True),
          comp(load("fh_deltanet_1.3b", "fh_deltanet_1.3b_v3mh0"), load("fh_deltanet_1.3b", "fh_deltanet_1.3b_v3mh1")),
          comp(load("fh_deltanet_1.3b", "fh_deltanet_1.3b_v3mh0", True), load("fh_deltanet_1.3b", "fh_deltanet_1.3b_v3mh1", True)), fhTg),
         ("fla-hub DN 2.7B", "fh_deltanet_2.7b", load("fh_deltanet_2.7b", "fh_deltanet_2.7b_plain"), load("fh_deltanet_2.7b", "fh_deltanet_2.7b_plain", True),
          comp(load("fh_deltanet_2.7b", "fh_deltanet_2.7b_v3mh0"), load("fh_deltanet_2.7b", "fh_deltanet_2.7b_v3mh1")),
          comp(load("fh_deltanet_2.7b", "fh_deltanet_2.7b_v3mh0", True), load("fh_deltanet_2.7b", "fh_deltanet_2.7b_v3mh1", True)), fh2Tg),
         ("m-a-p GDN seed 1", "gdn_s1", load("gdn", "gdn_plain"), load("gdn", "gdn_plain", True), load("gdn", "gdn_v3m_s1"), load("gdn", "gdn_v3m_s1", True), Tg),
         ("m-a-p GDN seed 2", "gdn_s2", load("gdn", "gdn_plain"), load("gdn", "gdn_plain", True), load("gdn", "gdn_v3m_s2"), load("gdn", "gdn_v3m_s2", True), Tg),
         ("m-a-p DN seed 1", "deltanet_s1", load("deltanet", "deltanet_plain"), load("deltanet", "deltanet_plain", True),
          comp(load("deltanet", "deltanet_v3mA_s1"), load("deltanet", "deltanet_v3mB_s1")),
          comp(load("deltanet", "deltanet_v3mA_s1", True), load("deltanet", "deltanet_v3mB_s1", True)), Tg),
         ("m-a-p GLA", "gla", load("gla", "gla_plain"), load("gla", "gla_plain", True),
          comp(load("gla", "gla_v3mA"), load("gla", "gla_v3mB")), comp(load("gla", "gla_v3mA", True), load("gla", "gla_v3mB", True)), Tg)]
    for nm, t, pg, pt, vg, vt, TT in V:
        if not (pg and vg):
            out.append(f"| {nm} | not finished |" + " – |" * 6); continue
        gi = [i for i in vg if i in pg]
        ti = [i for i in vt if i in pt]
        a0, a1 = sum(fid(pg[i]) for i in gi) / len(gi), sum(fid(vg[i]) for i in gi) / len(gi)
        tg = [i for i in gi if i in TT]
        t0 = sum(fid(TT[i]) for i in tg) / len(tg) if tg else None
        closed = f"{100 * (a1 - a0) / (t0 - a0):.0f}% (T {t0:.1f})" if t0 is not None and t0 > a0 else "–"
        lg = [i for i in gi if i in LR[t]]
        l0 = sum(fid(LR[t][i]) for i in lg) / len(lg) if lg else None
        closed_m = f"{100 * (a1 - a0) / (l0 - a0):.0f}% (T + LoRA {l0:.1f}, n {len(lg)})" if l0 is not None and l0 > a0 else "not run"
        out.append(f"| {nm} | {len(gi)} | {sum(pre(pt[i]) for i in ti) / max(1, len(ti)):.1f} → {sum(pre(vt[i]) for i in ti) / max(1, len(ti)):.1f} | "
                   f"{fmt(ci3([pre(vt[i]) - pre(pt[i]) for i in ti])) if ti else '–'} | {a0:.1f} → {a1:.1f} | "
                   f"{fmt(ci3([fid(vg[i]) - fid(pg[i]) for i in gi]))} | {closed} | {closed_m} |")
        if not ti:
            pc.append(f"| {nm} | teacher-forced not finished | | | |"); continue
        p0, p1 = sum(pre(pt[i]) for i in ti) / len(ti), sum(pre(vt[i]) for i in ti) / len(ti)
        def cl(ref):
            r = [i for i in ti if i in ref]
            if not r:
                return "not run"
            q0 = sum(pre(ref[i]) for i in r) / len(r)
            return f"{100 * (p1 - p0) / (q0 - p0):.0f}% ({q0:.1f})" if q0 > p0 else f"(ref {q0:.1f} ≤ plain)"
        pc.append(f"| {nm} | {len(ti)} | {p0:.1f} → {p1:.1f} | {cl(TTt[t])} | {cl(LRt[t])} |")
    out.append("\nSame, teacher-forced prefix: gap closed vs T plain / vs matched T + LoRA (reference prefix in brackets)\n")
    out.append("| model | n | prefix plain → v3m | closed vs T plain | closed vs matched T + LoRA |\n|---|---|---|---|---|")
    out += pc
    out.append("\nfla-hub group, gap to its T (plain): prefix / first-id\n")
    fhD, fhDg = load("fh_deltanet_1.3b", "fh_deltanet_1.3b_plain", True), load("fh_deltanet_1.3b", "fh_deltanet_1.3b_plain")
    if fhD and fhT:
        a = [i for i in fhD if i in fhT]; b = [i for i in fhDg if i in fhTg]
        out.append(f"- fla-hub T: prefix {sum(pre(fhT[i]) for i in a) / len(a):.1f}, first-id {sum(fid(fhTg[i]) for i in b) / len(b):.1f}; "
                   f"fla-hub DN: prefix {sum(pre(fhD[i]) for i in a) / len(a):.1f} (− T {fmt(ci3([pre(fhD[i]) - pre(fhT[i]) for i in a]))}), "
                   f"first-id {sum(fid(fhDg[i]) for i in b) / len(b):.1f} (− T {fmt(ci3([fid(fhDg[i]) - fid(fhTg[i]) for i in b]))}); n {len(a)}")
    f2D, f2Dg = load("fh_deltanet_2.7b", "fh_deltanet_2.7b_plain", True), load("fh_deltanet_2.7b", "fh_deltanet_2.7b_plain")
    b = [i for i in f2Dg if i in fh2Tg]
    if b:
        a_ = [i for i in f2D if i in fh2T]
        out.append(f"- fla-hub 2.7B: T first-id {sum(fid(fh2Tg[i]) for i in b) / len(b):.1f}, DN first-id {sum(fid(f2Dg[i]) for i in b) / len(b):.1f} "
                   f"(− T {fmt(ci3([fid(f2Dg[i]) - fid(fh2Tg[i]) for i in b]))}); prefix "
                   + (f"T {sum(pre(fh2T[i]) for i in a_) / len(a_):.1f}, DN {sum(pre(f2D[i]) for i in a_) / len(a_):.1f} "
                      f"(− T {fmt(ci3([pre(f2D[i]) - pre(fh2T[i]) for i in a_]))})" if a_ else "T teacher-forced not finished"))
    out.append("\n### v3m − plain, generation first-id by category × distance bin\n")
    for nm, t, pg, pt, vg, vt, TT in V:
        if not (pg and vg):
            continue
        out.append(f"#### {nm}\n")
        out.append("| category | " + " | ".join(bins) + " | all |\n|---|" + "---|" * (len(bins) + 1))
        for c in CATS + [None]:
            cells = []
            for b in bins + [None]:
                s = [i for i in vg if i in pg and (c is None or meta[i]["category"] == c) and (b is None or meta[i]["distance_bin"] == b)]
                cells.append(fmt(ci3([fid(vg[i]) - fid(pg[i]) for i in s])) if s else "–")
            out.append(f"| {c or 'all'} | " + " | ".join(cells) + " |")
        out.append("")
    open(os.path.join(R, "xnames.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
