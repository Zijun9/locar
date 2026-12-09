"""v3m on each model's five restore / read-out layers (fold-clean composite: items of one half use the run whose layers
were picked on the other half), and the held-out training-free read-out on fla-hub DN 2.7B. Change vs the same model's
plain run through the same path (one-chip zero branch for v3m; same-path plain for the read-out), paired bootstrap 95%
CI; gap to the same group's Transformer (T plain; for m-a-p also T + LoRA 50M).
  python tpu/analyze_v3_5l.py   ->  $RESULTS/v3_5l.md
"""
import hashlib
import json
import os

import bench_metrics as BM
from analyze_fix import R, bucket, first, rows
from analyze_scoreboard import ci3, comp, fmt, fx

md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2


def rb(name, tf=False):
    p = os.path.join(R, "bench_fix", f"{name}{'_tf' if tf else ''}.jsonl")
    if not os.path.exists(p):
        return {}
    d = {r["id"]: r for r in map(json.loads, open(p))}
    if not tf:
        BM.score_rows(d, "repobench")
    return d


def table(out, nm, tag, plain, run, tref, rbp=None, rbr=None, rbpt=None, rbrt=None):
    tf = rows(os.path.join(R, "bench", f"{tag}_cceval_ctx_full.jsonl"))
    ids = [i for i in run if i in plain and i in tf and tf[i].get("name")]
    if not ids:
        out.append(f"| {nm} | not finished |" + " – |" * 8); return
    fi = lambda q, i: first(q[i]["pred"], tf[i]["name"])
    xs = [i for i in ids if bucket(tf[i]) == "ctx"]
    d = lambda bk, f: fmt(ci3([f(run, i) - f(plain, i) for i in ids if bk == "all" or bucket(tf[i]) == bk]))
    es = lambda q, i: q[i]["es"]
    p0 = sum(fi(plain, i) for i in xs) / len(xs); p1 = sum(fi(run, i) for i in xs) / len(xs)
    gaps = []
    for lab, T in tref:
        tx = [i for i in xs if i in T]
        t0 = sum(first(T[i]["pred"], tf[i]["name"]) for i in tx) / max(1, len(tx))
        gaps.append(f"{lab} {t0:.1f}: {100 * (p1 - p0) / (t0 - p0):.0f}%" if t0 > p0 else f"{lab} {t0:.1f}: –")
    rbs = "–"
    if rbr and rbp:
        a = fmt(ci3([first(rbr[i]["pred"], rbp[i]["name"]) - first(rbp[i]["pred"], rbp[i]["name"]) for i in rbp if i in rbr]))
        e = fmt(ci3([rbr[i]["es"] - rbp[i]["es"] for i in rbp if i in rbr]))
        t = fmt(ci3([100.0 * (rbrt[i]["prefix"] - rbpt[i]["prefix"]) for i in rbpt if i in rbrt])) if rbrt and rbpt else "–"
        rbs = f"first-id {a}; prefix {t}; ES {e}"
    out.append(f"| {nm} | {len(ids)} | {d('ctx', fi)} | {p0:.1f} → {p1:.1f} | {'; '.join(gaps)} | {d('ctx', es)} | "
               f"{d('infile', es)} | {d('absent', es)} | {d('all', es)} | {rbs} |")


def main():
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    sol = lambda i: halves.get(i, md5(i))
    T = rows(os.path.join(R, "bench", "transformer_cceval_ctx_full.jsonl"))
    TL = rows(os.path.join(R, "bench_fix", "transformer_cad_br_transformer_lora_L17_50M.jsonl"))
    FT = rows(os.path.join(R, "bench", "fh_transformer_1.3b_cceval_ctx_full.jsonl"))
    F27 = rows(os.path.join(R, "bench", "fh_transformer_2.7b_cceval_ctx_full.jsonl"))
    br = lambda tag, n: rows(os.path.join(R, "bench_fix", f"{tag}_vwbb_br_{n}.jsonl"))
    out = ["# v3m on five layers (10M tokens, copy targets x10) and the held-out fla-hub DN 2.7B read-out\n",
           "| model / fix | n | xfile first-id | plain → fixed | gap to T closed | xfile ES | infile ES | absent ES | all ES | RepoBench xfile 344 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    table(out, "m-a-p GDN, v3m {10,17,18,20,21}", "gdn", br("gdn", "gdn_plain1chip"), br("gdn", "gdn_v3m_5L_10M"),
          [("T", T), ("T+LoRA 50M", TL)], rb("gdn_vwbb_br_gdn_plain1chip_rbxfile"), rb("gdn_vwbb_br_gdn_v3m_5L_10M_rbxfile"),
          rb("gdn_vwbb_br_gdn_plain1chip_rbxfile", True), rb("gdn_vwbb_br_gdn_v3m_5L_10M_rbxfile", True))
    A, B = br("deltanet", "deltanet_v3m_5LA_10M"), br("deltanet", "deltanet_v3m_5LB_10M")
    rA, rB = rb("deltanet_vwbb_br_deltanet_v3m_5LA_10M_rbxfile"), rb("deltanet_vwbb_br_deltanet_v3m_5LB_10M_rbxfile")
    tA, tB = rb("deltanet_vwbb_br_deltanet_v3m_5LA_10M_rbxfile", True), rb("deltanet_vwbb_br_deltanet_v3m_5LB_10M_rbxfile", True)
    table(out, "m-a-p DN, v3m restore sets (fold-clean)", "deltanet", br("deltanet", "deltanet_plain1chip"), comp(A, B, sol),
          [("T", T), ("T+LoRA 50M", TL)], rb("deltanet_vwbb_br_deltanet_plain1chip_rbxfile"), comp(rA, rB, md5),
          rb("deltanet_vwbb_br_deltanet_plain1chip_rbxfile", True), comp(tA, tB, md5))
    h0, h1 = br("fh_deltanet_1.3b", "fh_deltanet_1.3b_v3m_5Lh0_10M"), br("fh_deltanet_1.3b", "fh_deltanet_1.3b_v3m_5Lh1_10M")
    fhrun = comp(h0, h1, md5) if h0 else {i: v for i, v in h1.items() if md5(i) == 0}
    nm = "fla-hub DN 1.3B, v3m retention picks (fold-clean)" if h0 else "fla-hub DN 1.3B, v3m h1 pick (half-0 items only; h0 run pending)"
    r0, r1 = rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh0_10M_rbxfile"), rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh1_10M_rbxfile")
    t0, t1 = rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh0_10M_rbxfile", True), rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh1_10M_rbxfile", True)
    table(out, nm, "fh_deltanet_1.3b", br("fh_deltanet_1.3b", "fh_deltanet_1.3b_plain1chip"), fhrun, [("T", FT)],
          rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_plain1chip_rbxfile"), comp(r0, r1, md5) if r0 else {},
          rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_plain1chip_rbxfile", True), comp(t0, t1, md5) if t0 else {})
    g0, g1 = fx("fh_deltanet_2.7b_vwbb_retpick_h0"), fx("fh_deltanet_2.7b_vwbb_retpick_h1")
    table(out, "fla-hub DN 2.7B, training-free read-out (held out)", "fh_deltanet_2.7b", fx("fh_deltanet_2.7b_vwbb_plainpath"),
          comp(g0, g1, md5), [("T 2.7B", F27)])
    open(os.path.join(R, "v3_5l.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
