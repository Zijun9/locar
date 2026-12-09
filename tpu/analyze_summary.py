"""Main summary table for the learned read-out (v3m), recomputed from the per-item files. Rows = models; within each
group the Transformer references come from the same group only. CCEval (1857 items with a block; xfile 363) and
RepoBench (cross-file-only 344). Columns: plain, v3m (absolute), change [95% CI], T plain, matched T + LoRA, gap closed
against each, all-item ES change. Fold-clean composites as in analyze_v3_5l.py.
  python tpu/analyze_summary.py   ->  $RESULTS/summary_main.md
"""
import hashlib
import json
import os

import bench_metrics as BM
from analyze_fix import R, bucket, first, rows
from analyze_scoreboard import ci3, comp, fmt

md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2


def rb(name, tf=False):
    p = os.path.join(R, "bench_fix", f"{name}{'_tf' if tf else ''}.jsonl")
    if not os.path.exists(p):
        return {}
    d = {r["id"]: r for r in map(json.loads, open(p))}
    if not tf:
        BM.score_rows(d, "repobench")
    return d


def main():
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    sol = lambda i: halves.get(i, md5(i))
    br = lambda tag, n, mode="vwbb": rows(os.path.join(R, "bench_fix", f"{tag}_{mode}_br_{n}.jsonl"))
    bench = lambda n: rows(os.path.join(R, "bench", f"{n}.jsonl"))
    M = [  # name, tag, plain, v3m (run), T plain, T matched, RB plain, RB v3m, RB v3m tf, RB plain tf, RB T plain, RB T matched
        ("m-a-p GDN", "gdn", br("gdn", "gdn_plain1chip"), br("gdn", "gdn_v3m_5L_10M"),
         bench("transformer_cceval_ctx_full"), br("transformer", "transformer_lora5L_10M", "cad"),
         rb("gdn_vwbb_br_gdn_plain1chip_rbxfile"), rb("gdn_vwbb_br_gdn_v3m_5L_10M_rbxfile"),
         rb("gdn_vwbb_br_gdn_v3m_5L_10M_rbxfile", True), rb("gdn_vwbb_br_gdn_plain1chip_rbxfile", True),
         rb("transformer_cad_br_transformer_plain1chip_rbxfile"), rb("transformer_cad_br_transformer_lora5L_10M_rbxfile")),
        ("m-a-p DN", "deltanet", br("deltanet", "deltanet_plain1chip"),
         comp(br("deltanet", "deltanet_v3m_5LA_10M"), br("deltanet", "deltanet_v3m_5LB_10M"), sol),
         bench("transformer_cceval_ctx_full"), br("transformer", "transformer_lora5L_10M", "cad"),
         rb("deltanet_vwbb_br_deltanet_plain1chip_rbxfile"),
         comp(rb("deltanet_vwbb_br_deltanet_v3m_5LA_10M_rbxfile"), rb("deltanet_vwbb_br_deltanet_v3m_5LB_10M_rbxfile"), md5),
         comp(rb("deltanet_vwbb_br_deltanet_v3m_5LA_10M_rbxfile", True), rb("deltanet_vwbb_br_deltanet_v3m_5LB_10M_rbxfile", True), md5),
         rb("deltanet_vwbb_br_deltanet_plain1chip_rbxfile", True),
         rb("transformer_cad_br_transformer_plain1chip_rbxfile"), rb("transformer_cad_br_transformer_lora5L_10M_rbxfile")),
        ("fla-hub DN 1.3B", "fh_deltanet_1.3b", br("fh_deltanet_1.3b", "fh_deltanet_1.3b_plain1chip"),
         comp(br("fh_deltanet_1.3b", "fh_deltanet_1.3b_v3m_5Lh0_10M"), br("fh_deltanet_1.3b", "fh_deltanet_1.3b_v3m_5Lh1_10M"), md5),
         bench("fh_transformer_1.3b_cceval_ctx_full"), br("fh_transformer_1.3b", "fh_transformer_lora5L_10M", "cad"),
         rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_plain1chip_rbxfile"),
         comp(rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh0_10M_rbxfile"), rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh1_10M_rbxfile"), md5),
         comp(rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh0_10M_rbxfile", True), rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh1_10M_rbxfile", True), md5),
         rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_plain1chip_rbxfile", True),
         rb("fh_transformer_1.3b_cad_br_fh_transformer_1.3b_plain1chip_rbxfile"), rb("fh_transformer_1.3b_cad_br_fh_transformer_lora5L_10M_rbxfile")),
        ("fla-hub DN 2.7B (held out)", "fh_deltanet_2.7b", rows(os.path.join(R, "bench_fix", "fh_deltanet_2.7b_vwbb_plainpath.jsonl")),
         comp(br("fh_deltanet_2.7b", "fh_deltanet_2.7b_v3m_5Lh0_10M"), br("fh_deltanet_2.7b", "fh_deltanet_2.7b_v3m_5Lh1_10M"), md5),
         bench("fh_transformer_2.7b_cceval_ctx_full"), br("fh_transformer_2.7b", "fh_transformer_2.7b_lora5L_10M", "cad"),
         rb("fh_deltanet_2.7b_vwbb_rbxfile_plain"),
         comp(rb("fh_deltanet_2.7b_vwbb_br_fh_deltanet_2.7b_v3m_5Lh0_10M_rbxfile"), rb("fh_deltanet_2.7b_vwbb_br_fh_deltanet_2.7b_v3m_5Lh1_10M_rbxfile"), md5),
         comp(rb("fh_deltanet_2.7b_vwbb_br_fh_deltanet_2.7b_v3m_5Lh0_10M_rbxfile", True), rb("fh_deltanet_2.7b_vwbb_br_fh_deltanet_2.7b_v3m_5Lh1_10M_rbxfile", True), md5),
         rb("fh_deltanet_2.7b_vwbb_rbxfile_plain", True),
         rb("fh_transformer_2.7b_cad_br_fh_transformer_2.7b_plain1chip_rbxfile"), rb("fh_transformer_2.7b_cad_br_fh_transformer_2.7b_lora5L_10M_rbxfile")),
    ]
    cc = ["## CrossCodeEval Python (xfile first-id, 363 items; all ES over 1857)\n",
          "| model | plain | v3m | change [95% CI] | T plain | gap closed vs T plain | matched T + LoRA | gap closed vs matched (main) | all ES change |",
          "|---|---|---|---|---|---|---|---|---|"]
    rbt = ["\n## RepoBench Python, cross-file-only (344 items)\n",
           "| model | plain first-id | v3m first-id | change [95% CI] | prefix change (TF) | ES change | T plain first-id | matched T + LoRA first-id | gap closed (first-id) vs T plain / vs matched |",
           "|---|---|---|---|---|---|---|---|---|"]
    gap = lambda p0, p1, t: f"{100 * (p1 - p0) / (t - p0):.0f}%" if t is not None and t > p0 else "–"
    for nm, tag, pl, v, T0, TL, rp, rv, rvt, rpt, rT0, rTL in M:
        t = rows(os.path.join(R, "bench", f"{tag}_cceval_ctx_full.jsonl"))
        ids = [i for i in v if i in pl and i in t and t[i].get("name")]
        xs = [i for i in ids if bucket(t[i]) == "ctx"]
        if not xs:
            cc.append(f"| {nm} | not finished |" + " – |" * 7)
        else:
            acc = lambda q: (sum(first(q[i]["pred"], t[i]["name"]) for i in xs if i in q) / max(1, sum(1 for i in xs if i in q))) if q else None
            p0, p1, t0, t1 = acc(pl), acc(v), acc(T0), acc(TL)
            cc.append(f"| {nm} | {p0:.1f} | {p1:.1f} | {fmt(ci3([first(v[i]['pred'], t[i]['name']) - first(pl[i]['pred'], t[i]['name']) for i in xs]))} | "
                      f"{t0:.1f} | {gap(p0, p1, t0)} | {'–' if t1 is None else f'{t1:.1f}'} | {gap(p0, p1, t1)} | "
                      f"{fmt(ci3([v[i]['es'] - pl[i]['es'] for i in ids]))} |")
        rids = [i for i in rp if i in rv]
        if not rids:
            rbt.append(f"| {nm} | not finished |" + " – |" * 7); continue
        fa = lambda q: (sum(first(q[i]["pred"], rp[i]["name"]) for i in rids if i in q) / max(1, sum(1 for i in rids if i in q))) if q else None
        q0, q1, u0, u1 = fa(rp), fa(rv), fa(rT0), fa(rTL)
        pre = fmt(ci3([100.0 * (rvt[i]["prefix"] - rpt[i]["prefix"]) for i in rpt if i in rvt])) if rvt and rpt else "–"
        rbt.append(f"| {nm} | {q0:.1f} | {q1:.1f} | {fmt(ci3([first(rv[i]['pred'], rp[i]['name']) - first(rp[i]['pred'], rp[i]['name']) for i in rids]))} | "
                   f"{pre} | {fmt(ci3([rv[i]['es'] - rp[i]['es'] for i in rids]))} | {'–' if u0 is None else f'{u0:.1f}'} | "
                   f"{'–' if u1 is None else f'{u1:.1f}'} | {gap(q0, q1, u0)} / {gap(q0, q1, u1)} |")
    out = ["# v3m main table (recomputed from per-item files; within-group references only)\n"] + cc + rbt
    open(os.path.join(R, "summary_main.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
