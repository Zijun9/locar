"""Attention-branch pilot results (experiments/attention_branch_pilot.md). Every variant vs the plain model evaluated
through the same one-chip path (eval_branch.sh with a zero branch), paired bootstrap 95% CI; gap to the Transformer
(T plain from tf_eval, T + LoRA from eval_branch.sh) on the same items; the pre-registered pass rule.
  python tpu/analyze_branch.py   ->  $RESULTS/branch_pilot.md
"""
import json
import os

import bench_metrics as BM
from analyze_fix import R, bucket, first, rows
from analyze_scoreboard import ci3, fmt

VARIANTS = [("L17 branch", "gdn_L17_50M"), ("L23 branch", "gdn_L23_50M"), ("L3 branch", "gdn_L3_50M"),
            ("L14 branch", "gdn_L14_50M"), ("L17 LoRA", "gdn_lora_L17_50M"),
            ("L17 branch 10M", "gdn_L17_10M"), ("L17 branch 25M", "gdn_L17_25M"), ("L23 branch 25M", "gdn_L23_25M"),
            ("v2a L17 5M", "gdn_v2a_L17_5M"), ("v2b L17 5M", "gdn_v2b_L17_5M"), ("v2a L17 10M", "gdn_v2a_L17_10M"),
            ("v2b L17 10M", "gdn_v2b_L17_10M"), ("v2a L17 25M", "gdn_v2a_L17_25M"), ("v2b L17 25M", "gdn_v2b_L17_25M"),
            ("v2a L17 50M", "gdn_v2a_L17_50M"), ("v2b L17 50M", "gdn_v2b_L17_50M")] + \
    [(f"{v} {ck}", f"gdn_{v.replace(' ', '_')}_{ck}") for v in ("v3m L17", "v3m 5L", "v3 5L") for ck in ("2M", "5M", "10M")]


def cc(name, tag="gdn", mode="vwbb"):
    return rows(os.path.join(R, "bench_fix", f"{tag}_{mode}_br_{name}.jsonl"))


def rb(name, tf=False, tag="gdn", mode="vwbb"):
    p = os.path.join(R, "bench_fix", f"{tag}_{mode}_br_{name}_rbxfile{'_tf' if tf else ''}.jsonl")
    if not os.path.exists(p):
        return {}
    d = {r["id"]: r for r in map(json.loads, open(p))}
    if not tf:
        BM.score_rows(d, "repobench")
    return d


def main():
    tf = rows(os.path.join(R, "bench", "gdn_cceval_ctx_full.jsonl"))
    plain = cc("gdn_plain1chip")
    Tp = rows(os.path.join(R, "bench", "transformer_cceval_ctx_full.jsonl"))
    Tl = cc("transformer_lora_L17_50M", "transformer", "cad")
    ids = [i for i in plain if i in tf and tf[i].get("name")]
    fi = lambda r, i: first(r[i]["pred"], tf[i]["name"])
    out = ["# Attention-branch pilot, GDN 1.3B (CCEval 1857 generation; change vs plain GDN, same one-chip path)\n"]
    xs = [i for i in ids if bucket(tf[i]) == "ctx"]
    pl_x = sum(fi(plain, i) for i in xs) / len(xs)
    tp_x = sum(first(Tp[i]["pred"], tf[i]["name"]) for i in xs if i in Tp) / max(1, sum(1 for i in xs if i in Tp))
    line = f"plain GDN xfile first-id {pl_x:.1f}; T plain {tp_x:.1f}"
    tl_x = None
    if Tl:
        tl_x = sum(fi(Tl, i) for i in xs if i in Tl) / max(1, sum(1 for i in xs if i in Tl))
        line += f"; T + LoRA L17 {tl_x:.1f}"
    out.append(line + "\n")
    out.append("| variant | xfile first-id | abs | gap closed vs T+LoRA | xfile ES | infile ES | absent ES | all ES | RB first-id | RB prefix (TF) | RB ES |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    rbp, rbpt = rb("gdn_plain1chip"), rb("gdn_plain1chip", True)
    res = {}
    for lab, nm in VARIANTS:
        r = cc(nm)
        if not r:
            out.append(f"| {lab} | not run |" + " – |" * 9); continue
        s = [i for i in ids if i in r]
        d = lambda bk, f: ci3([f(r, i) - f(plain, i) for i in s if bk == "all" or bucket(tf[i]) == bk])
        es = lambda q, i: q[i]["es"]
        cx = d("ctx", fi)
        ab = sum(fi(r, i) for i in xs if i in r) / len(xs)
        gc = f"{100 * (ab - pl_x) / (tl_x - pl_x):.0f}%" if tl_x and tl_x > pl_x else "–"
        g, gt = rb(nm), rb(nm, True)
        rbf = ci3([first(g[i]["pred"], rbp[i]["name"]) - first(rbp[i]["pred"], rbp[i]["name"]) for i in rbp if i in g]) if g and rbp else None
        rbe = ci3([g[i]["es"] - rbp[i]["es"] for i in rbp if i in g]) if g and rbp else None
        rbt = ci3([100.0 * (gt[i]["prefix"] - rbpt[i]["prefix"]) for i in rbpt if i in gt]) if gt and rbpt else None
        res[lab] = r
        out.append(f"| {lab} | {fmt(cx)} | {ab:.1f} | {gc} | {fmt(d('ctx', es))} | {fmt(d('infile', es))} | {fmt(d('absent', es))} | "
                   f"{fmt(d('all', es))} | {fmt(rbf)} | {fmt(rbt)} | {fmt(rbe)} |")
    # pre-registered comparisons
    out.append("\nPre-registered differences (xfile first-id, L17 branch minus ...):\n")
    if "L17 branch" in res:
        a = res["L17 branch"]
        for lab in ("L23 branch", "L3 branch", "L14 branch", "L17 LoRA"):
            if lab in res:
                b = res[lab]
                out.append(f"- {lab}: {fmt(ci3([fi(a, i) - fi(b, i) for i in xs if i in a and i in b]))}")
    open(os.path.join(R, "branch_pilot.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
