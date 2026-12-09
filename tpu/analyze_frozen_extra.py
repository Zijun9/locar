"""Tables of experiments/summary_tables.md §4–§7 that were computed ad hoc on the VM, recomputed from the per-item
files with the same conventions as tpu/analyze_summary.py (same-path plain, xfile first-id over the model's own
tf_eval buckets, all-item ES over the items with a block, analyze_scoreboard.ci3 paired bootstrap, seed 0; DN / GLA
picks composed by the Sol halves, fla-hub picks by md5 of the item id).
  §4 seeds (GDN 0/1/2, DN 0/1), §5 training tokens (GDN 2M/5M/10M), §6 RepoBench import-only harm, §7 boundary
  (m-a-p GLA, fla-hub GLA 1.3B, GDN 24-1 hybrid)
  python tpu/analyze_frozen_extra.py   ->  $RESULTS/frozen_extra.md
"""
import hashlib
import json
import os

import bench_metrics as BM
from analyze_fix import R, bucket, first, rows
from analyze_scoreboard import ci3, comp, fmt

md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2


def br(tag, n):
    return rows(os.path.join(R, "bench_fix", f"{tag}_vwbb_br_{n}.jsonl"))


def rb(name):
    p = os.path.join(R, "bench_fix", f"{name}.jsonl")
    if not os.path.exists(p):
        return {}
    d = {r["id"]: r for r in map(json.loads, open(p))}
    BM.score_rows(d, "repobench")
    return d


def cc_change(tag, plain, arm):
    """xfile first-id change and all-item ES change of `arm` vs `plain` on CCEval Python (items with a block)."""
    t = rows(os.path.join(R, "bench", f"{tag}_cceval_ctx_full.jsonl"))
    ids = [i for i in arm if i in plain and i in t and t[i].get("name")]
    xs = [i for i in ids if bucket(t[i]) == "ctx"]
    fi = lambda q, i: first(q[i]["pred"], t[i]["name"])
    return (len(xs), len(ids), ci3([fi(arm, i) - fi(plain, i) for i in xs]), ci3([arm[i]["es"] - plain[i]["es"] for i in ids]))


def main():
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    sol = lambda i: halves.get(i, md5(i))
    out = ["# Seeds, training tokens, import-only harm, boundary (recomputed; `tpu/analyze_frozen_extra.py`)\n"]
    gp, dp = br("gdn", "gdn_plain1chip"), br("deltanet", "deltanet_plain1chip")
    out += ["## Seeds (CCEval Python: xfile first-id change / all-item ES change vs same-path plain)\n",
            "| model | seed | n xfile / all | xfile first-id | all ES |", "|---|---|---|---|---|"]
    for s, n in (("0", "gdn_v3m_5L_10M"), ("1", "gdn_v3m_5L_s1_10M"), ("2", "gdn_v3m_5L_s2_10M")):
        a = br("gdn", n)
        if a:
            nx, na, f, e = cc_change("gdn", gp, a)
            out.append(f"| m-a-p GDN | {s} | {nx} / {na} | {fmt(f)} | {fmt(e)} |")
    for s, suf in (("0", "10M"), ("1", "s1_10M")):
        a = comp(br("deltanet", f"deltanet_v3m_5LA_{suf}"), br("deltanet", f"deltanet_v3m_5LB_{suf}"), sol)
        if a:
            nx, na, f, e = cc_change("deltanet", dp, a)
            out.append(f"| m-a-p DN (fold-clean) | {s} | {nx} / {na} | {fmt(f)} | {fmt(e)} |")
    out += ["\n## Training tokens (GDN, five layers, seed 0)\n", "| tokens | n xfile / all | xfile first-id | all ES |", "|---|---|---|---|"]
    for k in ("2M", "5M", "10M"):
        a = br("gdn", f"gdn_v3m_5L_{k}")
        if a:
            nx, na, f, e = cc_change("gdn", gp, a)
            out.append(f"| {k} | {nx} / {na} | {fmt(f)} | {fmt(e)} |")
    out += ["\n## Harm: RepoBench import-only (name reachable in-file through the imports)\n",
            "| model | n | first-id change | ES change |", "|---|---|---|---|"]
    imp = [("m-a-p GDN", rb("gdn_vwbb_br_gdn_plain1chip_rbimport"), rb("gdn_vwbb_br_gdn_v3m_5L_10M_rbimport")),
           ("m-a-p DN", rb("deltanet_vwbb_br_deltanet_plain1chip_rbimport"),
            comp(rb("deltanet_vwbb_br_deltanet_v3m_5LA_10M_rbimport"), rb("deltanet_vwbb_br_deltanet_v3m_5LB_10M_rbimport"), md5)),
           ("fla-hub DN 1.3B", rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_plain1chip_rbimport"),
            comp(rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh0_10M_rbimport"),
                 rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh1_10M_rbimport"), md5)),
           ("m-a-p GDN LoRA rank 64", rb("gdn_vwbb_br_gdn_plain1chip_rbimport"), rb("gdn_vwbb_br_gdn_lora64_5L_10M_rbimport"))]
    for nm, p, a in imp:
        ids = [i for i in a if i in p]
        if ids:
            out.append(f"| {nm} | {len(ids)} | {fmt(ci3([first(a[i]['pred'], p[i]['name']) - first(p[i]['pred'], p[i]['name']) for i in ids]))} | "
                       f"{fmt(ci3([a[i]['es'] - p[i]['es'] for i in ids]))} |")
    out += ["\n## Boundary (CCEval Python)\n", "| model | n xfile / all | xfile first-id | all ES |", "|---|---|---|---|"]
    bnd = [("m-a-p GLA", "gla", br("gla", "gla_plain1chip"),
            comp(br("gla", "gla_v3m_5LA_10M"), br("gla", "gla_v3m_5LB_10M"), sol)),
           ("fla-hub GLA 1.3B", "fh_gla_1.3b", br("fh_gla_1.3b", "fh_gla_1.3b_plain1chip"),
            comp(br("fh_gla_1.3b", "fh_gla_1.3b_v3m_5Lh0_10M"), br("fh_gla_1.3b", "fh_gla_1.3b_v3m_5Lh1_10M"), md5)),
           ("m-a-p GDN 24-1 hybrid", "gdn_h24", br("gdn_h24", "gdn_h24_plain1chip"), br("gdn_h24", "gdn_h24_v3m_5L_10M"))]
    for nm, tag, p, a in bnd:
        if p and a:
            nx, na, f, e = cc_change(tag, p, a)
            out.append(f"| {nm} | {nx} / {na} | {fmt(f)} | {fmt(e)} |")
    open(os.path.join(R, "frozen_extra.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
