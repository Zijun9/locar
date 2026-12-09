"""v3m learned read-out across models: change vs the same model's plain run through the same one-chip path (zero
branch), with the training-free read-out on the same items for reference, and the gap to the same group's Transformer.
CCEval 1857 (generation) and RepoBench rbxfile 344 (generation first-id / ES, teacher-forced prefix).
  python tpu/analyze_v3.py   ->  $RESULTS/v3_models.md
"""
import json
import hashlib
import os

import bench_metrics as BM
from analyze_fix import R, bucket, first, rows
from analyze_scoreboard import ci3, comp, fmt, fx

md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
MODELS = [("gdn", "m-a-p GDN", "transformer", "gdn_v3m_L17"),
          ("deltanet", "m-a-p DN", "transformer", "deltanet_v3m_L17"),
          ("fh_deltanet_1.3b", "fla-hub DN 1.3B", "fh_transformer_1.3b", "fh_deltanet_1.3b_v3m_L17")]


def rbload(name, tf=False):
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
    ro = {"gdn": fx("gdn_vwbb_vwbb0.5_cap2048"),
          "deltanet": comp(fx("deltanet_vwbb_vwbb0.5_pickA_cap2048"), fx("deltanet_vwbb_vwbb0.5_pickB_cap2048"), sol),
          "fh_deltanet_1.3b": comp(fx("fh_deltanet_1.3b_vwbb_retpick_h0"), fx("fh_deltanet_1.3b_vwbb_retpick_h1"), md5)}
    out = ["# v3m learned read-out (layer 17, 10M tokens) vs plain, same one-chip path; CCEval 1857 and RepoBench 344\n",
           "| model | ckpt | xfile first-id | plain → v3m | gap to T closed | xfile ES | infile ES | absent ES | all ES | "
           "training-free read-out xfile / all ES | RB first-id | RB prefix (TF) | RB ES |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag, nm, ttag, run in MODELS:
        tf = rows(os.path.join(R, "bench", f"{tag}_cceval_ctx_full.jsonl"))
        plain = rows(os.path.join(R, "bench_fix", f"{tag}_vwbb_br_{tag}_plain1chip.jsonl")) or \
            rows(os.path.join(R, "bench_fix", f"{tag}_vwbb_br_gdn_plain1chip.jsonl"))
        base_note = "1-chip"
        if not plain:
            plain = fx(f"{tag}_vwbb_plainpath"); base_note = "4-chip plainpath"
        T = rows(os.path.join(R, "bench", f"{ttag}_cceval_ctx_full.jsonl"))
        for ck in ("10M", "5M", "2M"):
            r = rows(os.path.join(R, "bench_fix", f"{tag}_vwbb_br_{run}_{ck}.jsonl"))
            if not r or not plain:
                continue
            ids = [i for i in r if i in plain and i in tf and tf[i].get("name")]
            fi = lambda q, i: first(q[i]["pred"], tf[i]["name"])
            xs = [i for i in ids if bucket(tf[i]) == "ctx"]
            d = lambda bk, f: fmt(ci3([f(r, i) - f(plain, i) for i in ids if bk == "all" or bucket(tf[i]) == bk]))
            es = lambda q, i: q[i]["es"]
            p0 = sum(fi(plain, i) for i in xs) / len(xs); p1 = sum(fi(r, i) for i in xs) / len(xs)
            tx = [i for i in xs if i in T]
            t0 = sum(first(T[i]["pred"], tf[i]["name"]) for i in tx) / max(1, len(tx))
            gap = f"{100 * (p1 - p0) / (t0 - p0):.0f}% (T {t0:.1f})" if t0 > p0 else "–"
            R_ = ro.get(tag, {})
            rs = [i for i in ids if i in R_]
            roc = (f"{fmt(ci3([fi(R_, i) - fi(plain, i) for i in rs if bucket(tf[i]) == 'ctx']))} / "
                   f"{fmt(ci3([R_[i]['es'] - plain[i]['es'] for i in rs]))}") if rs else "–"
            rbr, rbt = rbload(f"{tag}_vwbb_br_{run}_{ck}_rbxfile"), rbload(f"{tag}_vwbb_br_{run}_{ck}_rbxfile", True)
            rbp = rbload(f"{tag}_vwbb_br_{tag}_plain1chip_rbxfile") or rbload(f"{tag}_vwbb_rbxfile_plain")
            rbpt = rbload(f"{tag}_vwbb_br_{tag}_plain1chip_rbxfile", True) or rbload(f"{tag}_vwbb_rbxfile_plain", True)
            rb1 = fmt(ci3([first(rbr[i]["pred"], rbp[i]["name"]) - first(rbp[i]["pred"], rbp[i]["name"]) for i in rbp if i in rbr])) if rbr and rbp else "–"
            rb2 = fmt(ci3([100.0 * (rbt[i]["prefix"] - rbpt[i]["prefix"]) for i in rbpt if i in rbt])) if rbt and rbpt else "–"
            rb3 = fmt(ci3([rbr[i]["es"] - rbp[i]["es"] for i in rbp if i in rbr])) if rbr and rbp else "–"
            out.append(f"| {nm} ({base_note}) | {ck} | {d('ctx', fi)} | {p0:.1f} → {p1:.1f} | {gap} | {d('ctx', es)} | "
                       f"{d('infile', es)} | {d('absent', es)} | {d('all', es)} | {roc} | {rb1} | {rb2} | {rb3} |")
    open(os.path.join(R, "v3_models.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
