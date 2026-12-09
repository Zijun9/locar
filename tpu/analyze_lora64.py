"""LoRA rank 64 (picked layers) vs v3m on every CCEval Python bucket (experiments/v3m_extensions.md §7), from existing
per-item rows; RepoBench import-only 1147 when the LoRA-64 run exists; random-layer LoRA-64 (§6) when it exists.
Each arm vs the same-path plain (fix_eval vwbb tau 2, one chip); paired bootstrap 95% CI over items.
  python tpu/analyze_lora64.py   ->  $RESULTS/lora64.md
"""
import os

from analyze_fix import R, rows, bucket, first
from analyze_xnames import ci3
from analyze_scoreboard import fmt
import bench_metrics as BM


def main():
    t = rows(f"{R}/bench/gdn_cceval_ctx_full.jsonl")
    F = lambda f: rows(f"{R}/bench_fix/{f}.jsonl") if os.path.exists(f"{R}/bench_fix/{f}.jsonl") else {}
    P, L, V, LR = F("gdn_vwbb_br_gdn_plain1chip"), F("gdn_vwbb_br_gdn_lora64_5L_10M"), F("gdn_vwbb_br_gdn_v3m_5L_10M"), \
        F("gdn_vwbb_br_gdn_lora64_rand5_10M")
    ids = [i for i in P if i in L and i in V and i in t and t[i].get("name")]
    fi = lambda q, i: first(q[i]["pred"], t[i]["name"])
    out = ["# LoRA rank 64 vs v3m (GDN, CCEval Python, same path; `experiments/v3m_extensions.md` §6–7)\n",
           "| bucket | n | arm | first-id change | ES change | predictions changed | v3m − LoRA-64 first-id | v3m − LoRA-64 ES |",
           "|---|---|---|---|---|---|---|---|"]
    B = [("xfile", "ctx"), ("infile", "infile"), ("absent", "absent"), ("all", None)]
    for lab, b in B:
        s = [i for i in ids if b is None or bucket(t[i]) == b]
        for nm, A in (("LoRA-64", L), ("v3m", V)):
            ch = sum(A[i]["pred"] != P[i]["pred"] for i in s)
            extra = (f"{fmt(ci3([fi(V, i) - fi(L, i) for i in s]))} | {fmt(ci3([V[i]['es'] - L[i]['es'] for i in s]))}"
                     if nm == "v3m" else " | ")
            out.append(f"| {lab} | {len(s)} | {nm} | {fmt(ci3([fi(A, i) - fi(P, i) for i in s]))} | "
                       f"{fmt(ci3([A[i]['es'] - P[i]['es'] for i in s]))} | {ch} ({100 * ch / len(s):.0f}%) | {extra} |")
    if LR:
        s = [i for i in ids if i in LR and bucket(t[i]) == "ctx"]
        a = [i for i in ids if i in LR]
        out.append(f"\n## Random-layer LoRA-64 {{8,9,14,16,23}} (n xfile {len(s)}, all {len(a)})\n")
        out.append(f"- xfile first-id change vs plain: {fmt(ci3([fi(LR, i) - fi(P, i) for i in s]))}; all ES: "
                   f"{fmt(ci3([LR[i]['es'] - P[i]['es'] for i in a]))}")
        out.append(f"- picked LoRA-64 − random LoRA-64 (xfile first-id): {fmt(ci3([fi(L, i) - fi(LR, i) for i in s]))}")
        out.append(f"- v3m − random LoRA-64 (xfile first-id): {fmt(ci3([fi(V, i) - fi(LR, i) for i in s]))}")
    else:
        out.append("\nRandom-layer LoRA-64: not run yet.")
    G = lambda f: BM.score_rows(BM.load(f"{R}/bench_fix/{f}.jsonl"), "repobench") if os.path.exists(f"{R}/bench_fix/{f}.jsonl") else {}
    ip, iv, il = G("gdn_vwbb_br_gdn_plain1chip_rbimport"), G("gdn_vwbb_br_gdn_v3m_5L_10M_rbimport"), \
        G("gdn_vwbb_br_gdn_lora64_5L_10M_rbimport")
    out.append("\n## RepoBench import-only (ES change vs same-path plain)\n")
    for nm, A in (("v3m", iv), ("LoRA-64", il)):
        if A and ip:
            s = [i for i in ip if i in A]
            out.append(f"- {nm}: n {len(s)}, ES change {fmt(ci3([A[i]['es'] - ip[i]['es'] for i in s]))}, "
                       f"predictions changed {sum(A[i]['pred'] != ip[i]['pred'] for i in s)}")
        else:
            out.append(f"- {nm}: not run yet")
    open(os.path.join(R, "lora64.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
