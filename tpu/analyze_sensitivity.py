"""Sensitivity of the GDN read-out (CCEval 1857 items, uncapped cache, restore layers) to the gate threshold tau and the
per-head budget m, against the chosen setting (tau 0.5, m 64). Not a re-pick. Change vs same-path plain.
  python tpu/analyze_sensitivity.py   ->  $RESULTS/sensitivity.md
"""
import os

from analyze_fix import R, bucket, ci, first, rows


def main():
    load = lambda s: rows(os.path.join(R, "bench_fix", f"gdn_vwbb_{s}.jsonl"))
    tf = rows(os.path.join(R, "bench", "gdn_cceval_ctx_full.jsonl"))
    pp = load("plainpath")
    arms = {"tau 0.5, m 64 (chosen)": load("vwbb0.5_cap2048"), "tau 0.4": load("sens_tau0.4"), "tau 0.6": load("sens_tau0.6"),
            "m 32": load("sens_m32"), "m 128": load("sens_m128")}
    arms = {k: v for k, v in arms.items() if v}
    ids = [i for i in pp if i in tf and tf[i].get("name") and all(i in v for v in arms.values())]
    fi = lambda r, i: first(r[i]["pred"], tf[i]["name"])
    out = ["# Sensitivity of the GDN read-out to tau and m (CCEval, uncapped cache; change vs same-path plain)\n",
           "| setting | xfile first-id | xfile ES | infile ES | absent ES | all ES |\n|---|---|---|---|---|---|"]
    for k, v in arms.items():
        cells = []
        for bk, f in (("ctx", fi), ("ctx", lambda r, i: r[i]["es"]), ("infile", lambda r, i: r[i]["es"]),
                      ("absent", lambda r, i: r[i]["es"]), ("all", lambda r, i: r[i]["es"])):
            s = [i for i in ids if bk == "all" or bucket(tf[i]) == bk]
            cells.append(ci([f(v, i) - f(pp, i) for i in s]))
        out.append(f"| {k} | " + " | ".join(cells) + " |")
    p = os.path.join(R, "sensitivity.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
