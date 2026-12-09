"""RepoBench rbxfile (344, Sol cross-file-only; held out): GDN plain / P1 / CAD / P1+CAD / combo, DN plain / P1
(both Sol layer picks, md5 split). Same code path; plain = tau 2. Teacher-forced prefix / full and generation
first-id / ES (rest of line); change vs plain [paired 95% CI]. Sol rbfix references (teacher-forced prefix): T 61.6,
GDN plain 49.1, CAD 52.6, combo 61.6; DN plain 50.9, combo 61.3.
  python tpu/analyze_rb_more.py   ->  $RESULTS/rb_more.md
"""
import hashlib
import json
import os

import bench_metrics as BM
from analyze_fix import R, ci, first


def load(t, name):
    p = os.path.join(R, "bench_fix", f"{t}_{name}.jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def table(out, plain_tf, plain_g, arms):
    out.append("| metric | n | plain | " + " | ".join(arms) + " |\n|---|---|---|" + "---|" * len(arms))
    for k in ("prefix", "full"):
        ids = [i for i in plain_tf if all(i in v[0] for v in arms.values() if v[0])]
        cells = [ci([100.0 * (v[0][i][k] - plain_tf[i][k]) for i in ids]) if v[0] else "–" for v in arms.values()]
        out.append(f"| teacher-forced {k} | {len(ids)} | {100 * sum(plain_tf[i][k] for i in ids) / len(ids):.1f} | " + " | ".join(cells) + " |")
    BM.score_rows(plain_g, "repobench")
    for v in arms.values():
        if v[1]:
            BM.score_rows(v[1], "repobench")
    ids = [i for i in plain_g if all(i in v[1] for v in arms.values() if v[1])]
    for k, f in (("generation first-id", lambda r, i: first(r[i]["pred"], plain_g[i]["name"])), ("generation ES", lambda r, i: r[i]["es"])):
        cells = [ci([f(v[1], i) - f(plain_g, i) for i in ids]) if v[1] else "–" for v in arms.values()]
        out.append(f"| {k} | {len(ids)} | {sum(f(plain_g, i) for i in ids) / len(ids):.1f} | " + " | ".join(cells) + " |")
    out.append("")


def main():
    out = ["# RepoBench rbxfile (344): P1 / CAD / P1+CAD / combo, same code path (change vs plain)\n",
           "Sol rbfix teacher-forced prefix references: T 61.6; GDN plain 49.1, CAD 52.6, combo 61.6; DN plain 50.9, combo 61.3.\n"]
    g = {k: load("gdn", f"vwbb_rbxfile_{k}") for k in ("plain", "plain_tf", "vwbb0.5", "vwbb0.5_tf", "cad", "cad_tf", "p1cad", "p1cad_tf")}
    gc = load("gdn", "combo_rbxfile_combo")
    out.append("## GDN\n")
    if g["plain"] and g["plain_tf"]:
        table(out, g["plain_tf"], g["plain"], {"P1": (g["vwbb0.5_tf"], g["vwbb0.5"]), "CAD": (g["cad_tf"], g["cad"]),
                                              "P1+CAD": (g["p1cad_tf"], g["p1cad"]), "combo (gen only)": ({}, gc)})
    d = {k: load("deltanet", f"vwbb_rbxfile_{k}") for k in ("plain", "plain_tf", "vwbb0.5_pickA", "vwbb0.5_pickA_tf", "vwbb0.5_pickB", "vwbb0.5_pickB_tf")}
    out.append("## DeltaNet\n")
    if all(d.values()):
        h = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
        comp = lambda A, B: {i: (B[i] if h(i) == 0 else A[i]) for i in set(A) & set(B)}
        table(out, d["plain_tf"], d["plain"], {"P1": (comp(d["vwbb0.5_pickA_tf"], d["vwbb0.5_pickB_tf"]),
                                                      comp(d["vwbb0.5_pickA"], d["vwbb0.5_pickB"]))})
    else:
        out.append("not finished\n")
    p = os.path.join(R, "rb_more.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
