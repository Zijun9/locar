"""DeltaNet on RepoBench rbxfile with read-out layers picked from the RepoBench retention attribution (right minus
wrong readout share, md5 halves; items of half h use the other half's pick), against the read-out with the CCEval
restore sets and the same-path plain. Uncapped cache. Teacher-forced prefix / full, generation first-id / ES.
  python tpu/analyze_dn_rbpick.py   ->  $RESULTS/dn_rbpick.md
"""
import hashlib
import json
import os

import bench_metrics as BM
from analyze_fix import R, ci, first


def load(name):
    p = os.path.join(R, "bench_fix", f"deltanet_vwbb_{name}.jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def main():
    md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
    comp = lambda a, b: {i: (b[i] if md5(i) == 0 else a[i]) for i in set(a) & set(b)}   # half 0 uses the h1 / B pick
    picks = json.load(open(os.path.join(R, "dn_rbpick.json")))["picks"]
    plain, plain_tf = load("rbxfile_plain"), load("rbxfile_plain_tf")
    rb = (comp(load("rbxfile_rbpick_h0_tf"), load("rbxfile_rbpick_h1_tf")), comp(load("rbxfile_rbpick_h0"), load("rbxfile_rbpick_h1")))
    cc = (comp(load("rbxfile_vwbb0.5_pickA_cap2048_tf"), load("rbxfile_vwbb0.5_pickB_cap2048_tf")),
          comp(load("rbxfile_vwbb0.5_pickA_cap2048"), load("rbxfile_vwbb0.5_pickB_cap2048")))
    out = ["# DeltaNet RepoBench read-out with layers picked from the RepoBench retention\n",
           f"Picks (md5 halves): {picks}; restore sets from CCEval: {{13,15,16,17,18}} / {{14,15,16,17,18}}. Uncapped cache, same-path plain.\n",
           "| metric | n | plain | RB-picked layers | CCEval restore sets | RB-picked − restore |\n|---|---|---|---|---|---|"]
    if not (rb[0] and rb[1] and cc[0] and cc[1]):
        out.append("| not finished | | | | | |")
    else:
        for k in ("prefix", "full"):
            ids = [i for i in plain_tf if i in rb[0] and i in cc[0]]
            f = lambda r, i: 100.0 * r[i][k]
            out.append(f"| teacher-forced {k} | {len(ids)} | {sum(f(plain_tf, i) for i in ids) / len(ids):.1f} | "
                       f"{ci([f(rb[0], i) - f(plain_tf, i) for i in ids])} | {ci([f(cc[0], i) - f(plain_tf, i) for i in ids])} | "
                       f"{ci([f(rb[0], i) - f(cc[0], i) for i in ids])} |")
        for d in (plain, rb[1], cc[1]):
            BM.score_rows(d, "repobench")
        ids = [i for i in plain if i in rb[1] and i in cc[1]]
        for k, f in (("generation first-id", lambda r, i: first(r[i]["pred"], plain[i]["name"])), ("generation ES", lambda r, i: r[i]["es"])):
            out.append(f"| {k} | {len(ids)} | {sum(f(plain, i) for i in ids) / len(ids):.1f} | {ci([f(rb[1], i) - f(plain, i) for i in ids])} | "
                       f"{ci([f(cc[1], i) - f(plain, i) for i in ids])} | {ci([f(rb[1], i) - f(cc[1], i) for i in ids])} |")
    p = os.path.join(R, "dn_rbpick.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
