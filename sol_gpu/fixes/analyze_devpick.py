"""Test half (929, CAD's held-out half) with dev-half picks: refresh-revert, refresh-revert + CAD name-only, CAD name-only
(GLA: every-step until its name-only run finishes); change vs plain greedy and pairwise, paired 95% CI.
Writes sol_gpu/results/fixes/bench_fix_devpick.md."""
import os
import glob
import random
import re

from bench_metrics import load, score_rows

F = os.path.expanduser("~") + "/project/results/bench_fix"
B = os.path.expanduser("~") + "/project/results/bench"
M = [("gdn", "GDN"), ("gla", "GLA"), ("deltanet", "DeltaNet")]


def ci(d, n=2000, seed=0):
    rng = random.Random(seed); v = []
    for _ in range(n):
        s = [d[rng.randrange(len(d))] for _ in d]; v.append(sum(s) / len(s))
    v.sort(); return v[int(0.025 * n)], v[int(0.975 * n) - 1]


def first(p, name):
    m = re.match(r"\s*(\w+)", p)
    return float(m is not None and m.group(1) == name)


def bucket(r):
    return "infile" if r.get("name_in_infile") else ("ctx" if r.get("name_in_ctx") else "absent")


def cell(d):
    lo, hi = ci(d); return f"{sum(d)/len(d):+.1f} [{lo:+.1f}, {hi:+.1f}]"


def main():
    test = {l.strip() for l in open(os.path.expanduser("~") + "/project/sol_gpu/results/fixes/cad_test_ids.txt")}
    L = ["## Held-out test half (929) with dev-half picks: refresh-revert, refresh-revert + CAD, CAD\n",
         "Dev picks: GDN {10,17,18,20,21} b=0.1, CAD a=0.25; GLA {8,12,19,20,21} b=0.3, CAD a=0.5; DeltaNet {15,...,19} b=0.25, "
         "CAD a=0.5. CAD only while the first identifier is generated (GLA's CAD comparator: name-only if available, else every step).\n",
         "| model | bucket | n | method | ES vs plain | first-id vs plain | ES vs CAD | first-id vs CAD |", "|---|---|---|---|---|---|---|---|"]
    for t, lab in M:
        pl = score_rows(load(f"{B}/{t}_cceval_ctx.jsonl"), "cceval")
        meth = {"refresh": glob.glob(f"{F}/{t}_refreshgenrev_b*_devpick.jsonl")[0],
                "refresh+CAD": glob.glob(f"{F}/{t}_refreshgenrevcad*_devpick.jsonl")[0]}
        cfs = glob.glob(f"{F}/{t}_cadgenname_a*.jsonl")
        if not cfs or sum(1 for _ in open(cfs[0])) < 2664:
            cfs = glob.glob(f"{F}/{t}_cadgen_a*.jsonl")
        cd = score_rows(load(cfs[0]), "cceval")
        R = {k: score_rows(load(v), "cceval") for k, v in meth.items()}
        for bk in ("ctx", "infile", "absent"):
            s = [i for i in test if i in pl and bucket(pl[i]) == bk and all(i in r for r in R.values()) and i in cd]
            for k, r in list(R.items()) + [("CAD", cd)]:
                c = [cell([r[i]["es"] - pl[i]["es"] for i in s]),
                     cell([100 * (first(r[i]["pred"], pl[i]["name"]) - first(pl[i]["pred"], pl[i]["name"])) for i in s])]
                if k != "CAD":
                    c += [cell([r[i]["es"] - cd[i]["es"] for i in s]),
                          cell([100 * (first(r[i]["pred"], pl[i]["name"]) - first(cd[i]["pred"], pl[i]["name"])) for i in s])]
                else:
                    c += ["–", "–"]
                L.append(f"| {lab} | {bk} | {len(s)} | {k} ({'name-only' if 'name' in cfs[0] else 'every step'} CAD)" if k == "CAD" else f"| {lab} | {bk} | {len(s)} | {k}")
                L[-1] += " | " + " | ".join(c) + " |"
    open(os.path.expanduser("~") + "/project/sol_gpu/results/fixes/bench_fix_devpick.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
