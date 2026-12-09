"""Real-generation metrics for refresh_gen.py vs plain greedy and vs CAD (name-only trigger where available, else
every step), by name location; paired bootstrap CI. Writes sol_gpu/results/fixes/bench_refreshgen{VAR}.md (rev = revert after name)."""
import os
import glob
import random
import re
import sys

VAR = sys.argv[1] if len(sys.argv) > 1 else ""

from bench_metrics import load, score_rows

F = os.path.expanduser("~") + "/project/results/bench_fix"
B = os.path.expanduser("~") + "/project/results/bench"
M = [("gdn", "GDN"), ("gla", "GLA"), ("deltanet", "DeltaNet")]


def ci(d, n=1000, seed=0):
    rng = random.Random(seed); v = []
    for _ in range(n):
        s = [d[rng.randrange(len(d))] for _ in d]; v.append(sum(s) / len(s))
    v.sort(); return v[int(0.025 * n)], v[int(0.975 * n) - 1]


def first(p, name):
    m = re.match(r"\s*(\w+)", p)
    return float(m is not None and m.group(1) == name)


def bucket(r):
    if r.get("name_in_infile"):
        return "infile"
    return "ctx" if r.get("name_in_ctx") else "absent"


def test_half():
    import json
    cad = [{json.loads(l)["id"] for l in open(f"{F}/{t}_cad.jsonl")} for t in ("transformer", "gla", "deltanet", "gdn", "gdn_h3")]
    ids = sorted(set.intersection(*cad)); rng = random.Random(1); dev = set(rng.sample(ids, len(ids) // 2))
    return set(ids) - dev


def main():
    L = ["## State refresh with real generation (CrossCodeEval, examples with a cross-file block)\n",
         "Localized layers mixed once before the last prompt token, b fixed from the matched-harm picks (GDN 0.25 on "
         "{10,17,18,20,21}, GLA 0.3 on {12,17,19,20,21}, DeltaNet 0.25 on {14,15,16,17,18}); then plain greedy. "
         "Cells: change vs plain greedy [paired 95% CI]; last column block: refresh minus CAD.\n",
         "| model | subset | n | EM | ES | ID-F1 | first identifier | ES vs CAD | first-id vs CAD |", "|---|---|---|---|---|---|---|---|---|"]
    for t, lab in M:
        pl = score_rows(load(f"{B}/{t}_cceval_ctx.jsonl"), "cceval")
        rf = score_rows(load(glob.glob(f"{F}/{t}_refreshgen{VAR}_b*.jsonl")[0]), "cceval")
        cfs = glob.glob(f"{F}/{t}_cadgenname_a*.jsonl") or glob.glob(f"{F}/{t}_cadgen_a*.jsonl")
        cd = score_rows(load(cfs[0]), "cceval")
        ids = [i for i in rf if i in pl and i in cd and "em" in pl[i]]
        test = test_half()
        for i in ids:
            for d in (pl, rf, cd):
                d[i]["first"] = first(d[i]["pred"], pl[i]["name"])
        for sub in ("test:ctx", "test:infile", "test:absent", "all", "ctx", "infile", "absent"):
            th = sub.startswith("test:"); sb = sub.split(":")[-1]
            s = [i for i in ids if (not th or i in test) and (sb == "all" or bucket(pl[i]) == sb)]
            cells = []
            for k, sc in (("em", 100), ("es", 1), ("id_f1", 100), ("first", 100)):
                d = [sc * (float(rf[i][k]) - float(pl[i][k])) for i in s]; lo, hi = ci(d)
                cells.append(f"{sum(d)/len(d):+.1f} [{lo:+.1f}, {hi:+.1f}]")
            for k, sc in (("es", 1), ("first", 100)):
                d = [sc * (float(rf[i][k]) - float(cd[i][k])) for i in s]; lo, hi = ci(d)
                cells.append(f"{sum(d)/len(d):+.1f} [{lo:+.1f}, {hi:+.1f}]")
            name = ("test half, " if th else "") + {"all": "all", "ctx": "name only in context", "infile": "name in in-file", "absent": "name not in prompt"}[sb]
            L.append(f"| {lab} | {name} | {len(s)} | " + " | ".join(cells) + " |")
    open(os.path.expanduser("~") + f"/project/sol_gpu/results/fixes/bench_refreshgen{VAR}.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
