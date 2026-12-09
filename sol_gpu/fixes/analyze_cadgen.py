"""EM / ES / ID-EM / ID-F1 / first-identifier match for CAD generation vs plain generation on the same examples
(those with a cross-file block), overall and by name location; paired bootstrap CI on the change.
CAD at every decoding step (cadgen) or only while the first identifier is generated (cadgenname).
Writes sol_gpu/results/fixes/bench_fix_gen.md."""
import glob
import json
import os
import random
import re

from bench_metrics import load, score_rows

B = os.path.expanduser("~") + "/project/results/bench"
F = os.path.expanduser("~") + "/project/results/bench_fix"
M = [("transformer", "Transformer"), ("gla", "GLA"), ("deltanet", "DeltaNet"), ("gdn", "GDN"), ("gdn_h3", "GDN hybrid 3-1")]
SUBS = (("all", lambda r: True),
        ("name only in context", lambda r: r.get("name_in_ctx") and not r.get("name_in_infile")),
        ("name in in-file", lambda r: r.get("name_in_infile")),
        ("name not in prompt", lambda r: r.get("name_in_ctx") is False and r.get("name_in_infile") is False))
KEYS = (("em", 100), ("es", 1), ("id_em", 100), ("id_f1", 100), ("first", 100))


def ci(d, n=1000, seed=0):
    rng = random.Random(seed); v = []
    for _ in range(n):
        s = [d[rng.randrange(len(d))] for _ in d]; v.append(sum(s) / len(s))
    v.sort(); return v[int(0.025 * n)], v[int(0.975 * n) - 1]


def first_ok(pred, name):
    m = re.match(r"\s*(\w+)", pred)
    return m is not None and m.group(1) == name


def main():
    L = ["## CAD with real generation (CrossCodeEval, examples with a cross-file block)\n",
         "CAD at every decoding step, or (name only) only while the first identifier is being generated. a chosen per model "
         "on the dev half of the scoring pilot. Cells: plain → CAD (change [95% paired CI]).\n",
         "| model | a | subset | n | EM | ES | ID-EM | ID-F1 | first identifier = name |",
         "|---|---|---|---|---|---|---|---|---|"]
    for t, lab in M:
        pl = None
        for var in ("cadgen", "cadgenname"):
            fs = glob.glob(f"{F}/{t}_{var}_a*.jsonl")
            if not fs:
                continue
            a = os.path.basename(fs[0]).split("_a")[-1][:-6] + (" (name only)" if var == "cadgenname" else "")
            if pl is None:
                pl = score_rows(load(f"{B}/{t}_cceval_ctx.jsonl"), "cceval")
            cg = score_rows(load(fs[0]), "cceval")
            ids = [i for i in cg if i in pl and "em" in pl[i]]
            for i in ids:
                cg[i]["first"] = first_ok(cg[i]["pred"], pl[i]["name"]); pl[i]["first"] = first_ok(pl[i]["pred"], pl[i]["name"])
            for sub, sel in SUBS:
                s = [i for i in ids if sel(pl[i])]
                if not s:
                    continue
                cells = []
                for k, sc in KEYS:
                    x = [sc * float(pl[i][k]) for i in s]; y = [sc * float(cg[i][k]) for i in s]
                    d = [b - c for b, c in zip(y, x)]; lo, hi = ci(d)
                    cells.append(f"{sum(x)/len(x):.1f} → {sum(y)/len(y):.1f} ({sum(d)/len(d):+.1f} [{lo:+.1f}, {hi:+.1f}])")
                L.append(f"| {lab} | {a} | {sub} | {len(s)} | " + " | ".join(cells) + " |")
    open(os.path.expanduser("~") + "/project/sol_gpu/results/fixes/bench_fix_gen.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
