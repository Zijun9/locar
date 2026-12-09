"""Table for cad_pilot.py: prefix-metric accuracy by name location for each contrast strength a; difference vs a=0
with paired bootstrap 95% CI. Writes sol_gpu/results/fixes/bench_fix.md."""
import json
import os
import random

R = os.path.expanduser("~") + "/project/results/bench_fix"
M = [("transformer", "Transformer"), ("gla", "GLA"), ("deltanet", "DeltaNet"), ("gdn", "GDN"), ("gdn_h3", "GDN hybrid 3-1")]
LOCS = [("ctx", "name only in cross-file context"), ("infile", "name in the in-file prompt"), ("absent", "name not in the prompt")]


def ci(d, n=1000, seed=0):
    rng = random.Random(seed); v = []
    for _ in range(n):
        s = [d[rng.randrange(len(d))] for _ in d]; v.append(100 * sum(s) / len(s))
    v.sort(); return v[int(0.025 * n)], v[int(0.975 * n) - 1]


def main():
    L = ["## Context-contrast scoring pilot (CrossCodeEval, names of 2+ tokens, prefix metric)\n",
         "a = contrast strength, scores (1+a)·logp(with context) − a·logp(same prompt without the cross-file block). "
         "Cells: accuracy, and change vs a=0 with paired bootstrap 95% CI.\n"]
    for key, metric in (("prefix", "prefix"), ("full", "full")):
        L.append(f"### metric: {metric}\n")
        for t, lab in M:
            p = f"{R}/{t}_cad.jsonl"
            if not os.path.exists(p):
                continue
            rows = [json.loads(l) for l in open(p)]
            alphas = sorted(float(k[1:]) for k in rows[0] if k.startswith("a"))
            if t == M[0][0] or not L[-1].startswith("|"):
                pass
            L.append(f"**{lab}** ({len(rows)} examples)\n")
            L.append("| location | n | " + " | ".join(f"a={a:g}" for a in alphas) + " |")
            L.append("|---|---|" + "---|" * len(alphas))
            for loc, ln in LOCS:
                rr = [r for r in rows if r["loc"] == loc]
                if not rr:
                    continue
                base = [r["a0.0"][key] for r in rr]
                cells = [f"{100*sum(base)/len(base):.1f}"]
                for a in alphas[1:]:
                    v = [r[f"a{a}"][key] for r in rr]
                    d = [x - y for x, y in zip(v, base)]
                    lo, hi = ci(d)
                    cells.append(f"{100*sum(v)/len(v):.1f} ({100*sum(d)/len(d):+.1f} [{lo:+.1f}, {hi:+.1f}])")
                L.append(f"| {ln} | {len(rr)} | " + " | ".join(cells) + " |")
            L.append("")
    open(os.path.expanduser("~") + "/project/sol_gpu/results/fixes/bench_fix.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
