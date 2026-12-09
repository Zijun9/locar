"""Adaptive refresh (scoring): apply the refresh with weight b only when the plain model is unsure about the name's first
token (top-1 prob < tau). b and tau chosen on the CAD dev half only, maximizing cross-file-only gain subject to in-file
loss <= 1 and not-in-prompt loss <= 0.5 (full metric = whole name incl. first token, and prefix metric); compared with the
best fixed b under the same rule; reported on the test half. Writes sol_gpu/results/fixes/bench_adapt.md."""
import os
import json
import random

F = os.path.expanduser("~") + "/project/results/bench_fix"


def ci(d, n=2000, seed=0):
    rng = random.Random(seed); v = []
    for _ in range(n):
        s = [d[rng.randrange(len(d))] for _ in d]; v.append(100 * sum(s) / len(s))
    v.sort(); return v[int(0.025 * n)], v[int(0.975 * n) - 1]


def main():
    test = {l.strip() for l in open(os.path.expanduser("~") + "/project/sol_gpu/results/fixes/cad_test_ids.txt")}
    L = ["## Adaptive refresh (scoring, CrossCodeEval): gate on the plain model's top-1 prob at the name's first token\n",
         "Chosen on the dev half (in-file loss ≤ 1, not-in-prompt loss ≤ 0.5); test-half gains vs no refresh [paired 95% CI]. "
         "Not-in-prompt bucket sampled 1 in 2.\n"]
    for metric in ("full", "prefix"):
        L.append(f"### metric: {metric}\n")
        L.append("| model | method | picked | cross-file only | in-file | not in prompt |"); L.append("|---|---|---|---|---|---|")
        for t in ("gdn", "gla", "deltanet"):
            rows = [json.loads(l) for l in open(f"{F}/{t}_adapt.jsonl")]
            dev = [r for r in rows if r["id"] not in test]; tst = [r for r in rows if r["id"] in test]
            betas = [k for k in rows[0] if k.startswith("loc_b")]
            taus = sorted({round(q, 3) for q in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]})

            def val(r, b, tau):
                return r[b][metric] if r["pmax"] < tau else r["none"][metric]

            def gains(rs, b, tau):
                out = {}
                for loc in ("ctx", "infile", "absent"):
                    s = [r for r in rs if r["loc"] == loc]
                    out[loc] = 100 * sum(val(r, b, tau) - r["none"][metric] for r in s) / len(s)
                return out
            for name, tgrid in (("fixed b", [1.01]), ("gated b", taus)):
                best, bg = None, -1e9
                for b in betas:
                    for tau in tgrid:
                        g = gains(dev, b, tau)
                        if g["infile"] >= -1 and g["absent"] >= -0.5 and g["ctx"] > bg:
                            best, bg = (b, tau), g["ctx"]
                if best is None:
                    L.append(f"| {t} | {name} | none qualifies | – | – | – |"); continue
                b, tau = best
                cells = []
                for loc in ("ctx", "infile", "absent"):
                    d = [val(r, b, tau) - r["none"][metric] for r in tst if r["loc"] == loc]; lo, hi = ci(d)
                    cells.append(f"{100*sum(d)/len(d):+.1f} [{lo:+.1f}, {hi:+.1f}] (n={len(d)})")
                L.append(f"| {t} | {name} | b={b[5:]}, tau={tau if tau < 1 else '—'} | " + " | ".join(cells) + " |")
        L.append("")
    open(os.path.expanduser("~") + "/project/sol_gpu/results/fixes/bench_adapt.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
