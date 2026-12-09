"""Sol fixes on TPU (fix_eval.py): pooled two-fold table as on Sol (sol_gpu/results/fixes/bench_fix_pooled.md), plus the
same fixes gated by a gold-free signal (strict two-fold), and repeat_filt (generation) for comparison.

Metrics on generations: first-id (the first identifier of the prediction equals the target name, as analyze_pooled)
and ES; buckets as on Sol (ctx = name in the cross-file block and not in the file; infile; absent) and all.
Gates: top1 (the model's own top-1 log-prob at the last prompt token, from the _top1 run) and readout (the
cross-file block readout share, run_gate.py); the gated variant uses the fix's prediction where the gate fires and
the plain prediction otherwise; rule direction and threshold picked on one half by first-id over all items.
  python tpu/analyze_fix.py   -> $RESULTS/fix.md
"""
import hashlib
import json
import os
import random
import re


import bench_metrics as BM

R = os.environ.get("RESULTS", "results_tpu")
KEY = {"gdn": [10, 17, 18, 20, 21], "deltanet": [13, 14, 15, 16, 17, 18], "gla": [12, 13, 17, 19, 20, 21]}


def rows(path):
    return BM.score_rows(BM.load(path), "cceval") if os.path.exists(path) else {}


def first(p, name):
    m = re.match(r"\s*(\w+)", p or "")
    return 100.0 * (m is not None and m.group(1) == name)


def bucket(r):
    return "infile" if r.get("name_in_infile") else ("ctx" if r.get("name_in_ctx") else "absent")


def ci(d, n=2000, seed=0):
    rng = random.Random(seed)
    v = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return f"{sum(d) / len(d):+.1f} [{v[int(0.025 * n)]:+.1f}, {v[int(0.975 * n) - 1]:+.1f}]"


def main():
    out = ["# Inference-time fixes on TPU (generation, CrossCodeEval Python, items with a cross-file block)\n"]
    for t in ("gdn", "deltanet", "gla"):
        plain = rows(os.path.join(R, "bench", f"{t}_cceval_ctx_full.jsonl"))
        fx = {}
        for mode in ("refresh", "cad", "combo"):
            d = {}
            for sfx in ("_devpick", "_testpick"):
                d.update(rows(os.path.join(R, "bench_fix", f"{t}_{mode}{sfx}.jsonl")))
            fx[mode] = d
        fx["repeat_filt"] = rows(os.path.join(R, "bench", f"{t}_cceval_ctx_repeatfiltgen.jsonl"))
        avail = {k: v for k, v in fx.items() if v}
        if not plain or not avail:
            out.append(f"## {t}: not finished\n"); continue
        ids = [i for i in plain if "es" in plain[i] and plain[i].get("name") and all(i in v for v in avail.values())]
        out.append(f"## {t} (n={len(ids)})\n")
        out.append("Ungated, change vs plain greedy [paired 95% CI]:\n")
        out.append("| bucket | n | metric | plain | " + " | ".join(avail) + " |\n|---|---|---|---|" + "---|" * len(avail))
        for bk in ("ctx", "infile", "absent", "all"):
            s = [i for i in ids if bk == "all" or bucket(plain[i]) == bk]
            if not s:
                continue
            for mname, f in (("first-id", lambda r, i: first(r[i]["pred"], plain[i]["name"])), ("ES", lambda r, i: r[i]["es"])):
                base = sum(f(plain, i) for i in s) / len(s)
                cells = [ci([f(v, i) - f(plain, i) for i in s]) for v in avail.values()]
                out.append(f"| {bk} | {len(s)} | {mname} | {base:.1f} | " + " | ".join(cells) + " |")
        # gated
        feats = {}
        t1 = BM.load(os.path.join(R, "bench", f"{t}_cceval_ctx_top1.jsonl"))
        if t1:
            feats["top1"] = {i: r["top1_lp_call"] for i, r in t1.items() if "top1_lp_call" in r}
        gp = os.path.join(R, "gate", f"{t}.pt")
        if os.path.exists(gp):
            import torch   # only for the stored gate features
            g = torch.load(gp)
            feats["readout"] = {i: float(v.float()[KEY[t]].max(-1).values.sum()) for i, v in g.items() if v is not None}
        for fname, feat in feats.items():
            gi = [i for i in ids if i in feat]
            half = {i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2 for i in gi}
            fi = lambda r, i: first(r[i]["pred"], plain[i]["name"])
            out.append(f"\nGated by {fname} (strict two-fold, picked by first-id over all items), change vs plain:\n")
            out.append("| bucket | n | metric | " + " | ".join(f"gated {k}" for k in avail) + " |\n|---|---|---|" + "---|" * len(avail))
            uses = {}
            for k, v in avail.items():
                taus = sorted(set(round(feat[i], 3) for i in gi))
                taus = [-1e9] + taus[:: max(1, len(taus) // 150)] + [1e9]
                use = {}
                for fold in (0, 1):
                    dev = [i for i in gi if half[i] == fold]
                    fire = lambda i, tt, dd: feat[i] < tt if dd == "<" else feat[i] > tt
                    best = max([(tt, dd) for tt in taus for dd in ("<", ">")],
                               key=lambda td: sum(fi(v if fire(i, *td) else plain, i) for i in dev))
                    for i in gi:
                        if half[i] != fold:
                            use[i] = fire(i, *best)
                uses[k] = use
            for bk in ("ctx", "infile", "absent", "all"):
                s = [i for i in gi if bk == "all" or bucket(plain[i]) == bk]
                for mname, f in (("first-id", fi), ("ES", lambda r, i: r[i]["es"])):
                    cells = [ci([f(v if uses[k][i] else plain, i) - f(plain, i) for i in s]) for k, v in avail.items()]
                    out.append(f"| {bk} | {len(s)} | {mname} | " + " | ".join(cells) + " |")
        out.append("")
    p = os.path.join(R, "fix.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
