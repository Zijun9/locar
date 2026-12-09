"""Selective repeat, gated by the gold-free block-readout share (run_gate.py), strict two-fold on CrossCodeEval Python.

Gate feature per item: sum over the model's key layers of the max-head share of the output at the last prompt token
that is read from the cross-file block's writes (low = the block is no longer being read). Rule: use the repeat prompt
when feature < tau, else the official prompt. tau is picked on one half (maximize prefix accuracy over all scored
items, so harm on in-file / no-context items counts) and applied to the other half; swap and pool.
Reports, vs the official prompt and vs always-repeat, paired 95% CIs by bucket (prefix metric); ES once the
_repeatgen runs exist.
  python tpu/analyze_gate.py --tags gdn,deltanet,gla        -> $RESULTS/gate.md
"""
import argparse
import hashlib
import json
import os
import random

import torch

R = os.environ.get("RESULTS", "results_tpu")
KEY = {"gdn": [10, 17, 18, 20, 21], "deltanet": [13, 14, 15, 16, 17, 18], "gla": [12, 13, 17, 19, 20, 21],
       "fh_gla_1.3b": [11, 13, 14, 15, 17], "fh_deltanet_1.3b": [11, 15, 16, 17, 19]}   # restore sets / top-5 readout


def load(tag, sfx):
    p = os.path.join(R, "bench", f"{tag}_cceval_ctx{sfx}.jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None


def bucket(r):
    if r.get("prefix") is None:
        return None
    if r["name_in_ctx"] and not r["name_in_infile"]:
        return "xfile" if r["name_ntok"] >= 2 else "other"
    return "infile" if r["name_in_infile"] else "none"


def ci(vals, n=2000, seed=0):
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return 100 * sum(vals) / len(vals), 100 * bs[int(0.025 * n)], 100 * bs[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="gdn,deltanet,gla,fh_gla_1.3b,fh_deltanet_1.3b")
    ap.add_argument("--feature", default="readout", choices=["readout", "top1"],
                    help="readout: cross-file readout share (run_gate.py); top1: the model's own top-1 log-prob at the "
                         "call position on the official prompt (from the _top1 run)")
    ap.add_argument("--variant", default="repeat", choices=["repeat", "repeatfilt"])
    a = ap.parse_args()
    out = [f"# Selective {a.variant} gated by {a.feature} (gold-free; strict two-fold, CrossCodeEval Python)\n"]
    for tag in a.tags.split(","):
        off = load(tag, "_full")
        rep = (load(tag, "_repeat") or load(tag, "_repeatgen")) if a.variant == "repeat" else load(tag, "_repeatfilt")
        if a.feature == "readout":
            gp = os.path.join(R, "gate", f"{tag}.pt")
            if not os.path.exists(gp):
                out.append(f"## {tag}: not finished (gate)\n"); continue
            gate = torch.load(gp)
            feat = {i: float(v.float()[KEY[tag]].max(-1).values.sum()) if v is not None else 0.0 for i, v in gate.items()}
        else:
            t1 = load(tag, "_top1")
            feat = {i: r["top1_lp_call"] for i, r in t1.items() if "top1_lp_call" in r} if t1 else None
        if not (feat and off and rep):
            out.append(f"## {tag}: not finished\n"); continue
        ids = [i for i in off if bucket(off[i]) and i in rep and rep[i].get("prefix") is not None and i in feat]
        half = {i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2 for i in ids}
        taus = sorted(set(round(feat[i], 3) for i in ids))
        taus = [-1.0] + taus[:: max(1, len(taus) // 200)] + [1e9]
        chosen, use = {}, {}
        for fold in (0, 1):
            dev = [i for i in ids if half[i] == fold]
            # rule direction is picked on the dev half too: repeat when feat < tau ("block no longer read") or > tau
            fire = lambda i, t, d: feat[i] < t if d == "<" else feat[i] > t
            acc = lambda td: sum(int((rep if fire(i, *td) else off)[i]["prefix"]) for i in dev)
            tau, d = max([(t, d) for t in taus for d in ("<", ">")], key=acc)
            chosen[fold] = (d, tau)
            for i in ids:
                if half[i] != fold:                    # applied to the other half
                    use[i] = fire(i, tau, d)
        frac = sum(use.values()) / len(use)
        out.append(f"## {tag} (n={len(ids)}; rule picked per fold: repeat if feat {chosen[0][0]} {chosen[0][1]:.3f} / {chosen[1][0]} {chosen[1][1]:.3f}; "
                   f"repeat used on {100 * frac:.0f}% of items)\n")
        out.append("| bucket | n | official | always repeat (vs official) | gated (vs official) | gated vs always repeat |\n"
                   "|---|---|---|---|---|---|")
        for b in ("xfile", "infile", "none", "all"):
            bi = [i for i in ids if b == "all" or bucket(off[i]) == b]
            g = {i: (rep if use[i] else off)[i]["prefix"] for i in bi}
            o = 100 * sum(off[i]["prefix"] for i in bi) / len(bi)
            d_rep = ci([int(rep[i]["prefix"]) - int(off[i]["prefix"]) for i in bi])
            d_g = ci([int(g[i]) - int(off[i]["prefix"]) for i in bi])
            d_gr = ci([int(g[i]) - int(rep[i]["prefix"]) for i in bi])
            f = lambda c: f"{c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}]"
            out.append(f"| {b} | {len(bi)} | {o:.1f} | {f(d_rep)} | {f(d_g)} | {f(d_gr)} |")
        out.append("")
    p = os.path.join(R, f"gate_{a.feature}_{a.variant}.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
