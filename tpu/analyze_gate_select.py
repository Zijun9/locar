"""Gate selectivity from the first-decode-step cos dump (diag_gate_select.py). Gold-free gates evaluated offline:
  fixed tau     : an entry passes if cos >= tau
  relative z    : an entry passes if cos >= max(floor, mean + z * std) over the item's budgeted entries of that head
Item-level firing = any key layer / head passes an entry at the first decode step. Buckets (xfile / infile / absent)
come from the scored plain run and are used only for reporting. Layers per item as in the read-out runs (fold-clean).
Also the DeltaNet RepoBench vs CCEval comparison of the per-head cos statistics.
  python tpu/analyze_gate_select.py   ->  $RESULTS/gate_select.md
"""
import glob
import hashlib
import json
import os

import torch

from analyze_fix import R, bucket, rows

md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
GATES = [("tau 0.5", 0.5, None), ("tau 0.6", 0.6, None), ("tau 0.7", 0.7, None)] + \
        [(f"z {z}", -1.0, z) for z in (2, 2.5, 3, 4)] + [(f"z {z}, floor 0.3", 0.3, z) for z in (2, 3)]


def load(tag, bench):
    d = {}
    for f in sorted(glob.glob(os.path.join(R, "gate_select", f"{tag}_{bench}.part*.pt"))):
        d.update(torch.load(f))
    return d


def layers_for(tag, bench, i, halves):
    if tag == "gdn":
        return [10, 17, 18, 20, 21]
    if tag == "deltanet":
        h = halves.get(i, md5(i)) if bench == "cceval" else md5(i)
        return [14, 15, 16, 17, 18] if h == 0 else [13, 15, 16, 17, 18]
    if tag == "fh_deltanet_1.3b":
        return [11, 14, 15, 17, 19] if md5(i) == 0 else [11, 15, 16, 17, 19]


def item_stats(rec, layers, floor, z):
    """fired (bool), number of passing entries (top-8 capped), max z-score of any head's top entry."""
    fired, npass, zmax = False, 0, -9.0
    for li in layers:
        d = rec.get(f"L{li}")
        if d is None:
            continue
        n, mu, sd, top = d["n"].float(), d["mu"].float(), d["sd"].float(), d["top"].float()   # [H], top [8, H]
        ok = n > 0
        thr = torch.full_like(mu, floor) if z is None else torch.maximum(mu + z * sd, torch.full_like(mu, floor))
        p = ((top >= thr[None]) & ok[None]).sum()
        npass += int(p); fired |= bool(p > 0)
        zt = ((top[0] - mu) / sd.clamp_min(1e-4))[ok]
        if zt.numel():
            zmax = max(zmax, float(zt.max()))
    return fired, npass, zmax


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    s = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    r, rank_sum = 0, 0.0
    for k, (v, y) in enumerate(s, 1):
        if y:
            rank_sum += k
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    names = {"deltanet": "m-a-p DN", "fh_deltanet_1.3b": "fla-hub DN 1.3B", "gdn": "m-a-p GDN"}
    out = ["# Gate selectivity at the first decode step (gold-free gates; buckets only for reporting)\n"]
    for tag in ("deltanet", "fh_deltanet_1.3b", "gdn"):
        cc = load(tag, "cceval")
        if not cc:
            continue
        pl = rows(os.path.join(R, "bench", f"{tag}_cceval_ctx_full.jsonl"))
        rb = load(tag, "rbxfile")
        groups = {bk: [i for i in cc if i in pl and bucket(pl[i]) == bk] for bk in ("ctx", "infile", "absent")}
        if rb:
            groups["RB xfile"] = list(rb)
        out.append(f"## {names[tag]} (" + ", ".join(f"{k} {len(v)}" for k, v in groups.items()) + ")\n")
        out.append("| gate | " + " | ".join(f"fired {k}" for k in groups) + " | entries passing / item (xfile, absent) |")
        out.append("|---|" + "---|" * (len(groups) + 1))
        for lab, floor, z in GATES:
            cells, ent = [], {}
            for k, ids in groups.items():
                src = rb if k == "RB xfile" else cc
                st = [item_stats(src[i], layers_for(tag, "rbxfile" if k == "RB xfile" else "cceval", i, halves), floor, z) for i in ids]
                cells.append(f"{100 * sum(s[0] for s in st) / max(1, len(st)):.0f}%")
                ent[k] = sum(s[1] for s in st) / max(1, len(st))
            out.append(f"| {lab} | " + " | ".join(cells) + f" | {ent.get('ctx', 0):.1f}, {ent.get('absent', 0):.1f} |")
        zs = {k: [item_stats((rb if k == "RB xfile" else cc)[i], layers_for(tag, "rbxfile" if k == "RB xfile" else "cceval", i, halves), -1, 99)[2]
                  for i in ids] for k, ids in groups.items()}
        out.append(f"\nAUROC of the item score max-z (largest z-score of a head's top entry), xfile vs absent: "
                   f"{auroc(zs['ctx'], zs['absent']):.3f}; xfile vs infile: {auroc(zs['ctx'], zs['infile']):.3f}\n")
        # per-head statistics: share of (layer, head) with mean cos >= 0.4 (a whole head above threshold) and top-1 cos
        out.append("| set | heads with mean cos ≥ 0.4 | heads with top-1 cos ≥ 0.5 | median top-1 cos | median std | cache entries (median) |")
        out.append("|---|---|---|---|---|---|")
        for k, ids in groups.items():
            src = rb if k == "RB xfile" else cc
            mus, tops, sds, csz = [], [], [], []
            for i in ids:
                csz.append(src[i]["cache"])
                for li in layers_for(tag, "rbxfile" if k == "RB xfile" else "cceval", i, halves):
                    d = src[i].get(f"L{li}")
                    if d is None:
                        continue
                    ok = d["n"].float() > 0
                    mus += d["mu"].float()[ok].tolist(); tops += d["top"][0].float()[ok].tolist(); sds += d["sd"].float()[ok].tolist()
            med = lambda v: sorted(v)[len(v) // 2] if v else float("nan")
            out.append(f"| {k} | {100 * sum(m >= 0.4 for m in mus) / max(1, len(mus)):.1f}% | {100 * sum(t >= 0.5 for t in tops) / max(1, len(tops)):.1f}% | "
                       f"{med(tops):.3f} | {med(sds):.3f} | {med(csz)} |")
        out.append("")
    open(os.path.join(R, "gate_select.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
