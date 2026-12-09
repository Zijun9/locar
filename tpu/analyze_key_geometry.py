"""Question 1: why the cache read-out only works on GDN. Key geometry (diag_key_geometry.py) per (layer, head) against
(i) how much of the name's write the head loses (retention captures: median over xfile items of the log erase, or log
decay for GLA, of the best-kept name token at that head) and (ii) the head's gate selectivity (AUROC xfile vs absent
of the budget-free top-1 cos at the first decode step, diag_gate_null.py dumps; key layers only).
Spearman rank correlations per model (heads pooled over layers), and a model-level table.
  python tpu/analyze_key_geometry.py   ->  $RESULTS/key_geometry.md
"""
import glob
import os

import torch

from analyze_fix import R
from analyze_gate_select import auroc

NAMES = {"gdn": "m-a-p GDN", "deltanet": "m-a-p DN", "gla": "m-a-p GLA", "fh_deltanet_1.3b": "fla-hub DN 1.3B",
         "fh_gla_1.3b": "fla-hub GLA 1.3B", "fh_deltanet_2.7b": "fla-hub DN 2.7B (held out)",
         "fh_gla_2.7b": "fla-hub GLA 2.7B (held out)", "gdn_h24": "m-a-p GDN 24-1 hybrid (held out)",
         "gdn_h12": "m-a-p GDN 12-1 hybrid", "gdn_h6": "m-a-p GDN 6-1 hybrid", "gdn_h3": "m-a-p GDN 3-1 hybrid"}
# read-out layers of models without a gate dump: the retention picks (union of the two md5-half picks)
READ_LAYERS = {"fh_deltanet_2.7b": [11, 14, 15, 18, 19, 20, 21], "fh_gla_2.7b": None}
READOUT = {"gdn": "works (+20.7, ES +0.8)", "deltanet": "partial (+10.2, ES −0.8)", "gla": "harmful (−4.7)",
           "fh_deltanet_1.3b": "fails (+2.5 n.s., ES −4.8)", "fh_gla_1.3b": "not run", "fh_deltanet_2.7b": "fails (+0.8 n.s., ES −1.4), as predicted",
           "fh_gla_2.7b": "not run", "gdn_h24": "no change (known before)", "gdn_h12": "not run", "gdn_h6": "not run", "gdn_h3": "not run"}


def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    for k, i in enumerate(o):
        r[i] = float(k)
    return r


def spearman(a, b):
    ok = [i for i in range(len(a)) if a[i] == a[i] and b[i] == b[i]]
    if len(ok) < 5:
        return float("nan"), len(ok)
    ra, rb = rank([a[i] for i in ok]), rank([b[i] for i in ok])
    n = len(ok); ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5; vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb), n


def main():
    out = ["# Key geometry vs erasure and gate selectivity (Question 1)\n",
           "Per (layer, head): mpc = mean pairwise cosine of keys; erank = effective rank of the key covariance; "
           "x_id_st = mean cosine between identifier keys and structural-token keys. Spearman ρ over heads.\n"]
    model_rows = []
    for tag, nm in NAMES.items():
        p = os.path.join(R, "key_geom", f"{tag}.pt")
        if not os.path.exists(p):
            out.append(f"## {nm}: geometry not captured\n"); continue
        G = torch.load(p)["layers"]
        geo = {(l, h): {k: float(G[l][k][h]) for k in ("mpc", "erank", "x_id_st", "mpc_id")}
               for l in G for h in range(len(G[l]["mpc"]))}
        # (i) loss of the name's write per head
        lossd = {}
        rp = os.path.join(R, "retention", f"{tag}.pt")
        if os.path.exists(rp):
            res = torch.load(rp, weights_only=False)
            key = "log_decay" if "gla" in tag else "log_erase"
            acc = {}
            for x in res:
                for l, L in enumerate(x["layers"]):
                    lr = L["log_ret"].float().nan_to_num(nan=float("-inf"))
                    for h in range(lr.shape[1]):
                        j = int(lr[:, h].argmax())
                        acc.setdefault((l, h), []).append(float(L[key][j, h].float().nan_to_num(0.0)))
            lossd = {k: sorted(v)[len(v) // 2] for k, v in acc.items()}
        # (ii) per-head gate selectivity at the first decode step
        sel = {}
        d = {}
        for f in sorted(glob.glob(os.path.join(R, "gate_null", f"{tag}.part*.pt"))):
            d.update(torch.load(f))
        if d:
            ids = list(d)
            for lk in d[ids[0]]["real"]:
                l = int(lk[1:])
                for h in range(len(d[ids[0]]["real"][lk])):
                    pos = [float(d[i]["real"][lk][h]) for i in ids if d[i]["bucket"] == "ctx"]
                    neg = [float(d[i]["real"][lk][h]) for i in ids if d[i]["bucket"] == "absent"]
                    sel[(l, h)] = auroc(pos, neg)
        out.append(f"## {nm}\n")
        out.append("| geometry | ρ with name loss (more negative log = more loss) | n | ρ with gate selectivity (AUROC) | n |")
        out.append("|---|---|---|---|---|")
        for gk in ("mpc", "erank", "x_id_st", "mpc_id"):
            ks1 = [k for k in geo if k in lossd]; ks2 = [k for k in geo if k in sel]
            r1, n1 = spearman([geo[k][gk] for k in ks1], [lossd[k] for k in ks1])
            r2, n2 = spearman([geo[k][gk] for k in ks2], [sel[k] for k in ks2])
            # bootstrap 95% CI over heads for the erasure correlation
            import random as _r
            rng = _r.Random(0); bs = []
            for _ in range(500 if n1 >= 5 else 0):
                smp = [ks1[rng.randrange(len(ks1))] for _ in ks1]
                bs.append(spearman([geo[k][gk] for k in smp], [lossd[k] for k in smp])[0])
            bs = sorted(b for b in bs if b == b)
            c1 = f" [{bs[int(0.025 * len(bs))]:+.2f}, {bs[int(0.975 * len(bs)) - 1]:+.2f}]" if bs else ""
            out.append(f"| {gk} | {r1:+.2f}{c1} | {n1} | {r2:+.2f} | {n2} |")
        keyl = sorted({l for l, _ in sel}) or READ_LAYERS.get(tag) or sorted(G)
        m = lambda k: sum(geo[(l, h)][k] for (l, h) in geo if l in keyl) / max(1, sum(1 for (l, h) in geo if l in keyl))
        model_rows.append(f"| {nm} | {m('mpc'):.3f} | {m('erank'):.1f} | {m('x_id_st'):.3f} | "
                          f"{(sum(sel.values()) / len(sel)) if sel else float('nan'):.3f} | {READOUT[tag]} |")
        out.append("")
    out += ["## Model level (key layers of each model's read-out)\n",
            "| model | mean mpc | mean erank | mean x_id_st | mean head selectivity (AUROC) | cache read-out on CCEval xfile |",
            "|---|---|---|---|---|---|"] + model_rows
    open(os.path.join(R, "key_geometry.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
