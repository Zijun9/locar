"""Experiment A analysis (results of run_retention.py + the TPU prefix labels).

1. Does the name-readout share at the call position predict which items are wrong (AUROC, with bootstrap CI)?
2. Which layers carry the readout, and do they match the state-restore sets of README section 4?
3. Decay vs erase: how the retained fraction of the name's key direction is lost in those layers.
4. Which tokens remove the name (per-token log-loss, by token type and by region), relative to how many there are.
Writes $RESULTS/retention.md.   python tpu/analyze_retention.py --tags gdn,deltanet,gla
"""
import argparse
import json
import keyword
import os
import random
import re

import torch

RESTORE = {"gdn": {10, 17, 18, 20, 21}, "deltanet": {13, 14, 15, 16, 17, 18}, "gla": {12, 13, 17, 19, 20, 21}}
R = os.environ.get("RESULTS", "results_tpu")


def auroc(scores, labels):
    """P(score of a positive > score of a negative), ties 1/2. labels: 1 = positive. NaN scores are dropped
    (a NaN made the tie loop below spin forever on the Mamba-2 8B retention scores)."""
    keep = [(s, l) for s, l in zip(scores, labels) if s == s]
    scores, labels = [s for s, _ in keep], [l for _, l in keep]
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    allv = sorted((s, l) for s, l in zip(scores, labels))
    rank, i = {}, 0
    ranks = [0.0] * len(allv)
    while i < len(allv):
        j = i + 1
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        for k in range(i, j):
            ranks[k] = (i + j + 1) / 2
        i = j
    rp = sum(r for r, (s, l) in zip(ranks, allv) if l)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def boot_auc(scores, labels, n=1000, seed=0):
    rng = random.Random(seed)
    idx = list(range(len(scores)))
    v = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        v.append(auroc([scores[i] for i in s], [labels[i] for i in s]))
    v = sorted(x for x in v if x == x)
    if not v:
        return float("nan"), float("nan")
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def tok_type(t):
    s = t.replace("▁", " ")
    if t.startswith("<0x0A>") or s.strip() == "" and "\n" in s:
        return "newline"
    if s.strip() == "":
        return "whitespace"
    w = s.strip()
    if w in keyword.kwlist:
        return "keyword"
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", w):
        return "identifier"
    if re.fullmatch(r"[0-9]+", w):
        return "number"
    if w == "#":
        return "comment mark"
    return "punctuation"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="gdn,deltanet,gla,fh_deltanet_1.3b,fh_gla_1.3b,fh_deltanet_2.7b,fh_gla_2.7b")
    ap.add_argument("--out", default="retention.md")
    ap.add_argument("--bench", default="cceval", choices=["cceval", "rbxfile"],
                    help="rbxfile: retention/{tag}_rbxfile.pt, labels from the same-path plain teacher-forced RepoBench run")
    a = ap.parse_args()
    out = ["# Experiment A: retention of the name's writes (" + ("CrossCodeEval cross-file-only" if a.bench == "cceval" else "RepoBench rbxfile, labels from the same-path plain teacher-forced runs") + ", CPU fp32)\n"]
    for tag in a.tags.split(","):
        p = os.path.join(R, "retention", f"{tag}{'' if a.bench == 'cceval' else '_' + a.bench}.pt")
        if not os.path.exists(p):
            continue
        res = torch.load(p, weights_only=False)
        lab = {}
        lf = os.path.join(R, "bench", f"{tag}_cceval_ctx.jsonl")
        if a.bench == "rbxfile":
            lf = os.path.join(R, "bench_fix", f"{tag}_vwbb_rbxfile_plain_tf.jsonl")
        if not os.path.exists(lf):
            lf = os.path.join(R, "bench", f"{tag}_cceval_ctx_full.jsonl")
        for l in open(lf):
            r = json.loads(l)
            if r.get("prefix") is not None:
                lab[r["id"]] = int(not r["prefix"])                    # 1 = wrong
        res = [x for x in res if x["id"] in lab]
        y = [lab[x["id"]] for x in res]
        nL = len(res[0]["layers"])
        share = torch.stack([torch.stack([L["share"] for L in x["layers"]]) for x in res])       # [n, layers, heads]
        # retention that underflows fp32 (Mamba-2 8B, GLA) gives -inf and inf - inf = NaN: both mean "fully decayed"
        nn = lambda t: t.float().nan_to_num(nan=float("-inf"))
        best_ret = torch.stack([torch.stack([nn(L["log_ret"]).max() for L in x["layers"]]) for x in res])   # [n, layers]
        out.append(f"## {tag} (n={len(res)}, wrong {sum(y)})\n")
        # 1. prediction
        mean_share = share.max(-1).values.mean(0)
        layers_ref = RESTORE.get(tag) or set(torch.topk(mean_share, 5).indices.tolist())
        ref_name = "state-restore set" if tag in RESTORE else "top-5 readout layers (no restore run for this model)"
        feats = {
            "readout share, sum over layers and heads": share.sum((1, 2)),
            "readout share, max head per layer, summed": share.max(-1).values.sum(1),
            f"readout share in the {ref_name}": share[:, sorted(layers_ref)].sum((1, 2)),
            "best log retention, max over layers": best_ret.max(1).values,
        }
        out.append("| predictor (lower = more likely wrong) | AUROC for wrong [95% CI] |\n|---|---|")
        for name, f in feats.items():
            sc = (-f).tolist()
            lo, hi = boot_auc(sc, y)
            out.append(f"| {name} | {auroc(sc, y):.3f} [{lo:.3f}, {hi:.3f}] |")
        # 2. layers
        gap = share.max(-1).values[[i for i, v in enumerate(y) if not v]].mean(0) - \
            share.max(-1).values[[i for i, v in enumerate(y) if v]].mean(0)
        top = torch.topk(mean_share, 5).indices.sort().values.tolist()
        topg = torch.topk(gap, 5).indices.sort().values.tolist()
        if tag in RESTORE:
            out.append(f"\nTop-5 layers by mean readout share: {top}; by (right - wrong) share: {topg}; "
                       f"state-restore set: {sorted(RESTORE[tag])}; overlap {len(set(top) & RESTORE[tag])} / "
                       f"{len(set(topg) & RESTORE[tag])} of 5.\n")
        else:
            out.append(f"\nTop-5 layers by mean readout share: {top}; by (right - wrong) share: {topg}.\n")
        out.append("| layer | mean max-head share | right − wrong |\n|---|---|---|")
        for l in range(nL):
            out.append(f"| {l}{' *' if l in layers_ref else ''} | {mean_share[l]:.3f} | {gap[l]:+.3f} |")
        # 3. decay vs erase in the restore layers, for the head with the largest share (per item and layer)
        dec, era = [], []
        for x in res:
            for l in layers_ref:
                L = x["layers"][l]
                h = int(L["share"].argmax())
                j = int(nn(L["log_ret"][:, h]).argmax())                # best-kept name token
                dec.append(float(nn(L["log_decay"][j, h]))); era.append(float(L["log_erase"][j, h].nan_to_num(0.0)))
        md = sorted(dec)[len(dec) // 2]; me = sorted(era)[len(era) // 2]
        out.append(f"\n{ref_name.capitalize()}, top readout head, best-kept name token: median log decay {md:.2f}, "
                   f"median log erase {me:.2f} (nats; retention = exp(decay + erase)).\n")
        # 4. which tokens remove it (restore layers): share of the total log-loss vs share of tokens, by type / region
        loss_t, cnt_t = {}, {}
        for x in res:
            T = x["T"]; s0 = min(x["name_pos"]) + 1
            toks = x["tokens"]
            # a key direction that decays to exactly 0 (fp32 underflow, GLA) makes later log-ratios undefined: dropped
            tl = sum(x["layers"][l]["tok_loss"].float().nan_to_num(0.0, posinf=0.0, neginf=0.0) for l in layers_ref)
            for u in range(s0, T + 1):
                ty = tok_type(toks[u])
                loss_t[ty] = loss_t.get(ty, 0.0) - float(tl[u]); cnt_t[ty] = cnt_t.get(ty, 0) + 1
        tot_l, tot_c = sum(loss_t.values()), sum(cnt_t.values())
        out.append("| token type (after the name, up to the call) | share of tokens | share of name loss | ratio |\n"
                   "|---|---|---|---|")
        for ty in sorted(loss_t, key=lambda t: -loss_t[t]):
            st, sl = cnt_t[ty] / tot_c, loss_t[ty] / tot_l
            out.append(f"| {ty} | {100 * st:.1f}% | {100 * sl:.1f}% | {sl / st:.2f} |")
        out.append("")
    path = os.path.join(R, a.out)
    open(path, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
