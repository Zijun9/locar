"""Learned gate for the cache read-out (CPU, from the diag_gate_null.py dumps; no new model runs).
Per item, gold-free features at the first decode step:
  top-1 cos (budget-free) over all key (layer, head): max, mean, mean of the 3 largest;
  null margin: max over (layer, head) of top-1 cos minus the null threshold (95% quantile on swapped-block prompts of
    the training half);
  block shift: KL(p || p0) and the mass moved onto the block's identifier starts;
  block read-out share at the key layers (gate/{tag}.pt, summed); log cache size.
Label (training half only): xfile vs not. Logistic regression (torch, L2), strict two-fold on md5 halves: fit on one
half, score the other, swap, pool. The decision threshold is also picked on the training half, by the simulated
change of (first-id + ES) over its items, using the existing per-item outputs (gate closed = the plain output, which is
bit-identical to plain: firing.md). Labels from the gold bucket are used only in the training half, like the layer
picks; the reported half never informs its own gate.
Reported: AUROC xfile vs absent / vs infile, and the simulated read-out with the learned gate vs plain (absent items
were subsampled 1/3 in the dump; "all" re-weights them by 3).
  python tpu/analyze_learned_gate.py   ->  $RESULTS/learned_gate.md
"""
import glob
import hashlib
import json
import math
import os

import torch

from analyze_fix import R, first, rows
from analyze_gate_select import auroc
from analyze_scoreboard import ci3, comp, fmt, fx

md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
NAMES = {"deltanet": "m-a-p DN", "fh_deltanet_1.3b": "fla-hub DN 1.3B", "gdn": "m-a-p GDN", "gla": "m-a-p GLA"}
KEY = {"deltanet": [13, 14, 15, 16, 17, 18], "fh_deltanet_1.3b": [11, 14, 15, 16, 17, 19], "gdn": [10, 17, 18, 20, 21],
       "gla": [12, 13, 17, 19, 20, 21]}


def readout_runs(tag, halves):
    sol = lambda i: halves.get(i, md5(i))
    if tag == "gdn":
        return fx("gdn_vwbb_plainpath"), fx("gdn_vwbb_vwbb0.5_cap2048")
    if tag == "deltanet":
        return fx("deltanet_vwbb_plainpath"), comp(fx("deltanet_vwbb_vwbb0.5_pickA_cap2048"), fx("deltanet_vwbb_vwbb0.5_pickB_cap2048"), sol)
    if tag == "fh_deltanet_1.3b":
        return fx("fh_deltanet_1.3b_vwbb_plainpath"), comp(fx("fh_deltanet_1.3b_vwbb_retpick_h0"), fx("fh_deltanet_1.3b_vwbb_retpick_h1"), md5)
    return rows(os.path.join(R, "bench", "gla_cceval_ctx_full.jsonl")), comp(fx("gla_vwbb_vwbb0.5"), fx("gla_vwbb_vwbb0.5_pickB"), sol)


def logreg(X, y, l2=1e-2, it=500):
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=it)
    def clos():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y) + l2 * (w ** 2).sum()
        loss.backward(); return loss
    opt.step(clos)
    return w.detach(), b.detach()


def main():
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    out = ["# Learned gate for the cache read-out (two-fold logistic regression on gold-free first-step features)\n"]
    for tag, nm in NAMES.items():
        d = {}
        for f in sorted(glob.glob(os.path.join(R, "gate_null", f"{tag}.part*.pt"))):
            d.update(torch.load(f))
        if not d:
            out.append(f"## {nm}: dump not finished\n"); continue
        share = torch.load(os.path.join(R, "gate", f"{tag}.pt"))
        ids = [i for i in d if share.get(i) is not None]
        real = {i: torch.stack([d[i]["real"][k].float() for k in sorted(d[i]["real"])]) for i in ids}
        swap = {i: torch.stack([d[i]["swap"][k].float() for k in sorted(d[i]["swap"])]) for i in ids}
        lab = {i: float(d[i]["bucket"] == "ctx") for i in ids}
        plain, ro = readout_runs(tag, halves)
        tf = rows(os.path.join(R, "bench", f"{tag}_cceval_ctx_full.jsonl"))
        score, gate = {}, {}
        for f in (0, 1):
            tr, te = [i for i in ids if md5(i) != f], [i for i in ids if md5(i) == f]
            thr = torch.quantile(torch.stack([swap[i] for i in tr]), 0.95, dim=0)
            def feats(i):
                t = real[i].flatten()
                return [float(t.max()), float(t.mean()), float(t.topk(3).values.mean()), float((real[i] - thr).max()),
                        d[i]["kl"], d[i]["shift"], float(share[i].float()[KEY[tag]].sum()), math.log1p(d[i]["cache"])]
            Xtr = torch.tensor([feats(i) for i in tr]); mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
            w, b = logreg((Xtr - mu) / sd, torch.tensor([lab[i] for i in tr]))
            s = lambda i: float(((torch.tensor(feats(i)) - mu) / sd) @ w + b)
            # threshold on the training half by the simulated change of first-id + ES over its items (absent x3)
            sim = [i for i in tr if i in plain and i in ro and i in tf and tf[i].get("name")]
            wt = lambda i: 3.0 if d[i]["bucket"] == "absent" else 1.0
            gain = lambda i: (first(ro[i]["pred"], tf[i]["name"]) - first(plain[i]["pred"], tf[i]["name"])) + (ro[i]["es"] - plain[i]["es"])
            best, best_c = 1e9, None
            for c in sorted({s(i) for i in sim}) + [1e9]:
                v = sum(wt(i) * gain(i) for i in sim if s(i) >= c)
                if best_c is None or v > best:
                    best, best_c = v, c
            for i in te:
                score[i] = s(i); gate[i] = score[i] >= best_c
        B = {i: d[i]["bucket"] for i in ids}
        sc = lambda bk: [score[i] for i in ids if B[i] == bk]
        out.append(f"## {nm} (xfile {len(sc('ctx'))}, infile {len(sc('infile'))}, absent {len(sc('absent'))} subsampled)\n")
        out.append(f"AUROC xfile vs absent {auroc(sc('ctx'), sc('absent')):.3f}, xfile vs infile {auroc(sc('ctx'), sc('infile')):.3f}; "
                   f"gate open: xfile {100 * sum(gate[i] for i in ids if B[i] == 'ctx') / max(1, len(sc('ctx'))):.0f}%, "
                   f"infile {100 * sum(gate[i] for i in ids if B[i] == 'infile') / max(1, len(sc('infile'))):.0f}%, "
                   f"absent {100 * sum(gate[i] for i in ids if B[i] == 'absent') / max(1, len(sc('absent'))):.0f}%\n")
        sim = [i for i in ids if i in plain and i in ro and i in tf and tf[i].get("name")]
        g = lambda i: ro[i] if gate[i] else plain[i]
        out.append("| bucket | metric | ungated read-out − plain | learned-gate read-out − plain |\n|---|---|---|---|")
        for bk in ("ctx", "infile", "absent", "all"):
            s_ = [i for i in sim if bk == "all" or B[i] == bk]
            if bk == "all":   # re-weight the 1/3 absent subsample
                s_ = s_ + [i for i in s_ if B[i] == "absent"] * 2
            for mname, fn in (("first-id", lambda r, i: first(r[i]["pred"], tf[i]["name"])), ("ES", lambda r, i: r[i]["es"])):
                out.append(f"| {bk} | {mname} | {fmt(ci3([fn(ro, i) - fn(plain, i) for i in s_]))} | "
                           f"{fmt(ci3([(fn(ro, i) if gate[i] else fn(plain, i)) - fn(plain, i) for i in s_]))} |")
        out.append("")
    open(os.path.join(R, "learned_gate.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
