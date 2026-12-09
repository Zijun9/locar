"""Selectivity pre-check of two gold-free gates from diag_gate_null.py dumps (first decode step, CCEval subsample).
  null-calibrated gate : per (key layer, head) threshold = q-quantile of the budget-free top-1 cos on swapped-block
                         prompts of the calibration fold (md5 half); an item of the other half fires if any (layer,
                         head) top-1 cos on its real prompt reaches the threshold. Item score = max over (layer, head)
                         of (top-1 cos - threshold). Two-fold: thresholds from one half, scored on the other, pooled.
  block shift          : KL(p || p0) and the probability mass moved onto first subtokens of the block's identifiers
                         (p with the block, p0 without it).
  fixed tau 0.5        : budget-free top-1 cos >= 0.5 in any key (layer, head), for comparison.
Reported: firing rate per bucket and AUROC xfile vs absent / xfile vs infile (buckets only for reporting).
  python tpu/analyze_gate_null.py   ->  $RESULTS/gate_null.md
"""
import glob
import hashlib
import os

import torch

from analyze_gate_select import auroc
from analyze_fix import R

md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
NAMES = {"deltanet": "m-a-p DN", "fh_deltanet_1.3b": "fla-hub DN 1.3B", "gdn": "m-a-p GDN", "gla": "m-a-p GLA"}


def load(tag):
    d = {}
    for f in sorted(glob.glob(os.path.join(R, "gate_null", f"{tag}.part*.pt"))):
        d.update(torch.load(f))
    return d


def mat(rec):
    return torch.stack([rec[k].float() for k in sorted(rec)])          # [layers, H]


def main():
    out = ["# Gold-free gate selectivity pre-check (first decode step, CCEval subsample: all xfile and infile, 1/3 of absent)\n"]
    for tag, nm in NAMES.items():
        d = load(tag)
        if not d:
            out.append(f"## {nm}: not run\n"); continue
        ids = list(d)
        B = {i: d[i]["bucket"] for i in ids}
        cnt = {b: sum(B[i] == b for i in ids) for b in ("ctx", "infile", "absent")}
        out.append(f"## {nm} (xfile {cnt['ctx']}, infile {cnt['infile']}, absent {cnt['absent']})\n")
        out.append("| gate | fired xfile | fired infile | fired absent | AUROC xfile vs absent | AUROC xfile vs infile |")
        out.append("|---|---|---|---|---|---|")
        real = {i: mat(d[i]["real"]) for i in ids}
        swap = {i: mat(d[i]["swap"]) for i in ids}

        def row(lab, fired, score):
            r = lambda b: f"{100 * sum(fired[i] for i in ids if B[i] == b) / max(1, cnt[b]):.0f}%" if fired else "–"
            s = lambda b: [score[i] for i in ids if B[i] == b]
            out.append(f"| {lab} | {r('ctx')} | {r('infile')} | {r('absent')} | {auroc(s('ctx'), s('absent')):.3f} | "
                       f"{auroc(s('ctx'), s('infile')):.3f} |")

        sc = {i: float(real[i].max()) for i in ids}
        row("fixed tau 0.5 (top-1 cos, budget-free)", {i: sc[i] >= 0.5 for i in ids}, sc)
        for q in (0.95, 0.99):
            fired, score = {}, {}
            for f in (0, 1):
                cal = torch.stack([swap[i] for i in ids if md5(i) != f])          # [N, layers, H]
                thr = torch.quantile(cal, q, dim=0)
                for i in ids:
                    if md5(i) == f:
                        m = real[i] - thr
                        fired[i], score[i] = bool((m >= 0).any()), float(m.max())
            row(f"null-calibrated, q {q} (two-fold)", fired, score)
        row("block shift: KL(p || p0)", None, {i: d[i]["kl"] for i in ids})
        row("block shift: mass onto block identifier starts", None, {i: d[i]["shift"] for i in ids})
        out.append("")
    open(os.path.join(R, "gate_null.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
