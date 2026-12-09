"""Qwen3.5 analysis-only summary (qwen_analysis.py outputs): CCEval cross-file-only items (name only in the block,
Qwen tokenizer), teacher-forced first-token and prefix accuracy per arm with paired bootstrap 95% CI vs plain; the
gold-free attention-layer ranking (mean attention mass of the last prompt token on the block) vs the blocking effect;
GDN-layer key geometry.
  python tpu/analyze_qwen.py   ->  $RESULTS/qwen_analysis.md
"""
import glob
import json
import os
import random

import torch

R = os.environ.get("RESULTS", "results_tpu")


def ci(d, n=2000, seed=0):
    rng = random.Random(seed)
    v = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return f"{sum(d) / len(d):+.1f} [{v[int(0.025 * n)]:+.1f}, {v[int(0.975 * n) - 1]:+.1f}]"


def main():
    out = ["# Qwen3.5 Base, analysis only (HF reference, CPU fp32; CCEval cross-file-only, teacher-forced)\n"]
    for tag, nm in (("qwen35_08b", "Qwen3.5-0.8B-Base"), ("qwen35_2b", "Qwen3.5-2B-Base")):
        rows = []
        for f in sorted(glob.glob(os.path.join(R, "qwen", f"{tag}.part*.json"))):
            rows += [json.loads(l) for l in open(f)]
        rows = [r for r in rows if r.get("plain") and all(v for k, v in r.items() if k not in ("id", "share"))]
        if not rows:
            continue
        arms = [k for k in rows[0] if k not in ("id", "share")]
        out.append(f"## {nm} (n={len(rows)} items)\n")
        out.append("| arm | first-token | Δ vs plain | prefix | Δ vs plain |\n|---|---|---|---|---|")
        for a in arms:
            f = [100.0 * r[a]["first"] for r in rows]; p = [100.0 * r[a]["prefix"] for r in rows]
            f0 = [100.0 * r["plain"]["first"] for r in rows]; p0 = [100.0 * r["plain"]["prefix"] for r in rows]
            out.append(f"| {a} | {sum(f) / len(f):.1f} | {ci([x - y for x, y in zip(f, f0)]) if a != 'plain' else '–'} | "
                       f"{sum(p) / len(p):.1f} | {ci([x - y for x, y in zip(p, p0)]) if a != 'plain' else '–'} |")
        layers = sorted(int(k) for k in rows[0]["share"])
        sh = {l: sum(r["share"][str(l)] for r in rows) / len(rows) for l in layers}
        drop = {l: sum(100.0 * (r["plain"]["prefix"] - r[f"block_{l}"]["prefix"]) for r in rows) / len(rows) for l in layers}
        out.append("\n| attention layer | mean block share of the last token (gold-free) | prefix drop when blocked |\n|---|---|---|")
        for l in layers:
            out.append(f"| {l} | {sh[l]:.3f} | {drop[l]:+.1f} |")
        rk = lambda d: {l: i for i, l in enumerate(sorted(d, key=lambda x: -d[x]))}
        a_, b_ = rk(sh), rk(drop)
        out.append(f"\nTop layer by share: {min(a_, key=a_.get)}; by blocking drop: {min(b_, key=b_.get)}; "
                   f"rank agreement (Spearman over {len(layers)} layers): "
                   f"{1 - 6 * sum((a_[l] - b_[l]) ** 2 for l in layers) / (len(layers) * (len(layers) ** 2 - 1)):+.2f}\n")
        kp = os.path.join(R, "qwen", f"{tag}_keygeom_raw.pt")
        if os.path.exists(kp):
            K = torch.load(kp)
            out.append("| GDN layer | mean pairwise key cos | effective rank |\n|---|---|---|")
            for li, d in sorted(K.items()):
                n = d["n"]
                mpc = ((n * (d["su"] / n).pow(2).sum(-1) - 1) / (n - 1)).mean()
                mu = d["sk"] / n
                cov = d["skk"] / n - torch.einsum("hi,hj->hij", mu, mu)
                ev = torch.linalg.eigvalsh(cov).clamp_min(0)
                p = ev / ev.sum(-1, keepdim=True).clamp_min(1e-12)
                er = torch.exp(-(p * p.clamp_min(1e-12).log()).sum(-1)).mean()
                out.append(f"| {li} | {float(mpc):.3f} | {float(er):.1f} |")
            out.append("")
    open(os.path.join(R, "qwen_analysis.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
