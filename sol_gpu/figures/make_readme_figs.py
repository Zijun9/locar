"""Figures for README.md -> figures/readme/*.png.

Reads per-example outputs on Sol (results/bench, results/bench_mech) where the figure needs CIs or per-set values, and the
phase-1 tables in sol_gpu/results/phase1_controlled. Numbers that only exist as hand-written tables are copied into the dicts
marked COPIED below, with the source table named next to each. Run from the repo root: python sol_gpu/figures/make_readme_figs.py
"""
import json
import os
import random
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.expanduser("~") + "/project"
B, MECH, P1 = f"{ROOT}/results/bench", f"{ROOT}/results/bench_mech", f"{ROOT}/results/phase1_controlled"
OUT = f"{ROOT}/figures/readme"

# one color per model in every figure (Transformer neutral gray)
COL = {"transformer": "#7d7c78", "gla": "#eb6834", "deltanet": "#1baf7a", "gdn": "#2a78d6", "gdn_h3": "#e87ba4",
       "gdn_h12": "#6250d6", "nv_transformer": "#7d7c78", "nv_mamba2": "#008300", "nv_hybrid": "#e87ba4"}
LAB = {"transformer": "Transformer", "gla": "GLA", "deltanet": "DeltaNet", "gdn": "GDN", "gdn_h3": "GDN 3-1",
       "gdn_h12": "GDN 12-1", "nv_transformer": "Transformer", "nv_mamba2": "Mamba-2", "nv_hybrid": "Mamba-2 hybrid"}
MAP = ["transformer", "gla", "deltanet", "gdn", "gdn_h3", "gdn_h12"]
NV = ["nv_transformer", "nv_mamba2", "nv_hybrid"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}


def boot(v, n=2000, seed=0):
    rng = random.Random(seed); m = []
    for _ in range(n):
        s = [v[rng.randrange(len(v))] for _ in v]; m.append(100 * sum(s) / len(s))
    m.sort(); return m[int(0.025 * n)], m[int(0.975 * n) - 1]


def pct(v):
    return 100 * sum(v) / len(v)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}", dpi=150, bbox_inches="tight"); plt.close(fig); print("wrote", name)


def bars_ci(ax, tags, acc, ci, noctx=None, ylabel=None):
    x = range(len(tags))
    ax.bar(x, acc, width=0.62, color=[COL[t] for t in tags], zorder=2)
    ax.errorbar(x, acc, yerr=[[a - c[0] for a, c in zip(acc, ci)], [c[1] - a for a, c in zip(acc, ci)]],
                fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
    if noctx is not None:
        ax.scatter(x, noctx, marker="_", s=260, color=INK, linewidths=2, zorder=4, label="no context")
    for i, a in zip(x, acc):
        ax.text(i, 2, f"{a:.1f}", ha="center", va="bottom", fontsize=8, color="white", fontweight="bold", zorder=5)
    ax.set_xticks(list(x)); ax.set_xticklabels([LAB[t] for t in tags], rotation=20, ha="right")
    ax.set_ylim(0, 100)
    if ylabel:
        ax.set_ylabel(ylabel)


# 1. gap -----------------------------------------------------------------------------------------------------------
def fig_gap():
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.2), gridspec_kw={"width_ratios": [6, 3]})
    for row, bench in enumerate(("cceval", "rbxfile")):
        for col, grp in enumerate((MAP, NV)):
            ax = axs[row][col]
            if bench == "cceval":
                d = {t: load(f"{B}/{t}_cceval_ctx.jsonl") for t in grp}
                nc = {t: load(f"{B}/{t}_cceval_noctx.jsonl") for t in grp}
                ref = d[grp[0]]
                ids = sorted(i for i in set.intersection(*[set(v) for v in d.values()])
                             if ref[i].get("prefix") is not None and ref[i]["name"] and ref[i]["name_in_ctx"] and not ref[i]["name_in_infile"])
                v = {t: [int(d[t][i]["prefix"]) for i in ids] for t in grp}
                vn = {t: [int(nc[t][i]["prefix"]) for i in ids if i in nc[t]] for t in grp}
                title = f"CrossCodeEval, {'m-a-p 1.3B' if col == 0 else 'NVIDIA 8B'} (n={len(ids)})"
            else:
                d = {t: load(f"{B}/{t}_rbxfile.jsonl") for t in grp}
                ids = sorted(set.intersection(*[set(x) for x in d.values()]))
                v = {t: [int(d[t][i]["ctx"]["prefix"]) for i in ids] for t in grp}
                vn = {t: [int(d[t][i]["noctx"]["prefix"]) for i in ids] for t in grp}
                title = f"RepoBench, {'m-a-p 1.3B' if col == 0 else 'NVIDIA 8B'} (n={len(ids)})"
            bars_ci(ax, grp, [pct(v[t]) for t in grp], [boot(v[t]) for t in grp], [pct(vn[t]) for t in grp],
                    "first-token accuracy (%)" if col == 0 else None)
            ax.set_title(title, fontsize=9, color=INK, loc="left")
    axs[0][0].legend(loc="upper right", frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "fig1_gap.png")


# 2. phase-1 insertion -------------------------------------------------------------------------------------------------
def fig_insertion():
    txt = open(f"{P1}/tables.md").read().split("# NVIDIA 8B")[0].split("## metric = full")[0]
    t2 = txt.split("### Table 2:")[1].split("###")[0]
    names = {"Transformer": "transformer", "GLA": "gla", "DeltaNet": "deltanet", "GDN": "gdn", "GDN hybrid 3:1": "gdn_h3",
             "GDN hybrid 12:1": "gdn_h12"}
    gap = {}
    for line in t2.splitlines():
        c = [x.strip() for x in line.strip("|").split("|")]
        if c and c[0] in names:
            gap[names[c[0]]] = [float(re.match(r"([+-]?[\d.]+)", x).group(1)) for x in c[1:6]]  # 0,4,8,16,32 defs
    rep = {}
    for line in open(f"{P1}/filler.md"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if c and c[0] in names:  # cols: n, 0 defs, 8 defs, 8 cmt, 8 rep, 32 defs, 32 cmt, 32 rep
            f = [float(re.match(r"([+-]?[\d.]+)", x).group(1)) for x in c[2:]]
            rep[names[c[0]]] = (f[0] - f[3], f[0] - f[6])
    K = [0, 4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ends = []
    for t in MAP:
        drop = [gap[t][0] - g for g in gap[t]]
        ax.plot(K, drop, color=COL[t], lw=2, marker="o", ms=4)
        ax.plot([0, 8, 32], [0, *rep[t]], color=COL[t], lw=1.2, ls="--", marker="s", ms=3.5, alpha=0.9)
        ends.append([drop[-1], t])
    ends.sort()
    for k in range(1, len(ends)):  # keep end labels at least 2.2 points apart
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 2.2)
    for y, t in ends:
        ax.text(33, y, LAB[t], va="center", color=INK, fontsize=8)
    ax.set_xticks(K); ax.set_xlabel("number of inserted definitions")
    ax.set_ylabel("drop in first-token accuracy above\nthe no-definition baseline (points)")
    ax.set_xlim(-1, 38)
    ax.text(0.01, 0.98, "solid: inserted definitions   dashed: repeated line of the same length (8, 32)",
            transform=ax.transAxes, va="top", fontsize=8, color=INK2)
    save(fig, "fig2_insertion.png")


# 3. decay vs overwrite --------------------------------------------------------------------------------------------
# COPIED from sol_gpu/results/mechanism/bench_mech.md (T t100 / t0), bench_decay_rbfix.md, bench_rbswap.md
DECAY = {"CrossCodeEval (n=363)": {"transformer": (77.4, None, 82.6), "gdn": (60.1, 75.8, 75.8), "gla": (34.7, 43.8, 69.7)},
         "RepoBench (n=343)": {"transformer": (61.5, None, 74.9), "gdn": (49.3, 68.8, 71.1), "gla": (32.1, 42.0, 65.6)}}


def shaded(ax, x, h, color, alphas, labels, w=0.26):
    for k, (v, a, lab) in enumerate(zip(h, alphas, labels)):
        xi = x + (k - 1) * w
        if v is None:
            ax.text(xi, 1, "n/a", ha="center", va="bottom", fontsize=7, color=INK2); continue
        ax.bar(xi, v, width=w - 0.03, color=color, alpha=a, zorder=2, edgecolor=color, linewidth=0.8)
        ax.text(xi, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)


def fig_decay():
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, (title, d) in zip(axs, DECAY.items()):
        for x, t in enumerate(d):
            shaded(ax, x, d[t], COL[t], (0.35, 0.65, 1.0), ("as is", "writes dropped", "span deleted"))
        ax.set_xticks(range(len(d))); ax.set_xticklabels([LAB[t] for t in d]); ax.set_ylim(0, 100)
        ax.set_title(f"{title}, m-a-p 1.3B", fontsize=9, loc="left", color=INK)
    axs[0].set_ylabel("first-token accuracy (%)")
    axs[0].text(0.01, 0.98, "bars left to right: as is / span writes dropped (decay kept) / span deleted",
                transform=axs[0].transAxes, va="top", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "fig3_decay.png")


# 4. localization ----------------------------------------------------------------------------------------------------
SETS = {"gdn": ("top5", "top5"), "deltanet": ("topA", "topB"), "gla": ("topA", "topB")}


def fig_restore():
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for x, (t, (ka, kb)) in enumerate(SETS.items()):
        rows = [json.loads(l) for l in open(f"{MECH}/{t}_swapsets.jsonl")]
        idx = {r["id"]: k for k, r in enumerate(json.loads(l) for l in open(f"{MECH}/{t}_swap.jsonl"))}
        wrong = [r for r in rows if r["none"] == 0]
        A = [r for r in wrong if idx[r["id"]] % 2 == 0]; Bh = [r for r in wrong if idx[r["id"]] % 2 == 1]
        net = lambda rr, k: 100 * sum(r[k] - r[k + "_ctrl"] for r in rr) / len(rr)  # noqa: E731
        vals = [net(Bh, ka), net(A, kb), net(wrong, "all")]
        rnd = [net(wrong, k) for k in rows[0] if k.startswith("rand") and not k.endswith("_ctrl")]
        for k, (v, a) in enumerate(zip(vals, (1.0, 1.0, 0.45))):
            xi = x + (k - 1.5) * 0.2
            ax.bar(xi, v, width=0.17, color=COL[t], alpha=a, zorder=2)
            ax.text(xi, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
        jit = random.Random(t)
        ax.scatter([x + 0.3 + jit.uniform(-0.05, 0.05) for _ in rnd], rnd, s=10, color=INK2, zorder=3)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{LAB[t]}" for t in SETS])
    ax.set_ylabel("net rescue of wrong examples (%)\n(real name − fake-name control)"); ax.set_ylim(-5, 80)
    ax.text(0.01, 0.98, "per model: picked 5 layers, each scored on the other half (2 dark bars);\n"
            "all 24 layers (light bar); 20 random 5-layer sets (dots)", transform=ax.transAxes, va="top", fontsize=8, color=INK2)
    save(fig, "fig4_restore.png")


# 5. hybrid attention -------------------------------------------------------------------------------------------------
def fig_hybrid():
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw={"width_ratios": [5, 2]}, sharey=True)
    for ax, t, layers in ((axs[0], "gdn_h3", [2, 5, 8, 11, 14, 17, 20, 23]), (axs[1], "gdn_h12", [11, 23])):
        rr = [json.loads(l) for l in open(f"{MECH}/{t}_masklayers.jsonl")]
        nc = load(f"{B}/{t}_cceval_noctx.jsonl")
        keys = ["none"] + [f"block_{l}" for l in layers] + ["all"]
        labs = ["none"] + [f"L{l}" for l in layers] + ["all"]
        vals = [pct([r[k] for r in rr]) for k in keys]
        ax.bar(range(len(keys)), vals, width=0.65, color=COL[t], zorder=2,
               alpha=1.0)
        for i, v in enumerate(vals):
            ax.text(i, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
        base = pct([int(nc[r["id"]]["prefix"]) for r in rr if r["id"] in nc])
        ax.axhline(base, color=INK, lw=1, ls="--", zorder=3)
        ax.text(-0.45, base - 1.5, f"no context {base:.1f}", ha="left", va="top", fontsize=7.5, color=INK)
        ax.set_xticks(range(len(keys))); ax.set_xticklabels(labs)
        ax.set_title(f"{LAB[t]} hybrid, CrossCodeEval (n={len(rr)})", fontsize=9, loc="left", color=INK)
    axs[0].set_ylabel("first-token accuracy (%)"); axs[0].set_ylim(0, 100)
    fig.supxlabel("attention layer(s) blocked from the cross-file block (none = no blocking)", fontsize=9, color=INK)
    fig.tight_layout()
    save(fig, "fig5_hybrid.png")


# 6. fixes -----------------------------------------------------------------------------------------------------------
# COPIED: CrossCodeEval plain levels from sol_gpu/results/fixes/bench_gate_vsT.md, changes [CI] from bench_fix_pooled.md
# (ctx, first-id); RepoBench from bench_rbfix.md (cross-file-only, prefix).
FIX = {
    "CrossCodeEval generation, first identifier (n=363)": {
        "ref": {"Transformer": 43.0, "Transformer + CAD": 47.4},
        "gdn": (20.4, [(4.7, 2.8, 6.9), (8.3, 5.2, 11.3), (14.6, 10.7, 18.5)]),
        "gla": (9.9, [(8.0, 5.0, 11.0), (4.7, 1.9, 7.4), (11.8, 7.4, 16.3)]),
        "deltanet": (21.5, [(7.2, 4.4, 9.9), (8.5, 5.5, 11.8), (16.0, 11.3, 20.9)])},
    "RepoBench, teacher-forced first-token metric (n=344)": {
        "ref": {"Transformer": 61.6, "Transformer + CAD": 67.7},
        "gdn": (49.1, [(7.3, 4.4, 10.5), (3.5, 1.2, 6.1), (12.5, 8.7, 16.6)]),
        "gla": (32.6, [(7.3, 4.1, 10.8), (2.9, 0.3, 5.8), (12.5, 8.1, 16.9)]),
        "deltanet": (50.9, [(3.2, 0.9, 5.8), (4.9, 2.3, 7.8), (10.5, 6.7, 14.2)])}}


def fig_fix():
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
    meth = ["plain", "refresh", "CAD", "combo"]
    for ax, (title, d) in zip(axs, FIX.items()):
        for x, t in enumerate(("gdn", "gla", "deltanet")):
            plain, ch = d[t]
            for k, a in enumerate((0.3, 0.55, 0.55, 1.0)):
                xi = x + (k - 1.5) * 0.2
                if k == 0:
                    v, lo, hi = plain, plain, plain
                else:
                    c, l, h = ch[k - 1]; v, lo, hi = plain + c, plain + l, plain + h
                ax.bar(xi, v, width=0.17, color=COL[t], alpha=a, zorder=2, hatch="//" if k == 2 else None,
                       edgecolor="white" if k == 2 else COL[t], linewidth=0)
                if k:
                    ax.errorbar(xi, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2, zorder=3)
                ax.text(xi, 1, meth[k], rotation=90, ha="center", va="bottom", fontsize=6.5, color=INK, zorder=4)
        for (lab, v), ls in zip(d["ref"].items(), (":", "--")):
            ax.axhline(v, color=COL["transformer"], lw=1.2, ls=ls, zorder=1)
            ax.text(1.5, v + 0.8, f"{lab} {v:.1f}", ha="center", fontsize=7.5, color=INK)
        ax.set_xticks(range(3)); ax.set_xticklabels([LAB[t] for t in ("gdn", "gla", "deltanet")])
        ax.set_title(title, fontsize=9, loc="left", color=INK); ax.set_xlim(-0.5, 2.5)
    axs[0].set_ylabel("accuracy on cross-file-only names (%)"); axs[0].set_ylim(0, 75)
    fig.tight_layout()
    save(fig, "fig6_fix.png")


if __name__ == "__main__":
    fig_gap(); fig_insertion(); fig_decay(); fig_restore(); fig_hybrid(); fig_fix()
