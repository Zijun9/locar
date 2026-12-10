"""Figure 2: where and how the name is lost. Numbers typed from the result files named next to them."""
import json
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from style import C, EB, TEXT_W, save

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "docs", "figures")
J = json.load(open(os.path.join(HERE, "..", "..", "docs", "frozen_numbers.json")))

# (a) prefix-accuracy gap to the same group's Transformer, cross-file-only names, m-a-p group, paired 95% CI
# CCEval: results_tpu/buckets_map.md; RepoBench: sol_gpu/results/benchmarks/bench_rbxfile.md;
# LCA: results_tpu/buckets_lca.md; xfile-names: results_tpu/xnames.md
GAP = {
    "CrossCodeEval": {"GLA": (-41.6, -47.1, -36.4), "DeltaNet": (-17.6, -22.3, -12.7), "GDN": (-17.4, -21.8, -12.9),
                      "GDN 3-1": (0.8, -2.2, 3.9), "GDN 6-1": (-3.9, -7.4, -0.6), "GDN 12-1": (-3.3, -6.6, 0.0),
                      "GDN 24-1": (-5.0, -8.8, -1.1)},
    "RepoBench": {"GLA": (-29.4, -35.2, -24.1), "DeltaNet": (-10.2, -16.0, -5.5), "GDN": (-12.2, -17.7, -7.3),
                  "GDN 3-1": (0.0, -4.9, 4.7), "GDN 12-1": (4.1, -0.3, 8.7)},
    "Long Code Arena": {"GLA": (-56.1, -60.1, -52.0), "DeltaNet": (-23.3, -27.5, -19.2), "GDN": (-25.7, -29.8, -21.9),
                        "GDN 3-1": (-1.8, -4.6, 1.2), "GDN 6-1": (-0.5, -3.5, 2.5), "GDN 12-1": (-4.0, -7.3, -0.7),
                        "GDN 24-1": (-5.3, -8.4, -2.2)},
    "xfile-names": {"GLA": (-31.4, -32.9, -29.7), "DeltaNet": (-12.9, -14.3, -11.4), "GDN": (-14.5, -15.9, -13.0),
                    "GDN 3-1": (0.6, -0.7, 1.7), "GDN 6-1": (-1.2, -2.4, 0.1), "GDN 12-1": (0.4, -0.9, 1.7),
                    "GDN 24-1": (-3.7, -5.0, -2.4)},
}
MODELS = ["GLA", "DeltaNet", "GDN", "GDN 3-1", "GDN 6-1", "GDN 12-1", "GDN 24-1"]
MCOL = {"GLA": C["GLA"], "DeltaNet": C["DeltaNet"], "GDN": C["GDN"]}
MARK = {"CrossCodeEval": "o", "RepoBench": "s", "Long Code Arena": "^", "xfile-names": "D"}

# (c) span counterfactual, CrossCodeEval cross-file-only, prefix accuracy (363 items)
# natural / span writes removed (decay kept): sol_gpu/results/mechanism/bench_decay_rbfix.md
# span deleted (call right after the chunk, t0): sol_gpu/results/mechanism/bench_mech.md
SPAN = {"GDN": (60.1, 75.8, 75.8), "GLA": (34.7, 43.8, 69.7)}
SPAN_T = (77.4, 82.6)  # Transformer natural, span deleted (bench_mech.md)

# (d) median log retention of the name's write at the call (nats), split into erase and decay parts
# experiments/retention_attribution.md (CrossCodeEval items; Mamba-2 8B on 358 items)
RET = {"GDN": (-0.55, -0.03), "DeltaNet": (-0.61, 0.0), "GLA": (0.0, -1.37), "Mamba-2 8B": (0.0, -0.59)}


def panel_gap(ax):
    off = {"CrossCodeEval": -0.27, "RepoBench": -0.09, "Long Code Arena": 0.09, "xfile-names": 0.27}
    for i, m in enumerate(MODELS):
        col = MCOL.get(m, C["hyb"])
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#F4F4F4", zorder=0, lw=0)
        for b, d in GAP.items():
            if m not in d:
                continue
            v, lo, hi = d[m]
            y = i + off[b]
            ax.plot([lo, hi], [y, y], color=col, lw=0.8, zorder=2, solid_capstyle="butt")
            ax.plot(v, y, marker=MARK[b], ms=3.0, mfc=col, mec="white", mew=0.4, color=col, zorder=3, ls="none")
    ax.axvline(0, color=C["T"], lw=0.7, zorder=1)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels(MODELS)
    for t, m in zip(ax.get_yticklabels(), MODELS):
        t.set_color(MCOL.get(m, C["hyb"]))
    ax.set_ylim(len(MODELS) - 0.5, -0.6)
    ax.set_xlim(-62, 10)
    ax.xaxis.set_major_locator(mt.MultipleLocator(20))
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("gap to Transformer (points)")
    ax.set_title("a  Gap to Transformer")
    h = [Line2D([], [], marker=MARK[b], ls="none", mfc="#555555", mec="white", mew=0.4, color="#555555", ms=3.5,
                label=b.replace("Long Code Arena", "LCA").replace("CrossCodeEval", "CCEval")) for b in MARK]
    ax.legend(handles=h, loc="lower left", ncol=1, handletextpad=0.1, columnspacing=0.6, borderaxespad=0.2,
              fontsize=6.3)


def panel_restore(fig, spec):
    L = J["restore_layers"]
    sub = spec.subgridspec(3, 1, hspace=0.12)
    axes = []
    for r, (k, name) in enumerate((("GDN", "GDN"), ("DN", "DeltaNet"), ("GLA", "GLA"))):
        ax = fig.add_subplot(sub[r], sharex=axes[0] if axes else None)
        axes.append(ax)
        d = {int(a): v for a, v in L["rescue_real_minus_control"][k].items()}
        picks = L["picked_sets"][k]
        both = set(picks[0]).intersection(*map(set, picks[1:]))
        col = C[name]
        for layer in sorted(d):
            v = d[layer]
            fc = col if layer in both else (C["light"])
            ax.bar(layer, v[0], 0.78, color=fc, zorder=2, lw=0)
            ax.plot([layer, layer], [v[1], v[2]], color="#333333", lw=0.5, zorder=3)
        ax.axhline(0, color="black", lw=0.5, zorder=1)
        ax.set_ylim(-4, 33)
        ax.set_yticks([0, 20])
        ax.text(0.03, 0.95, name, transform=ax.transAxes, fontsize=7, color=col, fontweight="bold", va="top")
        ax.set_xlim(-0.7, 23.7)
        if r < 2:
            ax.tick_params(axis="x", labelbottom=False)
    axes[0].set_title("b  Single-layer state restore")
    axes[1].set_ylabel("rescued (% of wrong)", labelpad=2)
    axes[2].set_xticks(range(0, 24, 4))
    axes[2].set_xlabel("restored layer")
    return axes


def panel_span(ax):
    xs = [0, 1, 2]
    for m, vals in SPAN.items():
        ax.plot(xs, vals, color=C[m], marker="o", ms=3.2, mec="white", mew=0.4, zorder=3)
        ax.text(2.12, vals[2], m, color=C[m], fontsize=7, va="center", fontweight="bold")
    ax.plot([0, 2], SPAN_T, color=C["T"], ls=(0, (3, 2)), lw=0.8, marker="o", ms=2.6, mfc="white", zorder=2)
    ax.text(2.12, SPAN_T[1], "T", color=C["T"], fontsize=7, va="center", fontweight="bold")
    # annotate what each step isolates
    g = SPAN["GDN"]; l = SPAN["GLA"]
    ax.annotate("", xy=(1, g[1]), xytext=(0, g[0]), arrowprops=dict(arrowstyle="-", lw=0))
    ax.text(0.5, (g[0] + g[1]) / 2 + 4, f"+{g[1]-g[0]:.1f}", color=C["GDN"], fontsize=6.5, ha="center")
    ax.text(1.55, (l[1] + l[2]) / 2 - 3, f"+{l[2]-l[1]:.1f}", color=C["GLA"], fontsize=6.5, ha="left")
    ax.set_xticks(xs)
    ax.set_xticklabels(["as is", "span writes\nremoved", "span\ndeleted"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.2, 2.5)
    ax.set_ylim(28, 88)
    ax.yaxis.set_major_locator(mt.MultipleLocator(20))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_ylabel("prefix accuracy (%)", labelpad=2)
    ax.set_title("c  Span counterfactual")


def panel_ret(ax):
    names = list(RET)
    for i, m in enumerate(names):
        e, d = RET[m]
        col = C.get(m.split()[0], C["Mamba-2"])
        ax.barh(i - 0.18, -e, 0.34, color=col, lw=0, zorder=2)
        ax.barh(i + 0.18, -d, 0.34, color="white", edgecolor=col, hatch="//////", lw=0.6, zorder=2)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([n.replace(" 8B", "\n8B") for n in names])
    for t, m in zip(ax.get_yticklabels(), names):
        t.set_color(C.get(m.split()[0], C["Mamba-2"]))
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.5)
    ax.set_xlabel("name lost (−log retention)")
    ax.set_title("d  Erase or decay")
    h = [Patch(facecolor="#555555", lw=0, label="erase"),
         Patch(facecolor="white", edgecolor="#555555", hatch="//////", lw=0.6, label="decay")]
    ax.legend(handles=h, loc="lower right", fontsize=6.3, handlelength=1.0, handletextpad=0.3, borderaxespad=0.1)


def main():
    fig = plt.figure(figsize=(TEXT_W, 2.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.55, 1.0], wspace=0.38)
    panel_gap(fig.add_subplot(gs[0]))
    panel_restore(fig, gs[1])
    panel_span(fig.add_subplot(gs[2]))
    save(fig, os.path.join(OUT, "fig_where_how"))


if __name__ == "__main__":
    main()
