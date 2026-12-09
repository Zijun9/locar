"""Paper figures, drawn only from docs/frozen_numbers.json (tpu/make_frozen.py); no numbers typed here.
  python tpu/make_figures.py   ->  docs/figures/{a..f}_*.pdf and .png (300 dpi)
Each figure is drawn at the size it is printed in the ICML two-column layout (column 3.25 in, text 6.75 in), so the
fonts come out at 7-8 pt next to the body text. Titles live in the LaTeX captions, not in the figures.
Colours: Okabe-Ito (colour-blind safe). Models are compared only with the Transformer of their own training-data group.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "..", "docs")
OUT = os.path.join(DOCS, "figures")
OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
      "red": "#D55E00", "purple": "#CC79A7", "grey": "#9A9A9A", "black": "#000000"}
PLAIN, READ = OI["grey"], OI["blue"]
COL_W, TEXT_W = 3.25, 6.75  # inches, ICML two-column layout
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.1, "errorbar.capsize": 1.8, "legend.frameon": False,
    "legend.handlelength": 1.4, "legend.columnspacing": 1.0, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02})
EB = {"elinewidth": 0.7, "capthick": 0.7, "ecolor": "#222222"}
BENCH_SHORT = {"CrossCodeEval": "CrossCodeEval", "RepoBench": "RepoBench", "Long Code Arena": "Long Code Arena"}
GROUPS = {"m-a-p": ["m-a-p GDN", "m-a-p DN", "m-a-p GLA"], "fla-hub": ["fla-hub DN 1.3B", "fla-hub DN 2.7B"]}
SHORT = {"m-a-p GDN": "GDN", "m-a-p DN": "DeltaNet", "m-a-p GLA": "GLA", "fla-hub DN 1.3B": "DeltaNet\n1.3B",
         "fla-hub DN 2.7B": "DeltaNet\n2.7B (held out)"}
NAME = {"GLA": "GLA", "DN": "DeltaNet", "GDN": "GDN"}


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)


def err(c):
    return [[c[0] - c[1]], [c[2] - c[0]]]


def bench_key(J, short):
    return next(k for k in J["headline"] if k.startswith(short))


def zero_line(ax):
    ax.axhline(0, color="black", lw=0.6, zorder=1)


def fig_a(J):
    """Gap to the same group's Transformer (plain) on cross-file-only first identifier, without / with LoCaR.
    Printed at 0.88 textwidth."""
    benches = list(BENCH_SHORT)
    fig, axes = plt.subplots(2, 3, figsize=(0.88 * TEXT_W, 2.8), sharey="row",
                             gridspec_kw={"height_ratios": [1.25, 1], "hspace": 0.5, "wspace": 0.08})
    for r, (g, models) in enumerate(GROUPS.items()):
        for cidx, b in enumerate(benches):
            ax = axes[r][cidx]
            d = J["headline"][bench_key(J, b)]
            for k, m in enumerate(models):
                c = d.get(m)
                if not c or c.get("gap_plain_vs_T_plain") is None:
                    ax.text(k, -1.5, "not run", ha="center", va="top", fontsize=6.5, color="#666666", style="italic")
                    continue
                p, q = c["gap_plain_vs_T_plain"], c["gap_readout_vs_T_plain"]
                ax.bar(k - 0.18, p[0], 0.34, color=PLAIN, yerr=err(p), error_kw=EB, zorder=2)
                ax.bar(k + 0.18, q[0], 0.34, color=READ, yerr=err(q), error_kw=EB, zorder=2)
            zero_line(ax)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels([SHORT[m] for m in models])
            ax.tick_params(axis="x", length=0)
            ax.set_xlim(-0.6, len(models) - 0.4)
            ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10 if r == 0 else 5))
            if r == 0:
                ax.set_title(BENCH_SHORT[b], pad=3)
            if cidx == 0:
                ax.set_ylabel(f"{g}\ngap to T (points)")
    fig.legend(handles=[Patch(color=PLAIN, label="plain model"), Patch(color=READ, label="+ LoCaR")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.955))
    save(fig, "a_gap_to_transformer")


def fig_b(J):
    """Gap closed against the matched T + LoRA, per model and benchmark. Printed at 0.8 textwidth (appendix)."""
    models = [m for g in GROUPS.values() for m in g]
    benches = list(BENCH_SHORT)
    cols = [OI["blue"], OI["orange"], OI["green"]]
    fig, ax = plt.subplots(figsize=(0.8 * TEXT_W, 2.2))
    w = 0.26
    for j, b in enumerate(benches):
        d = J["headline"][bench_key(J, b)]
        for k, m in enumerate(models):
            c = d.get(m)
            x = k + (j - 1) * w
            if not c or c.get("closed_vs_T_lora") is None:
                ax.text(x, 1, "not run", ha="center", va="bottom", fontsize=6, color="#666666", rotation=90,
                        style="italic")
                continue
            v = c["closed_vs_T_lora"]
            ax.bar(x, v, w * 0.92, color=cols[j], label=BENCH_SHORT[b] if k == 0 else None, zorder=2)
            ax.text(x, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=6)
    ax.axhline(100, color="black", lw=0.6, ls="--")
    ax.text(len(models) - 0.45, 102, "matched T + LoRA", ha="right", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([("m-a-p " if m.startswith("m-a-p") else "fla-hub ") + SHORT[m] for m in models])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("gap closed (%)")
    ax.set_ylim(0, 135)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.08))
    save(fig, "b_gap_closed_matched")


def fig_c(J):
    """xfile-names v1: gap to T by distance bin (teacher-forced prefix). Printed at 0.8 textwidth (appendix)."""
    X = J["xfile_names"]
    bins = X["bins"]
    x = list(range(len(bins)))
    fig, ax = plt.subplots(figsize=(0.8 * TEXT_W, 2.5))
    style = {"GLA": (OI["red"], "-", "o"), "DN": (OI["orange"], "-", "s"), "GDN": (OI["blue"], "-", "D"),
             "GDN 3-1 hybrid": (OI["green"], ":", "^"), "GDN 6-1 hybrid": (OI["green"], "-.", "v"),
             "GDN 12-1 hybrid": (OI["sky"], ":", "<"), "GDN 24-1 hybrid": (OI["purple"], "-.", ">")}
    for nm, (col, ls, mk) in style.items():
        d = X["gap_to_T"][nm]
        ys = [d[b]["prefix"] for b in bins]
        ax.errorbar(x, [y[0] for y in ys], yerr=[[y[0] - y[1] for y in ys], [y[2] - y[0] for y in ys]], color=col, ls=ls,
                    marker=mk, ms=3.5, elinewidth=0.7, capthick=0.7, label=NAME.get(nm, nm))
    for nm, col in (("GDN", OI["blue"]), ("DN", OI["orange"])):
        d = X["readout"][nm]
        ys = [d[b]["prefix_gap_with_readout"] for b in bins]
        ax.errorbar([v + 0.07 for v in x], [y[0] for y in ys], yerr=[[y[0] - y[1] for y in ys], [y[2] - y[0] for y in ys]],
                    color=col, ls="--", marker="o", ms=3.5, mfc="white", elinewidth=0.7, capthick=0.7,
                    label=f"{NAME[nm]} + LoCaR")
    zero_line(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([b.replace(">=", "≥ ").replace("<", "< ").replace("-", "–") for b in bins])
    ax.set_xlim(-0.25, len(bins) - 0.75)
    ax.set_xlabel("distance from definition to use (tokens)")
    ax.set_ylabel("prefix accuracy gap to T (points)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=2.2)
    save(fig, "c_xfile_names_distance")


def fig_d(J):
    """Controls on m-a-p GDN, CrossCodeEval Python, as horizontal bars. Printed at 0.9 textwidth (appendix)."""
    C = J["controls_gdn_cceval"]
    order = list(C)
    lab = {order[0]: "LoCaR (5 located layers)", order[1]: "LoRA r8, same layers (same params)",
           order[2]: "LoRA r64, same layers (8\u00d7 params)", order[3]: "LoRA r64, 5 random layers",
           order[4]: "read-out, 5 random layers", order[5]: "read-out, 5 lowest-share layers",
           order[6]: "training-free read-out (Eq. 1)"}
    cols = [OI["blue"], OI["orange"], OI["orange"], OI["yellow"], OI["sky"], OI["sky"], OI["green"]]
    fig, axes = plt.subplots(1, 2, figsize=(0.9 * TEXT_W, 1.9), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, key, title in ((axes[0], "firstid_change", "first identifier, cross-file items (n = 363)"),
                           (axes[1], "all_es_change", "edit similarity, all items (n = 1857)")):
        for k, a in enumerate(order):
            c = C[a][key]
            ax.barh(k, c[0], 0.68, color=cols[k], xerr=err(c), error_kw=EB, zorder=2)
        ax.axvline(0, color="black", lw=0.6, zorder=1)
        ax.set_xlabel("change vs plain (points)")
        ax.set_title(title, pad=3)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([lab[a] for a in order])
    axes[0].invert_yaxis()
    save(fig, "d_controls_gdn")


def fig_e(J):
    """Training-token curve (GDN) and seed scatter (GDN, DN), CrossCodeEval Python first identifier (not in the paper)."""
    T = J["tokens_gdn_cceval"]
    S = J["seeds_cceval"]
    fig, axes = plt.subplots(1, 2, figsize=(0.8 * TEXT_W, 2.2), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.3})
    ks = list(T)
    xs = [float(k.rstrip("M")) for k in ks]
    ys = [T[k]["firstid_change"] for k in ks]
    axes[0].errorbar(xs, [y[0] for y in ys], yerr=[[y[0] - y[1] for y in ys], [y[2] - y[0] for y in ys]], color=OI["blue"],
                     marker="o", ms=3.5, elinewidth=0.7, capthick=0.7)
    axes[0].set_xscale("log")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(ks)
    axes[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_xlabel("training tokens (log scale)")
    axes[0].set_ylabel("first identifier change (points)")
    axes[0].set_title("GDN: training tokens", pad=3)
    axes[0].set_ylim(0, None)
    for j, (m, col) in enumerate((("m-a-p GDN", OI["blue"]), ("m-a-p DN", OI["orange"]))):
        for s, c in S[m].items():
            v = c["firstid_change"]
            axes[1].errorbar(j + 0.15 * (int(s) - 1), v[0], yerr=err(v), color=col, marker="o", ms=3.5, elinewidth=0.7,
                             capthick=0.7)
    axes[1].set_xticks([0.15, 1.15])
    axes[1].set_xticklabels(["GDN", "DeltaNet"])
    axes[1].set_xlim(-0.5, 1.8)
    axes[1].set_ylim(0, None)
    axes[1].set_title("three seeds (10M tokens)", pad=3)
    save(fig, "e_tokens_seeds")


def fig_f(J):
    """Single-layer state restore: net rescue of wrong cross-file items per layer; picked layers marked.
    Printed at column width."""
    L = J["restore_layers"]
    names = [("GDN", "GDN"), ("DN", "DeltaNet"), ("GLA", "GLA")]
    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 2.9), sharex=True, sharey=True, gridspec_kw={"hspace": 0.18})
    for ax, (k, title) in zip(axes, names):
        d = {int(a): v for a, v in L["rescue_real_minus_control"][k].items()}
        picks = L["picked_sets"][k]
        both = set(picks[0]).intersection(*map(set, picks[1:])) if len(picks) > 1 else set(picks[0])
        any_ = set().union(*map(set, picks))
        for layer in sorted(d):
            v = d[layer]
            col = OI["blue"] if layer in both else (OI["sky"] if layer in any_ else PLAIN)
            ax.bar(layer, v[0], 0.72, color=col, yerr=[[v[0] - v[1]], [v[2] - v[0]]], error_kw=dict(EB, capsize=1.2),
                   zorder=2)
        zero_line(ax)
        ax.text(0.01, 0.92, title, transform=ax.transAxes, ha="left", va="top", fontsize=8, fontweight="bold")
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10))
        ax.set_xlim(-0.7, 23.7)
    axes[1].set_ylabel("net rescue (% of wrong items)")
    axes[-1].set_xlabel("layer whose state is restored")
    axes[-1].set_xticks(range(0, 24, 2))
    axes[-1].xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))
    fig.legend(handles=[Patch(color=OI["blue"], label="picked (both halves)"), Patch(color=OI["sky"], label="picked (one half)"),
                        Patch(color=PLAIN, label="other")], loc="upper center", ncol=3, bbox_to_anchor=(0.55, 0.985),
               handlelength=1.0, columnspacing=0.8)
    save(fig, "f_restore_by_layer")


def main():
    J = json.load(open(os.path.join(DOCS, "frozen_numbers.json")))
    for f in (fig_a, fig_b, fig_c, fig_d, fig_e, fig_f):
        f(J)
    print("\n".join(sorted(os.listdir(OUT))))


if __name__ == "__main__":
    main()
