"""Figures for slides and paper, drawn only from docs/frozen_numbers.json (tpu/make_frozen.py); no numbers typed here.
  python tpu/make_figures.py   ->  docs/figures/{a..f}_*.pdf and .png (300 dpi)
Colours: Okabe-Ito (colour-blind safe). Models are compared only with the Transformer of their own training-data group.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "..", "docs")
OUT = os.path.join(DOCS, "figures")
OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
      "red": "#D55E00", "purple": "#CC79A7", "grey": "#7F7F7F", "black": "#000000"}
PLAIN, READ = OI["grey"], OI["blue"]
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 11,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})
BENCH_SHORT = {"CrossCodeEval": "CrossCodeEval\nPython", "RepoBench": "RepoBench\nPython", "Long Code Arena": "Long Code\nArena"}
GROUPS = {"m-a-p (100B FineWeb-Edu)": ["m-a-p GDN", "m-a-p DN", "m-a-p GLA"],
          "fla-hub (100B SlimPajama)": ["fla-hub DN 1.3B", "fla-hub DN 2.7B"]}
SHORT = {"m-a-p GDN": "GDN", "m-a-p DN": "DeltaNet", "m-a-p GLA": "GLA", "fla-hub DN 1.3B": "DeltaNet\n1.3B",
         "fla-hub DN 2.7B": "DeltaNet\n2.7B\n(held out)"}


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)


def err(c):
    return [[c[0] - c[1]], [c[2] - c[0]]]


def bench_key(J, short):
    return next(k for k in J["headline"] if k.startswith(short))


def fig_a(J):
    """Gap to the same group's Transformer (plain) on cross-file-only first identifier, without / with the read-out."""
    benches = list(BENCH_SHORT)
    fig, axes = plt.subplots(len(GROUPS), len(benches), figsize=(13, 7.5), sharey="row",
                             gridspec_kw={"width_ratios": [1, 1, 1]})
    for r, (g, models) in enumerate(GROUPS.items()):
        for cidx, b in enumerate(benches):
            ax = axes[r][cidx]
            d = J["headline"][bench_key(J, b)]
            xs, labels = [], []
            for k, m in enumerate(models):
                c = d.get(m)
                labels.append(SHORT[m])
                if not c or c.get("gap_plain_vs_T_plain") is None:
                    ax.text(k, 0, "not run", ha="center", va="bottom", fontsize=10, color=OI["grey"])
                    continue
                p, q = c["gap_plain_vs_T_plain"], c["gap_readout_vs_T_plain"]
                ax.bar(k - 0.19, p[0], 0.36, color=PLAIN, yerr=err(p), capsize=3, label="plain" if k == 0 else None)
                ax.bar(k + 0.19, q[0], 0.36, color=READ, yerr=err(q), capsize=3, label="+ learned read-out" if k == 0 else None)
            ax.axhline(0, color="black", lw=1)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(labels)
            if r == 0:
                ax.set_title(BENCH_SHORT[b].replace("\n", " "))
            if cidx == 0:
                ax.set_ylabel(f"{g}\nfirst identifier − T\n(points)")
    axes[0][0].legend(loc="lower left", frameon=False)
    fig.suptitle("Gap to the same group's Transformer on cross-file names (0 = Transformer level; 95% CI)", y=1.0)
    fig.tight_layout()
    save(fig, "a_gap_to_transformer")


def fig_b(J):
    """Gap closed against the matched T + LoRA (headline), per model and benchmark."""
    models = [m for g in GROUPS.values() for m in g]
    benches = list(BENCH_SHORT)
    cols = [OI["blue"], OI["orange"], OI["green"]]
    fig, ax = plt.subplots(figsize=(12, 5))
    w = 0.26
    for j, b in enumerate(benches):
        d = J["headline"][bench_key(J, b)]
        for k, m in enumerate(models):
            c = d.get(m)
            x = k + (j - 1) * w
            if not c or c.get("closed_vs_T_lora") is None:
                ax.text(x, 2, "n/r" if not c else "n/a", ha="center", va="bottom", fontsize=9, color=OI["grey"], rotation=90)
                continue
            v = c["closed_vs_T_lora"]
            ax.bar(x, v, w, color=cols[j], label=BENCH_SHORT[b].replace("\n", " ") if k == 0 else None)
            ax.text(x, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(100, color="black", lw=1, ls="--")
    ax.text(len(models) - 0.5, 101, "matched T + LoRA level", ha="right", va="bottom", fontsize=10)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([("m-a-p " if m.startswith("m-a-p") else "fla-hub ") + SHORT[m] for m in models], fontsize=11)
    ax.set_ylabel("gap closed (%)")
    ax.set_title("Share of the gap to the matched Transformer + LoRA closed by the learned read-out")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    save(fig, "b_gap_closed_matched")


def fig_c(J):
    """xfile-names v1: gap to T by distance bin (teacher-forced prefix), plain models and with the read-out."""
    X = J["xfile_names"]
    bins = X["bins"]
    x = list(range(len(bins)))
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    style = {"GLA": (OI["red"], "-", "o"), "DN": (OI["orange"], "-", "s"), "GDN": (OI["blue"], "-", "D"),
             "GDN 3-1 hybrid": (OI["green"], ":", "^"), "GDN 6-1 hybrid": (OI["green"], "-.", "v"),
             "GDN 12-1 hybrid": (OI["sky"], ":", "<"), "GDN 24-1 hybrid": (OI["purple"], "-.", ">")}
    for nm, (col, ls, mk) in style.items():
        d = X["gap_to_T"][nm]
        ys = [d[b]["prefix"] for b in bins]
        ax.errorbar(x, [y[0] for y in ys], yerr=[[y[0] - y[1] for y in ys], [y[2] - y[0] for y in ys]], color=col, ls=ls,
                    marker=mk, capsize=3, label=nm)
    for nm, col in (("GDN", OI["blue"]), ("DN", OI["orange"])):
        d = X["readout"][nm]
        ys = [d[b]["prefix_gap_with_readout"] for b in bins]
        ax.errorbar([v + 0.06 for v in x], [y[0] for y in ys], yerr=[[y[0] - y[1] for y in ys], [y[2] - y[0] for y in ys]],
                    color=col, ls="--", marker="o", mfc="white", capsize=3, label=f"{nm} + learned read-out")
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b} tokens" for b in bins])
    ax.set_xlabel("distance bin of the benchmark (tokens)")
    ax.set_ylabel("prefix accuracy − Transformer (points)")
    ax.set_title("xfile-names v1 (3852 items; m-a-p group, 95% CI)")
    ax.legend(frameon=False, fontsize=10, ncol=2, loc="lower left")
    fig.tight_layout()
    save(fig, "c_xfile_names_distance")


def fig_d(J):
    """Controls on m-a-p GDN, CrossCodeEval Python."""
    C = J["controls_gdn_cceval"]
    order = list(C)
    lab = {order[0]: "learned read-out\n(5 located layers)", order[1]: "LoRA rank 8\n(same params)",
           order[2]: "LoRA rank 64\n(8x params)", order[3]: "LoRA rank 64\n(random layers)",
           order[4]: "read-out\n(random layers)", order[5]: "read-out\n(lowest-share layers)",
           order[6]: "training-free\nread-out"}
    cols = [OI["blue"], OI["orange"], OI["orange"], OI["yellow"], OI["sky"], OI["sky"], OI["green"]]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, key, title in ((axes[0], "firstid_change", "first identifier, cross-file items (n = 363)"),
                           (axes[1], "all_es_change", "edit similarity, all items (n = 1857)")):
        for k, a in enumerate(order):
            c = C[a][key]
            ax.bar(k, c[0], 0.7, color=cols[k], yerr=err(c), capsize=3, edgecolor="black", lw=0.5)
        ax.axhline(0, color="black", lw=1)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([lab[a] for a in order], rotation=40, ha="right", fontsize=10)
        ax.set_ylabel("change vs plain (points)")
        ax.set_title(title)
    fig.suptitle("Controls on m-a-p GDN, CrossCodeEval Python (95% CI)")
    fig.tight_layout()
    save(fig, "d_controls_gdn")


def fig_e(J):
    """Training-token curve (GDN) and seed scatter (GDN, DN), CrossCodeEval Python first identifier."""
    T = J["tokens_gdn_cceval"]
    S = J["seeds_cceval"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    ks = list(T)
    xs = [float(k.rstrip("M")) for k in ks]
    ys = [T[k]["firstid_change"] for k in ks]
    axes[0].errorbar(xs, [y[0] for y in ys], yerr=[[y[0] - y[1] for y in ys], [y[2] - y[0] for y in ys]], color=OI["blue"],
                     marker="o", capsize=4)
    axes[0].set_xscale("log")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(ks)
    axes[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_xlabel("training tokens (log scale)")
    axes[0].set_ylabel("first identifier change vs plain (points)")
    axes[0].set_title("m-a-p GDN: training tokens")
    axes[0].set_ylim(0, None)
    for j, (m, col) in enumerate((("m-a-p GDN", OI["blue"]), ("m-a-p DN", OI["orange"]))):
        for s, c in S[m].items():
            v = c["firstid_change"]
            axes[1].errorbar(j + 0.12 * (int(s) - 1), v[0], yerr=err(v), color=col, marker="o", capsize=4)
            axes[1].annotate(f"seed {s}", (j + 0.12 * (int(s) - 1), v[0]), textcoords="offset points", xytext=(6, -4), fontsize=9)
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["GDN", "DeltaNet"])
    axes[1].set_xlim(-0.6, 1.6)
    axes[1].set_ylim(0, None)
    axes[1].set_title("seeds (10M tokens)")
    fig.suptitle("Learned read-out, CrossCodeEval Python cross-file items (95% CI)")
    fig.tight_layout()
    save(fig, "e_tokens_seeds")


def fig_f(J):
    """Single-layer state restore (Sol phase): net rescue of wrong cross-file items per layer; picked layers marked."""
    L = J["restore_layers"]
    names = [("GDN", "GDN"), ("DN", "DeltaNet"), ("GLA", "GLA")]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for ax, (k, title) in zip(axes, names):
        d = {int(a): v for a, v in L["rescue_real_minus_control"][k].items()}
        picks = L["picked_sets"][k]
        both = set(picks[0]).intersection(*map(set, picks[1:])) if len(picks) > 1 else set(picks[0])
        any_ = set().union(*map(set, picks))
        ls = sorted(d)
        for layer in ls:
            v = d[layer]
            col = OI["blue"] if layer in both else (OI["sky"] if layer in any_ else OI["grey"])
            ax.bar(layer, v[0], 0.75, color=col, yerr=[[v[0] - v[1]], [v[2] - v[0]]], capsize=2)
        ax.axhline(0, color="black", lw=1)
        sets = " / ".join("{" + ",".join(map(str, p)) + "}" for p in picks)
        ax.set_title(f"{title}: picked 5-layer set{'s (two halves)' if len(picks) > 1 else ''} {sets}", fontsize=12)
        ax.set_ylabel("net rescue\n(% of wrong)")
    axes[-1].set_xlabel("layer (restored alone)")
    axes[-1].set_xticks(range(0, 24))
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=OI["blue"], label="picked (both halves)"), Patch(color=OI["sky"], label="picked (one half)"),
                            Patch(color=OI["grey"], label="other layers")], frameon=False, loc="upper left", fontsize=10)
    fig.suptitle("Where the name is lost: restoring one layer's state (CrossCodeEval wrong items; real − control, 95% CI)", y=1.0)
    fig.tight_layout()
    save(fig, "f_restore_by_layer")


def main():
    J = json.load(open(os.path.join(DOCS, "frozen_numbers.json")))
    for f in (fig_a, fig_b, fig_c, fig_d, fig_e, fig_f):
        f(J)
    print("\n".join(sorted(os.listdir(OUT))))


if __name__ == "__main__":
    main()
