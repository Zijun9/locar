"""controls figure (column width), from docs/frozen_numbers.json controls_gdn_cceval."""
import json
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as mt

from style import C, COL_W, save

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "docs", "figures")
J = json.load(open(os.path.join(HERE, "..", "..", "docs", "frozen_numbers.json")))
CT = J["controls_gdn_cceval"]
ORDER = list(CT)
LAB = ["LoCaR (located layers)", "LoRA r8, same layers (same size)", "LoRA r64, same layers (8\u00d7)", "LoRA r64, random layers",
       "read-out, random layers", "read-out, lowest-share", "training-free (Eq. 1)"]
COLS = [C["GDN"], "#9E9E9E", "#9E9E9E", "#9E9E9E", C["sky"], C["sky"], "#555555"]


def main():
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.55), sharey=True,
                             gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.08})
    for ax, key, title, lim in ((axes[0], "firstid_change", "first identifier (363)", (-4, 26)),
                                (axes[1], "all_es_change", "all-item ES (1857)", (-2, 2))):
        for k, a in enumerate(ORDER):
            v, lo, hi = CT[a][key]
            ax.barh(k, v, 0.66, color=COLS[k], lw=0, zorder=2)
            ax.plot([lo, hi], [k, k], color="#333333", lw=0.7, zorder=3)
        ax.axvline(0, color="black", lw=0.6, zorder=1)
        ax.set_xlim(*lim)
        ax.set_title(title, fontsize=7, fontweight="normal", loc="center")
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
    axes[0].xaxis.set_major_locator(mt.MultipleLocator(10))
    axes[1].xaxis.set_major_locator(mt.MultipleLocator(1))
    axes[0].set_yticks(range(len(ORDER)))
    axes[0].set_yticklabels(LAB)
    axes[0].get_yticklabels()[0].set_color(C["GDN"])
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    axes[0].invert_yaxis()
    fig.supxlabel("change vs plain GDN (points)", fontsize=7, y=-0.06)
    save(fig, os.path.join(OUT, "fig_controls"))


if __name__ == "__main__":
    main()
