"""Figure 1: overview schematic (problem, diagnosis, LoCaR). Coordinates are in inches."""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from style import C, TEXT_W, save

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "docs", "figures")
H = 1.85
MONO = {"family": "Liberation Mono", "size": 6.0}
CW = 6.0 * 0.6 / 72  # monospace character width (in)
RED, GREEN = "#C0392B", "#1E8449"


def box(ax, x, y, w, h, fc="#F7F7F7", ec="#BBBBBB", r=0.04, lw=0.6, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(ax, p, q, col="#444444", lw=0.8, style="-|>", rad=0.0, ms=6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=col, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=5))


def header(ax, x, y, letter, text):
    ax.text(x, y, letter, fontsize=8, fontweight="bold", va="top")
    ax.text(x + 0.13, y, text, fontsize=8, fontweight="bold", va="top")


def panel_problem(ax, x0):
    header(ax, x0, H - 0.02, "a", "A name the model has seen")
    # code card
    cx, cy, cw, ch = x0, 0.52, 2.05, 1.08
    box(ax, cx, cy, cw, ch, fc="white", ec="#BBBBBB")
    box(ax, cx, cy + 0.66, cw, 0.42, fc="#EAF2F8", ec="none", r=0.04)
    ax.text(cx + 0.06, cy + 1.0, "# retrieved from another file", color="#666666", va="top", **MONO)
    ax.text(cx + 0.06, cy + 0.84, "class ", va="top", **MONO)
    ax.text(cx + 0.06 + 6 * CW, cy + 0.84, "DeviceIDError", va="top", color=C["GDN"], fontweight="bold", **MONO)
    ax.text(cx + 0.06 + 19 * CW, cy + 0.84, "(Exception):", va="top", **MONO)
    ax.text(cx + 0.06, cy + 0.58, "# current file", color="#666666", va="top", **MONO)
    ax.text(cx + 0.06, cy + 0.40, "...", va="top", color="#888888", **MONO)
    ax.text(cx + 0.06, cy + 0.20, "raise ", va="top", **MONO)
    ax.add_patch(Rectangle((cx + 0.06 + 6 * CW, cy + 0.085), 0.012, 0.11, color="black", zorder=3))
    # completions
    ax.text(cx + 0.02, 0.34, "Transformer", fontsize=7, va="center")
    ax.text(cx + 0.72, 0.34, "DeviceIDError", color=GREEN, va="center", fontweight="bold", **MONO)
    ax.text(cx + 1.62, 0.34, "✓", color=GREEN, fontsize=8, va="center", family="DejaVu Sans")
    ax.text(cx + 0.02, 0.14, "GDN", fontsize=7, va="center", color=C["GDN"])
    ax.text(cx + 0.72, 0.14, "DeviceError", color=RED, va="center", fontweight="bold", **MONO)
    ax.text(cx + 1.62, 0.14, "✗", color=RED, fontsize=8, va="center", family="DejaVu Sans")


def panel_where(ax, x0):
    import numpy as np
    header(ax, x0, H - 0.02, "b", "Where and how it is lost")
    lx, ly, lw, lh = x0 + 0.02, 0.2, 0.24, 1.3
    picked = {10, 17, 18, 20, 21}
    step = lh / 24
    for i in range(24):
        fc = C["GDN"] if i in picked else "#E3E3E3"
        ax.add_patch(Rectangle((lx, ly + i * step + 0.007), lw, step - 0.014, fc=fc, ec="none", zorder=2))
    ax.text(lx + lw / 2, ly - 0.03, "24 layers", fontsize=6.0, ha="center", va="top")
    ax.text(lx + lw + 0.05, ly + 19.5 * step, "5 layers hold\nwhat can be\nrecovered", fontsize=6.0, va="center",
            color=C["GDN"], linespacing=1.1)
    gx, gy, gw, gh = x0 + 1.02, 0.30, 1.45, 1.12
    ax.plot([gx, gx], [gy, gy + gh], color="black", lw=0.6)
    ax.plot([gx, gx + gw], [gy, gy], color="black", lw=0.6)
    ax.text(gx - 0.05, gy + gh / 2, "name left in state", fontsize=6.0, ha="right", va="center", rotation=90)
    ax.text(gx + gw, gy - 0.04, "later tokens →", fontsize=6.0, ha="right", va="top")
    xs = [0, 0.16, 0.16, 0.36, 0.36, 0.52, 0.52, 0.76, 0.76, 1.0]
    ys = [1, 1, 0.80, 0.80, 0.62, 0.62, 0.50, 0.50, 0.40, 0.40]
    Y = lambda v: gy + 0.08 + v * (gh - 0.16)
    ax.plot([gx + v * gw for v in xs], [Y(v) for v in ys], color=C["GDN"], lw=1.2)
    for xv, lab in ((0.16, "⏎"), (0.36, "def"), (0.52, "⏎"), (0.76, "if")):
        ax.text(gx + xv * gw, gy + 0.02, lab, fontsize=5.4, ha="center", va="bottom", color="#777777",
                family="DejaVu Sans" if lab == "⏎" else "Liberation Mono")
    t = np.linspace(0, 1, 60)
    ax.plot(gx + t * gw, [Y(0.95 * np.exp(-2.6 * v)) for v in t], color=C["GLA"], lw=1.2, ls=(0, (3, 1.5)))
    ax.text(gx + 0.55 * gw, Y(0.86), "GDN, DeltaNet: erased\nby later writes", fontsize=6.0, color=C["GDN"],
            va="bottom", ha="left", linespacing=1.05)
    ax.text(gx + 0.04 * gw, Y(0.22), "GLA: decays", fontsize=6.0, color=C["GLA"], va="center", ha="left")


def panel_locar(ax, x0):
    header(ax, x0, H - 0.02, "c", "LoCaR reads it back")
    # cache of the retrieved block
    kx, ky = x0 + 0.02, 0.62
    box(ax, kx, ky, 0.62, 0.62, fc="#EAF2F8", ec=C["GDN"], lw=0.6)
    ax.text(kx + 0.31, ky + 0.55, "cache", fontsize=6.8, ha="center", va="top", fontweight="bold")
    ax.text(kx + 0.31, ky + 0.38, "keys, values of\nidentifier tokens\nin the retrieved\nblock", fontsize=5.8,
            ha="center", va="top")
    # located layer with read-out
    lx, ly, lw = x0 + 0.85, 0.18, 0.62
    ys = [0.30, 0.62, 0.88, 1.14]
    for j, y in enumerate(ys):
        loc = j in (1, 2)
        box(ax, lx, y, lw, 0.18, fc=C["GDN"] if loc else "#E3E3E3", ec="none", r=0.03)
        ax.text(lx + lw / 2, y + 0.09, "located layer" if loc else "layer", fontsize=5.8, ha="center", va="center",
                color="white" if loc else "#555555")
        if loc:
            arrow(ax, (kx + 0.62, ky + 0.31), (lx - 0.02, y + 0.09), col=C["GDN"], lw=0.7, rad=-0.05 if j == 1 else 0.05)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        arrow(ax, (lx + lw / 2, y0 + 0.18), (lx + lw / 2, y1), col="#888888", lw=0.6, ms=4)
    ax.text(kx + 0.31, ky - 0.04, "the call's query\nscores cached keys", fontsize=5.8, ha="center",
            va="top", color=C["GDN"], linespacing=1.05)
    # output
    arrow(ax, (lx + lw / 2, ys[-1] + 0.18), (lx + lw / 2, 1.50), col="#888888", lw=0.6, ms=4)
    ax.text(lx + lw / 2, 1.57, "name read back", color=GREEN, fontweight="bold", ha="center", va="center",
            fontsize=6.5)
    ax.text(kx + 0.31, 0.24, "0.66M params,\nbackbone frozen", fontsize=5.8, ha="center", va="center", color="#555555", linespacing=1.05)


def main():
    fig = plt.figure(figsize=(TEXT_W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, TEXT_W)
    ax.set_ylim(0, H)
    ax.axis("off")
    panel_problem(ax, 0.0)
    panel_where(ax, 2.22)
    panel_locar(ax, 5.05)
    for x in (2.12, 4.95):
        ax.plot([x, x], [0.1, H - 0.08], color="#DDDDDD", lw=0.6)
    save(fig, os.path.join(OUT, "fig_overview"))


if __name__ == "__main__":
    main()
