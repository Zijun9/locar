"""Shared style for the paper figures: printed size, serif 7-8 pt, one colour per model everywhere."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL_W, TEXT_W = 3.25, 6.75
C = {"T": "#222222", "GDN": "#0072B2", "DeltaNet": "#E69F00", "GLA": "#D55E00", "Mamba-2": "#CC79A7",
     "hyb": "#009E73", "LoCaR": "#0072B2", "grey": "#A6A6A6", "light": "#D9D9D9", "sky": "#56B4E9"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": "#E6E6E6",
    "grid.linewidth": 0.5, "lines.linewidth": 1.1, "legend.frameon": False, "legend.handlelength": 1.2,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "axes.titlepad": 3,
    "axes.titlelocation": "left", "axes.titleweight": "bold"})
EB = dict(elinewidth=0.8, capsize=0, ecolor="#333333")


def save(fig, path):
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=300)
    plt.close(fig)
