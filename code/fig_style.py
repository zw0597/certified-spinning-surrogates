import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

COL = dict(PCS="#1E6BB8", PCGPR="#0B3C73", GPR="#7A9CC6", MLP="#C8641E", SOFT="#E3A35C", GBDT="#8E6C8A",
           ENS="#B0413E", LCCW="#1F8A5B", LCCI="#7BC4A0", SC="#6B7685", KNN="#D8B13A", RM="#1A2433")
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.7, "lines.linewidth": 1.3,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def panel(ax, s, x=-0.14, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
