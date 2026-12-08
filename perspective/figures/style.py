"""Shared figure style for the Perspective. Figures are drawn at final print size:
single column 3.37 in (85.6 mm), double column 7.0 in (178 mm). Text 8 pt, legends 7 pt."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

COL1, COL2 = 3.37, 7.0

# Okabe-Ito categorical palette (colorblind-safe) and ordered ramps for parameter sweeps
K, ORANGE, SKY, GREEN, BLUE, VERM, PURPLE, GREY = ("#000000", "#E69F00", "#56B4E9", "#009E73",
                                                    "#0072B2", "#D55E00", "#CC79A7", "#8C8C8C")
BLUES = ["#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"]
ORANGES = ["#fdd0a2", "#fdae6b", "#fd8d3c", "#f16913", "#d94801", "#a63603", "#7f2704"]


def ramp(colors, n):
    """n colors spread across a ramp, skipping the lightest end so every line prints clearly."""
    import numpy as np
    idx = np.linspace(1, len(colors) - 1, n).round().astype(int)
    return [colors[i] for i in idx]


plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "legend.frameon": False, "legend.handlelength": 1.8, "legend.borderaxespad": 0.3,
    "legend.labelspacing": 0.3, "legend.handletextpad": 0.5,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "axes.linewidth": 0.8, "axes.spines.top": True, "axes.spines.right": True,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 2.0, "ytick.minor.size": 2.0,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
    "lines.linewidth": 1.4, "lines.markersize": 4, "lines.markeredgewidth": 0.8,
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def panel(ax, letter, x=-0.16, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def logminor(ax, which="both"):
    for a in ([ax.xaxis, ax.yaxis] if which == "both" else [getattr(ax, which + "axis")]):
        if a.get_scale() == "log":
            a.set_minor_locator(LogLocator(base=10, subs="auto", numticks=12)); a.set_minor_formatter(NullFormatter())


def save(fig, path):
    fig.savefig(path + ".pdf"); fig.savefig(path + ".png", dpi=300)
