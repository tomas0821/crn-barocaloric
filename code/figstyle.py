"""Shared figure style: drawn at the printed size (full text width 6.3 in), 8 pt text, vector PDF output."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FULL, HALF = 6.3, 3.35          # inches: full text width and one column
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "legend.frameon": False, "lines.linewidth": 1.1, "axes.linewidth": 0.7,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 300, "pdf.fonttype": 42,
    "mathtext.default": "regular",
})

def panel(ax, letter, x=-0.16, y=1.02):
    """Bold (a), (b), ... label outside the top-left corner of the axes."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontweight="bold", va="bottom", ha="left")

def save(fig, path_without_ext):
    """Save PDF (for the manuscript) and PNG (for quick viewing)."""
    fig.savefig(f"{path_without_ext}.pdf")
    fig.savefig(f"{path_without_ext}.png", dpi=300)

# Measured pressure range of T_N(P) (revision R1.12): Browne et al. 1971 measured to 0.4 GPa on the classic
# CrN0.997 specimens; Rivadulla et al. 2009 to 0.98 GPa (their Fig. 4). Above 0.98 GPa the boundary is extrapolated.
P_BROWNE, P_RIVADULLA = 0.4, 0.98


def measured_range(ax, label=True, fontsize=6.5, text="boundary extrapolated"):
    """Mark the measured T_N(P) range on a pressure axis: thin dash-dot lines at 0.4 and 0.98 GPa and a light
    hatch over P > 0.98 GPa. Call it after the x limits are set (they are kept). With label=True, small gray
    labels sit just above the top spine: the two pressures, and `text` right-aligned over the hatched span."""
    xl = ax.get_xlim()
    ax.axvspan(P_RIVADULLA, max(xl[1], P_RIVADULLA), facecolor="none", edgecolor="0.85", hatch="////", lw=0, zorder=0)
    ax.set_xlim(xl)
    tr = ax.get_xaxis_transform()
    for p in (P_BROWNE, P_RIVADULLA):
        if xl[0] < p < xl[1]:
            ax.axvline(p, color="0.5", ls="-.", lw=0.6, zorder=1)
            if label:
                ax.text(p, 1.012, f"{p:g}", transform=tr, ha="center", va="bottom", fontsize=fontsize, color="0.35")
    if label and text and xl[1] > P_RIVADULLA:
        ax.text(1.0, 1.012, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=fontsize, color="0.35")
