"""Step 10 (revision R1.2b/R1.2c): entropy-temperature schematic of the two reversibility constructions.

Built from the real anomaly: the digitized Chaussy C_p excess over baseline B1 (step3.chaussy_shape),
rescaled to the calorimetric ΔS_t (29 J/g), with a = 9.0 K/GPa and h = 4 K (the illustrative inputs of
step 2 and Fig. 4), no T_N spread, no curvature. Only the transition entropy S_ex is drawn; the
background and the always-reversible lattice term are left out, so the vertical changes are the
transition parts of the constructions.

Branches (code/baro.py, Baro.S_branch): warming S_w(T, P) = S_ex(T - aP), cooling S_c(T, P) = S_ex(T - aP + h).
States at one temperature T:
    A = S_w(T, 0)   (warming branch, P = 0)      B = S_c(T, P)   (cooling branch, P)
    C = S_c(T, 0)   (cooling branch, P = 0)      D = S_w(T, P)   (warming branch, P)
Cross-branch construction (eq. (3), Baro.dS_rev_trans): min(0, B - A). Every compression-release cycle
after the first runs between A and B.
Overlap construction (Baro.dS_rev_overlap): min(|ΔS_w|, |ΔS_c|), with the single-branch changes
ΔS_w = D - A and ΔS_c = B - C.

Independent-region picture (checks/construction.md, R1.2b). Region i disorders on warming at T_i (P = 0)
and orders on cooling at T_i - h; pressure shifts both by aP. At fixed T:
    regions that cycle between A and B:          T - aP + h < T_i < T      (empty if aP < h)
    regions counted by ΔS_w (one-shot, release): T - aP     < T_i < T
    regions counted by ΔS_c (one-shot, compr.):  T + h - aP < T_i < T + h
In entropy, these windows are the intervals [B, A], [D, A] and [B, C], because S_ex(T_i) maps T_i to
the entropy of all regions below it. For aP > h the cycling interval is the intersection of the other
two; for aP < h the two single-branch windows are disjoint and the cycling window is empty.

Panel (a): P = 1.0 GPa (aP = 9 K > h). Panel (b): P = 0.3 GPa (aP = 2.7 K < h). Each panel has a strip of
the local-T_i windows under it, over the distribution dS_ex/dT_i of the anomaly.
Outputs: figures/step10_construction_schematic.{pdf,png}; results/step10_construction_schematic.txt.
No isentrope is solved here. Run it capped (code/README.md); it takes seconds.
"""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baro import Baro
import step3_montecarlo as s3
import figstyle as fs
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[1]
A_SLOPE, H = 9.0, 4.0                       # K/GPa, K (Chaussy set, illustrative h as in Fig. 4)
DS_T = 29 * 66.003 / 281.65 / s3.M          # J/kg/K: calorimetric 29 J/g at 281.65 K
PANELS = (("a", 1.0), ("b", 0.3))           # GPa: aP > h, aP < h
TG = np.round(np.arange(250.0, 330.0001, 0.01), 3)
C0, CP = "#1f77b4", "#d95f02"               # P = 0 and P > 0 (validated pair; branch also coded by line style)
XL = (266.0, 302.0)
# State-label offsets (points) per panel, placed clear of the curves and arrows.
LABEL_OFFSETS = {"a": dict(A=(-11, 3), B=(10, -2), C=(-9, 4), D=(9, -3)),
                 "b": dict(A=(-11, 2), B=(-9, 7), C=(-9, 4), D=(9, -3))}


def states(b, T, P):
    """S of the four states at temperature T (J/kg/K)."""
    return dict(A=float(b.S_branch(T, 0.0, "heat")), B=float(b.S_branch(T, P, "cool")),
                C=float(b.S_branch(T, 0.0, "cool")), D=float(b.S_branch(T, P, "heat")))


def main():
    T, Cex, Cbg, _ = s3.chaussy_shape()
    b = Baro(T, Cex, Cbg, a=A_SLOPE, h=H, v=s3.V_kg, alphaV=lambda TT: s3.A0 + s3.A1 * TT, dS_target=DS_T)
    lines = []
    def out(s=""):
        print(s); lines.append(s)
    out("Step 10 — S-T schematic of the cross-branch and overlap constructions (transition entropy only)")
    out(f"Chaussy set: ΔS_t = {b.dS:.1f} J/kg/K (B1 shape rescaled), a = {A_SLOPE} K/GPa, h = {H} K, no T_N spread")
    out("States at T: A = warming@0, B = cooling@P, C = cooling@0, D = warming@P. Cross-branch = min(0, B-A);")
    out("ΔS_w = D-A, ΔS_c = B-C, overlap = min(|ΔS_w|, |ΔS_c|). Values in J/kg/K.")
    chosen = {}
    for letter, P in PANELS:
        cb = b.dS_rev_trans(TG, P); ov = b.dS_rev_overlap(TG, P)
        # Panel temperature: where the construction of interest peaks (cross-branch in (a), overlap in (b)).
        Ts = float(TG[np.argmax(np.abs(cb))] if letter == "a" else TG[np.argmax(np.abs(ov))])
        st = states(b, Ts, P)
        dSw, dSc = st["D"] - st["A"], st["B"] - st["C"]
        aP = A_SLOPE * P
        chosen[letter] = (P, Ts, st)
        out("")
        out(f"({letter}) P = {P:.1f} GPa: aP = {aP:.1f} K {'>' if aP > H else '<'} h = {H:g} K; panel temperature T = {Ts:.2f} K")
        out(f"   A = {st['A']:.2f}, B = {st['B']:.2f}, C = {st['C']:.2f}, D = {st['D']:.2f}")
        out(f"   cross-branch ΔS_rev,tr = {min(0.0, st['B'] - st['A']):.2f}; ΔS_w = {dSw:.2f}; ΔS_c = {dSc:.2f}; "
            f"overlap = {-min(abs(dSw), abs(dSc)):.2f}")
        out(f"   max over T: cross-branch {np.abs(cb).max():.2f} at {TG[np.argmax(np.abs(cb))]:.2f} K; "
            f"overlap {np.abs(ov).max():.2f} at {TG[np.argmax(np.abs(ov))]:.2f} K")
        lo_cyc, hi_cyc = Ts - aP + H, Ts
        out(f"   T_i windows: ΔS_w ({Ts - aP:.2f}, {Ts:.2f}); ΔS_c ({Ts + H - aP:.2f}, {Ts + H:.2f}); cycle A<->B "
            + (f"({lo_cyc:.2f}, {hi_cyc:.2f})" if lo_cyc < hi_cyc else "empty (aP < h)"))
    # The bound behind "conservative": |cross-branch| <= overlap at every T, for every P (k = 1).
    worst = -np.inf
    for P in np.round(np.arange(0.0, 2.0001, 0.01), 3):
        worst = max(worst, float(np.max(np.abs(b.dS_rev_trans(TG, P)) - np.abs(b.dS_rev_overlap(TG, P)))))
    out("")
    out(f"Bound check, P = 0-2 GPa (0.01 GPa), T = 250-330 K (0.01 K): max(|cross-branch| - |overlap|) = {worst:.2e} J/kg/K "
        f"({'holds' if worst <= 1e-9 else 'VIOLATED'})")
    Pg = np.round(np.arange(0.0, 1.0001, 0.005), 3)
    f_cb = np.array([np.abs(b.dS_rev_trans(TG, p)).max() for p in Pg]) / b.dS
    f_ov = np.array([np.abs(b.dS_rev_overlap(TG, p)).max() for p in Pg]) / b.dS
    first = lambda f, th: Pg[np.argmax(f >= th)] if np.any(f >= th) else np.nan
    out(f"Reversible fraction (transition part), 0.005 GPa grid: cross-branch is exactly 0 for aP <= h "
        f"(max over P <= {H / A_SLOPE:.3f} GPa: {f_cb[Pg <= H / A_SLOPE].max():.1e}); 1 % onset cross-branch "
        f"{first(f_cb, 0.01):.3f} GPa, overlap {first(f_ov, 0.01):.3f} GPa; the overlap has no threshold "
        f"(f = {f_ov[1]:.4f} at 0.005 GPa and {f_ov[2]:.4f} at 0.010 GPa, linear in P)")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/step10_construction_schematic.txt").write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ figure
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(fs.FULL, 3.75))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[3.4, 1.0], hspace=0.07, wspace=0.2,
                  left=0.075, right=0.99, top=0.855, bottom=0.115)
    Tx = np.round(np.arange(XL[0], XL[1] + 1e-9, 0.02), 3)
    dens = np.interp(Tx, b.T, np.gradient(b.Sex_tab, b.T))           # dS_ex/dT_i, J/kg/K^2
    dx = 0.9                                                         # K: single-branch arrows beside T
    arr = dict(arrowstyle="-|>", mutation_scale=7, shrinkA=2.5, shrinkB=2.5)
    for k, (letter, (P, Ts, st)) in enumerate(chosen.items()):
        ax = fig.add_subplot(gs[0, k]); sx = fig.add_subplot(gs[1, k], sharex=ax)
        aP = A_SLOPE * P
        ax.plot(Tx, b.S_branch(Tx, 0.0, "heat"), "-", color=C0)
        ax.plot(Tx, b.S_branch(Tx, 0.0, "cool"), "--", color=C0)
        ax.plot(Tx, b.S_branch(Tx, P, "heat"), "-", color=CP)
        ax.plot(Tx, b.S_branch(Tx, P, "cool"), "--", color=CP)
        ax.axvline(Ts, color="0.8", lw=0.6, zorder=0)
        # Single-branch changes just beside T (style = branch), cross-branch change at T.
        ax.annotate("", (Ts - dx, st["D"]), (Ts - dx, st["A"]), arrowprops=dict(arr, color="0.4", lw=0.9))
        ax.annotate("", (Ts + dx, st["B"]), (Ts + dx, st["C"]), arrowprops=dict(arr, color="0.4", lw=0.9, ls="--"))
        ax.hlines([st["A"], st["D"]], Ts - dx, Ts, color="0.4", lw=0.5)
        ax.hlines([st["C"], st["B"]], Ts, Ts + dx, color="0.4", lw=0.5)
        if st["B"] < st["A"]:
            ax.annotate("", (Ts, st["B"]), (Ts, st["A"]), arrowprops=dict(arr, color="k", lw=1.6, mutation_scale=9))
        else:
            ax.plot([Ts, Ts], [st["A"], st["B"]], ":", color="k", lw=1.0)
        for key, col, fill in (("A", C0, True), ("C", C0, False), ("B", CP, True), ("D", CP, False)):
            ax.plot(Ts, st[key], "o", ms=4.2, mec=col, mfc=col if fill else "white", mew=0.9, zorder=5)
        lab = LABEL_OFFSETS[letter]
        for key in "ABCD":
            ax.annotate(key, (Ts, st[key]), xytext=lab[key], textcoords="offset points", ha="center", va="center",
                        fontsize=7.5, fontweight="bold" if key in "AB" else "normal", zorder=6)
        ov_val = min(abs(st["D"] - st["A"]), abs(st["B"] - st["C"]))
        cb_val = max(0.0, st["A"] - st["B"])
        rel = ">" if aP > H else "<"
        ax.text(0.02, 0.975, f"$P$ = {P:.1f} GPa: $aP$ = {aP:.3g} K {rel} $h$ = {H:g} K\n"
                f"cross-branch {cb_val:.0f}, overlap {ov_val:.0f} J kg$^{{-1}}$ K$^{{-1}}$",
                transform=ax.transAxes, ha="left", va="top", fontsize=7, linespacing=1.35)
        ax.set_xlim(*XL); ax.set_ylim(-4, 124); ax.set_yticks(np.arange(0, 101, 20))
        if k == 0:
            ax.set_ylabel(r"transition entropy $S_\mathrm{ex}$ (J kg$^{-1}$ K$^{-1}$)")
        ax.tick_params(labelbottom=False)
        fs.panel(ax, letter, x=-0.115 if k == 0 else -0.06)
        # Strip: windows of local transition temperatures T_i (warming, P = 0) counted by each construction,
        # over the distribution dS_ex/dT_i of the anomaly (gray).
        sx.fill_between(Tx, 0, 2.75 * dens / dens.max(), color="0.9", lw=0, zorder=0)
        win = {2: (Ts - aP, Ts), 1: (Ts + H - aP, Ts + H), 0: (Ts - aP + H, Ts)}
        for y, (lo, hi) in win.items():
            if hi <= lo:
                sx.text(Ts + 0.5, y, "empty", fontsize=6.5, va="center", ha="left")
            elif y == 1:
                sx.barh(y, hi - lo, left=lo, height=0.5, fc="white", ec="0.4", hatch="/////", lw=0.6)
            else:
                sx.barh(y, hi - lo, left=lo, height=0.5, color="0.4" if y == 2 else "k", lw=0)
        sx.axvline(Ts, color="0.8", lw=0.6, zorder=0)
        sx.text(0.985, 0.9, "$T_i$ windows", transform=sx.transAxes, ha="right", va="top", fontsize=6.5, color="0.3")
        sx.set_ylim(-0.6, 2.8); sx.set_yticks([2, 1, 0])
        sx.set_yticklabels([r"$\Delta S_\mathrm{w}$", r"$\Delta S_\mathrm{c}$", "A$\\leftrightarrow$B"])
        sx.tick_params(axis="y", length=0, labelsize=6.5)
        sx.set_xlabel(r"$T$, or local transition temperature $T_i$ (K)")
    curves = [Line2D([], [], color=C0, ls="-", label="warming, $P$ = 0"),
              Line2D([], [], color=C0, ls="--", label="cooling, $P$ = 0"),
              Line2D([], [], color=CP, ls="-", label="warming, at $P$"),
              Line2D([], [], color=CP, ls="--", label="cooling, at $P$")]
    arrows = [Line2D([], [], color="k", lw=1.6, marker="v", ms=4, label=r"A$\to$B: cross-branch $\Delta S_\mathrm{rev}$"),
              Line2D([], [], color="0.4", lw=0.9, marker="v", ms=3.5, label=r"A$\to$D: $\Delta S_\mathrm{w}$ (warming branch)"),
              Line2D([], [], color="0.4", lw=0.9, ls="--", marker="v", ms=3.5, label=r"C$\to$B: $\Delta S_\mathrm{c}$ (cooling branch)")]
    fig.legend(handles=curves, loc="upper left", bbox_to_anchor=(0.07, 1.0), ncol=4, handlelength=2.2, columnspacing=1.6)
    fig.legend(handles=arrows, loc="upper left", bbox_to_anchor=(0.07, 0.955), ncol=3, handlelength=2.2, columnspacing=1.6)
    fs.save(fig, ROOT / "figures/step10_construction_schematic"); plt.close(fig)


if __name__ == "__main__":
    main()
