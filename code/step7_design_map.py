"""Step 7: the cross-material design-rule map.

Source table: data/benchmarks/barocaloric_benchmarks.csv, compiled and verified 2026-11-21. Every value
carries a DOI, an anchor, and a flag: stated / figure-read / derived / compiled. The NUMERIC TABLE below is
that CSV with each multi-valued cell turned into central (low-high) values. Every choice is commented;
nothing is filled in from memory.

Physics: Clausius–Clapeyron, |dT/dP| = ΔV/ΔS, so a volumetric transition entropy satisfies
    ΔS_vol = (ΔV/V) / |dT/dP|.
On a log-log plot of ΔS_vol against |dT/dP|, lines of constant ΔV/V are universal. A material whose
entropy is large but whose volume change is small (CrN) sits far below the line its entropy would need
for an efficient barocaloric effect. The CrN uniaxial point uses the shear transformation strain
(a-axis, paired by source: Chaussy 1.38-1.53 %) in place of ΔV/V: the same Clausius–Clapeyron form for the conjugate stress.
Panel (b): the reversibility-onset estimate h/|dT/dP| against ΔS_t. A single consistent definition is
used for all materials, so it is a screening metric, not a measured onset.
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# name: (dS_J_kgK c, lo, hi), (|a| K/GPa c, lo, hi), (h_K c, lo, hi or None), rho_g_cm3, sign of a, note
B = {
    "Mn3GaN":                 ((22.3, 22.3, 22.3), (65, 65, 65), None, 7.0, -1, "h n.v."),
    "Mn3NiN":                 ((43, 43, 43), (13.5, 13, 14), (8, 8, 8), 6.75, -1, "h = 8 K primary (Boldrin 2021 table lists 2 K from another sample)"),
    "Fe49Rh51":               ((12.5, 11.5, 13.5), (59, 54, 64), (10, 9.6, 10), 9.9, +1, "a: heating 54 / cooling 64"),
    "MnCoGeB0.03":            ((47, 47, 47), (100, 100, 100), (18, 13, 18), 8.0, -1, "h: 13-18 K across samples"),
    "Ni-Mn-In":               ((27, 24, 30), (18, 18, 18), None, 8.20, +1, "ΔS ±3; h n.v.; ΔS_t and slope not verified in the Nature full text (CSV flags)"),
    "NPG":                    ((372, 361, 383), (103, 93, 113), (20, 15, 25), 1.064, +1, "heat/cool ΔS and a; h 15-25 K: start-temperature (~15) vs peak (~24; Boldrin 2021: 25) hysteresis, both in the CSV"),
    "(MnNiSi)0.62(FeCoGe)0.38": ((62, 62, 62), (75, 75, 75), (15, 15, 15), 7.3, -1, "x = 0.38 (Samanta 2018)"),
    "NdCu3Fe4O12":            ((84.2, 84.2, 84.2), (36.1, 36.1, 36.1), None, 6.16, -1, "h n.v."),
    "Fe3(bntrz)6(tcnset)6 (SCO)": ((80, 80, 80), (250, 250, 250), (2, 2, 2), 1.43, +1, "spin crossover"),
    "(NH4)2SO4":              ((65, 65, 65), (51, 45, 57), (6, 3, 6), 1.8, -1, "first-order step only; h 3-6 K: 6 from the stated Th/Tc midpoints, 3 in Boldrin 2021 Table I (both in the CSV)"),
}
# Ni0.85Fe0.15S excluded: no ΔS_t verified. Its 52.8 J/kg/K is a barocaloric ΔS at 0.10 GPa (publisher abstract and
# ESI Table S1), not a transition entropy; the full text was not consulted (CSV anchors).
RHO_CRN = 4 * 66.003 / (6.02214076e23 * (4.148e-8) ** 3)       # g/cm^3 (x-ray, a = 4.148 Å)
# Sharp peak alone (R1.9c): background B4 drawn across the sharp peak only, 5.45 J/mol/K = 82.5 J/kg/K
# (results/step1_cp_validation.txt). Shown as an extra open marker below the whole-anomaly Chaussy star.
DS_SHARP = 82.5                                                  # J/kg/K
CRN = {
    "CrN hydrostatic (Chaussy set)":  ((103, 95, 106), (9.0, 8.1, 9.9), (3.5, 2, 5), RHO_CRN, +1, "calorimetric ΔS; a ±10 %; classic bulk h 2-5 K"),
    "CrN hydrostatic (Browne set)":   ((130, 124, 135), (7.41, 6.7, 8.15), (1.85, 1.7, 2.0), RHO_CRN, +1, "spin-only ΔS (not calorimetric); own h (Browne 1971 Fig. 1)"),
    "CrN uniaxial <110> (CC estimate)": ((103, 95, 106), (23.5, 22.6, 24.6), (3.5, 2, 5), RHO_CRN, +1, "single-domain/textured; a-axis strain 1.38-1.53 %"),
}

def main():
    lines = []
    def out(x=""):
        print(x); lines.append(x)
    out(f"Step 7 — design-rule table (CrN x-ray density {RHO_CRN:.3f} g/cm³)")
    out(f"{'material':34s} {'ΔS_t J/kg/K':>12s} {'ΔS_vol J/cm³/K':>15s} {'|dT/dP| K/GPa':>14s} {'ΔV/V (CC) %':>12s} {'h K':>6s} {'h/|dT/dP| GPa':>15s}")
    rows = {}
    for name, (dS, a, h, rho, sgn, note) in {**B, **CRN}.items():
        dSv = dS[0] * rho * 1e-3
        dVV = dSv * a[0] / 1e3 * 100                        # %, Clausius–Clapeyron
        pon = (h[0] / a[0], h[1] / a[2], h[2] / a[1]) if h else None
        rows[name] = (dS, a, h, rho, dSv, dVV, pon)
        out(f"{name:34s} {dS[0]:12.1f} {dSv:15.3f} {a[0]:14.1f} {dVV:12.2f} {('%g' % h[0]) if h else 'n.v.':>6s} "
            f"{(f'{pon[0]:.2f} ({pon[1]:.2f}-{pon[2]:.2f})') if pon else 'n.v.':>15s}")
    out("")
    out("CC consistency check: implied ΔV/V for CrN ≈ 0.57-0.6 % (measured 0.56-0.62 %); Mn3NiN ≈ 0.39 % (measured ~0.4 %).")
    dSv_sharp = DS_SHARP * RHO_CRN * 1e-3
    out(f"CrN sharp peak only (background B4): {DS_SHARP:.1f} J/kg/K = {dSv_sharp:.3f} J/cm³/K "
        f"(NdCu3Fe4O12 {rows['NdCu3Fe4O12'][4]:.3f}; ratio {dSv_sharp / rows['NdCu3Fe4O12'][4]:.3f})")
    out("Reading: per volume, CrN's calorimetric transition entropy integrated over the whole anomaly (0.63 J/cm³/K;")
    out("0.80 for Browne's spin-only inference) is the largest among the magnetic-ordering barocalorics compared here")
    out("(transitions at 220-340 K) and above NPG (≈ 0.40); the sharp peak alone (0.51) is second, just behind")
    out("NdCu3Fe4O12 (0.52). Its small volume change (0.6 %) puts it at |dT/dP| ≈ 7-9 K/GPa, so its hysteresis pressure")
    out("h/|dT/dP| (≈ 0.2-0.6 GPa for h = 2-5 K) is among the highest. The shear channel (uniaxial <110>, single-domain")
    out("Clausius–Clapeyron estimate) moves CrN to ≈ 20-25 K/GPa and a hysteresis pressure of ≈ 0.08-0.22 GPa.")
    (ROOT / "results/step7_benchmark_table.txt").write_text("\n".join(lines) + "\n")

    import figstyle as fs
    import matplotlib.pyplot as plt
    SHORT = {"Mn3GaN": "Mn$_3$GaN", "Mn3NiN": "Mn$_3$NiN", "Fe49Rh51": "FeRh", "MnCoGeB0.03": "MnCoGeB",
             "Ni-Mn-In": "Ni–Mn–In", "NPG": "NPG", "(MnNiSi)0.62(FeCoGe)0.38": "MnNiSi–FeCoGe",
             "NdCu3Fe4O12": "NdCu$_3$Fe$_4$O$_{12}$", "Fe3(bntrz)6(tcnset)6 (SCO)": "SCO",
             "(NH4)2SO4": "(NH$_4$)$_2$SO$_4$",
             # CrN entries carry provenance tags (R1.8a, R1.9b, R1.10); they are named in the legend, not in the panels.
             "CrN hydrostatic (Chaussy set)": "CrN, $P$ (Chaussy, calorimetric)",
             "CrN hydrostatic (Browne set)": "CrN, $P$ (Browne, spin-only)",
             "CrN uniaxial <110> (CC estimate)": r"CrN, $\sigma\parallel\langle110\rangle$ (single-domain est.)"}
    OFF_A = {"Mn3GaN": (5, -2), "Mn3NiN": (5, -3), "Fe49Rh51": (6, 3), "MnCoGeB0.03": (5, -9), "Ni-Mn-In": (5, -3),
             "NPG": (5, 1), "(MnNiSi)0.62(FeCoGe)0.38": (-4, -3), "NdCu3Fe4O12": (5, 2), "Fe3(bntrz)6(tcnset)6 (SCO)": (-8, 6),
             "(NH4)2SO4": (-30, -12), "CrN hydrostatic (Chaussy set)": (-32, -13), "CrN hydrostatic (Browne set)": (-28, 7),
             "CrN uniaxial <110> (CC estimate)": (-26, 8)}
    OFF_B = {"Mn3NiN": (6, -3), "Fe49Rh51": (6, -3), "MnCoGeB0.03": (-56, -3), "NPG": (6, 2), "(MnNiSi)0.62(FeCoGe)0.38": (6, -2),
             "Fe3(bntrz)6(tcnset)6 (SCO)": (6, 2), "(NH4)2SO4": (-62, -3), "CrN hydrostatic (Chaussy set)": (-10, -13),
             "CrN hydrostatic (Browne set)": (-22, 7), "CrN uniaxial <110> (CC estimate)": (-72, 6)}
    def style(name):
        crn = name.startswith("CrN")
        col = "tab:red" if "uniaxial" in name else ("tab:blue" if crn else "0.3")
        return crn, col
    # Open markers: inferred or estimated CrN values (Browne's spin-only ΔS_t; the uniaxial single-domain estimate).
    def mfc(name, col):
        return "white" if ("uniaxial" in name or "Browne" in name) else col
    def sharp_marker(ax, x, y_whole, y_sharp):
        """Sharp-peak-only value (R1.9c): small open star joined to the whole-anomaly Chaussy star by a dotted line."""
        ax.plot([x, x], [y_sharp, y_whole], ":", color="tab:blue", lw=0.8, zorder=2)
        ax.plot(x, y_sharp, "*", ms=6.5, mfc="white", mec="tab:blue", mew=0.8, zorder=3)
    fig, axs = plt.subplots(1, 2, figsize=(fs.FULL, 3.3))
    ax = axs[0]
    XL, YL = (2, 400), (0.08, 1.5)
    aa = np.logspace(np.log10(XL[0]), np.log10(XL[1]), 60)
    for dvv in (0.001, 0.003, 0.01, 0.03, 0.1):
        ax.plot(aa, dvv * 1e3 / aa, color="0.82", lw=0.8, zorder=0)
        xl = dvv * 1e3 / (0.88 * YL[1])
        if xl < XL[0] * 1.15:                      # line leaves through the left edge: label it at the bottom
            xl = dvv * 1e3 / (1.12 * YL[0])
        yl = dvv * 1e3 / xl
        # (isoline values are given in the caption; in-panel labels clipped at this size)
    for name, (dS, a, h, rho, dSv, dVV, pon) in rows.items():
        crn, col = style(name)
        xerr = [[a[0] - a[1]], [a[2] - a[0]]]; yerr = [[(dS[0] - dS[1]) * rho * 1e-3], [(dS[2] - dS[0]) * rho * 1e-3]]
        ax.errorbar(a[0], dSv, xerr=xerr, yerr=yerr, fmt="*" if crn else "o", ms=9 if crn else 4, color=col, capsize=1.5,
                    lw=0.7, mfc=mfc(name, col), mec=col, zorder=3)
        if name == "CrN hydrostatic (Chaussy set)":
            sharp_marker(ax, a[0], dSv, DS_SHARP * rho * 1e-3)
        if not crn:
            off = OFF_A.get(name, (4, 4))
            ax.annotate(SHORT[name], (a[0], dSv), fontsize=6.5, xytext=off, textcoords="offset points",
                        color=col, annotation_clip=True, ha="right" if name == "(MnNiSi)0.62(FeCoGe)0.38" else "left")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*XL); ax.set_ylim(*YL)
    ax.set_xlabel(r"$|dT_\mathrm{t}/dP|$ or $dT_\mathrm{N}/d\sigma$ (K GPa$^{-1}$)")
    ax.set_ylabel(r"$\Delta S_\mathrm{t}$ per volume (J cm$^{-3}$ K$^{-1}$)")
    fs.panel(ax, "a")
    ax = axs[1]
    for name, (dS, a, h, rho, dSv, dVV, pon) in rows.items():
        if pon is None:
            continue
        crn, col = style(name)
        ax.errorbar(pon[0], dS[0], xerr=[[pon[0] - pon[1]], [pon[2] - pon[0]]], yerr=[[dS[0] - dS[1]], [dS[2] - dS[0]]],
                    fmt="*" if crn else "o", ms=9 if crn else 4, color=col, capsize=1.5, lw=0.7,
                    mfc=mfc(name, col), mec=col, zorder=3)
        if name == "CrN hydrostatic (Chaussy set)":
            sharp_marker(ax, pon[0], dS[0], DS_SHARP)
        if not crn:
            ax.annotate(SHORT[name], (pon[0], dS[0]), fontsize=6.5, xytext=OFF_B.get(name, (6, 2)), textcoords="offset points",
                        color=col, annotation_clip=True)
    ax.axvline(0.6, color="gray", ls=":", lw=0.8)
    ax.text(0.57, 9.0, "0.6 GPa", fontsize=6.5, color="gray", ha="right")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.005, 2); ax.set_ylim(8, 600)
    ax.set_xlabel(r"hysteresis pressure $h/|dT_\mathrm{t}/dP|$ (GPa)"); ax.set_ylabel(r"$\Delta S_\mathrm{t}$ (J kg$^{-1}$ K$^{-1}$)")
    fs.panel(ax, "b")
    from matplotlib.lines import Line2D
    star = lambda col, fill, ms=8: Line2D([], [], ls="none", marker="*", ms=ms, mec=col, mfc=col if fill else "white", mew=0.9)
    handles = [star("tab:blue", True), star("tab:blue", False, 6.5), star("tab:blue", False), star("tab:red", False)]
    labels = [SHORT["CrN hydrostatic (Chaussy set)"], "CrN, $P$ (Chaussy, sharp peak only)",
              SHORT["CrN hydrostatic (Browne set)"], SHORT["CrN uniaxial <110> (CC estimate)"]]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=2.5, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.885)); fs.save(fig, ROOT / "figures/step7_design_map"); plt.close(fig)

if __name__ == "__main__":
    main()
