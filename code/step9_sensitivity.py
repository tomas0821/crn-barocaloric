"""Step 9: sensitivity of the CrN reversible response to the reversibility construction, the reading of the C_p
anomaly, a pressure-dependent transition profile, and the linear lattice term.

Every run uses the Chaussy set (digitized Chaussy 1971 anomaly, ΔS_t from the calorimetric 29 J/g, a = 9.0 K/GPa,
no slope curvature, no T_N spread) unless stated otherwise, and code/baro.py for every reversible quantity and
every isentrope. Units are per kg.

(A) Hysteresis-to-width ratio h/FWHM, both reversibility constructions of the paper:
      cross-branch (eq. 3; Baro.dS_rev_trans): cooling branch at P against heating branch at 0;
      overlap (Baro.dS_rev_overlap): the smaller of the two single-branch changes,
    the same definitions as SM table S2 (step4_crossbranch_posthoc.py, CrN block), which is reproduced first.
    h is scanned at the measured width; the width is then rescaled about the peak (x0.25-3, ΔS_t kept) at
    h = 2 and 4 K. For a rigid shift the cross-branch half-reversibility pressure is exactly
    P50 = (h + W50)/a, with W50 the shortest temperature interval that holds half of ΔS_t; this is checked row
    by row.
(B) Three readings of the anomaly (h = 2-5 K):
      whole anomaly: baseline B1 rescaled to 6.80 J/mol/K (the published case);
      sharp peak only: baseline B4 of step 1b, unscaled (82.5 J/kg/K); the shoulders (B1 - B4) become
        background C_p that does not shift with pressure;
      hybrid: the sharp peak cycles cross-branch with hysteresis h, the shoulders shift rigidly without
        hysteresis (both rescaled by the calorimetric factor, so the total is 103 J/kg/K).
(C) Monte Carlo for the sharp-peak reading: step 3's Chaussy wide-prior draws (step 3's generator, reset to its
    seeded state; same draws in the same order), each evaluated for the whole anomaly (as published) and for
    the sharp peak with ΔS_t = draw x (B4/B1): common random numbers, so the paired difference is sharp.
(D) Pressure-dependent profile (h = 3.5 K): (i) entropy lost from the conversion, k(P) = 1 - xP applied to the
    converted entropy only (Baro's `c` is a different route, a PM-phase Δα that raises ΔS_rev and ΔT_rev, and
    is not used here); (ii) a cooling-branch profile whose FWHM grows linearly with P (Gaussian convolution,
    ΔS_t kept); (iii) both; (iv) the same linear FWHM law realized by rescaling the profile about its peak,
    which also allows a profile that narrows under pressure (x0.75 at 1 GPa; 2026-12 revision).
(E) The linear lattice term -v α_V P against the exact -∫ V α_V dP, with a Murnaghan V(P) and an
    Anderson-Grüneisen α_V(P) = α_V(0) (V/V0)^δT.
(F) Absolute numbers for a narrower (or wider) ambient profile, both source sets (2026-12 revision): the
    measured profile rescaled about its peak by x1, x0.75, x0.5, x0.25 (ΔS_t kept), rigid shift, cross-branch;
    Chaussy set (a = 9.0 K/GPa, 103 J/kg/K, h = 2, 3.5, 5 K) and Browne set (a = 7.41 K/GPa, 8.58 J/mol/K =
    130 J/kg/K, shape moved to 287 K as in step 3, h = 1.85 K).

Conventions: |ΔS_rev| values are totals (transition part plus the lattice term); f, onset (f = 0.01), P50 and
P90 count the transition part only. ΔT_rev is the maximum over 240-330 K (step 2's window).

Outputs: results/step9_sensitivity.txt, figures/step9_hfwhm.{pdf,png}.
Light (a few minutes); run it capped as described in code/README.md.
"""
from pathlib import Path
import copy
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step3_montecarlo as s3
RNG_STATE0 = copy.deepcopy(s3.RNG.bit_generator.state)   # step 3's generator in its seeded state, before any draw
import baro
from baro import Baro, cumint, first_crossing, gaussian_broaden

ROOT = Path(__file__).resolve().parents[1]
M, V, A0, A1, CAL = s3.M, s3.V_kg, s3.A0, s3.A1, s3.CAL
A = 9.0                                   # K/GPa, Chaussy set
DS_CAL = 29 * 66.003 / 281.65             # J/mol/K: 29 J/g at 281.65 K = 6.80 J/mol/K = 103 J/kg/K
aV = lambda T: A0 + A1 * T                # 1/K

# Deterministic grids. The profile table runs from 140 to 420 K so that a width rescaled x3 about the peak
# stays inside it; outside step 3's 200-400 K the background is held at its end values (only the ΔT brackets
# reach there).
TF = np.round(np.arange(140.0, 420.0001, 0.02), 3)        # profile table, K
TG = np.round(np.arange(160.0, 400.0001, 0.05), 3)        # maximum of |ΔS| over T
TGD = np.round(np.arange(240.0, 330.0001, 0.05), 3)       # maximum of ΔT_rev over T (step 2's window)
DP = 0.005                                                # GPa
PGA = np.round(np.arange(0.0, 8.0 + 1e-9, DP), 4)         # (A): P90 reaches ~7.8 GPa for the widest profile
PGB = np.round(np.arange(0.0, 3.5 + 1e-9, DP), 4)         # (B)
PGD = np.round(np.arange(0.0, 2.0 + 1e-9, DP), 4)         # (D)

lines = []
def out(s=""):
    print(s, flush=True); lines.append(s)

def pick(P, y, p):
    return y[np.argmin(np.abs(P - p))]

def fmt(x, d=2, w=5):
    return f"{'nan':>{w}s}" if not np.isfinite(x) else f"{x:{w}.{d}f}"


# ---------------------------------------------------------------- profiles
def b4_excess(T):
    """Sharp-peak excess C_p [J/kg/K] on the grid T: baseline B4 of step 1b (a line between -10 and +25 degC),
    built with the conventions of step3_montecarlo.chaussy_shape for B1."""
    g = np.loadtxt(ROOT / "data/digitized/chaussy1971_cp_grid.csv", delimiter=",")
    T_C, C_cal = g[:, 0], g[:, 2]
    c3, c4 = np.interp(-10, T_C, C_cal), np.interp(25, T_C, C_cal)
    base = c3 + (c4 - c3) * (T_C + 10) / 35
    win = (T_C >= -10) & (T_C <= 25)
    ex = np.where(win, np.clip(C_cal - base, 0, None), 0.0) * CAL / M
    return np.interp(T, T_C + 273.15, ex, left=0.0, right=0.0)


T0, EX1_0, BG1_0, TPK = s3.chaussy_shape()       # step 3's 0.1 K grid on 200-400 K (B1 excess and background)
EX4_0 = b4_excess(T0)                           # sharp peak (B4)
EXSH_0 = np.clip(EX1_0 - EX4_0, 0.0, None)      # shoulders
BG4_0 = BG1_0 + EXSH_0                          # sharp-only reading: shoulders kept as non-shifting background
on_TF = lambda y: np.interp(TF, T0, y, left=0.0, right=0.0)
EX1, EX4, EXSH = on_TF(EX1_0), on_TF(EX4_0), on_TF(EXSH_0)
BG1 = np.interp(TF, T0, BG1_0)
BG4 = BG1 + EXSH
S_int = lambda T, y: cumint(y / T, T)[-1]
dS1_dig, dS4_dig, dSsh_dig = S_int(TF, EX1), S_int(TF, EX4), S_int(TF, EXSH)
SCALE = (DS_CAL / M) / dS1_dig                  # calorimetric rescale of the digitized whole anomaly
RATIO = S_int(T0, EX4_0) / S_int(T0, EX1_0)     # sharp share of the digitized anomaly (step 3 grid)


def fwhm(T, y):
    """FWHM of a single-peaked profile, from the outermost half-maximum crossings (linearly interpolated)."""
    m = y.max(); i = np.where(y >= 0.5 * m)[0]; i0, i1 = i[0], i[-1]
    tl = np.interp(0.5 * m, [y[i0 - 1], y[i0]], [T[i0 - 1], T[i0]])
    tr = np.interp(0.5 * m, [y[i1 + 1], y[i1]], [T[i1 + 1], T[i1]])
    return tr - tl


def w_shortest(T, Cex, frac):
    """Shortest temperature interval holding the fraction `frac` of ∫Cex/T dT (step 1b's W50, W90)."""
    c = cumint(Cex / T, T); c /= c[-1]
    j = np.searchsorted(c, c + frac)
    ok = j < T.size
    return float(np.min(T[j[ok]] - T[ok]))


def published_widths():
    """FWHM of the B1 excess as published (results/step1_cp_validation.txt, digitized grid) and FeRh's h and FWHM
    (results/step4_crossbranch_posthoc.txt)."""
    t1 = (ROOT / "results/step1_cp_validation.txt").read_text()
    t4 = (ROOT / "results/step4_crossbranch_posthoc.txt").read_text()
    w = float(re.search(r"FWHM = ([\d.]+) K", t1).group(1))
    hf, wf = map(float, re.search(r"FeRh h/FWHM = ([\d.]+)/([\d.]+) K", t4).groups())
    return w, hf, wf


W_PUB, H_FERH, W_FERH = published_widths()


def stretch(Cex, s):
    """The excess widened by s about the peak (∫Cex dT kept; Baro renormalizes ΔS_t)."""
    return Cex if s == 1.0 else np.interp(TPK + (TF - TPK) / s, TF, Cex, left=0.0, right=0.0) / s


def model(Cex, Bg, h, dS_target, P_max, a=A):
    return Baro(TF, Cex, Bg, a=a, h=h, v=V, alphaV=aV, dS_target=dS_target, P_max=P_max)


def dT_max(dT):
    return float(np.max(np.abs(dT)))           # NaN (unbracketed) propagates


# ---------------------------------------------------------------- (A) h/FWHM scan
def parse_table_s2():
    """The CrN block of results/step4_crossbranch_posthoc.txt (SM table S2): h -> (ov on, ov P50, x on, x P50)."""
    txt = (ROOT / "results/step4_crossbranch_posthoc.txt").read_text().split("== CrN")[1]
    rows = re.findall(r"^\s*([\d.]+)\s*\|\s*([\d.]+)\s*/\s*([\d.]+)\s*\|\s*([\d.]+)\s*/\s*([\d.]+)", txt, re.M)
    return {float(r[0]): tuple(r[1:]) for r in rows}


def scan_row(Cex, h, s=1.0):
    """Both constructions for one profile (the measured one widened by s) and one h. W is the reference FWHM,
    s x the published 5.30 K (stretching scales the FWHM exactly); W_own is the FWHM measured on the table."""
    b = model(Cex, BG1, h, DS_CAL / M, P_max=PGA[-1])
    fx = np.array([np.abs(b.dS_rev_trans(TG, p)).max() for p in PGA]) / b.dS
    fo = np.array([np.abs(b.dS_rev_overlap(TG, p)).max() for p in PGA]) / b.dS
    r = dict(h=h, s=s, W=s * W_PUB, W_own=fwhm(TF, Cex), W50=w_shortest(TF, Cex, 0.5), W90=w_shortest(TF, Cex, 0.9))
    for k, f in (("x", fx), ("o", fo)):
        r[f"on_{k}"], r[f"p50_{k}"], r[f"p90_{k}"] = (first_crossing(PGA, f, t) for t in (0.01, 0.5, 0.9))
    for p in (0.6, 1.0):
        r[f"Sx{p}"] = np.abs(b.dS_rev_trans(TG, p) + b.lat(TG, p)).max()
        r[f"So{p}"] = np.abs(b.dS_rev_overlap(TG, p) + b.lat(TG, p)).max()
        r[f"T{p}"] = dT_max(b.dT_rev(TGD, p))
    return r


def section_A():
    out("=" * 118)
    out("(A) h/FWHM scan: cross-branch (eq. 3, Baro.dS_rev_trans) and overlap (Baro.dS_rev_overlap) constructions")
    out("=" * 118)
    out("Chaussy set: B1 shape rescaled to 6.80 J/mol/K (103 J/kg/K), a = 9.0 K/GPa, b = 0, no T_N spread.")
    # Regression: SM table S2 on step 3's grids, with step 4's calls.
    s2 = parse_table_s2()
    out("Regression against SM table S2 (results/step4_crossbranch_posthoc.txt, CrN block; step 3's grids, 0.02 GPa):")
    ok_all = True
    for hh in (2.0, 3.0, 4.0, 5.0):
        bb = s3.make(T0, EX1_0, BG1_0, 0.0, 6.80, A, hh, 0.0, 1.0)
        fo = np.array([np.abs(bb.dS_rev_overlap(s3.TG, p)).max() for p in s3.PG]) / bb.dS
        fx = np.array([np.abs(bb.dS_rev_trans(s3.TG, p)).max() for p in s3.PG]) / bb.dS
        mine = tuple(f"{first_crossing(s3.PG, f, t):.2f}" for f in (fo, fx) for t in (0.01, 0.5))
        ok = mine == s2[hh]; ok_all &= ok
        out(f"   h = {hh:.0f} K: overlap onset/P50 {mine[0]}/{mine[1]}, cross-branch {mine[2]}/{mine[3]} GPa "
            f"(table S2: {s2[hh][0]}/{s2[hh][1]}, {s2[hh][2]}/{s2[hh][3]}) -> {'reproduced' if ok else 'MISMATCH'}")
    out(f"   table S2 {'REPRODUCED exactly' if ok_all else 'NOT reproduced'}")
    out("")
    W0 = W_PUB
    out(f"Width: FWHM = {W_PUB:.2f} K, as published (step 1b, digitized grid); a profile widened by s has FWHM = s x {W_PUB:.2f} K.")
    out(f"(Measured on this 0.02 K table, whose apex is lowered by regridding, the FWHM is {fwhm(TF, EX1):.2f} K: a 2 % axis "
        f"scale, no effect on the results.) W50 = {w_shortest(TF, EX1, 0.5):.2f} K, W90 = {w_shortest(TF, EX1, 0.9):.2f} K.")
    reg = {"Browne set (h 1.7-2.0 K)": (1.7 / W0, 2.0 / W0), "Chaussy set (h 2-5 K)": (2.0 / W0, 5.0 / W0),
           f"FeRh (h {H_FERH:g} K, FWHM {W_FERH:g} K)": (H_FERH / W_FERH, H_FERH / W_FERH)}
    out("Regimes: " + "; ".join(f"{k}: h/FWHM = {v[0]:.2f}" + (f"-{v[1]:.2f}" if v[1] != v[0] else "")
                                  for k, v in reg.items()))
    out(f"Grids: P step {DP} GPa (to {PGA[-1]:g} GPa), max over T on 160-400 K every 0.05 K; ΔT_rev max over 240-330 K.")
    out("Columns: onset/P50/P90 (GPa); aP50-h (K), which equals W50 for the cross-branch construction; gap = relative P50")
    out("gap (P50x - P50o)/P50x; |ΔS_rev| totals (J/kg/K) at 0.6 and 1 GPa, cross-branch x / overlap o and their ratio o/x;")
    out("ΔT_rev (K, cross-branch) at 0.6 and 1 GPa.")
    hdr = (f"{'case':>11s} {'h':>5s} {'FWHM':>5s} {'h/FW':>5s} {'W50':>5s} | {'x: onset  P50   P90':>19s} {'aP50-h':>6s} | "
           f"{'o: onset  P50   P90':>19s} {'aP50-h':>6s} | {'gap':>4s} | {'0.6 GPa: x / o (o/x)':>22s} | "
           f"{'1 GPa: x / o (o/x)':>22s} | {'ΔT 0.6/1':>9s}")
    def row(tag, r):
        g = 100 * (r["p50_x"] - r["p50_o"]) / r["p50_x"]
        return (f"{tag:>11s} {r['h']:5.2f} {r['W']:5.2f} {r['h']/r['W']:5.2f} {r['W50']:5.2f} | "
                f"{fmt(r['on_x'], 3, 5)} {fmt(r['p50_x'], 3, 5)} {fmt(r['p90_x'], 3, 5)} {A*r['p50_x']-r['h']:6.2f} | "
                f"{fmt(r['on_o'], 3, 5)} {fmt(r['p50_o'], 3, 5)} {fmt(r['p90_o'], 3, 5)} {A*r['p50_o']-r['h']:6.2f} | "
                f"{g:3.0f}% | {r['Sx0.6']:5.1f} / {r['So0.6']:5.1f} ({r['So0.6']/r['Sx0.6']:5.2f}) | "
                f"{r['Sx1.0']:5.1f} / {r['So1.0']:5.1f} ({r['So1.0']/r['Sx1.0']:5.2f}) | {r['T0.6']:4.2f}/{r['T1.0']:4.2f}")
    scanA, scanB = [], []
    out("")
    out("-- h scan at the measured width")
    out(hdr)
    for h in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0):
        r = scan_row(EX1, h); scanA.append(r); out(row("measured", r))
    for h in (2.0, 4.0):
        out(f"-- width rescaled about the peak at h = {h:g} K")
        out(hdr)
        for s in (0.25, 0.5, 1.0, 2.0, 3.0):
            r = scan_row(stretch(EX1, s), h, s) if s != 1.0 else next(q for q in scanA if q["h"] == h)
            if s != 1.0:
                scanB.append(r)
            out(row(f"width x{s:g}", r))
    out("")
    # Checks and the numbers for the text.
    allr = scanA + scanB
    tol = A * DP + 0.05 * 2
    dev = np.array([A * r["p50_x"] - r["h"] - r["W50"] for r in allr])
    out(f"Check, cross-branch P50 = (h + W50)/a: aP50 - h - W50 = {dev.min():+.3f} to {dev.max():+.3f} K over all "
        f"{len(allr)} rows (tolerance a*dP + 2 dT = {tol:.3f} K) -> {'PASS' if np.all(np.abs(dev) <= tol) else 'FAIL'}")
    r0 = scanA[0]
    out(f"h -> 0: the constructions coincide: P50 {r0['p50_x']:.3f} / {r0['p50_o']:.3f} GPa, onset {r0['on_x']:.3f} / "
        f"{r0['on_o']:.3f} GPa, |ΔS_rev|(1 GPa) {r0['Sx1.0']:.1f} / {r0['So1.0']:.1f} J/kg/K, ΔT_rev(1 GPa) {r0['T1.0']:.2f} K")
    rl = scanA[-1]
    out(f"h/FWHM >> 1 (h = {rl['h']:g} K, h/FWHM = {rl['h']/rl['W']:.1f}): overlap aP50 - h = {A*rl['p50_o']-rl['h']:.2f} K "
        f"(P50 -> h/a); absolute gap {rl['p50_x']-rl['p50_o']:.3f} GPa (W50/a = {rl['W50']/A:.3f}); "
        f"relative gap {100*(rl['p50_x']-rl['p50_o'])/rl['p50_x']:.0f} %")
    gaps = {r["h"]: 100 * (r["p50_x"] - r["p50_o"]) / r["p50_x"] for r in scanA}
    gmax_h = max(gaps, key=gaps.get)
    cz = [gaps[h] for h in (2.0, 3.0, 4.0, 5.0)]
    gb = []
    for hb in (1.7, 1.85, 2.0):
        rb = scan_row(EX1, hb); gb.append(f"h = {hb:g} K {100*(rb['p50_x']-rb['p50_o'])/rb['p50_x']:.1f} %")
    out("Relative P50 gap at the Browne set's hysteresis (h/FWHM 0.32-0.38; the gap does not depend on a): " + ", ".join(gb))
    out(f"Relative P50 gap: Chaussy set (h = 2-5 K) {min(cz):.0f}-{max(cz):.0f} %; maximum of the h scan {gaps[gmax_h]:.0f} % "
        f"at h/FWHM = {gmax_h/W0:.2f}; at h = 20 K (h/FWHM = {20/W0:.2f}, nearest to FeRh's {H_FERH/W_FERH:.2f}) {gaps[20.0]:.0f} %")
    for p in (0.6, 1.0):
        rr = [r[f"So{p}"] / r[f"Sx{p}"] for r in scanA if 2.0 <= r["h"] <= 5.0]
        out(f"Overlap / cross-branch |ΔS_rev| at {p:g} GPa, h = 2-5 K: " +
            ", ".join(f"{r['So'+str(p)]:.1f}/{r['Sx'+str(p)]:.1f}" for r in scanA if 2.0 <= r["h"] <= 5.0)
            + f" J/kg/K (factor {min(rr):.2f}-{max(rr):.2f})")
    out("")
    return scanA, scanB, reg, W0


# ---------------------------------------------------------------- (B) three readings of the anomaly
class Hybrid:
    """Sharp peak cycling cross-branch with hysteresis h; shoulders shifted rigidly without hysteresis.
    Both parts are Baro instances on the same table and background; the transition parts add."""
    def __init__(self, sharp, shoulders):
        self.x, self.s = sharp, shoulders
        self.dS = sharp.dS + shoulders.dS

    def dS_rev_trans(self, T, P):
        return self.x.dS_rev_trans(T, P) + (self.s.S_ex(T - self.s.sh_h(P)) - self.s.S_ex(T))

    def lat(self, T, P):
        return self.x.lat(T, P)

    def dT_rev(self, T, P):
        """Isentrope from the heating-branch state at (T, 0); the sharp part's ordered fraction may only grow:
        S_bg(T') + lat(T', P) + min(Sx(T), Sx(T' - aP + h)) + Ssh(T' - aP) = S_bg(T) + Sx(T) + Ssh(T)."""
        x, s = self.x, self.s
        sx0 = x.S_ex(T); target = x.S_bg(T) + sx0 + s.S_ex(T)
        g = lambda Tp: (x.S_bg(Tp) + x.lat(Tp, P) + np.minimum(sx0, x.S_ex(Tp - x.sh_c(P) + x.h))
                        + s.S_ex(Tp - s.sh_h(P)) - target)
        lo, hi = np.clip(T - 80.0, x.T[0], x.T[-1]), np.clip(T + 80.0, x.T[0], x.T[-1])
        root, _, _ = baro.bisect_increasing(g, lo, hi)
        return root - T


def reading_metrics(m, half_whole):
    tr = np.array([np.abs(m.dS_rev_trans(TG, p)).max() for p in PGB])   # transition part, J/kg/K
    f = tr / m.dS
    r = dict(dS=m.dS, on=first_crossing(PGB, f, 0.01), p50=first_crossing(PGB, f, 0.5),
             p90=first_crossing(PGB, f, 0.9), x515=first_crossing(PGB, tr, half_whole), tr=tr)
    for p in (0.6, 1.0):
        r[f"S{p}"] = np.abs(m.dS_rev_trans(TG, p) + m.lat(TG, p)).max()
        r[f"T{p}"] = dT_max(m.dT_rev(TGD, p))
    return r


def parse_step2():
    """Chaussy rows of results/step2_quasidirect.txt: h -> (onset, P50, |ΔS_rev| 0.6, 1.0, ΔT_rev 0.6, 1.0)."""
    out_ = {}
    for l in (ROOT / "results/step2_quasidirect.txt").read_text().splitlines():
        m = re.match(r"^Chaussy\s+(\d+)\s+9\.00\s+([\d.]+)\s+([\d.]+)\s+\S+\s*\|.*\|\s*([\d/]+)\s*\|\s*([\d./]+)\s*\|", l)
        if m:
            ds = m.group(4).split("/"); dt = m.group(5).split("/")
            out_[float(m.group(1))] = (m.group(2), m.group(3), ds[1], ds[2], dt[1], dt[2])
    return out_


def section_B():
    out("=" * 118)
    out("(B) Three readings of the anomaly (Chaussy set, a = 9.0 K/GPa, b = 0, no T_N spread; cross-branch construction)")
    out("=" * 118)
    half = 0.5 * DS_CAL / M
    out(f"Digitized integrals on the table: whole B1 {dS1_dig:.1f}, sharp B4 {dS4_dig:.1f}, shoulders B1-B4 {dSsh_dig:.1f} J/kg/K; "
        f"sharp share {dS4_dig/dS1_dig:.3f} (step 3 grid: {RATIO:.3f}); calorimetric rescale x{SCALE:.3f}.")
    out("whole  = B1 rescaled to 6.80 J/mol/K (103.0 J/kg/K), the published case;")
    out("sharp  = B4 unscaled; the shoulders are background C_p that does not shift (total C_p unchanged);")
    out("hybrid = B4 (x the calorimetric factor) cross-branch with h + shoulders (x the same factor) shifted with no hysteresis;")
    out("sharp x1.05 = variant: B4 scaled by the calorimetric factor.")
    out(f"Columns: ΔS_t (J/kg/K); onset, P50 (relative to the case's own ΔS_t), P(51.5) = pressure at which the transition part")
    out(f"reaches {half:.1f} J/kg/K (half of the whole 103), P90 (GPa); |ΔS_rev| totals (J/kg/K) and ΔT_rev (K) at 0.6 and 1 GPa.")
    out(f"P grid {DP} GPa to {PGB[-1]:g} GPa (P90 is nan where f never reaches 0.9 there).")
    hdr = (f"{'h':>4s} {'reading':>12s} {'ΔS_t':>6s} | {'onset':>5s} {'P50':>5s} {'P51.5':>5s} {'P90':>5s} | "
           f"{'|ΔS_rev| 0.6 / 1':>17s} | {'ΔT_rev 0.6 / 1':>14s}")
    res = {}
    s2 = parse_step2()
    for h in (2.0, 3.0, 3.5, 4.0, 5.0):
        out("")
        out(hdr)
        cases = {
            "whole": model(EX1, BG1, h, DS_CAL / M, PGB[-1]),
            "sharp": model(EX4, BG4, h, None, PGB[-1]),
            "hybrid": Hybrid(model(EX4, BG1, h, SCALE * dS4_dig, PGB[-1]),
                             model(EXSH, BG1, 0.0, SCALE * dSsh_dig, PGB[-1])),
            "sharp x1.05": model(EX4, BG4, h, SCALE * dS4_dig, PGB[-1]),
        }
        for name, m in cases.items():
            r = reading_metrics(m, half); res[(h, name)] = r
            out(f"{h:4.1f} {name:>12s} {r['dS']:6.1f} | {fmt(r['on'], 3)} {fmt(r['p50'], 3)} {fmt(r['x515'], 3)} {fmt(r['p90'], 3)} | "
                f"{r['S0.6']:6.1f} / {r['S1.0']:6.1f} | {r['T0.6']:5.2f} / {r['T1.0']:5.2f}")
        # overlap construction for the whole and the sharp-only readings (P50 relative to own ΔS_t)
        po = []
        for name in ("whole", "sharp"):
            m = cases[name]
            fo = np.array([np.abs(m.dS_rev_overlap(TG, p)).max() for p in PGB]) / m.dS
            po.append((first_crossing(PGB, fo, 0.01), first_crossing(PGB, fo, 0.5)))
        out(f"{'':4s} {'overlap':>12s} whole / sharp: onset {po[0][0]:.3f} / {po[1][0]:.3f}, P50 {po[0][1]:.3f} / {po[1][1]:.3f} GPa")
        hy, wh = res[(h, "hybrid")], res[(h, "whole")]
        out(f"{'':4s} {'below onset':>12s} transition part at 0.1/0.2/0.3/0.4 GPa, hybrid: "
            + "/".join(f"{pick(PGB, hy['tr'], p):.2f}" for p in (0.1, 0.2, 0.3, 0.4))
            + "; whole: " + "/".join(f"{pick(PGB, wh['tr'], p):.2f}" for p in (0.1, 0.2, 0.3, 0.4))
            + "; lattice term " + "/".join(f"{V*aV(280.0)*p*1e9:.2f}" for p in (0.1, 0.2, 0.3, 0.4)) + " J/kg/K (at 280 K)")
        if h in s2:
            # Step 2 prints rounded values and integrates the digitized grid directly, whereas this script uses
            # step 3's regridded profile (a 0.05 % difference in |ΔS_rev|). Each value here must lie within half a
            # unit of step 2's last printed digit, plus 0.1 % for the regridding.
            vals = (wh["on"], wh["p50"], wh["S0.6"], wh["S1.0"], wh["T0.6"], wh["T1.0"])
            dec = lambda t: len(t.split(".")[1]) if "." in t else 0
            same = [abs(v - float(t)) <= 0.5 * 10 ** -dec(t) + 1e-3 * abs(v) for v, t in zip(vals, s2[h])]
            out(f"{'':4s} {'regression':>12s} whole vs results/step2_quasidirect.txt (onset, P50, |ΔS| 0.6, 1, ΔT 0.6, 1): "
                + "/".join(f"{v:.3f}" for v in vals) + f" vs printed {'/'.join(s2[h])} -> "
                + ("consistent" if all(same) else "DIFFERS in " + str([i for i, q in enumerate(same) if not q])))
    out("")
    out("Sharp minus whole (deterministic): " + "; ".join(
        f"h = {h:g}: P50 {res[(h,'sharp')]['p50']-res[(h,'whole')]['p50']:+.3f} GPa, "
        f"|ΔS_rev|(1 GPa) {res[(h,'sharp')]['S1.0']-res[(h,'whole')]['S1.0']:+.1f} J/kg/K "
        f"({100*(res[(h,'sharp')]['S1.0']/res[(h,'whole')]['S1.0']-1):+.0f} %), "
        f"ΔT_rev(1 GPa) {res[(h,'sharp')]['T1.0']-res[(h,'whole')]['T1.0']:+.2f} K" for h in (2.0, 3.0, 3.5, 4.0, 5.0)))
    out("Hybrid minus whole (deterministic): " + "; ".join(
        f"h = {h:g}: onset {res[(h,'hybrid')]['on']-res[(h,'whole')]['on']:+.3f}, P50 {res[(h,'hybrid')]['p50']-res[(h,'whole')]['p50']:+.3f} GPa, "
        f"|ΔS_rev|(1 GPa) {res[(h,'hybrid')]['S1.0']-res[(h,'whole')]['S1.0']:+.1f} J/kg/K, "
        f"ΔT_rev(0.6/1 GPa) {res[(h,'hybrid')]['T0.6']-res[(h,'whole')]['T0.6']:+.2f}/{res[(h,'hybrid')]['T1.0']-res[(h,'whole')]['T1.0']:+.2f} K"
        for h in (2.0, 3.0, 3.5, 4.0, 5.0)))
    out("")
    return res


# ---------------------------------------------------------------- (C) sharp-peak Monte Carlo
def section_C():
    out("=" * 118)
    out("(C) Sharp-peak Monte Carlo, common random numbers with the published Chaussy wide-prior set (step 3)")
    out("=" * 118)
    s3.RNG.bit_generator.state = copy.deepcopy(RNG_STATE0)
    prior = dict(kind="wide")
    P_DT = (0.6, 1.0)
    keys = ("ON", "P50", "X", "S0.6", "S1.0", "T0.6", "T1.0")
    R = {c: {k: [] for k in keys} for c in ("whole", "sharp")}
    for _ in range(s3.N):
        # The draw sequence of step 3's first set, "Chaussy, wide slope prior (with curvature)".
        dS = s3.RNG.uniform(6.30, 7.00); a, bc = s3.sample_slope(9.0, prior); h = s3.RNG.uniform(2.0, 5.0)
        sig = s3.RNG.uniform(0.0, 1.5); aVs = s3.RNG.uniform(0.9, 1.1)
        whole = s3.make(T0, EX1_0, BG1_0, 0.0, dS, a, h, sig, aVs, b=bc, dalpha=0.0)
        sharp = Baro(T0, EX4_0, BG4_0, a=a, h=h, v=V, alphaV=lambda TT, sc=aVs: sc * (A0 + A1 * TT),
                     dS_target=RATIO * dS / M, sigma_broad=sig, b=bc)
        for key, m in (("whole", whole), ("sharp", sharp)):
            f, dSr, _, dT = m.summary(s3.TG, s3.PG, P_DT)
            o = R[key]
            o["ON"].append(first_crossing(s3.PG, f, 0.01)); o["P50"].append(first_crossing(s3.PG, f, 0.5))
            o["X"].append(first_crossing(s3.PG, f * m.dS, 0.5 * whole.dS))
            for p in P_DT:
                o[f"S{p}"].append(pick(s3.PG, dSr, p)); o[f"T{p}"].append(dT[p])
    R = {c: {k: np.array(v, float) for k, v in d.items()} for c, d in R.items()}
    q5 = lambda x: np.nanpercentile(x, [2.5, 16, 50, 84, 97.5])
    # Regression: the whole-anomaly lines must reproduce results/step3_montecarlo.txt.
    blk = (ROOT / "results/step3_montecarlo.txt").read_text().split("== Chaussy, wide slope prior (with curvature)")[1]
    blk = blk.split("\n== ")[0]
    W = R["whole"]
    mine = [f"   onset  [2.5,16,50,84,97.5]% = " + ", ".join(f"{x:.2f}" for x in q5(W["ON"])) + " GPa",
            f"   P50    [2.5,16,50,84,97.5]% = " + ", ".join(f"{x:.2f}" for x in q5(W["P50"])) + " GPa"]
    for p in P_DT:
        qq, dtt = q5(W[f"S{p}"]), q5(W[f"T{p}"])
        mine.append(f"   P = {p:4.2f} GPa: |ΔS_rev| median {qq[2]:5.1f} J/kg/K (68 %: {qq[1]:.1f}-{qq[3]:.1f}; 95 %: {qq[0]:.1f}-{qq[4]:.1f})"
                    f"; ΔT_rev median {dtt[2]:.1f} K (68 %: {dtt[1]:.1f}-{dtt[3]:.1f})")
    same = [l in blk.splitlines() for l in mine]
    out(f"N = {s3.N} draws (step 3's seed and order). Whole: s3.make as published; sharp: B4 shape with the shoulders as")
    out(f"non-shifting background, ΔS_t = draw x {RATIO:.3f} (B4/B1, digitized), same a, b, h, σ_TN and α_V scale.")
    out("Regression, whole-anomaly lines against results/step3_montecarlo.txt (Chaussy, wide slope prior):")
    for l, s in zip(mine, same):
        out(f"{l}   [{'identical' if s else 'DIFFERS'}]")
    out(f"   -> {'REPRODUCED exactly' if all(same) else 'NOT reproduced'}")
    out("")
    names = {"ON": "onset (GPa)", "P50": "P50, own ΔS_t (GPa)", "X": "P at half the whole draw (GPa)",
             "S0.6": "|ΔS_rev| 0.6 GPa (J/kg/K)", "S1.0": "|ΔS_rev| 1 GPa (J/kg/K)",
             "T0.6": "ΔT_rev 0.6 GPa (K)", "T1.0": "ΔT_rev 1 GPa (K)"}
    out(f"{'quantity':>32s} | {'whole: median (68 %)':>20s} | {'sharp: median (68 %)':>20s} | paired sharp - whole: median (68 %)")
    for k in keys:
        qw, qs = np.nanpercentile(R["whole"][k], [16, 50, 84]), np.nanpercentile(R["sharp"][k], [16, 50, 84])
        d = np.nanpercentile(R["sharp"][k] - R["whole"][k], [16, 50, 84])
        nd = 1 if k[0] in "ST" else 2
        out(f"{names[k]:>32s} | {qw[1]:7.{nd}f} ({qw[0]:.{nd}f}-{qw[2]:.{nd}f}) | {qs[1]:7.{nd}f} ({qs[0]:.{nd}f}-{qs[2]:.{nd}f}) | "
            f"{d[1]:+8.{nd+1}f} ({d[0]:+.{nd+1}f} to {d[2]:+.{nd+1}f})")
    nn = {c: int(sum(np.isnan(R[c][k]).sum() for k in keys)) for c in R}
    out(f"NaN entries (thresholds not reached on the 0-2.5 GPa grid): whole {nn['whole']}, sharp {nn['sharp']}")
    out("")
    return R


# ---------------------------------------------------------------- (D) pressure-dependent profile
class ProfileUnderPressure:
    """Cross-branch cycle with a pressure-dependent cooling-branch profile.

    The heating branch at P = 0 keeps the ambient profile S0(T) = S_ex(T) of `base` (a rigid Baro instance).
    The cooling branch at P is X(T, P) = S_P(T - aP + h), where S_P is the ambient excess convolved with a
    Gaussian of width sigma(P) and renormalized to the same ΔS_t (entropy kept). A fraction xP of the converted
    entropy is lost (k(P) = 1 - xP multiplies the conversion only):
        ΔS_rev(T, P) = -v α_V(T) P + k(P) min(0, X(T, P) - S0(T)),
        f(P) = max_T |min(0, X - S0)| / ΔS_t (fraction of the mass converted).
    Isentrope from the heating-branch state at (T, 0), the ordered fraction growing only:
        S_bg(T') - v α_V(T') P + k(P) min(0, X(T', P) - S0(T)) = S_bg(T).
    With x = 0 and sigma = 0 this is Baro.dS_rev_trans + lat and Baro.dT_rev exactly.
    scale_of_P (optional, instead of sigma_of_P): the cooling-branch profile is the ambient one rescaled about its
    peak by the factor scale_of_P(P) (stretch(); ΔS_t kept), so its FWHM is exactly scale x the ambient FWHM. This
    realizes the same FWHM(P) law for a profile that narrows (scale < 1), which a convolution cannot."""
    def __init__(self, base, Cex, x=0.0, sigma_of_P=None, cache=None, scale_of_P=None):
        self.b, self.Cex, self.x = base, Cex, float(x)
        self.sig = sigma_of_P if sigma_of_P is not None else (lambda P: 0.0)
        self.scale = scale_of_P
        self.cache = {} if cache is None else cache
        if scale_of_P is not None:
            assert sigma_of_P is None and np.array_equal(self.b.T, TF), "rescaling works on the TF table only"

    def S_P(self, T, P):
        if self.scale is not None:
            key = ("scale", round(float(self.scale(P)), 6))
            prof = lambda: stretch(self.Cex, key[1])
        else:
            key = round(float(self.sig(P)), 6)
            prof = lambda: gaussian_broaden(self.b.T, self.Cex, key)
        if key not in self.cache:
            tab = cumint(prof() / self.b.T, self.b.T)
            self.cache[key] = tab * self.b.dS / tab[-1]
        return np.interp(T, self.b.T, self.cache[key], left=0.0, right=self.b.dS)

    def k(self, P):
        return 1.0 - self.x * P

    def conv(self, T, P):
        return np.minimum(0.0, self.S_P(T - self.b.sh_c(P) + self.b.h, P) - self.b.S_ex(T))

    def dS_rev(self, T, P):
        return self.b.lat(T, P) + self.k(P) * self.conv(T, P)

    def dT_rev(self, T, P):
        b = self.b; s0 = b.S_ex(T); target = b.S_bg(T); kP = self.k(P)
        g = lambda Tp: (b.S_bg(Tp) + b.lat(Tp, P)
                        + kP * np.minimum(0.0, self.S_P(Tp - b.sh_c(P) + b.h, P) - s0) - target)
        lo, hi = np.clip(T - 80.0, b.T[0], b.T[-1]), np.clip(T + 80.0, b.T[0], b.T[-1])
        root, _, _ = baro.bisect_increasing(g, lo, hi)
        return root - T


def section_D():
    out("=" * 118)
    out("(D) Pressure-dependent transition profile (Chaussy set, a = 9.0 K/GPa, b = 0; cross-branch construction)")
    out("=" * 118)
    W0 = fwhm(TF, EX1)
    sig_tab = np.round(np.arange(0.0, 10.0001, 0.05), 3)
    fw_tab = np.array([fwhm(TF, gaussian_broaden(TF, EX1, s)) for s in sig_tab])
    mono = bool(np.all(np.diff(fw_tab) > 0))
    lin = lambda s1: (lambda P: float(np.interp(W0 * (1.0 + (s1 - 1.0) * P), fw_tab, sig_tab)))
    gam = lambda s1: float(np.interp(s1 * W0, fw_tab, sig_tab))
    out(f"Width law: the cooling-branch profile at P is the ambient one convolved with a Gaussian of std sigma(P), chosen so")
    out(f"that the FWHM (measured on the table) grows linearly, FWHM(P) = {W0:.2f} K x (1 + (s - 1) P/GPa); ΔS_t is kept. sigma at 1 GPa: "
        f"{gam(1.5):.2f} K (s = 1.5), {gam(2.0):.2f} K (s = 2). FWHM(sigma) monotonic: {mono}.")
    out("Entropy lost from the conversion: k(P) = 1 - xP multiplies the converted entropy only; f (onset, P50) counts the")
    out("converted mass and does not depend on x. x = 0.375/GPa gives 21 % by 0.56 GPa, like Mn3NiN (step 4: ΔS_t 43.1 -> 34.4")
    out("J/kg/K by 0.56 GPa, -20 %); x = 0.25/GPa is the same loss per kelvin of shift (Mn3NiN 13.5 K/GPa, CrN 9.0 K/GPa).")
    out("(Baro's c, the Δα route, raises ΔS_rev and ΔT_rev and is not used.)")
    out(f"P grid {DP} GPa to {PGD[-1]:g} GPa.")
    out("Second realization of the same law, FWHM(P) = FWHM(0) x (1 + (s - 1) P/GPa): the profile rescaled about its peak")
    out("by 1 + (s - 1) P ('rescaled'; ΔS_t kept). It changes the width without the Gaussian tails of the convolution and")
    out("allows narrowing: s = 0.75 is a profile 25 % narrower at 1 GPa (2026-12 revision). s = 1.5 and 2 are repeated with")
    out("it, so that narrowing and broadening are compared under one law.")
    cache_lin = {1.5: {}, 2.0: {}}
    cache_gam = {1.5: {}, 2.0: {}}
    cache_sc = {0.75: {}, 1.5: {}, 2.0: {}}
    scl = lambda s1: (lambda P: 1.0 + (s1 - 1.0) * P)
    def scen_list():
        return [("rigid shift (published)", 0.0, None, None, None),
                ("ΔS_t lost from conversion, 10 %/GPa", 0.10, None, None, None),
                ("ΔS_t lost from conversion, 25 %/GPa", 0.25, None, None, None),
                ("ΔS_t lost from conversion, 37.5 %/GPa", 0.375, None, None, None),
                ("width x1.5 at 1 GPa (linear), ΔS_t kept", 0.0, lin(1.5), cache_lin[1.5], None),
                ("width x2 at 1 GPa (linear), ΔS_t kept", 0.0, lin(2.0), cache_lin[2.0], None),
                ("width x0.75 at 1 GPa (linear, rescaled)", 0.0, None, cache_sc[0.75], scl(0.75)),
                ("width x1.5 at 1 GPa (linear, rescaled)", 0.0, None, cache_sc[1.5], scl(1.5)),
                ("width x2 at 1 GPa (linear, rescaled)", 0.0, None, cache_sc[2.0], scl(2.0)),
                ("37.5 %/GPa loss + width x2 at 1 GPa", 0.375, lin(2.0), cache_lin[2.0], None)]
    def run(h, x, sig, cache, scale=None):
        base = model(EX1, BG1, h, DS_CAL / M, PGD[-1])
        pp = ProfileUnderPressure(base, EX1, x=x, sigma_of_P=sig, cache=cache, scale_of_P=scale)
        f = np.array([np.abs(pp.conv(TG, p)).max() for p in PGD]) / base.dS
        r = dict(on=first_crossing(PGD, f, 0.01), p50=first_crossing(PGD, f, 0.5))
        for p in (0.6, 1.0):
            r[f"S{p}"] = np.abs(pp.dS_rev(TG, p)).max()
            r[f"T{p}"] = dT_max(pp.dT_rev(TGD, p))
        return r, base, pp
    hdr = (f"{'scenario':>42s} {'h':>4s} | {'onset':>5s} {'P50':>5s} | {'|ΔS_rev| 0.6':>12s} {'|ΔS_rev| 1':>12s} | "
           f"{'ΔT_rev 0.6':>10s} {'ΔT_rev 1':>8s}")
    res = {}
    sel = ("rigid", "x0.25", "w1.5", "w2", "n0.75")
    for h, names in ((3.5, None), (2.0, sel), (5.0, sel)):
        out("")
        out(hdr)
        ref = None
        for name, x, sig, cache, scale in scen_list():
            short = {"rigid shift (published)": "rigid", "ΔS_t lost from conversion, 25 %/GPa": "x0.25",
                     "width x1.5 at 1 GPa (linear), ΔS_t kept": "w1.5", "width x2 at 1 GPa (linear), ΔS_t kept": "w2",
                     "width x0.75 at 1 GPa (linear, rescaled)": "n0.75"}.get(name)
            if names is not None and short not in names:
                continue
            r, base, pp = run(h, x, sig, cache, scale)
            res[(h, name)] = r
            if ref is None:
                ref = r
                # rigid profile through this class equals Baro exactly
                d1 = max(np.abs(pp.dS_rev(TG, p) - (base.dS_rev_trans(TG, p) + base.lat(TG, p))).max() for p in (0.6, 1.0))
                d2 = max(np.nanmax(np.abs(pp.dT_rev(TGD, p) - base.dT_rev(TGD, p))) for p in (0.6, 1.0))
            rel = lambda k: f"({100*(r[k]/ref[k]-1):+4.0f}%)"
            out(f"{name:>42s} {h:4.1f} | {fmt(r['on'], 3)} {fmt(r['p50'], 3)} | {r['S0.6']:5.1f} {rel('S0.6')} {r['S1.0']:5.1f} {rel('S1.0')} | "
                f"{r['T0.6']:4.2f} {rel('T0.6')} {r['T1.0']:4.2f} {rel('T1.0')}")
        out(f"{'':>42s}      consistency: rigid case through this class vs Baro: max |Δ(ΔS_rev)| = {d1:.1e} J/kg/K, "
            f"max |Δ(ΔT_rev)| = {d2:.1e} K")
    out("")
    out("Cross-check with the other width law, sigma = gamma*P (FWHM growth not linear in P), h = 3.5 K:")
    for s1 in (1.5, 2.0):
        g1 = gam(s1)
        r, _, _ = run(3.5, 0.0, (lambda P, g=g1: g * P), cache_gam[s1])
        ref = res[(3.5, "rigid shift (published)")]
        out(f"   width x{s1:g} at 1 GPa (sigma = {g1:.2f} K/GPa x P): P50 {r['p50']:.3f} GPa, |ΔS_rev| 0.6/1 GPa "
            f"{r['S0.6']:.1f}/{r['S1.0']:.1f} J/kg/K, ΔT_rev 0.6/1 GPa {r['T0.6']:.2f}/{r['T1.0']:.2f} K "
            f"(rigid: {ref['p50']:.3f}, {ref['S0.6']:.1f}/{ref['S1.0']:.1f}, {ref['T0.6']:.2f}/{ref['T1.0']:.2f})")
    out("")
    out("Narrowing next to broadening (same linear FWHM law, 1 GPa factor s), P50 in GPa and change against the rigid shift:")
    for h in (2.0, 3.5, 5.0):
        rg = res[(h, "rigid shift (published)")]
        cells = [f"rigid {rg['p50']:.3f}"]
        for lab, key in (("x0.75 rescaled", "width x0.75 at 1 GPa (linear, rescaled)"),
                         ("x1.5 convolution", "width x1.5 at 1 GPa (linear), ΔS_t kept"),
                         ("x1.5 rescaled", "width x1.5 at 1 GPa (linear, rescaled)"),
                         ("x2 convolution", "width x2 at 1 GPa (linear), ΔS_t kept"),
                         ("x2 rescaled", "width x2 at 1 GPa (linear, rescaled)")):
            if (h, key) in res:
                r = res[(h, key)]
                cells.append(f"{lab} {r['p50']:.3f} ({r['p50']-rg['p50']:+.3f}; |ΔS_rev|(1) {r['S1.0']:.1f}, ΔT_rev(1) {r['T1.0']:.2f} K)")
        out(f"   h = {h:g} K: " + "; ".join(cells))
    out("")
    return res


# ---------------------------------------------------------------- (F) narrower ambient profile, both sets
def section_F():
    out("=" * 118)
    out("(F) Narrower (or wider) ambient profile, absolute numbers for both source sets (rigid shift, cross-branch)")
    out("=" * 118)
    sets = {"Chaussy": dict(a=A, dS=DS_CAL, shift=0.0, hs=(2.0, 3.5, 5.0)),
            "Browne": dict(a=7.41, dS=8.58, shift=287.0 - TPK, hs=(1.85,))}
    out(f"Profile: the measured B1 excess rescaled about its peak by the factor s (FWHM = s x {W_PUB:.2f} K; ΔS_t kept), moved")
    out(f"by +{287.0 - TPK:.2f} K for the Browne set (to 287 K, as in step 3); background B1; no slope curvature, no T_N spread.")
    out("Chaussy: a = 9.0 K/GPa, ΔS_t 6.80 J/mol/K (103 J/kg/K), h = 2-5 K (central 3.5); Browne: a = 7.41 K/GPa, ΔS_t 8.58")
    out(f"J/mol/K (130 J/kg/K), own h 1.85 K (central). Grids as in (B): P step {DP} GPa to {PGB[-1]:g} GPa.")
    out("Columns: onset and P50 (GPa) with the closed form (h + W50)/a; |ΔS_rev| totals at 0.6 and 1 GPa (J/kg/K); ΔT_rev")
    out("at 0.6 and 1 GPa (K).")
    hdr = (f"{'set':>8s} {'h':>5s} {'width':>6s} {'FWHM':>5s} {'W50':>5s} | {'onset':>5s} {'P50':>5s} {'(h+W50)/a':>9s} | "
           f"{'|ΔS_rev| 0.6':>12s} {'|ΔS_rev| 1':>10s} | {'ΔT_rev 0.6':>10s} {'ΔT_rev 1':>8s}")
    res = {}
    for nm, st in sets.items():
        out("")
        out(hdr)
        for h in st["hs"]:
            for sc in (1.0, 0.75, 0.5, 0.25):
                ex = stretch(EX1, sc)
                if st["shift"]:
                    ex = np.interp(TF - st["shift"], TF, ex, left=0.0, right=0.0)
                b = model(ex, BG1, h, st["dS"] / M, P_max=PGB[-1], a=st["a"])
                f = np.array([np.abs(b.dS_rev_trans(TG, p)).max() for p in PGB]) / b.dS
                w50 = w_shortest(TF, ex, 0.5)
                r = dict(on=first_crossing(PGB, f, 0.01), p50=first_crossing(PGB, f, 0.5), W50=w50,
                         cf=(h + w50) / st["a"])
                for p in (0.6, 1.0):
                    r[f"S{p}"] = np.abs(b.dS_rev_trans(TG, p) + b.lat(TG, p)).max()
                    r[f"T{p}"] = dT_max(b.dT_rev(TGD, p))
                res[(nm, h, sc)] = r
                out(f"{nm:>8s} {h:5.2f} {'x' + format(sc, 'g'):>6s} {sc*W_PUB:5.2f} {w50:5.2f} | {fmt(r['on'], 3)} {fmt(r['p50'], 3)} "
                    f"{r['cf']:9.3f} | {r['S0.6']:12.1f} {r['S1.0']:10.1f} | {r['T0.6']:10.2f} {r['T1.0']:8.2f}")
    dev = [r["p50"] - r["cf"] for r in res.values()]
    out(f"Check, P50 against (h + W50)/a: {min(dev):+.4f} to {max(dev):+.4f} GPa over {len(dev)} rows")
    out("")
    return res


# ---------------------------------------------------------------- (E) lattice term
def section_E():
    out("=" * 118)
    out("(E) Linear lattice term -v α_V P against the exact -∫0^P V α_V dP")
    out("=" * 118)
    from scipy.integrate import quad
    T_ref = 280.0
    lin1 = V * aV(T_ref) * 1e9                     # J/kg/K per GPa
    cbg = float(np.interp(T_ref, T0, BG1_0))       # J/kg/K, B1 background
    out(f"V(P) = V0 (1 + B'P/B)^(-1/B') (Murnaghan); α_V(P) = α_V(0) (V/V0)^δT; then V α_V = V0 α_V(0) (V/V0)^(1+δT) and")
    out(f"∫0^P (V/V0)^(1+δT) dp = (B/B') [(1 + B'P/B)^(1-n) - 1]/(1 - n), n = (1+δT)/B' (ln form for n = 1; checked by quadrature).")
    out(f"At {T_ref:g} K: linear term {lin1:.3f} J/kg/K per GPa; background C_p {cbg:.0f} J/kg/K; ΔT equivalent = T Δs / C_p.")
    out(f"{'B (GPa)':>8s} {'Bp':>3s} {'δT':>3s} | " + " | ".join(f"{'P = ' + str(P) + ' GPa: shortfall, Δs, ΔT':>36s}" for P in (1.0, 2.0, 2.5)))
    rel = {}
    qerr = 0.0
    for B in (257.0, 262.0, 200.0):
        for Bp in (4.0, 5.0):
            for dT in (4.0, 6.0, 8.0):
                n = (1.0 + dT) / Bp
                cells = []
                for P in (1.0, 2.0, 2.5):
                    u = 1.0 + Bp * P / B
                    ex = (B / Bp) * (np.log(u) if np.isclose(n, 1.0) else (u ** (1.0 - n) - 1.0) / (1.0 - n))
                    qerr = max(qerr, abs(ex - quad(lambda p: (1.0 + Bp * p / B) ** (-n), 0.0, P)[0]))
                    short = 1.0 - ex / P
                    ds = short * lin1 * P
                    rel[(B, Bp, dT, P)] = (short, ds, T_ref * ds / cbg)
                    cells.append(f"{100*short:5.2f} %, {ds:5.3f} J/kg/K, {1e3*T_ref*ds/cbg:4.0f} mK")
                out(f"{B:8.0f} {Bp:3.0f} {dT:3.0f} | " + " | ".join(f"{c:>36s}" for c in cells))
    out(f"closed form vs quadrature: max |difference| = {qerr:.1e} GPa")
    for Bset, lab in (((257.0, 262.0), "B = 257-262 GPa"), ((200.0,), "B = 200 GPa")):
        for P in (1.0, 2.0, 2.5):
            v = [rel[(B, Bp, dT, P)] for B in Bset for Bp in (4.0, 5.0) for dT in (4.0, 6.0, 8.0)]
            s_, d_, t_ = zip(*v)
            out(f"   {lab}, B' 4-5, δT 4-8, P = {P:g} GPa: exact term smaller by {100*min(s_):.1f}-{100*max(s_):.1f} % "
                f"({min(d_):.3f}-{max(d_):.3f} J/kg/K, {1e3*min(t_):.0f}-{1e3*max(t_):.0f} mK)")
    dCp = T_ref * V * (aV(T_ref) ** 2 + A1) * 1e9
    out(f"Background C_p: (∂C_p/∂P)_T = -T v (α_V² + ∂α_V/∂T) = -{dCp:.4f} J/kg/K per GPa = {100*dCp/cbg:.3f} % of C_p per GPa.")
    out(f"Scale: the whole lattice term is {lin1:.2f} J/kg/K at 1 GPa.")
    out("")
    return rel


# ---------------------------------------------------------------- figure
def figure(scanA, scanB, reg):
    """(a) a P50/FWHM against h/FWHM, both constructions; (b) overlap / cross-branch |ΔS_rev| at 0.6 and 1 GPa
    (measured width only: at fixed P the ratio also depends on aP/FWHM, so rescaled widths do not collapse)."""
    import figstyle as fs
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory
    cx, co = "tab:blue", "tab:orange"            # as in fig. S2: cross-branch blue, overlap orange dashed
    fig, axs = plt.subplots(1, 2, figsize=(fs.FULL, 2.6))
    xa = np.array([r["h"] / r["W"] for r in scanA])
    ax = axs[0]
    ax.plot(xa, [A * r["p50_x"] / r["W"] for r in scanA], "-o", color=cx, ms=3, label="cross-branch (eq. 3)")
    ax.plot(xa, [A * r["p50_o"] / r["W"] for r in scanA], "--s", color=co, ms=3, label="overlap")
    xb = np.array([r["h"] / r["W"] for r in scanB])
    ax.plot(xb, [A * r["p50_x"] / r["W"] for r in scanB], "o", mfc="none", color=cx, ms=4.5, mew=0.8,
            label="width ×0.25–3 ($h$ = 2, 4 K)")
    ax.plot(xb, [A * r["p50_o"] / r["W"] for r in scanB], "s", mfc="none", color=co, ms=4.5, mew=0.8)
    xx = np.array([0.0, xa.max()])
    ax.plot(xx, xx, ":", color="0.5", lw=0.8, label="$aP_{50} = h$")
    ax.set_xlabel(r"$h$/FWHM"); ax.set_ylabel(r"$aP_{50}$/FWHM")
    ax.set_ylim(0, None)
    ax.legend(loc="upper left")
    ax = axs[1]
    for p, st, col in ((0.6, "--^", "0.5"), (1.0, "-o", "k")):
        ax.plot(xa, [r[f"So{p}"] / r[f"Sx{p}"] for r in scanA], st, color=col, ms=3, label=f"{p:g} GPa")
    ax.axhline(1.0, color="0.6", lw=0.6)
    ax.set_yscale("log")
    ax.set_xlabel(r"$h$/FWHM"); ax.set_ylabel(r"overlap / cross-branch $|\Delta S_\mathrm{rev}|$")
    ax.legend(loc="upper right")
    (b0, b1), (c0, c1), (f0, _) = reg.values()
    for k, ax in enumerate(axs):
        ax.set_xlim(-0.1, xa.max() + 0.15)
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        ax.axvspan(c0, c1, color="0.88", lw=0)          # Chaussy set
        ax.axvspan(b0, b1, color="0.72", lw=0)          # Browne set
        ax.axvline(f0, color="0.3", ls=":", lw=0.8)
        ax.text(0.5 * (b0 + c1), 1.01, "CrN", transform=tr, fontsize=6.5, va="bottom", ha="center")
        ax.text(f0, 1.01, "FeRh", transform=tr, fontsize=6.5, va="bottom", ha="center")
        fs.panel(ax, "ab"[k], y=1.06)
    fig.tight_layout()
    fs.save(fig, ROOT / "figures/step9_hfwhm")
    plt.close(fig)


def main():
    out("Step 9: sensitivity of the CrN reversible response (construction, anomaly reading, pressure-dependent profile,")
    out("lattice term). |ΔS_rev| values are totals including the lattice term; f, onset, P50 and P90 count the transition")
    out("part only. Units: J/kg/K, K, GPa.")
    out("")
    scanA, scanB, reg, _ = section_A()
    section_B()
    section_C()
    section_D()
    section_E()
    section_F()
    out(baro.dt_stats_line())
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/step9_sensitivity.txt").write_text("\n".join(lines) + "\n")
    figure(scanA, scanB, reg)


if __name__ == "__main__":
    main()
