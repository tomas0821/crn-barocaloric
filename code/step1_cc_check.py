"""Step 1c: Clausius–Clapeyron consistency of the CrN inputs. This is INPUT VALIDATION, not a result.

Chaussy (1971) already checked it (28 J/g from Clapeyron vs 29 J/g calorimetric), and so did Browne
(1971). Here the check is redone for every pairing, to show which (ΔS, dT/dP, ΔV) combinations are
mutually consistent. Inputs are paired by source.

dT/dP = ΔV_m / ΔS_m, with ΔV_m = (ΔV/V)·N_A·V_fu.

Added in the 2026-12 revision, so that every number the text derives from the literature is computed here:
  - the slope implied by the later DSC entropy of Jankovský et al. 2014 (11.9 J/mol/K) and its miss against the
    measured slopes;
  - the numbers of limitation (viii) on the room-temperature symmetry lowering of Ebad-Allah et al. 2016: T_N at
    0.6 GPa under the rigid shift, the slope that would put T_N at room temperature there, and the closed-form
    P50 = (h + W50)/a for that slope (W50 as in step 9, from the digitized anomaly with baseline B1).
"""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NA = 6.02214076e23
VFU = 17.84e-30          # m^3
VM = NA * VFU            # m^3/mol
M = 66.003e-3            # kg/mol

dS_sets = {                                   # J/mol/K
    "Chaussy calorimetric (29 J/g @ 281.65 K)": 29 * 66.003 / 281.65,
    "this work, digitized whole anomaly":        6.47,
    "this work, digitized sharp part":           5.45,
    "Browne spin-only (0.130 J/g/K)":            0.130 * 66.003,
}
dVV_sets = {"-0.56 % (Bertaut/Sayetat 1969)": 0.0056, "-0.60 % (Chaussy text)": 0.0060, "-0.62 % (Wang 2023)": 0.0062}
# Rivadulla 2009: d ln T_N/dP = 2.77e-2 /GPa scaled to T_N = 281.65 K (their own fit: 7.97 K/GPa at 286.65 K).
measured_slopes = {"Browne 7.35-7.47": (7.35, 7.47), "Rivadulla 7.8 (scaled)": (7.8, 7.8), "Chaussy 9.0": (9.0, 9.0)}

lines = []
def out(s=""):
    print(s); lines.append(s)

out("Step 1c — Clausius–Clapeyron consistency (dT/dP = ΔV_m/ΔS_m), K/GPa")
out(f"V_m = {VM*1e6:.3f} cm^3/mol")
hdr = f"{'ΔS source':42s}" + "".join(f"{k:>30s}" for k in dVV_sets)
out(hdr)
for name, dS in dS_sets.items():
    row = f"{name:42s}"
    for dvv in dVV_sets.values():
        row += f"{dvv*VM/dS*1e9:30.2f}"
    out(row + f"   (ΔS = {dS:.2f} J/mol/K = {dS/M:.0f} J/kg/K)")
out("")
out("measured slopes (K/GPa): " + "; ".join(f"{k}" for k in measured_slopes))
out("")
out("Inverse check: the ΔS implied by each measured slope and ΔV/V (J/mol/K), and L at 281.65 K (J/g)")
for sk, (a1, a2) in measured_slopes.items():
    a = 0.5 * (a1 + a2) * 1e-9
    for dk, dvv in dVV_sets.items():
        dS = dvv * VM / a
        out(f"  slope {sk:22s} ΔV/V {dk:30s} -> ΔS = {dS:.2f} J/mol/K, L = {dS*281.65/66.003:.1f} J/g")
out("")
out("Reading: Chaussy's own pairing (9.0 K/GPa, -0.56 %) gives L = 28.5 J/g, i.e. their '28 J/g by Clapeyron';")
out("Browne's pairing (7.4 K/GPa, -0.6 %) gives 8.7 J/mol/K, close to his spin-only 0.130 J/g/K = 8.58 J/mol/K.")
out("The digitized whole-anomaly ΔS (6.47) pairs with 9.5-10 K/GPa. Never mix families or sources.")

# ---------------------------------------------------------------- Jankovský 2014
out("")
DS_JAN = 11.9                                     # J/mol/K, DSC on CrN0.99 (Jankovský et al. 2014)
dvv_jan = (0.0055, 0.0056, 0.0060, 0.0062)        # |ΔV/V|, table 1 range 0.55-0.62 %
out(f"Jankovský 2014 DSC entropy ΔS_t = {DS_JAN} J/mol/K ({DS_JAN/M:.0f} J/kg/K; {DS_JAN/6.80:.2f} x the Chaussy 6.80; "
    f"R ln 4 = {8.314462618*np.log(4):.2f}), V_m = {VM*1e6:.3f} cm^3/mol:")
out("  implied dT_N/dP = V_m |ΔV/V| / ΔS_t: " + ", ".join(f"{d*100:.2f} % -> {d*VM/DS_JAN*1e9:.2f}" for d in dvv_jan) + " K/GPa")
a_j = 0.0060 * VM / DS_JAN * 1e9
ref = {"Browne 7.35": 7.35, "Browne 7.41 (mean)": 7.41, "Browne 7.47": 7.47, "Rivadulla 7.8 (scaled)": 7.8,
       "Rivadulla fit 7.97": 7.97, "Chaussy 9.0": 9.0, "HP-synthesized 14": 14.0}
out(f"  miss at |ΔV/V| = 0.60 % ({a_j:.2f} K/GPa) against the measured slopes, (implied - measured)/measured: "
    + ", ".join(f"{k} {100*(a_j/v-1):+.0f} %" for k, v in ref.items()))
out(f"  range over 0.55-0.62 %: {0.0055*VM/DS_JAN*1e9:.2f}-{0.0062*VM/DS_JAN*1e9:.2f} K/GPa, below every measured slope "
    f"(7.35-14 K/GPa); over 0.55-0.60 %: {0.0055*VM/DS_JAN*1e9:.2f}-{a_j:.2f} K/GPa")
out(f"  the slopes 7.41 / 9.0 K/GPa would need ΔS_t = {0.006*VM/7.41e-9:.2f} / {0.006*VM/9.0e-9:.2f} J/mol/K at 0.60 %")

# ---------------------------------------------------------------- Ebad-Allah 2016, limitation (viii)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step3_montecarlo as s3                     # the anomaly shape (baseline B1) of steps 3 and 9
T3, EX3, _, _ = s3.chaussy_shape()
TF = np.round(np.arange(140.0, 420.0001, 0.02), 3)                 # step 9's profile table
EXF = np.interp(TF, T3, EX3, left=0.0, right=0.0)
cum = np.concatenate([[0.0], np.cumsum(0.5 * (EXF[1:] / TF[1:] + EXF[:-1] / TF[:-1]) * np.diff(TF))]); cum /= cum[-1]
jj = np.searchsorted(cum, cum + 0.5); okj = jj < TF.size
W50 = float(np.min(TF[jj[okj]] - TF[okj]))                         # shortest interval holding half of ΔS_t (step 9)
P_EA, T_ROOM = 0.6, 295.0
sets_ea = {"Chaussy": dict(TN0=281.65, a=9.0, h=(2.0, 5.0)), "Browne": dict(TN0=287.0, a=7.41, h=(1.7, 2.0))}
out("")
out(f"Ebad-Allah 2016 (symmetry lowering above ≈{P_EA} GPa at room temperature), limitation (viii); W50 = {W50:.2f} K:")
need, paired = {}, []
for nm, st in sets_ea.items():
    TN6 = st["TN0"] + st["a"] * P_EA
    need[nm] = (T_ROOM - st["TN0"]) / P_EA
    p50 = [(h + W50) / need[nm] for h in st["h"]]
    paired += p50
    out(f"  {nm} set: T_N(0) = {st['TN0']:.2f} K, a = {st['a']} K/GPa -> T_N({P_EA} GPa) = {TN6:.2f} K under the rigid shift; "
        f"T_N = {T_ROOM:g} K at {P_EA} GPa needs a = {need[nm]:.2f} K/GPa; then P50 = (h + W50)/a = "
        f"{p50[0]:.3f}-{p50[1]:.3f} GPa (own h {st['h'][0]:g}-{st['h'][1]:g} K)")
lo_a, hi_a = min(need.values()), max(need.values())
mix = [(h + W50) / a for a in (lo_a, hi_a) for h in (2.0, 5.0)]
out(f"  paired by source (each set's T_N(0) and own h): P50 = {min(paired):.3f}-{max(paired):.3f} GPa")
out(f"  h = 2-5 K with either slope ({lo_a:.1f}-{hi_a:.1f} K/GPa; pairs the Chaussy h range with the Browne-T_N(0) slope too): "
    f"P50 = {min(mix):.3f}-{max(mix):.3f} GPa")
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results/step1_cc_check.txt").write_text("\n".join(lines) + "\n")
