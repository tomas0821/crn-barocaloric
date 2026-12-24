"""Step 5: the interpretive mean-field section.

(1) The η split. Why does hydrostatic pressure couple weakly? In the S = 3/2 Bean–Rodbell-type free
    energy, F/R = -c·T0(1+βω)σ² - Q·σ⁴ + (V_m/R)[ω²/2K + Pω] - T·S(σ)/R, the effective coupling that
    makes the transition first order is η_tot = Q/(T0·d) (d = Brillouin quartic coefficient). Its volume
    (A1g) part is η_vol = K·c²·T0·β²·(R/V_m)/(2d). β is calibrated SELF-CONSISTENTLY:
        |β| = a·Δs(σ_j) / (K·c·T0·σ_j²),  with T0 = T_N/g(η)
    so the first-order model reproduces the measured dT_N/dP (the second-order recipe β = aB/T_N is wrong
    here). The calculation is restricted to the two PAIRED source sets.
(2) Entropy decomposition, with every number traced to an input file or a step-1/2 result.
(3) Spin dependence of η_vol (2026-12 revision): the same free energy, calibration and numerical procedure
    for S = 1, 3/2, 5/2 and classical (Langevin) spins, with σ_j fitted to ΔS_t for both sets, and at σ_j = 0.93.
Lightweight (scalar root-finding only; about 1.5 min). Run it capped (code/README.md).
"""
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
R = 8.314462618; NA = 6.02214076e23; M = 66.003e-3
Vm = 17.84e-30 * NA; RV = R / Vm
lines = []
def out(x=""):
    print(x); lines.append(x)


class SpinMF:
    """The single-order-parameter mean field of this step for one spin model: quantum spin S (Brillouin) or
    S = "classical" (Langevin). F/(R T0) = -c σ² - (Q/T0) σ⁴ + (T/T0) Ds(σ), with Ds the single-ion entropy loss
    (units of R), c its σ² coefficient and d its σ⁴ coefficient (fitted at small σ)."""
    def __init__(self, S):
        self.S = S
        if S == "classical":
            self.c, self.ymax = 1.5, 1e5
        else:
            self.ms = np.arange(-S, S + 1)
            self.c, self.ymax = 3 * S / (2 * (S + 1)), 200
        xs = np.array([0.01, 0.02, 0.03])
        self.d = np.polyfit(xs**2, [(self.Ds(x) - self.c * x**2) / x**4 for x in xs], 1)[1]

    def sig_of_y(self, y):
        if self.S == "classical":                     # Langevin function, with its series at small y
            return 1.0 / np.tanh(y) - 1.0 / y if y > 1e-4 else y / 3.0 - y**3 / 45.0
        w = np.exp(y * self.ms / self.S); return (w * self.ms).sum() / (self.S * w.sum())

    def Ds(self, sig):
        """Spin-entropy loss (units of R) at reduced moment sig."""
        if sig <= 0: return 0.0
        y = brentq(lambda y: self.sig_of_y(y) - sig, 1e-12, self.ymax)
        if self.S == "classical":                     # ln Z relative to y = 0: ln(sinh y / y), overflow-safe form
            lnz = np.log(np.sinh(y) / y) if y < 20 else y + np.log1p(-np.exp(-2 * y)) - np.log(2 * y)
            return y * sig - lnz
        w = np.exp(y * self.ms / self.S); return np.log(2 * self.S + 1) - (np.log(w.sum()) - y * sig)

    def fmin(self, T, T0, Q):
        c, Ds = self.c, self.Ds
        f = lambda s: -c * T0 * s**2 - Q * s**4 + T * Ds(s)
        grid = np.linspace(0.02, 0.999, 120); v = [f(s) for s in grid]; i = int(np.argmin(v))
        r = minimize_scalar(f, bounds=(grid[max(i-1, 0)], grid[min(i+1, len(grid)-1)]), method="bounded", options={"xatol": 1e-10})
        return r.fun, r.x

    def transition(self, eta, T0=1.0):
        Q = eta * self.d * T0
        if eta <= 1: return T0, 0.0
        Tt = brentq(lambda T: self.fmin(T, T0, Q)[0], T0 * 1.0000001, T0 * 20, xtol=1e-10)
        return Tt, self.fmin(Tt * (1 - 1e-9), T0, Q)[1]

    def eta_for_sig(self, sj, eta_max=60):
        return brentq(lambda e: self.transition(e)[1] - sj, 1.05, eta_max, xtol=1e-6)

    def couplings(self, sj, a, TN, B):
        """η_tot, T0, |β| and η_vol for a jump σ_j, slope a [K/GPa], T_N [K], bulk modulus B [Pa]; β calibrated so
        that the first-order model reproduces dT_N/dP (as in part (1))."""
        eta = self.eta_for_sig(sj); g, _ = self.transition(eta); T0 = TN / g
        K = 1 / B; b = a * 1e-9 * self.Ds(sj) / (K * self.c * T0 * sj**2)
        return eta, T0, b, K * self.c**2 * T0 * b**2 * RV / (2 * self.d)


# S = 3/2, the model of parts (1) and (2).
S = 1.5
MF = SpinMF(S)
c, d, Ds, transition, eta_for_sig = MF.c, MF.d, MF.Ds, MF.transition, MF.eta_for_sig

out("Step 5 — interpretive mean field (paired source sets only)")
out(f"S = 3/2: c = {c:.3f}, d = {d:.4f}, Bean–Rodbell prefactor c²/(2d) = {c*c/(2*d):.3f}")
out("")
out("(1) η split: total effective first-order coupling vs its hydrostatic (volume) part")
sets = {"Chaussy (ΔS 6.80, a 9.0, T_N 281.65)": (6.80, 9.0, 281.65), "Browne (ΔS 8.58, a 7.41, T_N 287)": (8.58, 7.41, 287.0)}
out(f"{'set':38s} {'σ_j':>6s} {'η_tot':>6s} {'T0(K)':>7s} {'|β|':>6s} {'η_vol (B 257-262)':>18s} {'η_vol/η_tot':>12s}")
for name, (dS, a, TN) in sets.items():
    sj = brentq(lambda s: R * Ds(s) - dS, 0.3, 0.999)
    eta = eta_for_sig(sj); g, _ = transition(eta); T0 = TN / g
    ev = []
    for B in (257e9, 262e9):
        K = 1 / B; b = a * 1e-9 * Ds(sj) / (K * c * T0 * sj**2)
        ev.append((K * c**2 * T0 * b**2 * RV / (2 * d), b))
    out(f"{name:38s} {sj:6.3f} {eta:6.2f} {T0:7.1f} {ev[0][1]:6.1f} {ev[0][0]:8.3f}-{ev[1][0]:<8.3f} {ev[0][0]/eta:6.3f}-{ev[1][0]/eta:.3f}")
out("Chaussy's α (θ_N(σ) = θ_N(0)(1+ασ²)) maps to η = c·α/(2d): " + ", ".join(f"α = {al} -> η = {c*al/(2*d):.2f}" for al in (2.3, 3.4)))
# σ_j scan: η_tot depends on the chosen jump; η_vol (calibrated to dT_N/dP, Chaussy set) stays < 1 throughout.
# With β calibrated, η_vol equals B·V_m·(ΔV/V)²/(2 d R T0 σ_j⁴), the elastic energy of the volume jump.
out("σ_j scan (Chaussy a = 9.0, T_N 281.65; B = 257 GPa; σ_j = 0.856 calibrated, 0.894-0.949 strain-implied):")
for sj in (0.856, 0.894, 0.93, 0.949, 0.96, 0.97):
    eta = eta_for_sig(sj); g, _ = transition(eta); T0 = 281.65 / g
    K = 1 / 257e9; b = 9.0e-9 * Ds(sj) / (K * c * T0 * sj**2)
    ev = K * c**2 * T0 * b**2 * RV / (2 * d)
    out(f"  σ_j = {sj:.3f}: η_tot = {eta:5.2f}, η_vol = {ev:.3f}, share {100*ev/eta:4.1f} %")
out("Reading: over σ_j = 0.856-0.949 the volume coupling alone is too weak to make the transition first order")
out("(η_vol < 1; it reaches 1 between σ_j = 0.96 and 0.97); its share of η_tot falls from 6.8 to 4.6 % (Browne set 3.5 %).")
out("With β calibrated to dT_N/dP, η_vol is the elastic energy of the volume jump that Clausius-Clapeyron implies")
out("for that slope; the mean field does not identify the remaining (non-volume) coupling.")
out("")
out("(2) Entropy decomposition (J mol⁻¹ K⁻¹; ×15.15 for J kg⁻¹ K⁻¹)")
Rln4 = R * np.log(4)
rows = [
    ("full spin entropy R ln 4 (S = 3/2)", Rln4, "upper bound"),
    ("Brillouin jump at σ_j(strain) = 0.89-0.95", f"{R*Ds(0.894):.2f}-{R*Ds(0.949):.2f}", "Chaussy strains 10-20 % below their 22 K values (strain ∝ σ², Chaussy 1971)"),
    ("Brillouin jump at Browne σ_c = 0.93", R * Ds(0.93), "Browne 1971 (spin-only; NOT calorimetric)"),
    ("calorimetric (Chaussy latent heat 29 J/g)", 29 * 66.003 / 281.65, "measured"),
    ("digitized whole anomaly, -30..+40 °C", "6.30-6.55", "results/step1_cp_validation.txt"),
    ("digitized sharp part only, -10..+25 °C", 5.45, "results/step1_cp_validation.txt"),
]
for name, val, src in rows:
    v = f"{val:.2f}" if isinstance(val, float) else val
    out(f"  {name:44s} {v:>11s}   [{src}]")
out(f"  -> calorimetric/R ln 4 = {29*66.003/281.65/Rln4:.2f}; strain-implied Brillouin exceeds calorimetry by "
    f"{R*Ds(0.894)-6.80:.1f}-{R*Ds(0.949)-6.80:.1f} J/mol/K ({(R*Ds(0.894)/6.80-1)*100:.0f}-{(R*Ds(0.949)/6.80-1)*100:.0f} %)")
out("  -> ≈ 16 % of the digitized anomaly sits in broad tails (pre-transition rise and post-transition tail)")
out("  lattice share: Browne 1971 states the lattice ΔS is < 1 % of the transition entropy; a Grüneisen")
out("  estimate (γ ≈ 1.7) gives ~0.5 J/mol/K (≈ 7 %). Reported as a range, unresolved.")
out("Reading (hedged): the calorimetric jump is ~59 % of R ln 4 and 11-26 % below the strain-implied")
out("mean-field value. That is consistent with entropy already removed above T_N by paramagnetic short-range")
out("order in a strongly frustrated lattice (|θ_p|/T_N ≈ 6-9; θ_p = -1650 to -2600 K, Chaussy), and with the")
out("broad tails. The single-order-parameter mean field cannot capture this; it is stated as a limitation.")

# ---------------------------------------------------------------- (3) spin dependence of η_vol
out("")
out("(3) Spin dependence of η_vol: the free energy, the calibration of β and the numerical procedure of (1), with the")
out("    S = 3/2 Brillouin entropy replaced by that of S = 1, 5/2 or classical (Langevin) spins. ΔV/V is the volume jump the")
out("    calibrated model implies, a·R·Ds(σ_j)/V_m (Clausius-Clapeyron with the model's own ΔS_t); measured 0.55-0.62 %.")
out("    'unreachable': σ_j lies above the largest jump the model gives for η_tot ≤ 60 (the search limit of (1)).")
SPINS = (1.0, 1.5, 2.5, "classical")
models = {}
for Sx in SPINS:
    mx = MF if Sx == 1.5 else SpinMF(Sx)
    smax = mx.transition(59.9)[1]
    models[Sx] = (mx, smax)
    lab = "classical" if Sx == "classical" else f"S = {Sx:g}"
    full = "diverges (classical)" if Sx == "classical" else f"R ln(2S+1) = {R*np.log(2*Sx+1):.2f} J/mol/K"
    out(f"  {lab:10s}: c = {mx.c:.3f}, d = {mx.d:.4f}, c²/(2d) = {mx.c**2/(2*mx.d):.3f}; full spin entropy {full}; "
        f"largest σ_j (η_tot = 60) = {smax:.3f}")
out("  σ_j fitted to ΔS_t (the procedure of (1)); B = 257-262 GPa:")
out(f"  {'model':10s} {'set':8s} {'σ_j':>6s} {'η_tot':>6s} {'T0(K)':>7s} {'|β|':>6s} {'η_vol (B 257-262)':>18s} {'η_vol/η_tot':>12s} {'ΔV/V (%)':>9s}")
for Sx in SPINS:
    mx, smax = models[Sx]
    lab = "classical" if Sx == "classical" else f"S = {Sx:g}"
    for name, (dS, a, TN) in (("Chaussy", (6.80, 9.0, 281.65)), ("Browne", (8.58, 7.41, 287.0))):
        sj = brentq(lambda s_: R * mx.Ds(s_) - dS, 0.3, 0.999)
        if sj > smax:
            out(f"  {lab:10s} {name:8s} {sj:6.3f}   unreachable: the fitted σ_j exceeds the largest jump {smax:.3f}")
            continue
        ev = [mx.couplings(sj, a, TN, B) for B in (257e9, 262e9)]
        eta, T0, b = ev[0][:3]
        out(f"  {lab:10s} {name:8s} {sj:6.3f} {eta:6.2f} {T0:7.1f} {b:6.1f} {ev[0][3]:8.3f}-{ev[1][3]:<8.3f} "
            f"{ev[0][3]/eta:6.3f}-{ev[1][3]/eta:.3f} {100*a*1e-9*R*mx.Ds(sj)/Vm:9.3f}")
out("  σ_j fixed at 0.93 (Browne's σ_c and the neutron moment); B = 257-262 GPa:")
out(f"  {'model':10s} {'slope set':28s} {'η_tot':>6s} {'η_vol (B 257-262)':>18s} {'model ΔS_t':>11s} {'ΔV/V (%)':>9s}")
for Sx in SPINS:
    mx, smax = models[Sx]
    lab = "classical" if Sx == "classical" else f"S = {Sx:g}"
    for name, (a, TN) in (("Chaussy (a 9.0, T_N 281.65)", (9.0, 281.65)), ("Browne (a 7.41, T_N 287)", (7.41, 287.0))):
        if 0.93 > smax:
            out(f"  {lab:10s} {name:28s} unreachable: σ_j = 0.93 exceeds the largest jump {smax:.3f}")
            continue
        ev = [mx.couplings(0.93, a, TN, B) for B in (257e9, 262e9)]
        out(f"  {lab:10s} {name:28s} {ev[0][0]:6.2f} {ev[0][3]:8.3f}-{ev[1][3]:<8.3f} {R*mx.Ds(0.93):8.2f} J/mol/K "
            f"{100*a*1e-9*R*mx.Ds(0.93)/Vm:7.3f}")
cl, cl_smax = models["classical"]
ev = cl.couplings(0.856, 9.0, 281.65, 257e9)
out(f"  classical, σ_j = 0.856 (the S = 3/2 Chaussy value; Chaussy a, B = 257 GPa): η_tot = {ev[0]:.2f}, η_vol = {ev[3]:.3f}, "
    f"model ΔS_t {R*cl.Ds(0.856):.2f} J/mol/K, ΔV/V {100*9.0e-9*R*cl.Ds(0.856)/Vm:.3f} %")
out("Reading: with σ_j fitted to the measured ΔS_t, η_vol stays far below 1 for every spin model; the 'below 0.6 for")
out("σ_j = 0.856-0.949' bound of the scan in (1) is specific to S = 3/2. A σ_j fixed near the model's saturation raises")
out("η_vol only where the model's own ΔS_t and ΔV/V exceed the measured values.")
(ROOT / "results/step5_interpretation.txt").write_text("\n".join(lines) + "\n")
