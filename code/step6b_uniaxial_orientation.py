"""Step 6b: orientation, polycrystal and variant-selection dependence of the uniaxial-stress estimate.

Added in the 2026-12 revision (Referee 1, point 8b). Step 6 gives one number: the Clausius–Clapeyron slope
for a single-domain sample compressed along cubic <110>. This script asks how much of that survives when
the stress axis, the grain orientation or the domain (variant) population is not ideal.

MODEL-FREE CLAUSIUS–CLAPEYRON ONLY (no Landau or other microscopic shear model). For a uniaxial
compression σ along the unit vector n, acting on a domain whose transformation strain on ordering is the
tensor E (ordered minus disordered),
    dT_N/dσ = V_m · |n·E·n| / ΔS_t        (compression raises T_N when n·E·n < 0).
Transformation strains, paired by source (Table 1), on ORDERING, in the orthorhombic frame (a, b, c):
  Browne 1971 (C1-975, citing Browne 1970 Table 3): on heating Δa/a = +1.6 %, Δb/b = -1.3 %, Δc/c = +0.25 %,
    so on ordering (-1.6, +1.3, -0.25) % (ΔV/V = -0.55 %); ΔS_t = 8.58 J/mol/K (0.130 J/g/K, spin-only).
  Chaussy 1971 (C1-978): deviatoric ε, η, ζ = -1.48, +1.56, -0.08 % at 22 K, 10-20 % smaller just below
    T_N (factor f ≈ 0.80-0.90, central 0.85; as in step 6 the range is |ε_a| = 1.38-1.53 %), plus the volume
    part ΔV/3V with ΔV/V = -0.6 %;
    ΔS_t = 6.80 J/mol/K (29 J/g).
Six orientational variants (domains): c along one of the three cube axes, a and b along the two face
diagonals of the perpendicular cube face (the 88.3° distortion of that face), in either assignment.
Hydrostatic reference: measured dT_N/dP = 7.35-7.47 (Browne) and 9.0 K/GPa (Chaussy).

Reported, for both source sets:
 1. single-domain slope along <110>, <111>, <100> for the best (most contracting) variant;
 2. a random polycrystal under uniform stress (Sachs) with ideal variant selection in every grain: the
    grain-mean slope and the 10-90 % grain spread (an upper bound: grain constraint lowers it);
 3. no variant selection (equal populations): only the volume part ΔV/3V couples on average;
 4. the polycrystal RESPONSE: each grain's reversible entropy change (cross-branch construction of
    code/baro.py with that grain's slope, the same uniform stress, the same h and the lattice term α_V/3)
    averaged over the grain distribution, then σ50, |ΔS_rev| and ΔT_rev at 0.5 GPa of the averaged
    response; central inputs and a paired Monte Carlo with step 6's priors;
    4a. no variant selection, both limits (2026-12 revision), central inputs: (i) a fine, self-accommodated
    mixture in which every region carries the average strain, i.e. one transition at the mean slope (the
    row of section 4); (ii) regions that each keep one fixed variant, the six variants superposed in equal
    volumes, each with its own signed slope (conventional for a_v > 0, inverse for a_v < 0);
 5. Browne's measured axial strain in stress-cooled specimens (≈1.4 %, C1-975) as a measured degree of
    selection;
 6. the slopes per MPa.
Light: about two minutes (mostly the paired Monte Carlo). Run it capped (code/README.md).
"""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baro import Baro, first_crossing
import baro
import step3_montecarlo as s3          # shared anomaly shape, constants and grids (its main() is not run)

ROOT = Path(__file__).resolve().parents[1]
M = s3.M                                # kg/mol
VM = s3.V_kg * s3.M                     # m^3/mol = N_A * 17.84 Å^3, as in step 6
lines = []
def out(x=""):
    print(x); lines.append(x)

# ---------------------------------------------------------------- strain tensors and variants
DV_CH = -0.6e-2                          # Chaussy ΔV/V
DEV_CH = np.array([-1.48, 1.56, -0.08]) * 1e-2
EPS_BR = np.array([-1.6, 1.3, -0.25]) * 1e-2
DS_CH, DS_BR = 6.80, 8.58               # J/mol/K
A_HYD = {"Chaussy": (9.0, 9.0), "Browne": (7.35, 7.47)}

def eps_chaussy(f):
    return DEV_CH * f + DV_CH / 3.0

def f_from_ea(ea):
    """Chaussy reduction factor f that gives the <110> (a-axis) strain |ε_a| = ea, volume part included."""
    return (ea - abs(DV_CH) / 3.0) / abs(DEV_CH[0])

# Chaussy range as in step 6: |ε_a| = 1.38-1.53 % (f = 0.797-0.899, i.e. the 10-20 % reduction); central f = 0.85.
F_LO, F_C, F_HI = f_from_ea(0.0138), 0.85, f_from_ea(0.0153)

def variants(eps):
    """The six variant strain tensors (cubic frame) for principal strains eps = (a, b, c)."""
    out_ = []
    for c in range(3):
        o = [i for i in range(3) if i != c]
        ec = np.zeros(3); ec[c] = 1.0
        d1 = np.zeros(3); d1[o[0]] = 1.0; d1[o[1]] = 1.0; d1 /= np.sqrt(2)
        d2 = np.zeros(3); d2[o[0]] = 1.0; d2[o[1]] = -1.0; d2 /= np.sqrt(2)
        for a, b in ((d1, d2), (d2, d1)):
            R = np.column_stack([a, b, ec])
            out_.append(R @ np.diag(eps) @ R.T)
    return out_

def proj(nvec, eps):
    """n·E·n for every variant: shape (len(n), 6)."""
    n = np.atleast_2d(nvec)
    return np.stack([np.einsum("ni,ij,nj->n", n, E, n) for E in variants(eps)], axis=1)

def slope(strain, dS):
    """dT_N/dσ [K/GPa] for an axial transformation strain (negative = contraction on ordering)."""
    return VM * np.abs(strain) / dS * 1e9

DIRS = {"<110>": np.array([1.0, 1.0, 0.0]) / np.sqrt(2), "<111>": np.ones(3) / np.sqrt(3),
        "<100>": np.array([0.0, 0.0, 1.0])}

# Random stress axes in the crystal frame = random grain orientations (uniaxial stress, cubic variant set).
RNG = np.random.default_rng(20261224)
NDIR = 400_000
NV = RNG.normal(size=(NDIR, 3)); NV /= np.linalg.norm(NV, axis=1)[:, None]
# Linearity used below: the volume part is the same for every variant, so for the Chaussy tensor
# min_v n·E_v(f)·n = f·min_v n·D_v·n + ΔV/3V (D = deviatoric). For Browne the tensor is only rescaled.
BEST_DEV = proj(NV, DEV_CH).min(axis=1)
BEST_BR = proj(NV, EPS_BR).min(axis=1)

def best_poly(name, f=0.85, scale=1.0):
    return f * BEST_DEV + DV_CH / 3.0 if name == "Chaussy" else scale * BEST_BR

# ---------------------------------------------------------------- 1. single-domain orientation dependence
out("Step 6b — uniaxial stress: orientation, polycrystal and variant selection (Clausius–Clapeyron only)")
out(f"dT_N/dσ = V_m·|n·E·n|/ΔS_t, V_m = {VM*1e6:.4f} cm^3/mol; six variants (c ∥ cube axis, a, b ∥ face diagonals)")
out("Transformation strain on ordering (a, b, c): Browne (-1.60, +1.30, -0.25) %, ΔS_t 8.58 J/mol/K;")
out(f"  Chaussy f·(-1.48, +1.56, -0.08) % + ΔV/3V (ΔV/V = -0.6 %), f = {F_LO:.3f}-{F_HI:.3f} (|ε_a| 1.38-1.53 %, as step 6;"
    " central f 0.85), ΔS_t 6.80 J/mol/K")
out("Hydrostatic, measured: Browne 7.35 (warming) / 7.47 (cooling) K/GPa; Chaussy 9.0 K/GPa; classic range 7.4-9 K/GPa")
out("")
out("1. Single domain, best (most contracting) variant, stress along n:")
for lab, n in DIRS.items():
    pb = proj(n, EPS_BR)[0]; vb = int(np.argmin(pb))
    pc = [proj(n, eps_chaussy(f))[0].min() for f in (F_LO, F_C, F_HI)]
    out(f"   {lab}: Browne strain {pb[vb]*100:+.3f} % -> {slope(pb[vb], DS_BR):5.1f} K/GPa | "
        f"Chaussy strain {pc[1]*100:+.3f} % ({pc[0]*100:+.3f} to {pc[2]*100:+.3f} %) -> "
        f"{slope(pc[1], DS_CH):5.1f} K/GPa ({slope(pc[0], DS_CH):.1f}-{slope(pc[2], DS_CH):.1f})")
out("   <110> selects a ∥ σ (b along the perpendicular face diagonal, as Browne's X-ray analysis found);")
out("   <100> selects c ∥ σ; <111> selects a variant with a at 35.3° to σ.")

# Same Monte-Carlo priors as step 6 (slope only, so cheap): median and 68 % band, per direction.
# Step 6 draws the <110> strain |ε_a| uniformly: Chaussy 1.38-1.53 %, Browne 1.55-1.65 %. Here that draw fixes the
# whole tensor: Chaussy f = (|ε_a| - |ΔV/3V|)/1.48 %, Browne a uniform rescaling |ε_a|/1.6 %.

NS = 200_000
mc = {"Chaussy": dict(dS=RNG.uniform(6.30, 7.00, NS), f=f_from_ea(RNG.uniform(0.0138, 0.0153, NS))),
      "Browne": dict(dS=RNG.uniform(8.20, 8.90, NS), s=RNG.uniform(0.0155, 0.0165, NS) / 0.016)}
out("   Step 6 Monte-Carlo priors (Chaussy ΔS_t 6.30-7.00, |ε_a| 1.38-1.53 %; Browne ΔS_t 8.20-8.90, |ε_a| 1.55-1.65 %):")
med110 = {}
for name, p in mc.items():
    row = []
    for lab, n in DIRS.items():
        if name == "Chaussy":
            pd = proj(n, DEV_CH)[0].min()
            sl = slope(p["f"] * pd + DV_CH / 3.0, p["dS"])
        else:
            sl = slope(p["s"] * proj(n, EPS_BR)[0].min(), p["dS"])
        q = np.percentile(sl, [16, 50, 84])
        row.append(f"{lab} {q[1]:.1f} ({q[0]:.1f}-{q[2]:.1f})")
        if lab == "<110>":
            med110[name] = q[1]
    out(f"   {name:7s} median (68 %) K/GPa: " + "; ".join(row))
ok = abs(med110["Chaussy"] - 23.5) < 0.15 and abs(med110["Browne"] - 20.1) < 0.15
out(f"   check: <110> medians {med110['Chaussy']:.1f} / {med110['Browne']:.1f} K/GPa vs step 6 23.5 / 20.1 -> "
    f"{'reproduced' if ok else 'NOT REPRODUCED'}")
assert ok, "step 6 <110> slope not reproduced"
out("")

# ---------------------------------------------------------------- 2. random polycrystal, Sachs, ideal selection
out(f"2. Random polycrystal, uniform stress (Sachs), ideal variant selection in every grain ({NDIR:,} random grain orientations):")
poly = {}
for name, dS, cases in (("Browne", DS_BR, ((1.0, ""),)), ("Chaussy", DS_CH, ((F_C, ""), (F_LO, " low"), (F_HI, " high")))):
    for par, tag in cases:
        b = best_poly(name, f=par) if name == "Chaussy" else best_poly(name, scale=par)
        sl = slope(b, dS)
        q10, q50, q90 = np.percentile(sl, [10, 50, 90])
        poly[name + tag] = dict(mean=sl.mean(), strain=b.mean())
        hyd = A_HYD[name]
        below = np.mean(sl < min(hyd)) * 100
        out(f"   {name+tag:12s}: grain-mean slope {sl.mean():5.1f} K/GPa (median {q50:.1f}; grain 10-90 %: {q10:.1f}-{q90:.1f}; "
            f"range {sl.min():.1f}-{sl.max():.1f}); mean axial strain {b.mean()*100:+.3f} %; "
            f"{below:.0f} % of grains below the hydrostatic {min(hyd):g} K/GPa")
out("   This is an UPPER bound for a real polycrystal: each grain is assumed to see the applied stress and to")
out("   switch freely to its best variant. Grain-to-grain constraint (strain compatibility) opposes the shape")
out("   change and lowers the effective slope.")
out("")

# ---------------------------------------------------------------- 3. no variant selection
out("3. No variant selection (equal variant populations): the six variants average to the isotropic ΔV/3V,")
out("   so only the volume part couples, for any orientation and for any texture:")
nosel = {}
for name, eps, dS in (("Browne", EPS_BR, DS_BR), ("Chaussy", eps_chaussy(0.85), DS_CH)):
    avg = proj(NV[:1000], eps).mean(axis=1)
    assert np.allclose(avg, eps.sum() / 3.0, atol=1e-12)
    nosel[name] = slope(eps.sum() / 3.0, dS)
    out(f"   {name:7s}: ΔV/3V = {eps.sum()/3*100:+.3f} % -> {nosel[name]:.2f} K/GPa = 1/3 of the Clausius–Clapeyron "
        f"hydrostatic {slope(eps.sum(), dS):.2f} K/GPa (measured {A_HYD[name][0]:g}"
        f"{'' if A_HYD[name][0] == A_HYD[name][1] else '-' + format(A_HYD[name][1], 'g')} K/GPa)")
out("   If every region carries this average strain (a fine, self-accommodated mixture of the six variants), uniaxial")
out("   stress couples about three times more weakly than pressure. Section 4a adds the other limit, in which each")
out("   region keeps one variant and the six slopes act separately.")
out("")

# ---------------------------------------------------------------- 4. response: grain-averaged reversible entropy
class GrainAverage:
    """Volume average over equal-volume grains that share one anomaly (the same S_ex, S_bg, h, v and lattice
    term) and differ only in their slope a_g = dT_N/dσ: uniform stress (Sachs), conventional sign, c = b = 0.
    The cross-branch construction and the isentrope are those of baro.Baro, applied grain by grain."""
    def __init__(self, grains):
        g0 = grains[0]
        for g in grains:
            assert g.sgn > 0 and g.c == 0.0 and g.b == 0.0 and g.h == g0.h and g.v == g0.v
            assert np.array_equal(g.Sex_tab, g0.Sex_tab) and np.array_equal(g.Sbg_tab, g0.Sbg_tab)
        self.grains, self.g0, self.dS = grains, g0, g0.dS

    def dS_rev_trans(self, T, s):
        return np.mean([g.dS_rev_trans(T, s) for g in self.grains], axis=0)

    def lat(self, T, s):
        return self.g0.lat(T, s)

    def dT_rev(self, T, s, iters=40):
        """Isentrope of Baro.dT_rev (conventional branch), with the transition entropy averaged over grains:
        each grain's fraction can only advance, min(s0, S_ex(T' - a_g σ + h)); solved by baro.bisect_increasing."""
        g0 = self.g0
        T = np.asarray(T, float)
        s0 = g0.S_ex(T); target = g0.S_bg(T) + s0
        comb = lambda Tp: np.mean([g.k(s) * np.minimum(s0, g.S_ex(Tp - g.sh_c(s) + g.h)) for g in self.grains], axis=0)
        lo = np.clip(T - 80.0, g0.T[0], g0.T[-1]); hi = np.clip(T + 80.0, g0.T[0], g0.T[-1])
        gfun = lambda Tp: g0.S_bg(Tp) + g0.lat(Tp, s) + comb(Tp) - target
        root, ok_, res = baro.bisect_increasing(gfun, lo, hi, iters=iters)
        return root - T

    def summary(self, Tgrid, Sgrid, S_dT):
        f = np.empty(len(Sgrid)); dSr = np.empty(len(Sgrid))
        for i, s in enumerate(Sgrid):
            tr = self.dS_rev_trans(Tgrid, s)
            f[i] = np.abs(tr).max() / self.dS
            dSr[i] = np.abs(tr + self.lat(Tgrid, s)).max()
        dT = {s: np.abs(self.dT_rev(Tgrid, s)).max() for s in S_dT}
        return f, dSr, dT


T, Cex, Cbg, Tpk = s3.chaussy_shape()
TG = s3.TG
SG = np.round(np.arange(0.0, 1.5001, 0.01), 3)
SG_LONG = np.round(np.arange(0.0, 3.0001, 0.01), 3)    # for the no-selection slope (σ50 near 2.5-3 GPa)
S_DT = (0.3, 0.5, 1.0)
KGR = 40                                                 # equal-probability grain classes (quantile midpoints)
aV_lin = lambda TT: (s3.A0 + s3.A1 * TT) / 3.0           # linear thermal expansion α_V/3 (step 6)

def grain_slopes(best, dS, K=KGR):
    return np.quantile(slope(best, dS), (np.arange(K) + 0.5) / K)

def mk(Cx, a, h, dS_mol, sig=0.0, aVs=1.0):
    return Baro(T, Cx, Cbg, a=a, h=h, v=s3.V_kg, alphaV=lambda TT: aVs * aV_lin(TT), dS_target=dS_mol / M, sigma_broad=sig)

def metrics(f, dSr, dT, grid, s=0.5):
    i = int(np.argmin(abs(grid - s)))
    return (first_crossing(grid, f, 0.01), first_crossing(grid, f, 0.5), first_crossing(grid, f, 0.9), dSr[i], dT[s])

def fmt(x, smax):
    return f"{'>' + format(smax, 'g'):>6s}" if not np.isfinite(x) else f"{x:6.2f}"

# Regression: a one-grain average reproduces Baro exactly.
b_chk = mk(Cex, 23.0, 3.5, DS_CH)
f1, d1, _, t1 = b_chk.summary(TG, SG[:61], (0.5,))
f2, d2, t2 = GrainAverage([b_chk]).summary(TG, SG[:61], (0.5,))
assert np.array_equal(f1, f2) and np.array_equal(d1, d2) and t1[0.5] == t2[0.5], "GrainAverage([b]) != Baro"

out("4. Response, grain-averaged: each grain's ΔS_rev(T, σ) (cross-branch, code/baro.py, its own slope, the same σ")
out(f"   and h, lattice α_V/3) averaged over {KGR} equal-probability grain classes of the Sachs distribution; then")
out("   onset (1 %), σ50, σ90 [GPa], peak |ΔS_rev| [J/kg/K] and peak ΔT_rev [K] at 0.5 GPa of the AVERAGED response.")
out("   (check: a one-grain average reproduces baro.Baro.summary exactly)")
central = {
    "Chaussy": dict(Cx=Cex, dS=DS_CH, h=3.5, a_hyd=9.0, best=best_poly("Chaussy", f=0.85),
                    s110=slope(proj(DIRS["<110>"], eps_chaussy(0.85))[0].min(), DS_CH),
                    s111=slope(proj(DIRS["<111>"], eps_chaussy(0.85))[0].min(), DS_CH),
                    s100=slope(proj(DIRS["<100>"], eps_chaussy(0.85))[0].min(), DS_CH),
                    desc="B1 shape, ΔS_t 6.80 J/mol/K, f 0.85, h 3.5 K, σ_TN 0"),
    "Browne": dict(Cx=np.interp(T - (287.0 - Tpk), T, Cex, left=0.0, right=0.0), dS=DS_BR, h=1.85, a_hyd=7.41,
                   best=best_poly("Browne"), s110=slope(-0.016, DS_BR),
                   s111=slope(proj(DIRS["<111>"], EPS_BR)[0].min(), DS_BR),
                   s100=slope(proj(DIRS["<100>"], EPS_BR)[0].min(), DS_BR),
                   desc="B1 shape moved to 287 K, ΔS_t 8.58 J/mol/K, h 1.85 K, σ_TN 0"),
}
resp = {}
for name, c in central.items():
    out(f"   {name} central inputs ({c['desc']}):")
    out(f"     {'case':46s} {'slope K/GPa':>14s} {'onset':>6s} {'σ50':>6s} {'σ90':>6s} {'|ΔS|0.5':>8s} {'ΔT0.5':>6s}")
    rows = []
    bh = s3.make(T, c["Cx"], Cbg, 0.0, c["dS"], c["a_hyd"], c["h"], 0.0, 1.0)     # hydrostatic, full α_V
    f, dSr, _, dT = bh.summary(TG, SG, S_DT)
    rows.append(("hydrostatic pressure (reference, full α_V)", f"{c['a_hyd']:.2f}", metrics(f, dSr, dT, SG), SG[-1]))
    for lab, a in (("single domain, σ ∥ <110>", c["s110"]), ("single domain, σ ∥ <111>", c["s111"]),
                   ("single domain, σ ∥ <100>", c["s100"])):
        grid = SG_LONG if a < 8 else SG
        f, dSr, _, dT = mk(c["Cx"], a, c["h"], c["dS"]).summary(TG, grid, S_DT)
        rows.append((lab, f"{a:.2f}", metrics(f, dSr, dT, grid), grid[-1]))
    if name == "Browne":
        a14 = slope(-0.014, DS_BR)
        f, dSr, _, dT = mk(c["Cx"], a14, c["h"], c["dS"]).summary(TG, SG, S_DT)
        rows.append(("measured axial strain 1.4 % (stress-cooled)", f"{a14:.2f}", metrics(f, dSr, dT, SG), SG[-1]))
    ga = GrainAverage([mk(c["Cx"], a, c["h"], c["dS"]) for a in grain_slopes(c["best"], c["dS"])])
    f, dSr, dT = ga.summary(TG, SG, S_DT)
    m_poly = metrics(f, dSr, dT, SG)
    rows.append(("random polycrystal, ideal selection (Sachs)", f"mean {slope(c['best'], c['dS']).mean():.2f}", m_poly, SG[-1]))
    a_ns = nosel[name]
    f, dSr, _, dT = mk(c["Cx"], a_ns, c["h"], c["dS"]).summary(TG, SG_LONG, S_DT)
    rows.append(("no variant selection (ΔV/3V only)", f"{a_ns:.2f}", metrics(f, dSr, dT, SG_LONG), SG_LONG[-1]))
    for lab, sl_, m, smax in rows:
        out(f"     {lab:46s} {sl_:>14s} " + " ".join(fmt(x, smax) for x in m[:3]) + f" {m[3]:8.1f} {m[4]:6.2f}")
    resp[name] = {lab: m for lab, _, m, _ in rows}
    sd, pc = resp[name]["single domain, σ ∥ <110>"], m_poly
    a_eq = central[name]["s110"] * sd[1] / pc[1]
    out(f"     -> polycrystal vs <110> single domain: σ50 {sd[1]:.2f} -> {pc[1]:.2f} GPa (x{pc[1]/sd[1]:.2f}); |ΔS_rev| at 0.5 GPa "
        f"{sd[3]:.1f} -> {pc[3]:.1f} J/kg/K; ΔT_rev at 0.5 GPa {sd[4]:.1f} -> {pc[4]:.1f} K; "
        f"slope giving the same σ50 in a single domain ≈ {a_eq:.1f} K/GPa")

# Grain-class convergence (central Chaussy).
c = central["Chaussy"]
conv = []
for K in (20, 40, 100):
    ga = GrainAverage([mk(c["Cx"], a, c["h"], c["dS"]) for a in grain_slopes(c["best"], c["dS"], K)])
    f, dSr, dT = ga.summary(TG, SG, (0.5,))
    conv.append(f"K={K}: σ50 {first_crossing(SG, f, 0.5):.2f} GPa, |ΔS_rev|(0.5) {dSr[50]:.1f} J/kg/K, ΔT_rev(0.5) {dT[0.5]:.2f} K")
out("   grain-class convergence (Chaussy central): " + "; ".join(conv))
out("")


# ---------------------------------------------------------------- 4a. no variant selection: the two limits
class VariantMix:
    """Equal-volume superposition of regions that each keep one fixed variant (no selection). Every region shares
    the anomaly (S_ex, S_bg, h, v and the lattice term α_V/3) and has its own signed slope a_v = -V_m n·E_v·n/ΔS_t.
    Each region follows baro.Baro for its sign: a_v > 0 converts conventionally (cooling@σ against heating@0),
    a_v < 0 inversely (heating@σ against cooling@0). The isentrope starts every region on its own σ = 0 branch, and
    each region's fraction can only advance in the direction the stress drives it (Baro.dT_rev, region by region)."""
    def __init__(self, regions):
        g0 = regions[0]
        for g in regions:
            assert g.c == 0.0 and g.b == 0.0 and g.h == g0.h and g.v == g0.v
            assert np.array_equal(g.Sex_tab, g0.Sex_tab) and np.array_equal(g.Sbg_tab, g0.Sbg_tab)
        self.regions, self.g0, self.dS = regions, g0, g0.dS

    def dS_rev_trans(self, T, s):
        return np.mean([g.dS_rev_trans(T, s) for g in self.regions], axis=0)

    def lat(self, T, s):
        return self.g0.lat(T, s)

    def dT_rev(self, T, s, iters=40):
        g0 = self.g0
        T = np.asarray(T, float)
        start = [g.S_ex(T) if g.sgn > 0 else g.S_ex(T + g.h) for g in self.regions]
        target = g0.S_bg(T) + np.mean(start, axis=0)
        def comb(Tp):
            return np.mean([np.minimum(s0, g.S_ex(Tp - g.sh_c(s) + g.h)) if g.sgn > 0 else
                            np.maximum(s0, g.S_ex(Tp - g.sh_h(s))) for g, s0 in zip(self.regions, start)], axis=0)
        lo = np.clip(T - 80.0, g0.T[0], g0.T[-1]); hi = np.clip(T + 80.0, g0.T[0], g0.T[-1])
        root, ok_, res = baro.bisect_increasing(lambda Tp: g0.S_bg(Tp) + g0.lat(Tp, s) + comb(Tp) - target, lo, hi,
                                                iters=iters)
        return root - T


# Regression: a one-region mixture reproduces Baro for either sign of the slope.
for a_chk in (23.0, -17.0):
    b_chk = mk(Cex, a_chk, 3.5, DS_CH)
    vm = VariantMix([b_chk])
    assert np.array_equal(vm.dS_rev_trans(TG, 0.5), b_chk.dS_rev_trans(TG, 0.5))
    d_ref, d_mix = b_chk.dT_rev(TG, 0.5), vm.dT_rev(TG, 0.5)
    assert np.nanmax(np.abs(d_ref - d_mix)) < 1e-9, "VariantMix([b]).dT_rev != Baro.dT_rev"

out("4a. No variant selection, both limits, stress along <110> (central inputs; cross-branch construction, lattice α_V/3):")
out("   (i) fine mixture: every region carries the average strain ΔV/3V, one transition at the mean slope (section 4 row);")
out("   (ii) fixed variants: equal volumes of the six variants, each with its own signed slope; conventional where the")
out("        variant contracts along σ on ordering (T_N rises), inverse where it expands (T_N falls).")
out("   Columns: onset (1 %) and σ50 of the net reversible fraction max_T|ΔS_rev,tr|/ΔS_t [GPa; '>3' = not reached by")
out("   3 GPa, with the largest f on 0-3 GPa]; at σ = 0.5 GPa the conventional peak |ΔS_rev| (entropy released) and the")
out("   inverse peak (entropy absorbed), totals with the lattice term [J/kg/K], with their temperatures; ΔT_rev(0.5)")
out("   largest heating / largest cooling [K]. (check: a one-region mixture reproduces baro.Baro for a > 0 and a < 0)")
nosel_lim = {}
for name, eps, cases in (("Chaussy", eps_chaussy(0.85), (3.5, 2.0, 5.0)), ("Browne", EPS_BR, (1.85,))):
    c = central[name]
    av = -slope(1.0, c["dS"]) * proj(DIRS["<110>"], eps)[0]          # signed: + where the variant contracts along σ
    out(f"   {name}: <110> variant slopes " + ", ".join(f"{x:+.2f}" for x in av) + f" K/GPa (mean {av.mean():.3f};"
        f" {c['desc'].split(', h ')[0]})")
    hyd = resp[name]["hydrostatic pressure (reference, full α_V)"]
    for h in cases:
        rows = []
        for lab, regions in (("(i) fine mixture, mean slope", [mk(c["Cx"], av.mean(), h, c["dS"])]),
                             ("(ii) fixed variants, superposed", [mk(c["Cx"], a, h, c["dS"]) for a in av])):
            vm = VariantMix(regions)
            f = np.array([np.abs(vm.dS_rev_trans(TG, s_)).max() for s_ in SG_LONG]) / vm.dS
            tot = vm.dS_rev_trans(TG, 0.5) + vm.lat(TG, 0.5)
            dT = vm.dT_rev(TG, 0.5)
            r = dict(on=first_crossing(SG_LONG, f, 0.01), s50=first_crossing(SG_LONG, f, 0.5), fmax=f.max(),
                     conv=-tot.min(), Tconv=TG[np.argmin(tot)], inv=max(tot.max(), 0.0), Tinv=TG[np.argmax(tot)],
                     dTp=np.nanmax(dT), dTm=np.nanmin(dT))
            rows.append((lab, r))
            nosel_lim[(name, h, lab[:4].strip())] = r
        out(f"     h = {h:g} K ({'central' if h == c['h'] else 'range'}):")
        for lab, r in rows:
            s50 = f"{r['s50']:.2f}" if np.isfinite(r["s50"]) else f">3 (f ≤ {r['fmax']:.3f})"
            inv = f"{r['inv']:.1f} at {r['Tinv']:.1f} K" if r["inv"] > 0.05 else "none"
            out(f"       {lab:33s} onset {r['on']:.3f}, σ50 {s50}; |ΔS_rev|(0.5) conventional {r['conv']:.1f} at "
                f"{r['Tconv']:.1f} K, inverse {inv}; ΔT_rev(0.5) {r['dTp']:+.2f} / {r['dTm']:+.2f} K")
        if h == c["h"]:
            out(f"       {'hydrostatic pressure (same h)':33s} onset {hyd[0]:.3f}, P50 {hyd[1]:.2f}; |ΔS_rev|(0.5) {hyd[3]:.1f}; "
                f"ΔT_rev(0.5) {hyd[4]:.2f} K")
for name in ("Chaussy", "Browne"):
    hc = central[name]["h"]; hyd = resp[name]["hydrostatic pressure (reference, full α_V)"]
    mi, fx = nosel_lim[(name, hc, "(i)")], nosel_lim[(name, hc, "(ii)")]
    s50 = lambda r: f"{r['s50']:.2f} GPa" if np.isfinite(r["s50"]) else f"> 3 GPa (f ≤ {r['fmax']:.3f})"
    out(f"   {name} central (h = {hc:g} K), fine mixture / fixed variants / hydrostatic: onset {mi['on']:.2f} / {fx['on']:.2f} / "
        f"{hyd[0]:.2f} GPa; half reversibility {s50(mi)} / {s50(fx)} / {hyd[1]:.2f} GPa; |ΔS_rev|(0.5) {mi['conv']:.1f} / "
        f"{fx['conv']:.1f} (+ {fx['inv']:.1f} inverse) / {hyd[3]:.1f} J/kg/K; ΔT_rev(0.5) {mi['dTp']:.2f} / "
        f"{fx['dTp']:+.2f}, {fx['dTm']:+.2f} / {hyd[4]:.2f} K")
s50s = [r["s50"] for k, r in nosel_lim.items()]
out(f"   Over all cases above, σ50 without selection is {np.nanmin(s50s):.2f} GPa or more"
    f"{' (not reached by 3 GPa in ' + str(int(np.sum(~np.isfinite(s50s)))) + ' cases)' if np.any(~np.isfinite(s50s)) else ''}.")
out("")

# ---------------------------------------------------------------- 4b. paired Monte Carlo, step 6 priors
NMC = 500
KMC = 20
SGM = np.round(np.arange(0.0, 1.2001, 0.01), 3)          # the step 6 stress grid
MC_DT = (0.5,)
out(f"4b. Paired Monte Carlo with the step 6 priors (N = {NMC} per set; σ_TN 0-1.5 K, α ±10 %; {KMC} grain classes;")
out("    the same draw feeds the single-domain <110> and the polycrystal response): median (68 % band)")
rng = np.random.default_rng(6112)
for name in ("Chaussy", "Browne"):
    R = {"sd": [], "pc": []}
    for _ in range(NMC):
        if name == "Chaussy":
            dS = rng.uniform(6.30, 7.00); f_ = f_from_ea(rng.uniform(0.0138, 0.0153)); h = rng.uniform(2.0, 5.0); shift = 0.0
            best = best_poly("Chaussy", f=f_); a110 = slope(f_ * proj(DIRS["<110>"], DEV_CH)[0].min() + DV_CH / 3.0, dS)
        else:
            dS = rng.uniform(8.20, 8.90); sc = rng.uniform(0.0155, 0.0165) / 0.016; h = rng.uniform(1.7, 2.0)
            shift = 287.0 - Tpk; best = best_poly("Browne", scale=sc); a110 = slope(-0.016 * sc, dS)
        sig = rng.uniform(0.0, 1.5); aVs = rng.uniform(0.9, 1.1)
        Cx = np.interp(T - shift, T, Cex, left=0.0, right=0.0)
        b1 = mk(Cx, a110, h, dS, sig, aVs)
        f, dSr, _, dT = b1.summary(TG, SGM, MC_DT)
        R["sd"].append(metrics(f, dSr, dT, SGM))
        ga = GrainAverage([mk(Cx, a, h, dS, sig, aVs) for a in grain_slopes(best, dS, KMC)])
        f, dSr, dT = ga.summary(TG, SGM, MC_DT)
        R["pc"].append(metrics(f, dSr, dT, SGM))
    for key, lab in (("sd", "single domain <110>"), ("pc", "random polycrystal (Sachs, ideal selection)")):
        A = np.array(R[key], float)
        A[:, 2] = 0.0          # σ90 lies beyond the 1.2 GPa grid for most polycrystal draws; not reported here
        q = np.nanpercentile(A, [16, 50, 84], axis=0)
        nnan = int(np.isnan(A[:, 1]).sum())
        out(f"   {name:7s} {lab:44s}: onset {q[1,0]:.2f} ({q[0,0]:.2f}-{q[2,0]:.2f}); σ50 {q[1,1]:.2f} ({q[0,1]:.2f}-{q[2,1]:.2f}) GPa"
            f"{'' if nnan == 0 else f' [{nnan} draws with σ50 > 1.2 GPa]'}; |ΔS_rev|(0.5) {q[1,3]:.1f} ({q[0,3]:.1f}-{q[2,3]:.1f}) J/kg/K;"
            f" ΔT_rev(0.5) {q[1,4]:.1f} ({q[0,4]:.1f}-{q[2,4]:.1f}) K")
def step6_medians(setname):
    """σ50, |ΔS_rev|(0.5) and ΔT_rev(0.5) medians of step 6 (results/step6_field_uniaxial.txt; run step 6 first)."""
    import re
    blk = (ROOT / "results/step6_field_uniaxial.txt").read_text().split(f"== {setname} set, uniaxial")[1].split("\n== ")[0]
    s50 = re.search(r"σ50 = ([\d.]+) GPa", blk).group(1)
    m = re.search(r"σ = 0\.50 GPa: \|ΔS_rev\| median\s+([\d.]+) J/kg/K.*?ΔT_rev median ([\d.]+) K", blk)
    return f"σ50 {s50}, {m.group(1)} J/kg/K, {m.group(2)} K"
out(f"   step 6 single-domain medians for comparison (N = 1000): Chaussy {step6_medians('Chaussy')}; "
    f"Browne {step6_medians('Browne')}")
out("")

# ---------------------------------------------------------------- 5. measured degree of selection (Browne)
e_meas, e_sd, e_iso, e_pc = 0.014, 0.016, -EPS_BR.sum() / 3.0, -poly["Browne"]["strain"]
out("5. Measured selection (Browne 1971, C1-975): cylinders cooled through T_N under compression up to")
out(f"   1700 kg/cm^2 = {1700*9.80665e4/1e9:.3f} GPa; axial transformation strain on reheating 'about 1.4 %' (zero-stress-cooled: smaller).")
out(f"   implied slope with the Browne ΔS_t: {slope(e_meas, DS_BR):.1f} K/GPa (1.4 %) to {slope(e_sd, DS_BR):.1f} K/GPa (1.6 %, single domain)")
out(f"   fraction of the single-domain <110> strain: 1.4/1.6 = {e_meas/e_sd:.3f}; linear mixing between no selection"
    f" ({e_iso*100:.3f} %) and full selection: ({e_meas*100:.2f} - {e_iso*100:.3f})/({e_sd*100:.2f} - {e_iso*100:.3f}) = {(e_meas-e_iso)/(e_sd-e_iso):.3f}")
out(f"   against the random-polycrystal ideal-selection mean axial strain ({e_pc*100:.3f} %): 1.4/{e_pc*100:.3f} = {e_meas/e_pc:.2f}."
    f" The measured strain EXCEEDS the")
out("   Sachs maximum of an untextured aggregate, so Browne's specimen was not a random aggregate in this picture")
out("   (texture or orientation not stated in the 1971 paper), or its strains differ from the tabulated 1.6/1.3/0.25 %.")
r14 = resp["Browne"]["measured axial strain 1.4 % (stress-cooled)"]
out(f"   Browne central response with 17.5 K/GPa: σ50 {r14[1]:.2f} GPa, |ΔS_rev|(0.5) {r14[3]:.1f} J/kg/K, ΔT_rev(0.5) {r14[4]:.1f} K")
out("")

# ---------------------------------------------------------------- 6. per unit stress
out("6. Per unit stress (K/MPa):")
out("   hydrostatic pressure: 0.00735-0.00900 (Browne 7.35-7.47, Chaussy 9.0 K/GPa)")
out(f"   uniaxial, single domain <110>: Browne {slope(-0.016, DS_BR)*1e-3:.4f}; Chaussy "
    f"{slope(eps_chaussy(F_LO)[0], DS_CH)*1e-3:.4f}-{slope(eps_chaussy(F_HI)[0], DS_CH)*1e-3:.4f} "
    f"(step 6 MC medians {med110['Browne']*1e-3:.4f} / {med110['Chaussy']*1e-3:.4f})")
out(f"   uniaxial, random polycrystal (Sachs, ideal selection), grain mean: Browne {poly['Browne']['mean']*1e-3:.4f}; "
    f"Chaussy {poly['Chaussy low']['mean']*1e-3:.4f}-{poly['Chaussy high']['mean']*1e-3:.4f}")
out(f"   uniaxial, no variant selection: Browne {nosel['Browne']*1e-3:.4f}; Chaussy {nosel['Chaussy']*1e-3:.4f}")
out(f"   ratio stress/pressure slope: single domain <110> {slope(-0.016, DS_BR)/7.41:.1f} (Browne) and "
    f"{slope(eps_chaussy(F_LO)[0], DS_CH)/9.0:.1f}-{slope(eps_chaussy(F_HI)[0], DS_CH)/9.0:.1f} (Chaussy); "
    f"polycrystal grain mean {poly['Browne']['mean']/7.41:.1f} (Browne) / {poly['Chaussy']['mean']/9.0:.1f} (Chaussy); no selection "
    f"{nosel['Browne']/7.41:.2f} / {nosel['Chaussy']/9.0:.2f}")
out("")
out("CAVEATS: model-free Clausius–Clapeyron only (no microscopic or Landau model); the hysteresis h is assumed")
out("unchanged under uniaxial stress; uniform stress (Sachs) per grain, so the polycrystal numbers are upper bounds;")
out("grains equal in volume and randomly oriented; the variant population switches reversibly at each cycle (domain")
out("re-selection, its own hysteresis and any fatigue are not modeled); the brittle-fracture and fatigue limits of")
out("bulk CrN under cyclic 0.3-0.5 GPa compression are untested.")
out(baro.dt_stats_line())
(ROOT / "results/step6b_uniaxial_orientation.txt").write_text("\n".join(lines) + "\n")
