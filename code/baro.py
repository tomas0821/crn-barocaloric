"""Reusable quasi-direct barocaloric core (used by step 3 Monte Carlo and step 4 blind validation).

The physics matches step2_quasidirect.py, generalized to either sign of dT_t/dP. Units are per kg
throughout.

Given:
  T [K] grid; excess heat capacity of the transition Cex(T) [J/kg/K], measured on WARMING;
  background Cbg(T) [J/kg/K]; signed slope a = dT_t/dP [K/GPa]; hysteresis h [K] (T_heat - T_cool > 0);
  specific volume v [m^3/kg]; volumetric thermal expansion alphaV(T) [1/K].
Entropy branches:
  S_ex(T): cumulative ∫ Cex/T dT (0 in the low-T phase, ΔS_t in the high-T phase)
  warming branch at P: S_ex(T - aP);  cooling branch at P: S_ex(T - aP + h)
  lattice: -v alphaV P (always reversible)
Reversible cycle:
  a > 0 (conventional; compression drives high-T -> low-T, so it heats):
      ΔS_rev,tr = min(0, S_ex(T - aP + h) - S_ex(T))       [cooling@P vs heating@0]
  a < 0 (inverse; compression drives low-T -> high-T, so it cools):
      ΔS_rev,tr = max(0, S_ex(T - aP) - S_ex(T + h))       [heating@P vs cooling@0]
  Adiabatic ΔT_rev: start from the appropriate branch at P = 0. The transformed fraction can only
  advance in the direction the pressure drives it, so take min (a>0) or max (a<0) of the two branch
  entropies. Solve isentropically by bisection.

Numerical safeguards (added for the 2026-12 revision, after a referee review of this file):
  * bisect_increasing() checks that every root is bracketed, returns NaN where it is not, and
    records the entropy-balance residual; DT_STATS keeps running totals that the step scripts print;
  * the background entropy is NaN outside its table, and the search interval is clipped to the table;
  * the shift direction comes from the actual branch shifts, which must keep one sign and grow
    monotonically with P up to P_max (otherwise ValueError);
  * k(P) = 1 - cP must stay positive up to P_max (otherwise ValueError).
Threshold crossings (onset f = 0.01, P50, P90) are interpolated linearly between grid points by first_crossing()
(second 2026-12 revision); before, they were the first grid point at or above the threshold.
"""
import numpy as np

# Running totals over every isentrope solved in this process (printed by the step scripts).
DT_STATS = {"n": 0, "unbracketed": 0, "max_residual": 0.0}


def bisect_increasing(g, lo, hi, iters=40, stats=DT_STATS):
    """Root of a function g that increases monotonically on [lo, hi] (element-wise over arrays).

    Returns (root, bracketed, residual). The root is NaN wherever g(lo) > 0 or g(hi) <= 0, i.e. where no
    root lies in the interval, so a failure can never pass as a boundary value. The residual is g at the
    returned root. Updates the counters in `stats`."""
    lo = np.array(lo, dtype=float, copy=True)
    hi = np.array(hi, dtype=float, copy=True)
    glo, ghi = g(lo), g(hi)
    ok = np.isfinite(glo) & np.isfinite(ghi) & (glo <= 0) & (ghi > 0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        gm = g(mid)
        hi = np.where(gm > 0, mid, hi)
        lo = np.where(gm > 0, lo, mid)
    root = 0.5 * (lo + hi)
    res = g(root)
    root = np.where(ok, root, np.nan)
    stats["n"] += int(np.size(root))
    stats["unbracketed"] += int(np.size(ok) - np.count_nonzero(ok))
    if np.any(ok):
        stats["max_residual"] = max(stats["max_residual"], float(np.max(np.abs(np.where(ok, res, 0.0)))))
    return root, ok, res


def dt_stats_line(stats=DT_STATS, unit="J/kg/K"):
    """One line for the results files: how many isentropes were solved, bracketed, and how well."""
    n, bad = stats["n"], stats["unbracketed"]
    state = "all bracketed" if bad == 0 else f"{bad} NOT bracketed (returned as NaN)"
    return f"Isentrope solutions: {n:,}, {state}; max |entropy-balance residual| = {stats['max_residual']:.1e} {unit}"


def cumint(y, x):
    out = np.zeros_like(y)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


def gaussian_broaden(T, y, sigma):
    """Convolve y(T) on a uniform grid with a normalized Gaussian of std sigma [K]."""
    if sigma <= 1e-6:
        return y
    dT = T[1] - T[0]
    n = int(np.ceil(5 * sigma / dT))
    k = np.exp(-0.5 * (np.arange(-n, n + 1) * dT / sigma) ** 2)
    k /= k.sum()
    return np.convolve(y, k, mode="same")


class Baro:
    def __init__(self, T, Cex, Cbg, a, h, v, alphaV, dS_target=None, sigma_broad=0.0, a_heat=None, a_cool=None,
                 b=0.0, c=0.0, P_max=3.0):
        """T: uniform grid [K]; Cex, Cbg: arrays on T [J/kg/K]; alphaV: callable or float.
        a_heat / a_cool: optional branch-specific initial slopes [K/GPa] (default: both = a).
        b: curvature of T_t(P) [K/GPa^2]; the shift is a*P + b*P^2.
        c: relative decline of ΔS_t per GPa; S_ex is scaled by (1 - c*P) (sensitivity; default 0).
        P_max: largest pressure [GPa] this instance may be evaluated at. Up to P_max both branch shifts
        must keep one sign and grow in magnitude, and k(P) must stay positive; otherwise ValueError."""
        self.T = np.asarray(T, float)
        cex = gaussian_broaden(self.T, np.asarray(Cex, float), sigma_broad)
        sex = cumint(cex / self.T, self.T)
        if dS_target is not None:
            sex *= dS_target / sex[-1]
        self.Sex_tab = sex
        self.dS = sex[-1]
        self.Sbg_tab = cumint(np.asarray(Cbg, float) / self.T, self.T)
        self.a, self.h, self.v = float(a), float(h), float(v)
        self.a_h = float(a if a_heat is None else a_heat)
        self.a_c = float(a if a_cool is None else a_cool)
        self.b, self.c = float(b), float(c)
        self.alphaV = alphaV if callable(alphaV) else (lambda T, x=float(alphaV): x + 0 * T)
        self.P_max = float(P_max)
        # Direction of the pressure-induced conversion, from the actual branch shifts (not the sign of a).
        Pc = np.linspace(0.0, self.P_max, 601)[1:]
        shifts = (self.sh_h(Pc), self.sh_c(Pc))
        allv = np.concatenate(shifts)
        if not (np.all(allv > 0) or np.all(allv < 0)):
            raise ValueError("heating and cooling shifts a*P + b*P^2 must keep one common, nonzero sign "
                             f"over (0, {self.P_max}] GPa")
        for s in shifts:
            if np.any(np.diff(np.abs(s)) < 0):
                raise ValueError(f"the shift magnitude must grow monotonically with P up to {self.P_max} GPa")
        self.sgn = 1.0 if allv[0] > 0 else -1.0
        if self.c > 0 and self.c * self.P_max >= 1.0:
            raise ValueError(f"k(P) = 1 - cP must stay positive up to P_max: c*P_max = {self.c * self.P_max:.3f}")

    def S_branch(self, T, P, branch):
        """Transition entropy on the warming ('heat') or cooling ('cool') branch at pressure P."""
        if branch == "heat":
            return self.k(P) * self.S_ex(T - self.sh_h(P))
        return self.k(P) * self.S_ex(T - self.sh_c(P) + self.h)

    def dS_branch(self, T, P, branch):
        """Single-branch (isobaric-pair) transition ΔS = S_branch(T, P) - S_branch(T, 0)."""
        return self.S_branch(T, P, branch) - self.S_branch(T, 0.0, branch)

    def dS_rev_overlap(self, T, P):
        """Overlap construction: min(|ΔS_cool|, |ΔS_heat|) of the two single-branch changes, signed like the
        conversion (negative for a conventional effect). A different reversibility criterion from the
        cross-branch one: it suits an intrinsic, anhysteretic width, while the cross-branch construction
        suits independent hysteretic regions. For any monotonic S_ex, |dS_rev_trans| <= |dS_rev_overlap|
        at every T (k = 1), so the cross-branch value is the conservative one (bound derived in the SM)."""
        dc, dh = self.dS_branch(T, P, "cool"), self.dS_branch(T, P, "heat")
        m = np.minimum(np.abs(dc), np.abs(dh))
        return -m if self.sgn > 0 else m

    def S_ex(self, T):
        # Exact outside the table: the excess heat capacity is zero at both table ends.
        return np.interp(T, self.T, self.Sex_tab, left=0.0, right=self.dS)

    def S_bg(self, T):
        # NaN outside the tabulated background, so an excursion fails loudly instead of reading a plateau.
        return np.interp(T, self.T, self.Sbg_tab, left=np.nan, right=np.nan)

    def sh_h(self, P):
        return self.a_h * P + self.b * P * P

    def sh_c(self, P):
        return self.a_c * P + self.b * P * P

    def k(self, P):
        if np.any(np.asarray(P) > self.P_max + 1e-12):
            raise ValueError(f"pressure above P_max = {self.P_max} GPa; construct Baro with a larger P_max")
        return 1.0 - self.c * P

    def lat(self, T, P):
        return -self.v * self.alphaV(T) * P * 1e9

    def dS_rev_trans(self, T, P):
        """Cross-branch construction (conservative), PHASE-CONVERSION part only: cooling@P vs heating@0 (a>0),
        heating@P vs cooling@0 (a<0). With c ≠ 0 the continuous part from the phase-dependent thermal
        expansion is returned separately by phase_lat()."""
        h = self.h
        if self.sgn > 0:
            return self.k(P) * np.minimum(0.0, self.S_ex(T - self.sh_c(P) + h) - self.S_ex(T))
        return self.k(P) * np.maximum(0.0, self.S_ex(T - self.sh_h(P)) - self.S_ex(T + h))

    def phase_lat(self, T, P):
        """Continuous entropy change of the high-T-phase fraction when ΔS_t declines with P. Equivalent to an
        extra thermal expansion Δα = c·ΔS_t/v of the high-T phase. It is (k-1)·S_ex(initial state)."""
        s0 = self.S_ex(T) if self.sgn > 0 else self.S_ex(T + self.h)
        return (self.k(P) - 1.0) * s0

    def dS_first(self, T, P):
        """Single-branch (first-application, upper-bound) transition ΔS: warming@P vs warming@0."""
        return self.k(P) * self.S_ex(T - self.sh_h(P)) - self.S_ex(T)

    def dT_rev(self, T, P, iters=40, return_info=False):
        """Reversible adiabatic ΔT at each T: solve S_bg(T') + lat(T', P) + comb(T') = S_bg(T) + s0 for T'.
        The search interval is clipped to the tabulated background; points with no bracketed root are NaN.
        With return_info=True, also return (bracketed, residual) arrays."""
        h = self.h
        T = np.asarray(T, float)
        kP = self.k(P)
        if self.sgn > 0:
            s0 = self.S_ex(T); target = self.S_bg(T) + s0
            comb = lambda Tp: kP * np.minimum(s0, self.S_ex(Tp - self.sh_c(P) + h))
        else:
            s0 = self.S_ex(T + h); target = self.S_bg(T) + s0
            comb = lambda Tp: kP * np.maximum(s0, self.S_ex(Tp - self.sh_h(P)))
        # Symmetric window: the lattice term heats on compression whatever the sign of the transition
        # shift, so an inverse (a < 0) transition can still end above T. Clipped to the background table.
        lo = np.clip(T - 80.0, self.T[0], self.T[-1]); hi = np.clip(T + 80.0, self.T[0], self.T[-1])
        g = lambda Tp: self.S_bg(Tp) + self.lat(Tp, P) + comb(Tp) - target
        root, ok, res = bisect_increasing(g, lo, hi, iters=iters)
        if return_info:
            return root - T, ok, res
        return root - T

    def summary(self, Tgrid, Pgrid, P_dT=(0.25, 0.5, 0.6, 0.75, 1.0, 1.5, 2.0)):
        """Return f(P), peak |ΔS_rev| (incl. lattice) and peak |ΔS_first| on Pgrid, and peak |ΔT_rev| at P_dT."""
        f = np.empty(len(Pgrid)); dSr = np.empty(len(Pgrid)); dS1 = np.empty(len(Pgrid))
        for i, p in enumerate(Pgrid):
            tr = self.dS_rev_trans(Tgrid, p)
            f[i] = np.abs(tr).max() / self.dS
            dSr[i] = np.abs(tr + self.lat(Tgrid, p) + self.phase_lat(Tgrid, p)).max()
            dS1[i] = np.abs(self.dS_first(Tgrid, p)).max()
        dT = {p: np.abs(self.dT_rev(Tgrid, p)).max() for p in P_dT}
        return f, dSr, dS1, dT


def first_crossing(P, f, th):
    """Pressure at which f(P) first reaches the threshold th, interpolated linearly between the two bracketing grid
    points (2026-12 revision: the first grid point at or above th rounded every crossing up by up to one step).
    NaN if f never reaches th on the grid; P[0] if the first grid point already meets it."""
    P = np.asarray(P, float); f = np.asarray(f, float)
    j = np.flatnonzero(f >= th)
    if j.size == 0:
        return np.nan
    j = int(j[0])
    if j == 0 or not np.isfinite(f[j - 1]):
        return float(P[j])
    return float(P[j - 1] + (th - f[j - 1]) * (P[j] - P[j - 1]) / (f[j] - f[j - 1]))
