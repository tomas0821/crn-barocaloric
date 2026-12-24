"""Tests for code/baro.py, the quasi-direct barocaloric core.

Run with `python tests/test_baro.py` (no dependencies beyond NumPy) or with pytest. They cover the limiting
cases a referee asked for (P = 0, h = 0, c = 0, both slope signs, k(P) -> 0, bracketing success and
failure) plus the parameter guards, the background-table guard, the bound between the two
reversibility constructions, and an analytic regression: for a box-shaped anomaly of width W the
cross-branch half-reversibility pressure is P50 = (h + W/2)/a.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import baro  # noqa: E402
from baro import Baro, bisect_increasing, first_crossing  # noqa: E402

DS = 100.0            # J/kg/K, transition entropy of the test anomaly
V = 1.0 / 6150.0      # m^3/kg
ALPHA = 2.0e-5        # 1/K


def gaussian_case(a=9.0, h=4.0, b=0.0, c=0.0, a_heat=None, a_cool=None, width=2.5, P_max=3.0):
    T = np.round(np.arange(200.0, 400.0001, 0.02), 4)
    Cex = np.exp(-0.5 * ((T - 285.0) / width) ** 2)
    Cex *= DS / np.trapezoid(Cex / T, T)            # normalised so that ∫Cex/T dT = DS
    Cbg = np.full_like(T, 650.0)                     # J/kg/K
    return Baro(T, Cex, Cbg, a=a, h=h, v=V, alphaV=ALPHA, b=b, c=c, a_heat=a_heat, a_cool=a_cool,
                P_max=P_max), T


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


# ---------------------------------------------------------------- limiting cases
def test_P0_gives_no_reversible_change():
    m, T = gaussian_case()
    Tw = T[(T > 260) & (T < 310)]
    assert np.all(m.dS_rev_trans(Tw, 0.0) == 0.0)
    dT, ok, res = m.dT_rev(Tw, 0.0, return_info=True)
    assert ok.all() and np.abs(dT).max() < 1e-9 and np.abs(res).max() < 1e-8


def test_h0_cross_branch_equals_single_branch_and_overlap():
    m, T = gaussian_case(h=0.0)
    Tw = T[(T > 260) & (T < 320)]
    for P in (0.2, 0.6, 1.0):
        cross = m.dS_rev_trans(Tw, P)
        assert np.allclose(cross, np.minimum(0.0, m.dS_first(Tw, P)), atol=1e-12)
        assert np.allclose(cross, m.dS_rev_overlap(Tw, P), atol=1e-12)


def test_c0_means_no_entropy_decline():
    m, T = gaussian_case(c=0.0)
    assert m.k(2.0) == 1.0 and np.all(m.phase_lat(T, 1.5) == 0.0)


def test_signs_for_positive_and_negative_slopes():
    # Transition part only (lattice off): a conventional effect (a > 0) heats on compression and
    # releases entropy; an inverse one (a < 0) cools and absorbs entropy. Every root must be bracketed.
    Tw = np.arange(260.0, 320.0, 0.5)
    pos, _ = gaussian_case(a=9.0); neg, _ = gaussian_case(a=-9.0)
    pos.alphaV = neg.alphaV = (lambda T: 0.0 * T)
    for P in (0.5, 1.0, 2.0):
        dTp, okp, _ = pos.dT_rev(Tw, P, return_info=True)
        dTn, okn, _ = neg.dT_rev(Tw, P, return_info=True)
        assert okp.all() and okn.all()
        assert np.all(pos.dS_rev_trans(Tw, P) <= 0.0) and dTp.min() > -1e-9 and dTp.max() > 0.1
        assert np.all(neg.dS_rev_trans(Tw, P) >= 0.0) and dTn.max() < 1e-9 and dTn.min() < -0.1
    assert pos.sgn == 1.0 and neg.sgn == -1.0


def test_lattice_heating_away_from_the_transition():
    # Far from the anomaly only the lattice term acts: ΔT ≈ T v α_V P / C_bg, positive for either slope sign.
    for a in (9.0, -9.0):
        m, _ = gaussian_case(a=a)
        T0, P = np.array([350.0]), 2.0
        dT, ok, _ = m.dT_rev(T0, P, return_info=True)
        expect = T0[0] * V * ALPHA * P * 1e9 / 650.0
        assert ok.all() and abs(dT[0] - expect) / expect < 0.01


# ---------------------------------------------------------------- guards
def test_k_must_stay_positive_up_to_Pmax():
    assert raises(lambda: gaussian_case(c=1.0 / 3.0, P_max=3.0))          # k(3 GPa) = 0
    assert raises(lambda: gaussian_case(c=0.5, P_max=3.0))                # k < 0
    m, _ = gaussian_case(c=0.3, P_max=3.0)                                # k(3 GPa) = 0.1 > 0
    assert m.k(3.0) > 0
    assert raises(lambda: m.k(3.5))                                       # above P_max


def test_branch_direction_must_be_consistent():
    assert raises(lambda: gaussian_case(a_heat=9.0, a_cool=-9.0))          # opposite signs
    assert raises(lambda: gaussian_case(a=9.0, b=-5.0, P_max=3.0))         # reverses at 1.8 GPa
    assert raises(lambda: gaussian_case(a=0.0))                           # no shift at all
    m, _ = gaussian_case(a=9.0, b=-0.8, P_max=3.0)                        # shift still grows to 3 GPa
    assert m.sgn == 1.0


def test_background_is_nan_outside_its_table():
    m, T = gaussian_case()
    assert np.isnan(m.S_bg(T[0] - 1.0)) and np.isnan(m.S_bg(T[-1] + 1.0)) and np.isfinite(m.S_bg(300.0))


# ---------------------------------------------------------------- bracketing
def test_bisection_success_reports_small_residual():
    stats = {"n": 0, "unbracketed": 0, "max_residual": 0.0}
    root, ok, res = bisect_increasing(lambda x: x ** 3 - 2.0, np.array([0.0, 1.0]), np.array([2.0, 3.0]),
                                      stats=stats)
    assert ok[0] and abs(root[0] - 2.0 ** (1 / 3)) < 1e-10 and abs(res[0]) < 1e-9
    assert ok[1] and abs(root[1] - 2.0 ** (1 / 3)) < 1e-10                 # also bracketed: g(1) < 0 < g(3)
    root2, ok2, _ = bisect_increasing(lambda x: x ** 3 - 2.0, np.array([2.0]), np.array([3.0]), stats=stats)
    assert not ok2[0] and np.isnan(root2[0])                              # g(2) > 0: no root in [2, 3]
    assert stats["n"] == 3 and stats["unbracketed"] == 1


def test_bisection_failure_is_nan_not_a_boundary_value():
    stats = {"n": 0, "unbracketed": 0, "max_residual": 0.0}
    root, ok, _ = bisect_increasing(lambda x: x - 10.0, np.array([0.0]), np.array([5.0]), stats=stats)
    assert not ok[0] and np.isnan(root[0]) and stats["unbracketed"] == 1


def test_dT_rev_unbracketed_when_the_root_lies_beyond_the_table():
    # A table that ends 4 K above the anomaly: a large shift pushes the isentrope root off the table.
    T = np.round(np.arange(270.0, 290.0001, 0.02), 4)
    Cex = np.exp(-0.5 * ((T - 280.0) / 1.0) ** 2); Cex *= DS / np.trapezoid(Cex / T, T)
    m = Baro(T, Cex, np.full_like(T, 650.0), a=9.0, h=1.0, v=V, alphaV=ALPHA, P_max=3.0)
    before = baro.DT_STATS["unbracketed"]
    dT, ok, _ = m.dT_rev(np.array([281.0]), 3.0, return_info=True)
    assert (not ok[0]) and np.isnan(dT[0]) and baro.DT_STATS["unbracketed"] == before + 1


# ---------------------------------------------------------------- physics regressions
def test_cross_branch_never_exceeds_overlap():
    m, T = gaussian_case(h=3.0)
    Tw = T[(T > 250) & (T < 330)]
    for P in np.linspace(0.05, 2.0, 12):
        assert np.all(np.abs(m.dS_rev_trans(Tw, P)) <= np.abs(m.dS_rev_overlap(Tw, P)) + 1e-12)


def test_box_anomaly_half_reversibility_pressure():
    a, h, W = 9.0, 4.0, 6.0
    T = np.round(np.arange(200.0, 400.0001, 0.005), 4)
    Cex = np.where((T >= 282.0) & (T <= 282.0 + W), 1.0, 0.0) * T   # S_ex rises linearly over the box
    Cex *= DS / np.trapezoid(Cex / T, T)
    m = Baro(T, Cex, np.full_like(T, 650.0), a=a, h=h, v=V, alphaV=ALPHA, P_max=3.0)
    P = np.round(np.arange(0.0, 2.0001, 0.001), 4)
    Tw = T[(T > 270) & (T < 300)]
    f = np.array([np.abs(m.dS_rev_trans(Tw, p)).max() / m.dS for p in P])
    assert abs(first_crossing(P, f, 0.5) - (h + W / 2) / a) <= 0.0015
    assert abs(first_crossing(P, f, 1e-9) - h / a) <= 0.0015                # onset at aP = h


def test_interpolated_P50_matches_closed_form_on_coarse_and_fine_grids():
    # For a rigid shift the cross-branch P50 is exactly (h + W50)/a, with W50 the shortest temperature
    # interval that holds half of ΔS_t. The interpolated crossing must reproduce it on the 0.02 GPa grid of steps
    # 3, 4 and 6 as well as on the 0.005 GPa grid of steps 2 and 9 (the first-grid-point rule was off by up to a step).
    a, h = 9.0, 3.5
    m, _ = gaussian_case(a=a, h=h, width=2.0)
    Tf = np.arange(255.0, 315.0, 0.001)                       # W50 from the entropy table, independent of first_crossing
    S = m.S_ex(Tf) / m.dS
    j = np.searchsorted(S, S + 0.5)
    ok = j < Tf.size
    W50 = float(np.min(Tf[j[ok]] - Tf[ok]))
    p_exact = (h + W50) / a
    Tw = np.round(np.arange(260.0, 310.0, 0.005), 4)
    for dP in (0.02, 0.005):
        P = np.round(np.arange(0.0, 1.2 + 1e-9, dP), 4)
        f = np.array([np.abs(m.dS_rev_trans(Tw, p)).max() for p in P]) / m.dS
        assert abs(first_crossing(P, f, 0.5) - p_exact) <= 0.005, (dP, first_crossing(P, f, 0.5), p_exact)


def test_first_crossing_edge_cases():
    P = np.array([0.0, 0.1, 0.2, 0.3])
    assert np.isnan(first_crossing(P, np.array([0.0, 0.1, 0.2, 0.3]), 0.5))          # never reached: NaN
    assert first_crossing(P, np.array([0.6, 0.7, 0.8, 0.9]), 0.5) == 0.0             # met at the first point
    assert abs(first_crossing(P, np.array([0.0, 0.2, 0.6, 1.0]), 0.5) - 0.175) < 1e-12   # linear between 0.1 and 0.2
    assert first_crossing(P, np.array([0.0, 0.5, 0.6, 1.0]), 0.5) == 0.1             # exactly on a grid point


def test_stats_line_mentions_counts():
    line = baro.dt_stats_line({"n": 5, "unbracketed": 0, "max_residual": 1e-10})
    assert "5" in line and "all bracketed" in line


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}  {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
