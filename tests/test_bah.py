"""BAH wing on a free fuselage (Examples/bah_wing): published structure, and how dynamic divergence is born."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).parents[1] / "Examples" / "bah_wing"
sys.path.insert(0, str(HERE))
import airfoil as af  # noqa: E402
import bah_data as d  # noqa: E402
import bah_wing as bw  # noqa: E402


@pytest.fixture(scope="module")
def ae():
    return bw.bah_wing()


@pytest.fixture(scope="module")
def straight(ae):
    spec = importlib.util.spec_from_file_location("bah_plots", HERE / "plots.py")  # other examples have a plots.py, too
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    f = m.Straight(ae)
    f.theory = (m.UD, m.MU, m.KAPPA)
    m.theory(f)
    return f


def test_published_structure():
    """Frequencies that MSC Nastran prints for HA145B; bending and torsion separate about the 35 % axis."""
    nastran = [12.79753, 22.32145, 45.74440, 73.50424, 93.49916]
    assert np.allclose(d.modes()[:5], nastran, rtol=1e-4)
    diag = np.sqrt(np.diag(d.C))
    assert np.abs(d.C[:5, 5:] / np.outer(diag[:5], diag[5:])).max() < 1e-3


def test_static_divergence_becomes_an_oscillation(ae):
    held = bw.instabilities(ae, np.array([1650.0, 1690.0, 1730.0]), k_plunge=1e6 * bw.K_WING)
    assert len(held) == 1 and held[0][1] < 1e-3 and np.isclose(held[0][0], 1715.0, atol=0.5)
    free = bw.instabilities(ae, np.array([1900.0, 1950.0, 2050.0]))
    assert len(free) == 1 and np.allclose(free[0], (1996.7, 9.12), rtol=1e-3)


def test_birth_from_two_real_roots(straight):
    """s^2 - mu (U - U_D) s + kappa eps = 0: two real roots merge at -w, cross the axis at +- i w, separate at +w, with w = sqrt(kappa eps)."""
    UD, mu, kappa = straight.theory
    eps = 1e-4  # the theory is the limit of a heavy fuselage: its error falls with sqrt(eps)
    w = np.sqrt(kappa * eps)
    slow = lambda x: (lambda l: l[np.argsort(abs(l))[:2]])(straight.roots(UD + x * 2 * w / mu, eps))
    for x in (-1.3, -0.5, 0.0, 0.5, 1.3):
        s = np.sort_complex(slow(x))
        expected = np.sort_complex(np.roots([1, -2 * x * w, w**2]))
        assert np.allclose(s, expected, atol=0.06 * w), (x, s, expected)
        assert (abs(s.imag).max() > 1e-6) == (abs(x) < 1)


def test_modes_exchange_beside_the_double_root(straight):
    """Followed over the airspeed, the slow pair becomes unstable with a heavier fuselage and the wing bending mode with a lighter one."""
    U = np.arange(1150.0, 2150.0, 1.0)
    for mass, slow_diverges in ((1.4, True), (0.85, False)):
        l = straight.roots(U[0], 1 / mass)
        slow, bend = (straight.follow(l[np.argmin(abs(l - s))], U, 1 / mass) for s in (-5.3 + 1.8j, -5.0 + 15.3j))
        assert (slow[-1].real > 0) == slow_diverges and (bend[-1].real > 0) != slow_diverges


def test_plunge_spring_scales_the_growth_of_divergence(ae):
    """A spring leaves the speed of static divergence alone and multiplies its growth rate by k/(k + k_ref)."""

    def growth(U, k):
        l = bw.roots(ae, U, k_plunge=k)
        l = l[abs(l.imag) < 1e-9].real
        return l[np.argmin(abs(l))]

    slope = lambda k: growth(1715.5, k) - growth(1714.5, k)
    K, held = bw.SUPPORT["k_plunge"], slope(1e5 * bw.SUPPORT["k_plunge"])
    for ratio in (0.1, 1.0, 10.0):
        assert growth(1714.9, ratio * K) < 0 < growth(1715.1, ratio * K)
        assert np.isclose(slope(ratio * K) / held, ratio / (1 + ratio), rtol=2e-3)


def test_plunge_damper_turns_the_oscillation_into_a_creep(ae):
    """Weak damper: dynamic divergence at a higher airspeed than without.  Strong damper: static divergence, which falls to that of the held wing."""
    D = bw.SUPPORT["d_plunge"]
    weak = bw.instabilities(ae, np.array([2000.0, 2150.0]), d_plunge=0.25 * D)
    assert len(weak) == 1 and weak[0][0] > 2050 and weak[0][1] > 5
    speeds = [bw.instabilities(ae, np.arange(1690.0, 2300.0, 60.0), d_plunge=x * D) for x in (1.5, 4.0, 1000.0)]
    assert all(len(s) == 1 and s[0][1] < 1e-6 for s in speeds)
    assert speeds[0][0][0] > speeds[1][0][0] > speeds[2][0][0] and np.isclose(speeds[2][0][0], 1715.0, atol=1.0)


def test_airfoil_of_edwards_and_wieseman():
    """Table I with exact air loads.  Held: to the printed digits; free: eq. (6) as printed gives up to 1.3 % less.  Heavy fuselage: flutter becomes that of the held airfoil, dynamic divergence static."""
    for (cg, state), (uf, wf, ud, wd) in af.TABLE.items():
        x = af.CG[cg]
        assert np.allclose(af.onset((uf, wf), float(state == "free"), x), (uf, wf), rtol=1e-3 if state == "held" else 1.4e-2)
        if state == "free":
            assert np.allclose(af.onset((ud, wd), 1.0, x), (ud, wd), rtol=1.4e-2)
            assert np.allclose(af.onset((uf, wf), 1e-2, x), af.onset(af.TABLE[(cg, "held")][:2], 0.0, x), rtol=1e-3)
            assert np.isclose(af.onset((af.STATIC, 0.064), 1e-2, x)[0], af.STATIC, rtol=2e-3)


def test_pk_method_is_right_at_the_onset_only():
    """Airfoil, c.g. at 37 %: the p-k method crosses at the exact speed, but with the bending mode, which with exact loads is damped out."""
    x, U = af.CG[37], np.arange(5.0, 240.0, 1.0)
    pk, exact = af.follow_pk(-0.2 + 14j, U, 1.0, x), af.follow(-0.2 + 14j, U, 1.0, x)
    k = np.flatnonzero((pk.real[:-1] < 0) & (pk.real[1:] >= 0))
    assert k.size == 1 and np.isclose(np.interp(0, pk.real[k[0] : k[0] + 2], U[k[0] : k[0] + 2]), af.onset((232.9, 7.29), 1.0, x)[0], atol=0.1)
    assert abs(pk[60] - exact[60]) < 0.05 and exact[-1].real < -10


def test_aileron_control():
    """Thin-airfoil flap; the law of ``control.py`` removes flutter and dynamic divergence; rate signals alone cannot remove static divergence of the held wing."""
    from moyra.multibody.aero import flap_coefficients

    for name in ("control", "plots"):  # other examples have modules of the same names
        sys.modules.pop(name, None)
    sys.path.insert(0, str(HERE))
    import control as c

    np.testing.assert_allclose(flap_coefficients(0.25), (0.6090, -0.6495), atol=1e-4)  # Theodorsen T10/pi, -(T4 + T10)/2 with the hinge at half a semichord
    np.testing.assert_allclose(flap_coefficients(1.0), (1.0, 0.0), atol=1e-12)  # the whole airfoil turns
    w = c.Wing()
    X = 1e-3 * np.random.default_rng(0).standard_normal(w.ae.nX)
    zero = [np.zeros(w.N), np.zeros(w.N)]
    np.testing.assert_array_equal(w.ae.rhs(X, U_inf=300.0), w.ae.rhs(X, U_inf=300.0, flap=zero))
    U = np.arange(1000.0, 2201.0, 50.0)
    for mass, onset, limit in ((1.0, 1133, 2082), (10.0, 1492, 1879), (np.inf, 1574, 1836)):
        assert abs(c.first_unstable(U, w.roots(U, mass, 0 * c.LAW)) - onset) < 20
        assert abs(c.first_unstable(U, w.roots(U, mass)) - limit) < 35  # steep: straight line between coarse steps
    F, G, H = w.loop(np.array([1650.0, 1800.0]), np.inf)
    det = [np.linalg.slogdet(-(F - np.einsum("ki,j->kij", G, np.array(g) @ H))) for g in ((0, 0, 0, 0), (0, 0.02, 0, 0.01), (-1.0, 0, 0, 0))]
    np.testing.assert_allclose(det[0].logabsdet, det[1].logabsdet, rtol=1e-9)  # steady state unchanged by rates ...
    assert list(det[0].sign) == list(det[1].sign) == [1, -1]  # ... one positive real root above 1715 ft/s remains
    assert list(det[2].sign) == [1, 1]  # the twist signal removes it
