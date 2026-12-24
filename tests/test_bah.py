"""BAH wing on a free fuselage (Examples/bah_wing): published structure, and how dynamic divergence is born."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).parents[1] / "Examples" / "bah_wing"
sys.path.insert(0, str(HERE))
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
