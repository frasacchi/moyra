"""Tunnel wing of the CAD with adjustable rake (Examples/cad_wing).  The note with the CAD data is not part of the repository: without data/handover.md the tests are skipped."""
import pathlib
import sys

import numpy as np
import pytest

EXAMPLE = pathlib.Path(__file__).resolve().parents[1] / "Examples" / "cad_wing"
sys.path.insert(0, str(EXAMPLE))
import cad_wing  # noqa: E402

sys.path.remove(str(EXAMPLE))
pytestmark = pytest.mark.skipif(not (EXAMPLE / "data" / "handover.md").exists(), reason="note about the CAD missing")


@pytest.fixture(scope="module", params=["free", "locked"])
def w(request):
    return cad_wing.Wing(request.param == "locked")


def test_masses_of_the_note():
    """Totals of the note from its single parts; the wingtip turned about the pivot at all eleven settings of the joint."""
    cad = cad_wing.Cad()
    fixed = [n for n in cad.parts if n.startswith(("Panel", "Cover")) or n in ("Inner Spar cut", "Aileron", "Hinge Panel", "Hinge Cover", "Inner Hinge")]
    m, X, I = cad.together(*(cad.parts[n] for n in fixed))
    assert m == pytest.approx(1.35245, abs=2e-5) and np.allclose(X, [-0.1911, 0.4361, 0.0002], atol=1e-4) and I[0, 0] == pytest.approx(0.102479936, rel=1e-3)
    wing = cad_wing.Wing(False, n_theta=2, n_psi=1, n_phi=1, n_wing=2, n_tip=1, zeta=0)
    for chi, (m, X, _, about) in cad.tips.items():
        q = wing.about_hinge(chi)
        assert q[0] == pytest.approx(m, rel=6e-3) and q[2] == pytest.approx(about, rel=5e-3)


def test_against_nastran(w):
    """Doublet lattice (nastran_cad.py), without weight: divergence within 2 %, onset of flutter within 3 %, its end within 5 %."""
    U = np.arange(8.0, 35.0, 0.1)
    for rake, ref in ((-35.0, (20.8, 10.0, 27.4, 32.9)), (-10.0, (20.1, 10.4, 27.2, 28.5))):
        ev = cad_wing.events(U, w.set(rake=rake).roots(U))
        static = next(u for u, f, s in ev if f < 1e-3 and s > 0)
        if w.locked:
            assert static == pytest.approx(ref[0], rel=0.02) and len(ev) == 1
        else:
            on, off = (next(u for u, f, s in ev if f > 0.5 and s == d) for d in (1, -1))
            assert static == pytest.approx(ref[2], rel=0.02) and on == pytest.approx(ref[1], rel=0.03) and off == pytest.approx(ref[3], rel=0.05)
