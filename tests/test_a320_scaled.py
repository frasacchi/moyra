"""A320neo-class wing scaled to a tunnel model (Examples/a320_scaled).  The aircraft data are not part of the repository: without data/a320.json the tests are skipped."""
import pathlib
import sys

import numpy as np
import pytest

EXAMPLE = pathlib.Path(__file__).resolve().parents[1] / "Examples" / "a320_scaled"
sys.path.insert(0, str(EXAMPLE))
import a320  # noqa: E402

sys.path.remove(str(EXAMPLE))
pytestmark = pytest.mark.skipif(not (EXAMPLE / "data" / "a320.json").exists(), reason="aircraft data missing, see a320_data.m")


@pytest.fixture(scope="module", params=["free", "locked"])
def w(request):
    return a320.Wing(request.param == "locked")


def test_scale_factors_of_gu():
    """Table 2 of AIAA 2024-0618: length factor 0.1, density ratio 3.29."""

    class Jet:
        semispan, rho = 10.0, 1.0

    f, q = (a320.factors(law, span=1.0, rho=3.29, aircraft=Jet) for law in ("froude", "frequency"))
    assert (f["speed"], f["mass"], f["stiffness"], f["gravity"]) == pytest.approx((0.1**0.5, 3.29e-3, 3.29e-5, 1.0))
    assert (q["speed"], q["mass"], q["stiffness"], q["gravity"], q["frequency"]) == pytest.approx((0.1, 3.29e-3, 3.29e-6, 0.1, 1.0))


def test_mass_and_wingtip_over_the_rake():
    a = a320.Aircraft()
    x = (np.arange(1000) + 0.5) / 1000
    inner = np.mean([a.rho_w(s) for s in x]) * a.L + sum(v[0] for v in a.lumps.values())
    assert inner + a.m_tip == pytest.approx(12978.1, rel=1e-3)  # wing with 20 % fuel, engine and landing gear in the model of the aircraft
    assert a.fit_error < 0.01
    for t in a.d["tips"]:  # end of the wingtip axis relative to the hinge
        r, d = a.rake(np, float(t["rake"]), a.L), np.ravel(t["d"])
        assert r["L_f"] == pytest.approx(np.hypot(*d[:2]), rel=1e-5) and np.tan(-r["Sweep_f"]) == pytest.approx(d[0] / abs(d[1]), abs=1e-5)


def test_both_models_repeat_the_aircraft(w):
    """Loaded steady state and eigenvalues of the exact, nonlinear model: the same shape, frequencies in the ratio of the scale factors."""
    ae, V, base = w.ae, 170.0, None
    for law, gravity in (("full", "scaled"), ("froude", "tunnel"), ("frequency", "scaled")):
        w.set(law, gravity=gravity, Aoa=a320.AOA, rake=10.0)
        U = V * w.factor["speed"]
        X = np.zeros(ae.nX)
        for u in (0.4, 0.7, 1.0):
            X = ae.equilibrium(X, U_inf=u * U, max_step=0.15)
        lam = np.linalg.eigvals(ae.jacobian(X, U_inf=U)) / w.factor["frequency"]
        lam = lam[np.abs(lam) < 60.0]
        now = X[: ae.nz], lam[np.lexsort((lam.imag.round(6), lam.real.round(6)))]
        if base is not None:
            assert np.allclose(now[0], base[0], atol=1e-8) and np.allclose(now[1], base[1], rtol=1e-6, atol=1e-5)
        base = base or now


def test_against_nastran(w):
    """Aircraft at Mach 0 without load; doublet lattice with plate splines (nastran_a320.m): divergence within 4 %, onset of flutter within 5 %."""
    U = np.arange(60.0, 420.0, 1.0)
    for rake, static, flutter in ((-60, 271.3, 0), (-25, 228.8, 0), (15, 314.8, 0), (60, 357.9, 0)) if w.locked else ((-60, 354.7, 142.9), (-25, 350.0, 132.4), (15, 348.6, 0), (60, 353.3, 186.0)):
        w.set("full", rake=float(rake))
        ev = a320.events(U, w.roots(U))
        assert next(u for u, f, s in ev if f < 1e-3 and s > 0) == pytest.approx(static, rel=0.04)
        onset = [u for u, f, s in ev if 0.5 < f < 1.6 and s > 0]
        assert onset[:1] == ([pytest.approx(flutter, rel=0.05)] if flutter else [])
