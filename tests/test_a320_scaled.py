"""A320neo-class wing scaled to a tunnel model (Examples/a320_scaled).  The aircraft data are not part of the repository: without data/a320.json and data/reduction the tests are
skipped."""
import pathlib
import sys

import numpy as np
import pytest

EXAMPLE = pathlib.Path(__file__).resolve().parents[1] / "Examples" / "a320_scaled"
sys.path.insert(0, str(EXAMPLE))
import a320  # noqa: E402

sys.path.remove(str(EXAMPLE))
pytestmark = pytest.mark.skipif(not all((EXAMPLE / "data" / f).exists() for f in ("a320.json", "reduction/rake_-25.json")), reason="aircraft data missing, see a320_data.m and a320_reduction.m")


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


def test_stiffness_out_of_the_nastran_decks():
    """Beam reduction of the decks (six unit loads) against the section data of the wing box from which the decks were written: every bay, all rakes."""
    deck, box = a320.Aircraft(), a320.Aircraft(stiffness="sections")
    first = deck.reduction[-25]
    i, j = first["ends"]["wing"]
    assert len(deck.reduction) == 14
    for rake, r in deck.reduction.items():
        d, X = r["raw"], r["X"]
        assert max(d["asym"]) < 1e-8 and max(np.abs(d[n]).max() for n in ("PsiF", "PsiC", "SCy", "SCz")) < 1e-8  # reciprocal; no bending-torsion coupling, shear centre on the spar
        quarter = X[0, [i, j]] - 0.05 * np.array(deck.chord[:2])  # the spar is at 30 % of the chord; x aft, y to the left
        assert np.degrees(np.arctan2(quarter[1] - quarter[0], X[1, i] - X[1, j])) == pytest.approx(-25.0, abs=0.02)  # quarter chord swept 25 deg forward
        tip = deck.rake(np, float(rake), deck.L)  # length and direction of the wingtip of the model
        assert np.hypot(*(X[:2, -1] - X[:2, j])) == pytest.approx(tip["L_f"], rel=1e-5) and (X[0, -1] - X[0, j]) / (X[1, j] - X[1, -1]) == pytest.approx(np.tan(-tip["Sweep_f"]), abs=1e-5)
        for n in ("EIflap", "EIchord", "GJ"):
            assert np.allclose(d[n][:j], first["raw"][n][:j], rtol=1e-6)  # the inner wing does not depend on the rake
    at = (-(first["X"][1, i + 1 : j + 1] + first["X"][1, i:j]) / 2 - deck.y0) / (deck.y1 - deck.y0)
    for n, key in (("EIx", "EIflap"), ("EIz", "EIchord"), ("GJ", "GJ")):
        assert np.allclose(first["raw"][key][i:j], [box.beam[n](x) for x in at], rtol=6e-3)
        assert first["connector"][n] > 0
    for k in ("k_roll", "k_pitch"):
        assert deck.connector[k] == pytest.approx(box.connector[k], rel=1e-3)


def test_solid_bar_as_spar():
    """Rectangle with given bending and torsional stiffness, and its size at the hinge of the iso-Froude model."""
    sys.path.insert(0, str(EXAMPLE))
    import spar

    sys.path.remove(str(EXAMPLE))
    assert spar.torsion(1.0, 1.0) == pytest.approx(0.1406, abs=1e-4) and spar.torsion(2.0, 1.0) == pytest.approx(2 * 0.2287, abs=2e-4)  # Timoshenko's table
    rows = {law: spar.stations(a320.Aircraft(), law) for law in ("froude", "frequency")}
    for (_, _, c, t, EI, GJ, _, _), slow in zip(rows["froude"], rows["frequency"]):
        b, h = spar.bar(EI, GJ)
        assert (spar.E * b * h**3 / 12, spar.G * spar.torsion(b, h)) == pytest.approx((EI, GJ)) and h < 0.75 * c * t  # fits into the aerofoil
        assert spar.bar(*slow[4:6]) == pytest.approx((b * (1.2 / 22.5) ** 0.25, h * (1.2 / 22.5) ** 0.25))
    S, a = a320.factors("froude")["stiffness"], a320.Aircraft()
    for x in np.linspace(0, 1, 11):  # the straight-tapered bar comes close to both stiffnesses everywhere
        b, h = spar.straight(x)
        assert (spar.E * b * h**3 / 12, spar.G * spar.torsion(b, h)) == pytest.approx((S * a.beam["EIx"](x), S * a.beam["GJ"](x)), rel=0.09)
    p = spar.panels(a320.Aircraft())
    assert sum(q["demanded"] for q in p[:8]) == pytest.approx(2.72, abs=0.01) and sum(q["demanded"] for q in p[8:]) == pytest.approx(0.0965, rel=0.02)
    assert min(q["room"] for q in p) > 7.9e-3  # head and plastic 2.9 mm, thread 4 mm, skin 1 mm
    assert spar.bar(*rows["froude"][4][4:6]) == pytest.approx((3.74e-3, 7.18e-3), rel=5e-3)


def test_clamped_pads_fit():
    """Both printed halves of every pad, screws and nuts lie inside the aerofoil, 0.8 mm of skin included; the pin does not meet the screws."""
    sys.path.insert(0, str(EXAMPLE))
    import assembly
    import spar

    sys.path.remove(str(EXAMPLE))
    a = a320.Aircraft()
    for j, p in enumerate(spar.panels(a)[:8]):
        c, half = assembly.clamp(j), assembly.Shell(p, a.sweep).half
        for part in ("upper", "lower"):
            assert np.all(np.abs(c[part][:, 1]) <= half(c[part][:, 0]) - assembly.SKIN)
        end = assembly.SCREWS[j] - half(c["x"])  # of the screw, above half height
        assert assembly.UPPER - 0.25 * assembly.NUT[0] < end < half(c["x"]) - assembly.SKIN
        assert c["pin"] / 2 < c["x"] - 1.7 and c["pin"] / 2 > c["bar"][0, 0] + 2


def test_hinge_fits_into_the_wing():
    """Fork, bar and knuckles of the hinge lie far enough below the surface for a skin of 0.8 mm (knuckles, without skin: 0.7 mm); the lower plate holds four threads."""
    sys.path.insert(0, str(EXAMPLE))
    import hinge

    sys.path.remove(str(EXAMPLE))
    assert hinge.clearance(hinge.plate(), hinge.TOP) > 0.8 and hinge.clearance([(p, -y) for f in hinge.FORK for p in f for y in (0.0, hinge.BODY[0])], hinge.KNUCKLE) > 0.7
    assert np.linalg.norm(hinge.INWARD) == pytest.approx(1.0) and np.degrees(np.arccos(-hinge.INWARD[1])) == pytest.approx(25.43 + 10.0, abs=0.05)
    fork, tip = hinge.weights()
    assert fork < 78.0 and tip < 10.0


def test_bar_with_pockets_has_all_stiffnesses():
    """Torsion constant against the series solutions; all three stiffnesses of the fitted bar within 2 % of the scaled aircraft, also between the stations; next to the hinge softer by the wanted factors; the rails stay inside of the wing."""
    sys.path.insert(0, str(EXAMPLE))
    import h_bar
    import hinge  # noqa: F401, used by h_bar.clearance

    sys.path.remove(str(EXAMPLE))
    assert h_bar.torsion(10, 10, 2.5, 9.99999) == pytest.approx(1405.8, rel=1e-3) and h_bar.torsion(20, 10, 5, 9.99999) == pytest.approx(4573.6, rel=1e-3)
    assert max(h_bar.errors(lambda x: h_bar.section(x, h_bar.fit(False)))) < 2.0
    final = h_bar.fit()
    np.testing.assert_allclose(h_bar.of(h_bar.section(0.875, final)) / h_bar.demanded(0.875), h_bar.SOFTER[1], rtol=0.02)
    assert h_bar.clearance(final)[0] > 0.8


def test_wing_from_onshape():
    """Branch B2: with ballast the inner wing has the mass of the scaled aircraft without engine and gear, balanced on the spar except for the last panel; spar within 7 % of the scaled stiffness."""
    sys.path.insert(0, str(EXAMPLE))
    import b2_model as b
    import h_bar

    sys.path.remove(str(EXAMPLE))
    if not (EXAMPLE / "data" / "b2_cad.txt").exists():
        pytest.skip("masses of the CAD are not in the repository")
    bodies, _ = b.inner()
    for j, (y0, y1) in enumerate(b.ENDS, 1):
        m, c, inertia = bodies[f"p{j}"][1]
        bar = np.mean([b.bar_mass(y / b.HINGE_Y) for y in np.linspace(y0, y1 + 3, 20)]) * (y1 + 3 - y0) / np.cos(b.SWEEP)
        assert m + bar == pytest.approx(b.wanted(y0 if j > 1 else 0.0, y1 + 3), rel=1e-6)
        assert abs((c[:2] - np.array([np.tan(b.SWEEP) * (y0 + y1) / 2, (y0 + y1) / 2])) @ b.AFT) < (1.0 if j < 9 else 5.0)  # mm; panel 9 has too little ballast to be balanced
        assert (np.linalg.eigvalsh(inertia) > 0).all()
    k0 = b.K * b.A.y0
    for y in (200.0, 400.0, 600.0, 800.0):
        np.testing.assert_allclose(b.bar_stiffness(y / b.HINGE_Y)[:2], h_bar.demanded((y - k0) / (960.0 - k0))[:2], rtol=0.07)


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
