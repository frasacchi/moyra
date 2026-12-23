"""Dynamic divergence of a half wing with a free fuselage (Examples/dynamic_divergence): published airfoil, independent wing model, moyra."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "Examples" / "dynamic_divergence"))
import airfoil_reference as ref  # noqa: E402
import divergence_wing as dw  # noqa: E402

FT = ref.FT


@pytest.mark.parametrize("case", list(ref.TABLE))
def test_airfoil_matches_edwards_and_wieseman(case):
    paper, r = ref.TABLE[case], ref.characteristics(*case)
    assert np.allclose([r[0] / FT, r[1], r[2] / FT, r[3]], paper, rtol=0.014, atol=0.05)
    if case in ref.FIGURE:
        assert np.allclose([r[0] / FT, r[2] / FT], ref.FIGURE[case], atol=0.15)


@pytest.fixture(scope="module", params=[37, 45])
def wing(request):
    return request.param, dw.half_wing(request.param, induced=False, n_psi=0)  # chordwise bending does not enter the linear problem


def test_static_divergence_of_the_held_wing_equals_the_formula(wing):
    _, ae = wing
    static = [u for u, w in dw.instabilities(ae, np.array([210.0, 225.0]) * FT, k_plunge=1e9, k_pitch=1e7 * ae.torsion) if w < 1e-3]
    assert np.isclose(static[0], ref.static_divergence(), rtol=5e-4)


def test_dynamic_divergence_equals_assumed_modes(wing):
    """The same linear problem solved without moyra: cantilever modes, strip theory, determinant of the flutter equation."""
    cg, ae = wing
    C_s, ae.C_s = ae.C_s, 0 * ae.C_s  # the reference has no structural damping
    try:
        U, w = min(dw.instabilities(ae, np.array([215.0, 235.0, 255.0]) * FT), key=lambda r: r[1])
    finally:
        ae.C_s = C_s
    Ur, wr = ref.boundary(lambda s, U: ref.wing_matrix(s, U, cg, dw.SPAN, bending=5, torsion=5), U, w)
    assert np.isclose(U, Ur, rtol=1e-3) and np.isclose(w, wr, rtol=3e-3)


def test_deflected_wing_needs_enough_chordwise_functions():
    """Beyond divergence the wing bends and twists: without curvature about its normal it turns with psi' = theta' tan(phi)/cos(theta).  One function cannot follow, and the static branch goes the wrong way."""
    speed = {}
    for n in (1, 3, 4):
        ae = dw.half_wing(37, induced=False, strips=6, n_theta=4, n_phi=3, n_psi=n, n_s=10)
        speed[n] = dw.deflected(ae, 6.0)[1]
    assert speed[1] > 1.05 * ref.static_divergence()
    assert speed[3] < ref.static_divergence() and np.isclose(speed[3], speed[4], rtol=2e-3)


def test_heavy_fuselage_turns_dynamic_into_static_divergence(wing):
    cg, ae = wing
    if cg != 37:
        pytest.skip("one centre of gravity is enough")
    m = dw.MASS * dw.SPAN
    r = [dw.instabilities(ae, np.array([210.0, 230.0, 252.0]) * FT, m_b=k * m)[0] for k in (1, 8, 64)]
    assert r[0][0] > r[1][0] > r[2][0] > ref.static_divergence() and r[0][1] > r[1][1] > r[2][1]
    assert np.isclose(r[2][0], ref.static_divergence(), rtol=0.01)
