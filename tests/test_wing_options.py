"""Options of ffwt_aeroelastic for swept wings with raked wingtips: bound vortices, flexible wingtip, connector, linked parameters."""
import numpy as np
import pytest

from moyra.multibody.aero import ffwt_aeroelastic

WING = dict(n_theta=3, n_psi=1, n_phi=2, n_s=6)


def rigid(ae, **over):
    """Strip loads of the undeformed wing in steady flow."""
    X = np.zeros(ae.nX)
    N, nz = ae.aero.N, ae.nz
    a = np.arange(2 * nz, ae.nX)
    A = ae.jacobian(X, **over)[np.ix_(a, a)]
    X[a] = np.linalg.solve(A, -ae.rhs(X, **over)[a])  # linear in the aerodynamic states
    assert N * 3 == a.size
    return ae.loads(X, **over)


@pytest.fixture(scope="module")
def swept():
    ae = ffwt_aeroelastic(2, 2, bound=True, locked=True, **WING)
    s = np.radians(45.0)
    ae.set_values(L_w=0.25 / np.cos(s), L_f=0.25 / np.cos(s), c_root=0.2, c_hinge=0.2, c_tip=0.2, Sweep_w=-s, Sweep_f=-s, U_inf=10.0, a_inf=1e6, g=0.0, EIx_w=1e9, GJ_w=1e9, EIz_w=1e9)
    return ae


def test_bound_vortices_give_the_textbook_lift_of_a_swept_wing(swept):
    """Bertin & Smith, Aerodynamics for Engineers, example with aspect ratio 5, 45 deg sweep, no taper, four horseshoe vortices per half wing: C_L = 3.443 alpha."""
    a = 1e-4
    k = rigid(swept, Aoa=a)
    q = 0.5 * 1.225 * 100.0
    assert k["F"].sum() / (q * 0.5 * 0.2 * a) == pytest.approx(3.443, abs=0.01)


def test_flexible_wingtip_reduces_to_the_rigid_one():
    """A very stiff wingtip beam has the frequencies of the rigid wingtip with the same mass, centre of mass and inertia; a flexible one lowers them."""
    m, L = 0.3, 0.4
    common = dict(L_w=1.0, L_f=L, rho_w=1.0, EIx_w=20.0, GJ_w=10.0, EIz_w=200.0, Irot_w=(1e-3, 2e-3, 2e-3), Sweep_w=0.2, Sweep_f=-0.3, Lambda=0.2, g=0.0)
    body = ffwt_aeroelastic(3, 2, **WING)
    body.set_values(m_f=m, X_f=(0, L / 2, 0), I_f=(m * L**2 / 12 + 1e-3 * L, 2e-3 * L, m * L**2 / 12 + 2e-3 * L, 0, 0, 0), **common)
    beam = ffwt_aeroelastic(3, 2, tip=(2, 1, 1), tip_n_s=5, **WING)
    beam.set_values(rho_f=m / L, Irot_f=(1e-3, 2e-3, 2e-3), EIx_f=1e7, GJ_f=1e7, EIz_f=1e7, **common)
    f = body.wind_off_modes(weightless=True)[0]
    g = beam.wind_off_modes(weightless=True)[0]
    assert g[: f.size] == pytest.approx(f, rel=1e-4, abs=1e-3)
    beam.set_values(EIx_f=2.0, GJ_f=1.0)
    assert (beam.wind_off_modes(weightless=True)[0][1:4] < f[1:4] + 1e-6).all()


def test_connector_and_link():
    """Unswept connector: rotation and deflection of the wing root under a force at the hinge as for a beam.  Linked parameter: one number that changes several others, exactly differentiated."""
    ae = ffwt_aeroelastic(3, 2, connector=True, bound=True, locked=True, masses={"end": 1.0}, **WING)
    Lc, EI, GJ, L, s = 0.3, 50.0, 30.0, 1.0, 0.4
    ae.set_values(L_c=Lc, k_roll=EI / Lc, k_pitch=GJ / Lc, L_w=L, Sweep_w=s, Sweep_f=s, L_f=0.3, m_b=1e-3, I_b=(1e-3,) * 3 + (0,) * 3, m_f=1e-3, I_f=(1e-5,) * 3 + (0,) * 3, rho_w=1e-3, EIx_w=1e7,
                  GJ_w=1e7, EIz_w=1e7, rho_inf=1e-9, g=1.0)
    d = []
    for m in (0.0, 1e-3):
        ae.set_values(m_end=m)
        X = ae.equilibrium(U_inf=10.0)
        d.append(X[ae.system.index("pitch") : ae.system.index("pitch") + 2])
    turn = (d[1] - d[0]) / 1e-3  # per newton, downwards
    x, y = -np.sin(s) * L, np.cos(s) * L  # force point relative to the wing root: ahead of it
    assert abs(turn[0]) == pytest.approx(abs(x) * Lc / GJ, rel=1e-3)
    assert abs(turn[1]) == pytest.approx((y + Lc / 2) * Lc / EI, rel=1e-3)

    ae.system.link("size", 0.3, lambda xp, v, Lw: dict(L_f=v * Lw, Sweep_f=xp.sin(v), I_f=[v * 1e-5, v * 1e-5, v * 1e-5, 0 * v, 0 * v, 0 * v]), uses=("L_w",))
    assert ae.p.L_f.value == pytest.approx(0.3) and ae.p.Sweep_f.value == pytest.approx(np.sin(0.3))
    ae.set_values(L_w=2.0, size=0.5)
    assert ae.p.L_f.value == pytest.approx(1.0) and ae.p.I_f.value[0] == pytest.approx(5e-6)
    X = 1e-2 * np.random.default_rng(1).standard_normal(ae.nX)
    exact = ae.rhs(X[:, None] + 0j, size=np.array([0.5 + 1e-30j]))[:, 0].imag / 1e-30
    slope = (ae.rhs(X, size=0.5 + 1e-5) - ae.rhs(X, size=0.5 - 1e-5)) / 2e-5
    assert np.allclose(exact, slope, rtol=1e-5, atol=1e-5 * abs(slope).max())
    direct = ae.rhs(X)
    ae.system.links.clear()
    assert np.array_equal(direct, ae.rhs(X))  # the stored values are those of the link
    with pytest.raises(ValueError):
        ae.system.link("L_w", 1.0, lambda xp, v: {})
