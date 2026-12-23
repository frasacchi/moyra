"""Section offsets, spanwise variation and lumped masses of the symbolic beam, minimal states, the unsteady lifting line
(moyra.multibody.aero) and the tunnel model used for the continuation example."""
import pathlib
import subprocess
import sys

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import hankel2
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "Examples" / "coco_ffwt"))
import tunnel_ffwt  # noqa: E402
from matlab_roundtrip_check import find_matlab  # noqa: E402
from moyra.beam import section as S  # noqa: E402
from moyra.beam.shapes import shape_set  # noqa: E402
from moyra.multibody import SymbolicBeam, SymbolicMultibodySystem, ffwt_system  # noqa: E402
from moyra.multibody.aero import M_I, N_I, PHI_0, AeroelasticSystem, ffwt_aeroelastic, graded_strips, influence_matrix, wing_lifting_line  # noqa: E402
from moyra.multibody.visual import animate  # noqa: E402

# ---------------------------------------------------------------------- non-uniform beam
L = 1.3
RHO, EIX, EIZ, GJ = (lambda x: 1.2 - 0.7 * x), (lambda x: 20 - 9 * x), (lambda x: 50 - 30 * x**2), (lambda x: 12 - 5 * x)
IROT = [lambda x: 1e-3 * (1 - 0.5 * x), lambda x: 2e-3 * (1 - 0.5 * x), lambda x: 3e-3 * (1 - 0.5 * x)]
XCG = [lambda x: 0.03 * (1 + x), lambda x: 0.0, lambda x: -0.01 * (1 + x)]
MASSES = {"b1": 0.55, "b2": 1.0}
LUMPED = dict(m_b1=0.3, X_b1=(-0.05, 0.01, 0.02), I_b1=(1e-3, 2e-3, 1.5e-3), m_b2=0.1, X_b2=(0.02, 0, 0.01), I_b2=(1e-4, 2e-4, 3e-4))


def _nonuniform(clamped=True, mirror=False):
    s = SymbolicMultibodySystem([SymbolicBeam("w", 3, 2, 2, n_s=14, clamped=clamped, mirror=mirror, distributed=True, cg=True, masses=MASSES)])
    s.set_values(L_w=L, **LUMPED, g_v=(0.2, 0.3, -1))
    s.set_distribution("w", rho=RHO, EIx=EIX, EIz=EIZ, GJ=GJ, Irot=IROT, Xcg=XCG)
    return s


def _kinetic_energy_brute_force(q, qd, phi, v, mirror, N=60):
    """Velocities of the centres of mass and angular velocities by finite differences of the positions and triads of the sections."""
    gauss = lambda n: tuple(a / 2 for a in np.polynomial.legendre.leggauss(n))
    (x, w), (z0, wz), h, sm = gauss(N), gauss(30), 1e-5, np.array([-1, 1, 1]) if mirror else np.ones(3)

    def pose(t, xi):
        ang = lambda s: np.stack([shape_set(n, s, 1.0)[0].T @ (q + t * qd)[o : o + n] for n, o in ((3, 0), (2, 3), (2, 5))])
        p = L * (S.ey_fn(*ang((z0 + 0.5) * xi)) @ (wz * xi))
        R = (Rotation.from_rotvec(t * v[3:6]) * Rotation.from_rotvec(phi)).as_matrix()
        return t * v[:3] + R @ p, R @ S.E_fn(*ang(np.array([xi])))[:, :, 0]

    def element(xi, m, d, I):
        (pp, Ep), (pm, Em), (_, E) = pose(h, xi), pose(-h, xi), pose(0, xi)
        W = E.T @ (Ep - Em) / (2 * h)
        om, vel = np.array([W[2, 1], W[0, 2], W[1, 0]]), (pp + Ep @ (sm * d) - pm - Em @ (sm * d)) / (2 * h)
        return 0.5 * m * vel @ vel + 0.5 * om @ (I * om)

    ev = lambda f, s: np.array([g(s) for g in f])
    T = sum(element(s, L * wi * RHO(s), ev(XCG, s), L * wi * ev(IROT, s)) for s, wi in zip(x + 0.5, w))
    return T + sum(element(xi, LUMPED[f"m_{k}"], np.array(LUMPED[f"X_{k}"]), np.array(LUMPED[f"I_{k}"])) for k, xi in MASSES.items())


@pytest.mark.parametrize("clamped, mirror", [(True, True), (False, False)])
def test_offset_and_distributed_mass(clamped, mirror):
    s = _nonuniform(clamped, mirror)
    rng = np.random.default_rng(0)
    q, qd = rng.normal(size=7) * 0.2, rng.normal(size=7)
    phi, v = (np.zeros(3), np.zeros(6)) if clamped else (rng.normal(size=3) * 0.5, rng.normal(size=6))
    U = np.r_[q, qd] if clamped else np.r_[0, 0, 0, phi, q, v, qd]
    T, M = s.compile([s.T, s.M])(U, s.parameter_vector())
    assert np.isclose(T[0, 0], _kinetic_energy_brute_force(q, qd, phi, v, mirror), rtol=1e-8)
    assert np.isclose(T[0, 0], 0.5 * U[s.n :] @ M @ U[s.n :], rtol=1e-12)


def test_nonuniform_beam_equations_follow_from_the_energies():
    """``f - Q`` equals Lagrange's equations of ``M`` and ``U``; the floating beam conserves energy in free flight with gravity."""
    s = _nonuniform()
    rng = np.random.default_rng(1)
    U, P, h = np.r_[rng.normal(size=7) * 0.2, rng.normal(size=7)], s.parameter_vector(), 1e-5
    fun, qd = s.compile([s.M, s.U]), U[7:]
    d = [[a - b for a, b in zip(fun(U + h * e, P), fun(U - h * e, P))] for e in np.eye(14)[:7]]
    dM, dV = np.array([a[0] for a in d]) / (2 * h), np.array([a[1][0, 0] for a in d]) / (2 * h)
    _, f, Q, *_ = s.evaluate(U)
    ref = np.einsum("kij,k,j->i", dM, qd, qd) - 0.5 * np.einsum("kij,i,j->k", dM, qd, qd) + dV
    assert np.allclose(f - Q, ref, atol=1e-8 * np.abs(ref).max())
    s = _nonuniform(clamped=False)
    U0 = np.r_[0, 0, 0, 0.1, -0.2, 0.3, U[:7] * 0.5, rng.normal(size=6), 0.5 * qd]
    sol = solve_ivp(s.numeric_rhs(), (0, 0.1), U0, method="DOP853", rtol=1e-10, atol=1e-12)
    E = [sum(e[0, 0] for e in s.compile([s.T, s.U])(u, P)) for u in (U0, sol.y[:, -1])]
    assert abs(E[1] - E[0]) < 1e-8 * abs(s.compile([s.T])(U0, P)[0][0, 0])


def test_minimal_states_reproduce_the_constrained_system():
    kw = dict(n_theta=3, n_psi=1, n_phi=1, n_s=8, offset=True, cg=True, sides=("R", "L"))
    full, small = ffwt_system(**kw), ffwt_system(**kw, minimal=True)
    for s in (full, small):
        s.set_values(L_w=1.0, EIx_w=10, GJ_w=20, EIz_w=30, Xcg_w=(0.02, 0, 0), m_f=0.3, X_f=(0.02, 0.15, 0.01), I_f=(2e-3, 1e-3, 3e-3, 1e-4, 0, 0),
                     X_h=(0.01, 0.03, 0.0), Lambda=-0.4, Sweep_w=0.3, Sweep_f=-0.2, Aoa=0.1, k_h=0.2, d_h=0.01)
    opt = dict(method="DOP853", rtol=1e-10, atol=1e-12)
    a, b = (solve_ivp(s.numeric_rhs(), (0, 0.2), s.initial_state(), **opt).y[:, -1] for s in (full, small))
    fold = [x[0, 0] for x in full.compile([full.funcs["get_fold_R"], full.funcs["get_fold_L"]])(a, full.parameter_vector())]
    assert small.n == 12 and abs(fold[0]) > 0.05
    assert np.allclose(b[[small.coordinates[k].start for k in "RL"]], fold, atol=1e-9)
    assert np.allclose(b[small.coordinates["wing_R"]], a[full.slices["wing_R"]], atol=1e-9)


# ---------------------------------------------------------------------- lifting line
def _rigid_wing(n, chord=0.25, induced=True):
    s = SymbolicMultibodySystem([SymbolicBeam("w", 1, n_s=4)], minimal=True)
    ae = AeroelasticSystem(s, wing_lifting_line(s, n, induced=induced))
    s.set_values(L_w=1.0, c_root=chord, c_tip=chord, a_inf=1e9, g=0, rho_w=1e6, EIx_w=1e9, U_inf=20)
    return ae


def test_static_lift_converges_to_glauert_solution():
    alpha, chord, cl = 1e-3, 0.25, []
    for n in (10, 20, 40):
        ae = _rigid_wing(n)
        ae.set_values(u_v=(1, 0, alpha))
        k = ae.terms(np.zeros((ae.nX, 1)))
        A = influence_matrix(k["ez"], k["Pm"], k["Pn"], k["u"])[0] @ ae.aero.D
        sig = k["cn"][0] * k["c"][0] / 2  # paper eq. 58
        G = np.linalg.solve(np.eye(n) - sig[:, None] * A, sig * 20 * alpha)
        cl.append(2 * G @ k["ds"][0] / (20 * chord) / alpha)
        lag = 20 / (chord / 2)
        a_eff = G / (sig * 20)
        X = np.r_[0, 0, a_eff / (lag * N_I[0]), a_eff / (lag * N_I[1]), G]
        assert np.abs(ae.rhs(X)[2:]).max() < 1e-5 * np.abs(G).max() * lag  # equilibrium of the unsteady states
    th, k = np.arange(1, 61) * np.pi / 120, np.arange(1, 121, 2)
    mu = chord * 2 * np.pi / 8
    A1 = np.linalg.solve(np.sin(np.outer(th, k)) * (k * mu + np.sin(th)[:, None]), mu * np.sin(th))[0]
    err = np.array(cl) / (np.pi * 2 / chord * A1) - 1
    assert 0 < err[2] < 0.008 and np.allclose(err[:-1] / err[1:], 2, atol=0.25)  # first order in the strip width


def test_lag_states_approximate_theodorsen():
    """Circulatory lift of the state equations against the exact ``C(k)``."""
    for k in (0.02, 0.08, 0.2, 0.5, 1.0):
        C = PHI_0 + (M_I * N_I / (1j * k + N_I)).sum()
        exact = hankel2(1, k) / (hankel2(1, k) + 1j * hankel2(0, k))
        assert abs(C - exact) < 0.025
    ae = _rigid_wing(1, induced=False)  # step of the angle of attack: Wagner function
    ae.set_values(u_v=(1, 0, 0.01))
    f = lambda t, x: ae.rhs(np.r_[0, 0, x])[2:]
    sol = solve_ivp(f, (0, 0.05), np.zeros(3), rtol=1e-9, atol=1e-13)
    s = 20 * 0.05 / 0.125
    a_eff = ae.loads(np.r_[0, 0, sol.y[:, -1]])["a_eff"][0] / np.arctan(0.01)
    assert np.isclose(a_eff, 1 - M_I @ np.exp(-N_I * s), atol=1e-6)


def test_two_half_wings_equal_one_with_its_image_and_loads_do_the_right_work():
    kw = dict(n_wing=4, n_tip=2, n_theta=2, n_psi=1, n_phi=1, n_s=6)
    val = dict(L_w=1.0, EIx_w=10, GJ_w=5, EIz_w=30, L_f=0.3, Lambda=-0.3, Sweep_w=-0.2, Sweep_f=0.1, Aoa=0.05, x_ea=0.35, U_inf=15, m_f=0.2, X_f=(0.01, 0.15, 0))
    one, two = ffwt_aeroelastic(**kw), ffwt_aeroelastic(**kw, sides=("R", "L"))
    one.set_values(**val), two.set_values(**val)
    rng = np.random.default_rng(2)
    z, zd, xa = rng.normal(size=5) * 0.15, rng.normal(size=5) * 0.5, rng.normal(size=18) * 0.05
    r1 = one.rhs(np.r_[z, zd, xa])
    sign = np.array([1, 1, -1, -1, 1])  # mirror image: chordwise bending and twist change sign
    xa2 = np.concatenate([np.tile(b, 2) for b in xa.reshape(3, 6)])
    c = two.system.coordinates
    order = np.r_[np.arange(c["wing_R"].start, c["wing_R"].stop), c["R"].start, np.arange(c["wing_L"].start, c["wing_L"].stop), c["L"].start]
    Z = np.zeros(20)
    Z[order], Z[10 + order] = np.r_[z, sign * z], np.r_[zd, sign * zd]
    r2 = two.rhs(np.r_[Z, xa2])
    assert np.allclose(r2[10 + order], np.r_[r1[5:10], sign * r1[5:10]], rtol=1e-9)
    assert np.allclose(r2[20:].reshape(3, 12)[:, :6], r1[10:].reshape(3, 6), rtol=1e-9)
    # power of the strip loads = generalised forces times body velocities; without flare the control points Pm are the 1/4-chord points of the
    # sections (with flare they are moved along the axis to keep their spacing regular)
    one.set_values(Lambda=0.0)
    k = one.terms(np.r_[z, zd, xa][:, None])
    v = one.system.compile([one.system.v])(np.r_[z, zd], one.system.parameter_vector())[0][:, 0]
    x, h = np.r_[z, zd], 1e-6
    aero = one.aero.outputs
    pos = one.system.compile([aero["Pm"], aero["ez"]])
    (Pp, _), (Pm, _), (_, ez) = (pos(np.r_[z + t * zd, zd], one.system.parameter_vector()) for t in (h, -h, 0))
    vn = ((Pp - Pm) / (2 * h) * ez).sum(0)  # normal velocity of the quarter-chord points
    c4 = (0.35 - 0.25) * k["c"][0]
    assert np.allclose(v @ k["QF"][0] + c4 * (v @ k["QM"][0]), vn, atol=1e-8)  # lift at the quarter chord: F at the axis and its moment
    assert np.allclose(v @ k["QM"][0], k["rate"][0], atol=1e-12)


def test_energy_balance_of_the_wing():
    """The energy changes by the work of the air loads and of the structural damping and by nothing else."""
    ae = ffwt_aeroelastic(3, 2, n_theta=2, n_psi=1, n_phi=1, n_s=6, cg=True, offset=True)
    ae.set_values(L_w=1.0, EIx_w=10, GJ_w=20, EIz_w=30, Xcg_w=(0.02, 0, 0), m_f=0.3, X_f=(0.02, 0.15, 0.01), I_f=(2e-3, 1e-3, 3e-3, 1e-4, 0, 0),
                  X_h=(0.01, 0.03, 0.0), Lambda=-0.4, Sweep_w=0.3, Sweep_f=-0.2, Aoa=0.1, k_h=0.2, U_inf=15)
    ae.set_modal_damping(0.02)
    rng = np.random.default_rng(4)
    X = rng.normal(size=(ae.nX, 5)) * np.r_[np.full(ae.nz, 0.2), np.full(ae.nz, 1.0), np.full(ae.nX - 2 * ae.nz, 0.05)][:, None]
    rate = ae.energy(X + 1e-30j * ae.rhs(X)).sum(0).imag / 1e-30
    air, damping = ae.power(X)
    assert air.shape == (5, 5) and np.all(damping < 0) and np.abs(air.sum(0)).min() > 1e-3
    assert np.allclose(rate, air.sum(0) + damping, rtol=1e-9, atol=1e-10)
    assert np.allclose(ae.energy(X[:, 0]), ae.energy(X)[:, 0]) and np.allclose(ae.power(X[:, 0])[0], air[:, 0])
    # without air and damping the energy stays constant during the motion
    ae.set_values(rho_inf=0.0)
    ae.C_s = 0 * ae.C_s
    Y = ae.simulate(X[:, 0], np.linspace(0, 0.3, 4), rtol=1e-7, atol=1e-9)
    T, U = ae.energy(Y)
    assert np.ptp(T) > 0.01 and np.ptp(T + U) < 1e-6 * np.ptp(T)


def test_goland_wing_flutter():
    """Strip theory: flutter of the Goland wing against an independent assumed-modes model with the same sectional aerodynamics."""
    span, c, m, Iea, EI, GJt, xea, xcg, rho = 6.096, 1.8288, 35.71, 8.64, 9.77e6, 0.987e6, 0.33, 0.43, 1.225
    off = (xcg - xea) * c
    s = SymbolicMultibodySystem([SymbolicBeam("w", 4, 0, 4, cg=True)], minimal=True)
    ae = AeroelasticSystem(s, wing_lifting_line(s, 12, induced=False))
    ae.set_values(L_w=span, rho_w=m, EIx_w=EI, GJ_w=GJt, EIz_w=1e8, Irot_w=(1e-3, Iea - m * off**2, 1e-3), Xcg_w=(off, 0, 0), c_root=c, c_tip=c,
                  x_ea=xea, a_inf=1e9, g=0, rho_inf=rho)
    assert np.allclose(ae.wind_off_modes()[0][:3], (7.66, 15.24, 38.80), rtol=4e-3)  # published values
    U, om, _ = ae.hopf("U_inf", 60, 220)
    # --- reference
    x, wg = np.polynomial.legendre.leggauss(60)
    y, wg, n = (x + 1) * span / 2, wg * span / 2, 10
    bl = np.array([1.8751040687, 4.6940911330, 7.8547574382, 10.9955407349, 14.1371683910])
    sg, z = ((np.cosh(bl) + np.cos(bl)) / (np.sinh(bl) + np.sin(bl)))[:, None], np.outer(bl, y / span)
    kt = (2 * np.arange(5) + 1) * np.pi / 2 / span
    O = np.zeros((5, 60))
    w, th = np.vstack([np.cosh(z) - np.cos(z) - sg * (np.sinh(z) - np.sin(z)), O]), np.vstack([O, np.sin(np.outer(kt, y))])
    w2 = np.vstack([(np.cosh(z) + np.cos(z) - sg * (np.sinh(z) + np.sin(z))) * (bl[:, None] / span) ** 2, O])
    t1 = np.vstack([O, kt[:, None] * np.cos(np.outer(kt, y))])
    dot = lambda a, b: (a * wg) @ b.T
    Mi = np.linalg.inv(m * dot(w, w) - m * off * (dot(w, th) + dot(th, w)) + Iea * dot(th, th))
    K, b = EI * dot(w2, w2) + GJt * dot(t1, t1), c / 2

    def jac(V):
        q, N = 0.5 * rho * V * V * c, 2 * n + 120
        J = np.zeros((N, N))
        J[:n, n : 2 * n] = np.eye(n)
        aq, av = th.T, -(w - (0.75 - xea) * c * th).T / V
        lift = (w + (xea - 0.25) * c * th) * wg
        J[n : 2 * n, :n] = Mi @ (q * 2 * np.pi * lift @ (PHI_0 * aq) - K)
        J[n : 2 * n, n : 2 * n] = Mi @ (q * lift @ (2 * np.pi * PHI_0 * av + np.pi * b / V * th.T) - (th * wg) @ (q * c * np.pi / 2 * b / V * th.T))
        for i in range(2):
            o = slice(2 * n + 60 * i, 2 * n + 60 * (i + 1))
            J[n : 2 * n, o] = Mi @ (q * 2 * np.pi * lift) * V / b * M_I[i] * N_I[i]
            J[o, :n], J[o, n : 2 * n], J[o, o] = aq, av, -V / b * N_I[i] * np.eye(60)
        return J

    def growth(V):
        lam = np.linalg.eigvals(jac(V))
        lam = lam[np.abs(lam.imag) > 1]
        return lam[np.argmax(lam.real)]

    lo, hi = 60.0, 220.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if growth(mid).real > 0 else (mid, hi)
    assert np.isclose(U, mid, rtol=2e-3) and np.isclose(om, abs(growth(mid).imag), rtol=2e-3)
    assert np.isclose(U, 137.2, rtol=0.025)  # published value; the difference is the neglected apparent mass


# ---------------------------------------------------------------------- mesh, beam axis in the chord, simulation, film
def test_strip_mesh_and_position_of_the_beam_axis():
    nodes = graded_strips(5, 4, 0.3)
    w = [np.diff(n) * scale for n, scale in zip(nodes, (1.0, 0.3))]
    assert np.allclose([n[-1] for n in nodes], 1) and (np.concatenate(w) > 0).all()
    assert np.isclose(w[0][-1] + (w[0][-1] - w[0][-2]) / 2, w[1][0] - (w[1][1] - w[1][0]) / 2)  # no jump at the hinge
    ae = ffwt_aeroelastic(*nodes, n_theta=2, n_psi=1, n_phi=1, n_s=6)
    val = dict(L_w=1.0, EIx_w=10, GJ_w=5, EIz_w=30, L_f=0.3, Lambda=-0.3, Sweep_w=-0.2, Sweep_f=-0.2, Aoa=0.05, x_ea=0.3, U_inf=15, m_f=0.2,
               X_f=(0.01, 0.15, 0), c_root=0.2, c_hinge=0.14, c_tip=0.122)
    ae.set_values(**val, k_ea=1.0)
    k = ae.terms(np.zeros((ae.nX, 1)))
    assert np.allclose(k["xle"], 0.3 * 0.2)  # leading edge parallel to the beam axis
    m = ae.mesh(np.zeros(ae.nX), Aoa=0.0)
    for name, part in (("LE", slice(0, 6)), ("TE", slice(0, 6)), ("LE", slice(5, 10)), ("TE", slice(5, 10))):  # straight edges
        x, y, _ = m[name][:, part]
        assert np.abs(np.polyval(np.polyfit(y, x, 1), y) - x).max() < 1e-12
    h = m["TE"][:, 5] - m["LE"][:, 5]
    assert np.isclose(np.arctan2(h[1], h[0]), -0.3)  # hinge line at the flare angle from the flow
    z = np.r_[0.1, 0.05, 0.02, 0.03]
    a, b = (ae.mesh(np.r_[z, fold, np.zeros(ae.nX - 5)]) for fold in (0.0, 0.7))
    moved = [np.abs(a[n] - b[n]).max(0) for n in ("LE", "TE", "EA")]
    assert max(d[:6].max() for d in moved) < 1e-12 and min(d[6:].min() for d in moved) > 1e-3  # folding leaves the hinge line in place
    # quarter-chord points: on the quarter-chord line, control points amid the filaments also next to the flared hinge line
    Pm, Pn = k["Pm"][0], k["Pn"][0]
    qc = np.polyfit(Pn[1], Pn[0], 1)
    assert np.abs(np.polyval(qc, Pn[1]) - Pn[0]).max() < 1e-12 and np.abs(np.polyval(qc, Pm[1]) - Pm[0]).max() < 1e-12
    chord = lambda n: np.cross(Pn[:, 5] - n["LE"][:, 5], n["TE"][:, 5] - n["LE"][:, 5])
    assert np.abs(chord(ae.mesh(np.zeros(ae.nX)))).max() < 1e-12  # their common point is on the hinge line
    assert np.allclose(np.diff(Pn[1, :6]) / np.diff(nodes[0]), np.ptp(Pn[1, :6])) and np.allclose(np.diff(Pn[1, 5:]) / np.diff(nodes[1]), np.ptp(Pn[1, 5:]))
    assert np.allclose(Pm[1], (Pn[1, 1:] + Pn[1, :-1]) / 2)
    # strip loads about the beam axis: moving the axis with the masses and the motion fixed only moves the moment
    ae.set_values(k_ea=0.0)
    assert np.allclose(ae.terms(np.zeros((ae.nX, 1)))["xle"][0], 0.3 * k["c"][0])


def test_simulation_grows_like_the_unstable_eigenvalue_and_film_is_written(tmp_path):
    ae = tunnel_ffwt.tunnel_model(3, 1, 1, 4, 3)
    over = dict(U_inf=22.0, Aoa=np.radians(8))
    X = ae.equilibrium(**over)
    lam, vec = np.linalg.eig(ae.jacobian(X, **over))
    i = np.argmax(np.where(lam.imag > 1, lam.real, -np.inf))
    v = vec[:, i] / vec[ae.nz - 1, i]
    t = np.linspace(0, 0.5, 26)
    Y = ae.simulate(X + 1e-3 * v.real, t, rtol=1e-6, atol=1e-9, **over) - X[:, None]
    exact = 1e-3 * (v[:, None] * np.exp(lam[i] * t)).real
    assert np.abs(Y - exact)[: ae.nz].max() < 1e-5
    from PIL import Image

    film = Image.open(animate(ae, t, X[:, None] + Y, str(tmp_path / "film.gif"), fps=8, speed=1.0, dpi=30, **over))
    assert film.n_frames == 5


# ---------------------------------------------------------------------- tunnel model
@pytest.fixture(scope="module")
def tunnel():
    return tunnel_ffwt.tunnel_model()


def test_tunnel_model_frequencies(tunnel):
    f = tunnel.wind_off_modes()[0]
    assert np.allclose(f[:5], tunnel_ffwt.TABLE3["free"][:5], rtol=0.07)  # hanging model, no tuning


def test_tunnel_model_flutter_points(tunnel):
    """Hopf points at 5 deg found by COCO (``Examples/coco_ffwt``), and the converged basis: two unstable windows."""
    X10 = tunnel.equilibrium(U_inf=10.0, Aoa=np.radians(5))
    assert np.abs(tunnel.rhs(X10, U_inf=10.0, Aoa=np.radians(5))).max() < 1e-8
    J = tunnel.jacobian(X10, U_inf=10.0, Aoa=np.radians(5))
    h, e = 1e-6, np.random.default_rng(0).normal(size=tunnel.nX)
    fd = (tunnel.rhs(X10 + h * e, U_inf=10.0, Aoa=np.radians(5)) - tunnel.rhs(X10 - h * e, U_inf=10.0, Aoa=np.radians(5))) / (2 * h)
    assert np.allclose(J @ e, fd, atol=1e-6 * np.abs(fd).max())
    U, om, _ = tunnel.hopf("U_inf", 15.0, 22.0, X10, Aoa=np.radians(5))
    assert np.isclose(U, 18.557, atol=0.01) and np.isclose(om / (2 * np.pi), 2.19, atol=0.01)
    assert abs(U - 19.7) < 1.5  # boundary of the paper's model (Fig. 12a)
    X = X10
    for U, f in ((30.658, 11.6), (35.415, 10.9), (36.082, 3.2), (43.949, 3.8)):  # the other Hopf points of COCO
        X = tunnel.equilibrium(X, U_inf=U, Aoa=np.radians(5))
        lam = np.linalg.eigvals(tunnel.jacobian(X, U_inf=U, Aoa=np.radians(5)))
        lam = lam[np.abs(lam.imag / (2 * np.pi) - f) < 0.2]
        assert np.abs(lam.real).min() < 1e-3


def test_static_divergence_of_the_forward_swept_tunnel_model(tunnel):
    """A real eigenvalue passes zero where COCO finds the branch point; beyond it the wing rests in a bent equilibrium."""
    over = dict(Aoa=0.0, Sweep_w=np.radians(20), Sweep_f=np.radians(20))

    def real(U):
        lam = np.linalg.eigvals(tunnel.jacobian(tunnel.equilibrium(U_inf=U, **over), U_inf=U, **over))
        return lam[np.abs(lam.imag) < 1e-6].real.max()

    assert real(31.55) < 0 < real(31.56)


def test_tunnel_model_scaling(tunnel):
    J = tunnel.jacobian(tunnel.equilibrium(U_inf=10.0, Aoa=np.radians(5)), U_inf=10.0, Aoa=np.radians(5))
    T = tunnel.scaling()
    assert np.linalg.norm(np.linalg.solve(T, J @ T)) < 0.05 * np.linalg.norm(J)


@pytest.mark.skipif(find_matlab() is None, reason="MATLAB not found")
def test_generated_aeroelastic_class_matches_python(tmp_path):
    ae = ffwt_aeroelastic(3, 2, n_theta=2, n_psi=1, n_phi=1, n_s=6, cg=True, distributed=True, masses={"b": 0.6})
    ae.set_values(L_w=1.0, EIx_w=10, GJ_w=5, EIz_w=30, L_f=0.3, Lambda=-0.3, Aoa=0.05, x_ea=0.35, U_inf=15, m_f=0.2, X_f=(0.01, 0.15, 0), Xcg_w=(0.02, 0, 0), m_b=0.1)
    ae.C_s = 0.01 * np.eye(4)
    ae.export_matlab(str(tmp_path), "AE_CHECK")
    rng = np.random.default_rng(4)
    X = np.concatenate([rng.normal(size=(5, 3)) * 0.2, rng.normal(size=(5, 3)), rng.normal(size=(15, 3)) * 0.05])
    q = np.array([[12.0, 20, 33], [-0.1, 0.2, 0.1]])
    over = [dict(U_inf=a, Sweep_w=b, Sweep_f=b) for a, b in q.T]
    np.savetxt(tmp_path / "X.csv", X, delimiter=",", fmt="%.17g")
    np.savetxt(tmp_path / "q.csv", q, delimiter=",", fmt="%.17g")
    np.savetxt(tmp_path / "R.csv", ae.rhs(X, U_inf=q[0], Sweep_w=q[1], Sweep_f=q[1]), delimiter=",", fmt="%.17g")
    m = ae.mesh(X)
    np.savetxt(tmp_path / "E.csv", np.concatenate([m[k].transpose(0, 2, 1).ravel() for k in ("LE", "TE", "EA", "QC")]), fmt="%.17g")
    np.savetxt(tmp_path / "J.csv", np.hstack([ae.jacobian(X[:, i], **over[i]) for i in range(3)]), delimiter=",", fmt="%.17g")
    (tmp_path / "check.m").write_text("""
p = AE_CHECK(); X = readmatrix('X.csv'); q = readmatrix('q.csv'); R = readmatrix('R.csv'); J = reshape(readmatrix('J.csv'),25,25,3);
n = {'U_inf',{'Sweep_w','Sweep_f'}}; r = get_dXdt(p,X,n,q); j = get_dFdX(p,X,n,q); d = get_dFdP(p,X,n,q); h = [1e-5;0];
e = (get_dXdt(p,X,n,q+h)-get_dXdt(p,X,n,q-h))/2e-5; fid = fopen('result.txt','w');
[LE,TE,EA,QC] = get_mesh(p,X); g = max(abs([LE(:);TE(:);EA(:);QC(:)] - readmatrix('E.csv')));
animate(p,[0 0.1 0.2],X,'film.gif',1,'test'); g = g + (numel(imfinfo('film.gif')) ~= 4);
fprintf(fid,'%.3e %.3e %.3e %.3e',g,max(abs(r-R),[],'all')/max(abs(R),[],'all'),max(abs(j-J),[],'all')/max(abs(J),[],'all'),max(abs(squeeze(d(:,1,:))-e),[],'all')/max(abs(e),[],'all')); fclose(fid);
""")
    subprocess.run([find_matlab(), "-batch", "check"], cwd=tmp_path, check=True, capture_output=True, timeout=600)
    err = [float(a) for a in (tmp_path / "result.txt").read_text().split()]
    assert err[0] < 1e-12 and err[1] < 1e-12 and err[2] < 1e-12 and err[3] < 1e-7, err
