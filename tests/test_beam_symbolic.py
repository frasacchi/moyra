"""Closed-form symbolic beam / Udwadia-Kalaba system (moyra.multibody.symbolic) against the numeric engine, MBDyn, analytic
results and the generated MATLAB class."""
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import ffwt_beam_case as F  # noqa: E402
import moyra as ma  # noqa: E402
from matlab_roundtrip_check import find_matlab  # noqa: E402
from moyra.beam.euler_beam import EulerChebyshevBeam  # noqa: E402
from moyra.multibody import (  # noqa: E402
    SymbolicBeam, SymbolicJoint, SymbolicMultibodySystem, SymbolicRigidBody, analysis, ffwt_system)

MBDYN = pathlib.Path(__file__).resolve().parents[2] / "FENIAX" / "examples" / "MBDyn" / "reference" / "ffwt.npz"
WING = dict(L_w=1.3, rho_w=0.8, EIx_w=10, GJ_w=20, EIz_w=30, EI12_w=2, Irot_w=(5e-4, 1e-3, 7e-4))
TIP = dict(m_f=0.4, X_f=(0.03, 0.15, 0.01), I_f=(4e-3, 1e-3, 5e-3, 2e-4, -1e-4, 3e-4))
G_DIR = np.array([0.2, 0.3, -1.0])


def rel(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


def benchmark(system, K=1.0, C=0.01):
    """Parameters of the FENIAX/MBDyn soft-wing case (tests/ffwt_beam_case.py) for :func:`ffwt_system`."""
    system.set_values(alpha=0, Sweep_w=0, Sweep_f=0)
    Phi0 = np.load(F.DATA)["b1_phi1l"][:, :, 0]
    M6 = F.T6 @ np.linalg.inv(Phi0.T @ Phi0) @ F.T6.T
    m = M6[0, 0]
    c = np.array([M6[5, 1], M6[3, 2], M6[4, 0]]) / m
    Ic = M6[3:, 3:] - m * (c @ c * np.eye(3) - np.outer(c, c))
    system.set_values(L_w=1, rho_w=1, EIx_w=10, GJ_w=20, EIz_w=10, Irot_w=(5e-4, 1e-3, 5e-4), m_f=m, X_f=c,
                      I_f=(Ic[0, 0], Ic[1, 1], Ic[2, 2], Ic[0, 1], Ic[0, 2], Ic[1, 2]), Lambda=-np.deg2rad(20), k_h=K, d_h=C)
    return system


@pytest.fixture(scope="module")
def ffwt():
    return ffwt_system(4, 2, 2)


@pytest.mark.parametrize("clamped", [True, False])
def test_beam_matches_numeric_engine(clamped):
    """M, f, Q (elastic, inertial, weight) of one beam; the floating beam uses different velocity variables."""
    s = SymbolicMultibodySystem([SymbolicBeam("w", 4, 2, 2, n_s=16, clamped=clamped)])
    s.set_values(**WING, g_v=G_DIR)
    ref = EulerChebyshevBeam(L=1.3, rho_A=0.8, I_rot=WING["Irot_w"], EIx=10, GJ=20, EIz=30, EI12=2, n_theta=4, n_psi=2, n_phi=2, n_s=24, n_g=24)
    rng = np.random.default_rng(1)
    q, qd, g = rng.normal(size=8) * 0.2, rng.normal(size=8), 9.81 * G_DIR
    if clamped:
        M, f, Q, A, b, xd = s.evaluate(np.r_[q, qd])
        Mr, fr = ref.mass_force(q, qd)
        fr, Qr = fr + ref.elastic(q)[1], ref.gravity_force(q, g)
        assert np.allclose(xd, qd)
    else:
        phi, v = np.array([0.4, -0.7, 0.9]), np.r_[rng.normal(size=6), qd]
        M, f, Q, A, b, xd = s.evaluate(np.r_[1, 2, 3, phi, q, v])
        R = Rotation.from_rotvec(phi).as_matrix()
        T = np.eye(14)
        T[:3, :3] = T[3:6, 3:6] = R.T
        nu = T @ v  # body-frame twist of the numeric engine; nu_dot = T v_dot - (w x v0, 0, 0)
        Mr, fr = ref.mass_force_floating(q, nu)
        fr = T.T @ (fr + Mr @ np.r_[-np.cross(nu[3:6], nu[:3]), np.zeros(11)])
        Mr, Qr = T.T @ Mr @ T, T.T @ ref.gravity_wrench_floating(q, R.T @ g)
        h = 1e-6
        dR = (Rotation.from_rotvec(phi + h * xd[3:6]).as_matrix() - Rotation.from_rotvec(phi - h * xd[3:6]).as_matrix()) / (2 * h)
        W = dR @ R.T
        assert np.allclose([W[2, 1], W[0, 2], W[1, 0]], v[3:6], atol=1e-8)  # phi_dot = T^-1 omega
    assert rel(M, Mr) < 1e-11 and rel(f, fr) < 1e-11 and rel(Q, Qr) < 1e-11


def test_rotation_vector_is_regular_at_zero_and_pi():
    s = SymbolicMultibodySystem([SymbolicRigidBody("b")])
    fun = s.compile([s.bodies[0].R, s.G])
    for a in (0.0, 1e-12, 1e-8, 1e-4, 1.0, np.pi, 5.0):
        phi = a * np.array([0.6, 0.0, 0.8])
        R, G = fun(np.r_[0, 0, 0, phi, np.zeros(6)], s.parameter_vector())
        assert np.allclose(R, Rotation.from_rotvec(phi).as_matrix(), atol=1e-14)
        K = np.array([[0, -phi[2], phi[1]], [phi[2], 0, -phi[0]], [-phi[1], phi[0], 0]])
        c1, c2 = ((1 - np.cos(a)) / a**2, (a - np.sin(a)) / a**3) if a > 1e-3 else (0.5, 1 / 6)
        T = np.eye(3) + c1 * K + c2 * K @ K  # paper eq. 10
        assert np.allclose(G[3:, 3:] @ T, np.eye(3), atol=1e-7 if 0 < a < 1e-3 else 1e-12)


def _general_system():
    """Floating beam welded to the ground, floating beam welded at a right angle, flared offset hinge, rigid tip."""
    Rx = sp.Matrix([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])  # R_z(-pi/2), the L-shaped beam of the paper
    a = SymbolicBeam("a", 2, 1, 1, n_s=8, clamped=False)
    b = SymbolicBeam("b", 2, 1, 1, n_s=8, clamped=False)
    c = SymbolicRigidBody("c")
    joints = [SymbolicJoint("root", "clamp", None, a),
              SymbolicJoint("elbow", "clamp", a, b, R_rest=Rx, offsetA=(0.05, 0.02, 0.01)),
              SymbolicJoint("hinge", "revolute", b, c, offsetA=(0.0, 0.04, 0.01), offsetB=(0.01, -0.03, 0.0), spring=True),
              ]
    s = SymbolicMultibodySystem([a, b, c], joints)
    s.set_values(**WING, **TIP, g_v=G_DIR, Lambda=0.6, k_h=0.7, theta0_h=0.1)
    return s


@pytest.fixture(scope="module")
def general():
    return _general_system()


def test_constraint_right_hand_side_is_the_exact_derivative(general):
    """``b = -A_dot v - alpha A v`` with ``A_dot`` along ``x_dot = G v`` (central differences of ``A``), at a violating state."""
    s = general
    rng = np.random.default_rng(5)
    U = np.r_[rng.normal(size=s.n) * 0.3, rng.normal(size=s.n)]
    s.set_values(alpha=0.0)
    _, _, _, A, b, xd = s.evaluate(U)
    h, d = 1e-6, np.r_[xd, np.zeros(s.n)]
    dA = (s.evaluate(U + h * d)[3] - s.evaluate(U - h * d)[3]) / (2 * h)
    v = U[s.n :]
    assert np.allclose(b, -dA @ v, atol=1e-7), np.abs(b + dA @ v).max()
    s.set_values(alpha=3.0)
    assert np.allclose(s.evaluate(U)[4], b - 3.0 * A @ v, atol=1e-11)
    s.set_values(alpha=0.0)
    # translational rows: rate of the joint gap
    gap = s.compile([s.funcs["get_gap_hinge"]])
    P = s.parameter_vector()
    dgap = (gap(U + h * d, P)[0] - gap(U - h * d, P)[0])[:, 0] / (2 * h)
    assert np.allclose(A[12:15] @ v, dgap, atol=1e-8)


def test_general_chain_assembly_and_energy(general):
    """Initial assembly closes all joints; release under gravity conserves energy, joints stay closed, axis stays aligned."""
    s = general
    U0 = s.initial_state()
    P = s.parameter_vector()
    names = ["get_gap_root", "get_gap_elbow", "get_gap_hinge", "get_fold_hinge", "get_fold_dt_hinge"]
    diag = s.compile([s.funcs[k] for k in names] + [s.T, s.U])
    assert max(np.abs(d).max() for d in diag(U0, P)[:4]) < 1e-14
    sol = solve_ivp(s.numeric_rhs(), (0, 0.4), U0, method="DOP853", rtol=1e-9, atol=1e-11, t_eval=np.linspace(0, 0.4, 9))
    assert sol.status == 0
    out = [diag(y, P) for y in sol.y.T]
    E = np.array([o[5][0, 0] + o[6][0, 0] for o in out])
    assert np.ptp([o[5][0, 0] for o in out]) > 0.1 and np.abs(E - E[0]).max() < 1e-7 * np.ptp([o[5][0, 0] for o in out])
    assert max(np.abs(o[k]).max() for o in out for k in range(3)) < 1e-8
    h = 1e-6  # theta_dot is the rate of the geometric fold angle
    U, d = sol.y[:, 5], s.numeric_rhs()(0, sol.y[:, 5])
    assert abs(diag(U, P)[4][0, 0]) > 0.05
    assert np.isclose((diag(U + h * d, P)[3] - diag(U - h * d, P)[3])[0, 0] / (2 * h), diag(U, P)[4][0, 0], atol=1e-6)


@pytest.mark.skipif(not MBDYN.exists(), reason="MBDyn reference not found in the FENIAX checkout")
def test_ffwt_release_matches_mbdyn_and_numeric_engine(ffwt):
    s = benchmark(ffwt)
    mb = np.load(MBDYN)
    t = mb["t"]
    sol = solve_ivp(s.numeric_rhs(), (0, t[-1]), s.initial_state(), method="DOP853", rtol=1e-9, atol=1e-11, t_eval=t)
    assert sol.status == 0
    P = s.parameter_vector()
    out = s.compile([s.funcs["get_fold_R"], s.funcs["get_pos_wing_R"], s.funcs["get_gap_R"]])
    res = [out(y, P) for y in sol.y.T]
    th = -np.array([r[0][0, 0] for r in res])  # hinge line reversed with respect to the reference
    tip = F.to_feniax(np.array([r[1][:, 0] for r in res]))
    assert np.degrees(np.abs(th - mb["theta"]).max()) < 0.25  # numeric engine: 0.214 deg, 1.03 mm
    assert np.abs(tip - mb["x_wing_tip"]).max() < 1.1e-3
    assert np.abs([r[2] for r in res]).max() < 1e-7  # no drift of the hinge point
    sysm, y0, beam, wing, tipb, d = F.build(4, 2, 2)
    ref = solve_ivp(sysm.rhs, (0, 0.5), y0, method="DOP853", rtol=1e-9, atol=1e-11, t_eval=t[t <= 0.5])
    k = ref.y.shape[1]
    assert np.abs(sol.y[:8, :k] - ref.y[:8]).max() < 1e-6 and np.abs(th[:k] - ref.y[sysm.NX]).max() < 1e-6


def test_equilibrium_keeps_the_hinge_assembled(ffwt):
    """Same static state from the symbolic system and from the numeric engine, with consistent hinge angle and geometry."""
    s = benchmark(ffwt, C=0.5)
    y = analysis.equilibrium(s, s.initial_state())
    fold = s.compile([s.funcs["get_fold_R"]])(y, s.parameter_vector())[0][0, 0]
    sysm, y0, beam, wing, tip, d = F.build(4, 2, 2, C=0.5)
    ye = analysis.equilibrium(sysm, y0)
    assert np.allclose(y[:8], ye[:8], atol=1e-7) and np.isclose(-fold, ye[sysm.NX], atol=1e-7)
    from moyra.intrinsic.chain import quaternion_rotation

    axis = sysm.joints[0].axis_loc
    Rel = beam.tip(ye[:8])[1].T @ quaternion_rotation(ye[8:12])
    assert np.allclose(Rel @ axis, axis, atol=1e-8)  # hinge line common to both bodies
    assert np.isclose(np.arccos((np.trace(Rel) - 1) / 2), abs(ye[sysm.NX]), atol=1e-8)
    ls, ln = (np.linalg.eigvals(analysis.constrained_jacobian(*a)) for a in ((s, y), (sysm, ye)))
    assert ls.size == 18  # 8 beam coordinates + fold angle: no redundant states
    assert np.allclose(np.sort_complex(ls), np.sort_complex(ln), rtol=1e-5, atol=1e-5)
    assert ls.real.max() < 1e-6 and ls.real.min() < -1.0


def test_inner_wing_weight_small_deflection():
    """Tip deflection ``rho g L^4 / (8 EI)`` of the wing under its own weight (no tip body)."""
    s = SymbolicMultibodySystem([SymbolicBeam("w", 5)])
    s.set_values(L_w=2.0, rho_w=0.3, EIx_w=400.0)
    y = analysis.equilibrium(s, np.zeros(2 * s.n))
    z = s.compile([s.funcs["get_pos_w"]])(y, s.parameter_vector())[0][2, 0]
    assert np.isclose(z, -0.3 * 9.81 * 2.0**4 / (8 * 400.0), rtol=2e-4)


def test_welded_floating_wing_is_the_clamped_wing(ffwt):
    sc, sf = benchmark(ffwt), benchmark(ffwt_system(4, 2, 2, clamped=False))
    Uc, Uf = sc.initial_state(), sf.initial_state()
    rng = np.random.default_rng(3)
    q, qd = rng.normal(size=8) * 0.1, rng.normal(size=8)
    n = sc.n
    Uc[:8], Uc[n : n + 8] = q, qd
    Uf[6:14], Uf[n + 12 : n + 20] = q, qd
    rc, rf = sc.rhs(0, Uc), sf.rhs(0, Uf)
    assert np.allclose(rc[n : n + 8], rf[n + 12 : n + 20], atol=1e-7 * np.abs(rc).max())
    assert np.abs(rf[n + 6 : n + 12]).max() < 1e-8 * np.abs(rc).max()


def test_left_wing_mirrors_right_wing():
    s = ffwt_system(3, 1, 1, n_s=10, sides=("R", "L"), offset=True)
    s.set_values(**WING, **TIP, X_h=(0.02, 0.05, 0.01), Lambda=0.4, k_h=0.3, Sweep_w=0.35, Sweep_f=-0.2)
    sol = solve_ivp(s.numeric_rhs(), (0, 0.3), s.initial_state(), rtol=1e-9, atol=1e-11, method="DOP853")
    out = s.compile([s.funcs[k] for k in ("get_fold_R", "get_fold_L", "get_pos_wing_R", "get_pos_wing_L")])
    R, L, pR, pL = out(sol.y[:, -1], s.parameter_vector())
    assert abs(R[0, 0]) > 0.05 and np.isclose(R[0, 0], L[0, 0], atol=1e-8)
    assert np.allclose(pR[:, 0] * [1, -1, 1], pL[:, 0], atol=1e-8)


def test_swept_ffwt_matches_numeric_engine(ffwt):
    """Wing sweep, wingtip sweep and flare all different: the numeric engine knows no sweep, so the same case is set up there in
    wing axes (gravity is along z), with the rotated hinge line and the rotated mass matrix of the tip."""
    sw, sf, lam = -0.35, 0.25, -0.5
    s = benchmark(ffwt, C=0.05)
    s.set_values(X_f=(0.04, 0.15, 0.01), Sweep_w=sw, Sweep_f=sf, Lambda=lam)
    U0 = s.initial_state()
    out = s.compile([s.funcs[k] for k in ("get_gap_R", "get_fold_R", "get_pos_wing_R", "get_fwt_R_A")])
    P = s.parameter_vector()
    Rz = lambda a: Rotation.from_rotvec([0, 0, a]).as_matrix()
    gap, th0, tip0, A0 = out(U0, P)
    assert np.abs(gap).max() < 1e-14 and abs(th0[0, 0]) < 1e-14
    assert np.allclose(tip0[:, 0], [-np.sin(sw), np.cos(sw), 0]) and np.allclose(A0, Rz(sf))
    val = lambda k: np.array(getattr(s.p, k).value)
    m, c, I = val("m_f"), val("X_f"), val("I_f")
    cx = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
    Ic = np.array([[I[0], I[3], I[4]], [I[3], I[1], I[5]], [I[4], I[5], I[2]]])
    M6 = np.block([[m * np.eye(3), -m * cx], [m * cx, Ic - m * cx @ cx]])
    T = np.kron(np.eye(2), Rz(sf - sw))  # tip axes -> wing axes
    sysm, y0, beam, wing, tip, d = F.build(4, 2, 2, C=0.05)
    from moyra.multibody import Joint, MultibodySystem, RigidBody

    tip = RigidBody(T @ M6 @ T.T, gravity=wing.gravity)
    hinge = Joint("revolute", wing, tip, axis=Rz(lam - sw) @ [1, 0, 0], stiffness=1.0, damping=0.05)
    ref = MultibodySystem([wing, tip], [hinge])
    t = np.linspace(0, 0.4, 9)
    kw = dict(method="DOP853", rtol=1e-9, atol=1e-11, t_eval=t)
    a, b = solve_ivp(s.numeric_rhs(), (0, 0.4), U0, **kw), solve_ivp(ref.rhs, (0, 0.4), y0, **kw)
    fold = np.array([out(u, P)[1][0, 0] for u in a.y.T])
    assert np.ptp(fold) > 0.1 and np.abs(a.y[4:8]).max() > 1e-3  # chordwise bending and twist take part
    assert np.abs(a.y[:8] - b.y[:8]).max() < 1e-6 and np.abs(fold - b.y[ref.NX]).max() < 1e-6
    assert max(np.abs(out(u, P)[0]).max() for u in a.y.T) < 1e-8


def test_sweep_and_flare_angles_are_those_of_the_tunnel_notebook():
    """Folded tip orientation of the rigid wing equals the notebook chain ``R_z(Lambda) R_x(-q) R_z(Sweep - Lambda)`` and does not depend
    on the wing sweep; the notebook counts the fold angle about the opposite direction."""
    s = ffwt_system(1, 0, 0, n_s=4, sides=("R", "L"))
    lam, sf = 0.3, 0.45
    Rx, Rz = (lambda a: Rotation.from_rotvec([a, 0, 0]).as_matrix()), (lambda a: Rotation.from_rotvec([0, 0, a]).as_matrix())
    fun = s.compile([s.funcs["get_fold_R"], s.funcs["get_fold_L"], s.funcs["get_gap_R"], s.funcs["get_gap_L"], s.A])
    for sw in (0.0, 0.6):
        s.set_values(Lambda=lam, Sweep_w=sw, Sweep_f=sf)
        U = s.initial_state()
        r = {k: s.slices[f"fwt_{k}"].start for k in "RL"}
        q = -0.8
        A = {"R": Rz(lam) @ Rx(-q) @ Rz(sf - lam), "L": Rz(-lam) @ Rx(q) @ Rz(lam - sf) @ np.diag([-1, -1, 1])}  # beam axes point outboard
        w = {"R": Rz(lam) @ [1, 0, 0], "L": Rz(-lam) @ [1, 0, 0]}
        for k in "RL":
            U[r[k] + 3 : r[k] + 6] = Rotation.from_matrix(A[k]).as_rotvec()
            U[s.n + r[k] + 3 : s.n + r[k] + 6] = w[k]  # rotation about the notebook's hinge line
        fR, fL, gR, gL, C = fun(U, s.parameter_vector())
        assert np.isclose(fR[0, 0], -q, atol=1e-13) and np.isclose(fL[0, 0], -q, atol=1e-13)
        assert max(np.abs(gR).max(), np.abs(gL).max()) < 1e-13
        assert np.abs(C @ U[s.n :]).max() < 1e-13  # allowed by the joints: same hinge line


def test_closed_form_contains_only_states_and_parameters():
    s = SymbolicMultibodySystem([SymbolicBeam("w", 2, n_s=6)])
    s.set_values(L_w=1.3, rho_w=0.8, EIx_w=10)
    sm = s.symbolic_model()
    assert isinstance(sm, ma.SymbolicModel)
    names = {str(a) for e in (sm.M, sm.f, sm.ExtForces.Q()) for a in e.free_symbols}
    assert names <= {"L_w", "rho_w", "EIx_w", "EI12_w", "GJ_w", "EIz_w", "Irot_w_0", "Irot_w_1", "Irot_w_2", "g", "g_v_0", "g_v_1", "g_v_2", "t"}
    U = np.array([0.3, -0.2, 0.7, 0.4])
    sub = {**{k: v for k, v in s._parameters()}, **dict(zip([*s.p.q, *s.p.qd], U))}
    M, f, Q, *_ = s.evaluate(U)
    for expr, val in ((sm.M, M), (sm.f, f[:, None]), (sm.ExtForces.Q(), Q[:, None])):
        assert np.allclose(np.array(expr.xreplace(sub).evalf().tolist(), dtype=float), val, atol=1e-12)
    # Lagrange: f - Q = d/dt(dT/dqd) - dT/dq + dV/dq, from T and U of the same model
    q, qd = s.p.q, s.p.qd
    lag = sm.M.diff(q[0]) * qd * qd[0] + sm.M.diff(q[1]) * qd * qd[1] - sp.Matrix([sm.T.diff(a) - sm.U.diff(a) for a in q])
    assert np.allclose(np.array(lag.xreplace(sub).evalf().tolist(), dtype=float), (f - Q)[:, None], atol=1e-11)


@pytest.mark.skipif(find_matlab() is None, reason="MATLAB not found")
def test_generated_matlab_class_matches_python(ffwt, tmp_path):
    s = benchmark(ffwt)
    s.set_values(alpha=0.5, Sweep_w=0.35, Sweep_f=-0.2)
    s.export_matlab(str(tmp_path), "UK_CHECK")
    rng = np.random.default_rng(8)
    U, Xi, W = np.r_[rng.normal(size=s.n) * 0.2, rng.normal(size=s.n)], rng.normal(size=3), rng.normal(size=6)
    P = s.parameter_vector()
    M, f, Q, A, b, xd = s.evaluate(U)
    ref = dict(M=M, f=f, Q=Q, A=A, b=b, dU=s.rhs(0, U), U0=s.initial_state())
    calls = dict(M="get_M(p,U)", f="get_f(p,U)", Q="get_Q(p,U)", A="get_A(p,U)", b="get_b(p,U)", dU="get_dUdt(p,U)", U0="get_U0(p)")
    point = {**{s.Xi[i, 0]: float(Xi[i]) for i in range(3)}, **{s.W[i, 0]: float(W[i]) for i in range(6)}}
    for k, e in {"get_KE": s.T, "get_PE": s.U, "get_G": s.G, **s.funcs}.items():
        args = "".join(f",{v}" for v in ("W", "Xi") if f"{v}[" in str(e))
        ref[k], calls[k] = s.compile([e.xreplace(point)])(U, P)[0], f"{k}(p,U{args})"
    for k, x in {**{f"ref_{k}": np.atleast_2d(np.asarray(v)) for k, v in ref.items()}, "U": U, "Xi": Xi, "W": W}.items():
        np.savetxt(tmp_path / f"{k}.csv", x, delimiter=",", fmt="%.17g")
    lines = ["p = UK_CHECK(); rd = @(k) readmatrix([k '.csv']); U = rd('U'); Xi = rd('Xi'); W = rd('W'); fid = fopen('result.txt','w');"]
    lines += [f"a = {c}; r = rd('ref_{k}'); fprintf(fid,'%s %.3e\\n','{k}',max(abs(a(:)-reshape(r,[],1)))/max(1,max(abs(r(:)))));" for k, c in calls.items()]
    # assembled initial state of both wings, without sweep (left tip turned by exactly pi) and with sweep
    two = ffwt_system(1, 0, 0, n_s=4, sides=("R", "L"))
    two.export_matlab(str(tmp_path), "UK_TWO")
    for i, (sw, sf) in enumerate([(0.0, 0.0), (-0.4, 0.3)]):
        two.set_values(Sweep_w=sw, Sweep_f=sf)
        lines.append(f"p2 = UK_TWO(); p2.Sweep_w = {sw}; p2.Sweep_f = {sf}; V = get_U0(p2);")
        for k in ("get_fwt_L_A", "get_fwt_R_A", "get_gap_L", "get_gap_R", "get_fold_L"):
            ref[f"{k}{i}"], calls[f"{k}{i}"] = two.compile([two.funcs[k]])(two.initial_state(), two.parameter_vector())[0], k
            np.savetxt(tmp_path / f"ref_{k}{i}.csv", ref[f"{k}{i}"], delimiter=",", fmt="%.17g")
            lines.append(f"a = {k}(p2,V); r = rd('ref_{k}{i}'); fprintf(fid,'%s %.3e\\n','{k}{i}',max(abs(a(:)-reshape(r,[],1))));")
    (tmp_path / "check.m").write_text("\n".join(lines).replace("reshape(r,[],1)", "reshape(r,numel(r),1)") + "\nfclose(fid);\n")
    subprocess.run([find_matlab(), "-batch", "check"], cwd=tmp_path, check=True, capture_output=True, timeout=600)
    res = dict(line.split() for line in (tmp_path / "result.txt").read_text().splitlines())
    assert set(res) == set(calls)
    assert max(float(v) for v in res.values()) < 1e-10, res
