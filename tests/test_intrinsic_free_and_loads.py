"""M4 (loads, damping) and M5 (free flight) checks for moyra.intrinsic.

F1  torque-free axisymmetric rigid body: analytic Euler precession, conserved inertial L, P, T
F2  free fall with gravity projected through the quaternion-rotated node frame
F3  free rigid wing + hinged rigid tip: total linear & angular momentum and energy conserved
L1  modal damping == analytic damped oscillator
L2  external wrench on the hinged body == moyra Lagrangian with Q = J_b^T W
C1  chain port: node frames orthonormal, base rotation propagated
"""

import numpy as np
import pytest
import sympy as sym
from sympy.abc import t
from scipy.integrate import solve_ivp

import moyra as ma
from moyra.intrinsic import HingedRigidBody, IntrinsicModalBody, QuasiVelocityModel, StrainChain
from moyra.intrinsic.chain import quaternion_rotation
from moyra.intrinsic.model import lambdify_plain

RNG = np.random.default_rng(11)


def _skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def rigid_mass(m, c, Jc):
    """6x6 mass matrix about a point at offset -c from the c.o.m. (body-frame origin; c.o.m. at ``c``)."""
    cx = _skew(c)
    M = np.zeros((6, 6))
    M[:3, :3] = m * np.eye(3)
    M[:3, 3:] = -m * cx
    M[3:, :3] = m * cx
    M[3:, 3:] = Jc - m * cx @ cx
    return M


def rigid_body(M6, gravity=None):
    """Free rigid body as six mass-orthonormal rigid modes at node 0 (+ Gamma1 from its definition)."""
    L = np.linalg.cholesky(np.linalg.inv(M6))  # M6^-1 = L L^T
    Phi0 = L.T  # rows = modes: Phi0^T Phi0 = L L^T = M6^-1
    psi = Phi0 @ M6  # momentum modes (rows)
    Nm = 6
    G1 = np.zeros((Nm, Nm, Nm))
    for j in range(Nm):
        v, w = Phi0[j, :3], Phi0[j, 3:]
        L1 = np.block([[_skew(w), np.zeros((3, 3))], [_skew(v), _skew(w)]])
        for k in range(Nm):
            G1[:, j, k] = Phi0 @ (L1 @ psi[k])
    kw = {}
    if gravity is not None:
        kw = dict(
            chain=StrainChain(np.zeros((Nm, 6, 1)), [0.0], np.eye(3)[:, :, None]),
            phi1l=Phi0[:, :, None],
            nodal_force=np.concatenate([M6[:3, :3] @ np.asarray(gravity), M6[3:, :3] @ np.asarray(gravity)])[:, None],
        )
    body = IntrinsicModalBody(omega=np.zeros(Nm), gamma1=G1, node_modes={0: Phi0}, **kw)
    return body, Phi0


def test_F1_torque_free_axisymmetric_body():
    m, I1, I3 = 2.0, 0.5, 0.2
    M6 = rigid_mass(m, np.zeros(3), np.diag([I1, I1, I3]))
    body, Phi0 = rigid_body(M6)
    model = QuasiVelocityModel(body, [], free_base=True)
    w0 = np.array([0.4, 0.0, 1.3])
    v0 = np.array([0.3, -0.2, 0.1])
    V0 = np.concatenate([v0, w0])
    q1_0 = np.linalg.solve(Phi0.T, V0)
    z0 = np.array([np.cos(0.3), np.sin(0.3) * 0.6, np.sin(0.3) * 0.0, np.sin(0.3) * 0.8])
    z0 /= np.linalg.norm(z0)
    x0 = np.zeros(model.num_states)
    x0[:6] = q1_0
    x0[-4:] = z0
    T = 8.0
    ts = np.linspace(0, T, 81)
    sol = solve_ivp(model.rhs, (0, T), x0, method="DOP853", rtol=1e-11, atol=1e-13, t_eval=ts)
    assert sol.status == 0
    V = Phi0.T @ sol.y[:6]  # body twist (6, nt)
    # analytic precession: w3 constant, (w1, w2) rotate with rate (I3 - I1)/I1 * w3
    lam = (I3 - I1) / I1 * w0[2]
    assert np.allclose(V[5], w0[2], atol=1e-8)
    w1 = w0[0] * np.cos(lam * ts)
    w2 = w0[0] * np.sin(lam * ts)
    assert np.allclose(V[3], w1, atol=1e-8) and np.allclose(V[4], w2, atol=1e-8)
    # conserved inertial angular momentum / linear momentum, unit quaternion
    Rs = [quaternion_rotation(z) for z in sol.y[-4:].T]
    L = np.array([R @ (M6[3:, 3:] @ V[3:, i]) for i, R in enumerate(Rs)])
    P = np.array([R @ (m * V[:3, i]) for i, R in enumerate(Rs)])
    assert np.abs(L - L[0]).max() < 1e-8 and np.abs(P - P[0]).max() < 1e-8
    assert np.abs(np.linalg.norm(sol.y[-4:], axis=0) - 1).max() < 1e-9


def test_F2_free_fall_with_rotated_base():
    m = 1.7
    M6 = rigid_mass(m, np.zeros(3), np.diag([0.3, 0.4, 0.5]))
    g = np.array([0.0, 0.0, -9.81])
    body, Phi0 = rigid_body(M6, gravity=g)
    model = QuasiVelocityModel(body, [], free_base=True)
    ang = 0.7
    z0 = np.array([np.cos(ang / 2), np.sin(ang / 2) * 0.6, np.sin(ang / 2) * 0.0, np.sin(ang / 2) * 0.8])
    x0 = np.zeros(model.num_states)
    x0[-4:] = z0
    sol = solve_ivp(model.rhs, (0, 1.5), x0, method="DOP853", rtol=1e-11, atol=1e-13, t_eval=[0.5, 1.0, 1.5])
    V = Phi0.T @ sol.y[:6]
    R = quaternion_rotation(z0)
    for i, tt in enumerate([0.5, 1.0, 1.5]):
        assert np.allclose(R @ V[:3, i], g * tt, atol=1e-8)  # inertial velocity = g t
        assert np.allclose(V[3:, i], 0.0, atol=1e-9)


def test_F3_free_wing_plus_hinged_tip_conserves_momentum_and_energy():
    m_w, c_w = 3.0, np.array([0.1, -0.05, 0.02])
    M6w = rigid_mass(m_w, c_w, np.diag([0.8, 1.1, 1.4]) + 0.05)
    body, Phi0 = rigid_body(M6w)
    # tip hinged at node 0 through an offset, flared axis, general inertia, no spring
    m_t = 0.9
    Jt = np.diag([0.031, 0.007, 0.036]) + 0.002 * (np.ones((3, 3)) - np.eye(3))
    com = np.array([0.11, 0.37, -0.02])
    hp = np.array([0.3, 0.2, 0.05])
    axis = np.array([np.cos(0.4), np.sin(0.4), 0.0])
    att = HingedRigidBody(0, axis, m_t, Jt, com=com, hinge_point=hp)
    model = QuasiVelocityModel(body, [att], free_base=True)
    Mb = np.block([[m_t * np.eye(3), np.zeros((3, 3))], [np.zeros((3, 3)), Jt]])
    ang = 0.5
    z0 = np.array([np.cos(ang / 2), 0.3 * np.sin(ang / 2), -0.6 * np.sin(ang / 2), 0.74 * np.sin(ang / 2)])
    z0 /= np.linalg.norm(z0)
    x0 = np.zeros(model.num_states)
    x0[:6] = RNG.normal(size=6) * 0.5          # wing rigid velocities
    x0[6] = 0.8                                  # hinge rate
    x0[7 + 6 + 0] = 0.0                          # theta index below
    nx_th = model.n + model.Nm
    x0[nx_th] = 0.25                             # theta
    x0[-4:] = z0

    def full_rhs(tt, y):
        x = y[:-3]
        dx = model.rhs(tt, x)
        R0 = quaternion_rotation(x[-4:])
        v0 = (Phi0.T @ x[:6])[:3]
        return np.concatenate([dx, R0 @ v0])

    y0 = np.concatenate([x0, np.zeros(3)])
    ts = np.linspace(0, 5.0, 51)
    sol = solve_ivp(full_rhs, (0, 5.0), y0, method="DOP853", rtol=1e-11, atol=1e-13, t_eval=ts)
    assert sol.status == 0

    def invariants(y):
        x, r0 = y[:-3], y[-3:]
        q1, thd, _, th = model._unpack(x)
        R0 = quaternion_rotation(x[-4:])
        V0 = Phi0.T @ q1
        mu0 = M6w @ V0
        Ad_inv, s, _, _, A_nf, _ = (np.asarray(f(th[0]), dtype=float) for f in model._lam_blocks[0])
        J = np.zeros((6, model.n))
        J[:, : model.Nm] = Ad_inv @ model.body.node_modes[0].T
        J[:, model.Nm] = s.reshape(6)
        Vf = J @ np.concatenate([q1, thd])
        muf = Mb @ Vf
        Rf = R0 @ A_nf
        # A_nf includes the hinge offset only through T; rotation part of Rot(axis, th) = A_nf here
        r_f = r0 + R0 @ hp + Rf @ com
        P = R0 @ mu0[:3] + Rf @ muf[:3]
        Lm = R0 @ mu0[3:] + np.cross(r0, R0 @ mu0[:3]) + Rf @ muf[3:] + np.cross(r_f, Rf @ muf[:3])
        E = 0.5 * V0 @ M6w @ V0 + 0.5 * Vf @ Mb @ Vf
        return P, Lm, E

    inv = [invariants(sol.y[:, i]) for i in range(sol.y.shape[1])]
    P = np.array([i[0] for i in inv]); Lm = np.array([i[1] for i in inv]); E = np.array([i[2] for i in inv])
    assert np.abs(P - P[0]).max() < 1e-8, np.abs(P - P[0]).max()
    assert np.abs(Lm - Lm[0]).max() < 1e-8, np.abs(Lm - Lm[0]).max()
    assert np.abs(E - E[0]).max() < 1e-8 * max(1, E[0])
    # the hinge really moves (non-trivial test)
    assert np.ptp(sol.y[nx_th]) > 0.3


def test_L1_modal_damping_matches_damped_oscillator():
    Om, zeta = 7.0, 0.05
    body = IntrinsicModalBody(omega=[Om], node_modes={}, zeta=zeta)
    model = QuasiVelocityModel(body, [])
    x0 = np.array([0.0, 1.0])  # q1, q2
    ts = np.linspace(0, 3, 31)
    sol = solve_ivp(model.rhs, (0, 3), x0, method="DOP853", rtol=1e-12, atol=1e-14, t_eval=ts)
    wd = Om * np.sqrt(1 - zeta**2)
    q2 = np.exp(-zeta * Om * ts) * (np.cos(wd * ts) + zeta * Om / wd * np.sin(wd * ts))  # q2(0)=1, q2'(0)=-Om q1(0)=0
    assert np.allclose(sol.y[1], q2, atol=1e-9)


def test_L2_external_wrench_matches_lagrangian_Q():
    m = 0.9
    Jc = np.diag([0.031, 0.007, 0.036]) + 0.001 * (np.ones((3, 3)) - np.eye(3))
    com, hp = [0.11, 0.37, -0.02], [0.0, 0.05, 0.01]
    axis = [np.cos(0.31), np.sin(0.31), 0.0]
    Wc = np.array([0.4, -0.3, 0.7, 0.05, -0.02, 0.09])
    p = ma.DynamicModelParameters(1)
    q = p.q
    E_c = ma.frames.HomogenousFrame().Translate(*hp).R_rodriguez(axis, q[0]).Translate(*com)
    Me = ma.elements.MassMatrix(m, *(float(v) for v in (Jc[0, 0], Jc[1, 1], Jc[2, 2], Jc[0, 1], Jc[0, 2], Jc[1, 2])))
    sm = ma.elements.RigidElement(q, E_c, Me, alt_method=True, simplify=False).to_symbolic_model()
    s_col = E_c.BodyJacobian(q)  # 6x1
    th_s, thd_s = sym.symbols("th_s thd_s")
    sub = lambda e: e.subs({q[0].diff(t): thd_s}).subs({q[0]: th_s})
    Q = float((sub(s_col).T * sym.Matrix(Wc)).evalf(subs={th_s: 0.6})[0])  # body-frame wrench -> generalised force
    body = IntrinsicModalBody(omega=[1.0], node_modes={0: np.zeros((1, 6))})
    att = HingedRigidBody(0, axis, m, Jc, com=com, hinge_point=hp, wrench=lambda tt, th, thd, V, Rf: Wc)
    model = QuasiVelocityModel(body, [att])
    for th, thd in [(0.6, 0.0), (-0.4, 1.1)]:
        Mth = float(sub(sm.M)[0, 0].subs({th_s: th, thd_s: thd}))
        f = float(sub(sm.f)[0].subs({th_s: th, thd_s: thd}))
        Qv = float((sub(s_col).T * sym.Matrix(Wc)).evalf(subs={th_s: th})[0])
        ref = (Qv - f) / Mth
        got = model.rhs(0.0, np.array([0.0, thd, 0.0, th]))[1]
        assert np.isclose(got, ref, rtol=1e-9, atol=1e-9), (th, thd, got, ref)


def test_C1_chain_frames_orthonormal_and_follow_base():
    Nm, Nn = 4, 7
    psi = RNG.normal(size=(Nm, 6, Nn)) * 0.4
    C0 = np.repeat(np.eye(3)[:, :, None], Nn, axis=2)
    ds = np.full(Nn, 0.2)
    ch = StrainChain(psi, ds, C0)
    q2 = RNG.normal(size=Nm)
    R = ch.rotations(q2)
    for k in range(Nn):
        assert np.abs(R[:, :, k].T @ R[:, :, k] - np.eye(3)).max() < 1e-12
    Rb = quaternion_rotation(np.array([0.8, 0.3, -0.4, 0.3]) / np.linalg.norm([0.8, 0.3, -0.4, 0.3]))
    Rr = ch.rotations(q2, Rb)
    for k in range(Nn):
        assert np.allclose(Rr[:, :, k], Rb @ R[:, :, k], atol=1e-12)  # base rotation propagates as a left factor
