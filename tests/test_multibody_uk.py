"""Udwadia-Kalaba multibody layer: rigid double pendulum with a flared hinge vs moyra's own Lagrangian model."""
import numpy as np
import sympy as sym
from sympy.abc import t
from scipy.integrate import solve_ivp

import moyra as ma
from moyra.intrinsic.model import lambdify_plain
from moyra.multibody import RigidBody, GroundBody, Joint, MultibodySystem


def _skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def rigid_mass(m, c, Jc):
    cx = _skew(c)
    M = np.zeros((6, 6))
    M[:3, :3] = m * np.eye(3)
    M[:3, 3:] = -m * cx
    M[3:, :3] = m * cx
    M[3:, 3:] = Jc - m * cx @ cx
    return M


def _setup():
    g = np.array([0.0, 0.0, -9.81])
    m1, c1, J1 = 1.3, np.array([0.25, 0.02, 0.0]), np.diag([0.02, 0.11, 0.12]) + 0.003
    m2, c2, J2 = 0.7, np.array([0.18, -0.01, 0.03]), np.diag([0.01, 0.05, 0.05]) + 0.002
    r_h = np.array([0.5, 0.0, 0.05])                 # hinge-2 location in body-1 axes
    a2 = np.array([0.6, 0.3, 0.74]); a2 /= np.linalg.norm(a2)   # flared axis in body-1 axes
    return g, (m1, c1, J1), (m2, c2, J2), r_h, a2


def _lagrangian_reference(g, b1, b2, r_h, a2):
    m1, c1, J1 = b1
    m2, c2, J2 = b2
    p = ma.DynamicModelParameters(2)
    q = p.q
    F = ma.frames.HomogenousFrame()
    E1 = F.R_rodriguez([0, 1, 0], q[0])
    E1c = E1.Translate(*c1)
    E2c = E1.Translate(*r_h).R_rodriguez(list(a2), q[1]).Translate(*c2)
    mk = lambda m, J: ma.elements.MassMatrix(m, *(float(v) for v in (J[0, 0], J[1, 1], J[2, 2], J[0, 1], J[0, 2], J[1, 2])))
    gv = sym.Matrix(g)
    els = [ma.elements.RigidElement(q, E1c, mk(m1, J1), grav_vec=gv, alt_method=True, simplify=False),
           ma.elements.RigidElement(q, E2c, mk(m2, J2), grav_vec=gv, alt_method=True, simplify=False)]
    sm = ma.SymbolicModel.FromElementsAndForces(q, els)
    s1, s2, d1, d2 = sym.symbols("s1 s2 d1 d2")
    sub = lambda e: e.subs({q[0].diff(t): d1, q[1].diff(t): d2}).subs({q[0]: s1, q[1]: s2})
    fM = lambdify_plain((s1, s2), sub(sm.M))
    ff = lambdify_plain((s1, s2, d1, d2), sub(sm.f))
    def rhs(tt, y):
        M = np.array(fM(y[0], y[1]), dtype=float)
        f = np.array(ff(*y[:4]), dtype=float).reshape(-1)
        return np.concatenate([y[2:], np.linalg.solve(M, -f)])
    return rhs


def test_double_pendulum_flared_hinge_matches_lagrangian():
    g, b1, b2, r_h, a2 = _setup()
    body1 = RigidBody(rigid_mass(*b1), gravity=g, name="b1")
    body2 = RigidBody(rigid_mass(*b2), gravity=g, name="b2")
    ground = GroundBody()
    j0 = Joint("revolute", ground, body1, anchorA={}, anchorB={"r": np.zeros(3)}, axis=[0, 1, 0])
    j1 = Joint("revolute", body1, body2, anchorA={"r": r_h}, anchorB={"r": np.zeros(3)}, axis=a2)
    sysm = MultibodySystem([body1, body2], [j0, j1], alpha=0.0)
    q0 = RigidBody.initial_state()
    y0 = sysm.pack([q0, q0], [0.0, 0.0], [np.zeros(6), np.zeros(6)])
    T = 2.0
    ts = np.linspace(0, T, 41)
    sol = solve_ivp(sysm.rhs, (0, T), y0, method="DOP853", rtol=1e-11, atol=1e-13, t_eval=ts)
    assert sol.status == 0
    ref = solve_ivp(_lagrangian_reference(g, b1, b2, r_h, a2), (0, T), np.zeros(4), method="DOP853", rtol=1e-11, atol=1e-13, t_eval=ts)
    th = sol.y[sysm.NX : sysm.NX + 2]
    assert np.abs(th - ref.y[:2]).max() < 1e-6, np.abs(th - ref.y[:2]).max()
    assert np.ptp(ref.y[1]) > 0.1                                   # the flared hinge really moves
    res = np.array([sysm.velocity_residual(y) for y in sol.y.T])
    assert np.abs(res).max() < 1e-8                                  # velocity-level constraints satisfied


def test_velocity_feedback_damps_initial_violation():
    g, b1, b2, r_h, a2 = _setup()
    body1 = RigidBody(rigid_mass(*b1), gravity=g)
    body2 = RigidBody(rigid_mass(*b2), gravity=g)
    j0 = Joint("revolute", GroundBody(), body1, anchorB={"r": np.zeros(3)}, axis=[0, 1, 0])
    j1 = Joint("revolute", body1, body2, anchorA={"r": r_h}, anchorB={"r": np.zeros(3)}, axis=a2)
    sysm = MultibodySystem([body1, body2], [j0, j1], alpha=5.0)
    q0 = RigidBody.initial_state()
    u1 = np.array([0, 0, 0, 0.1, 0.6, -0.2])                           # inconsistent initial velocity
    y0 = sysm.pack([q0, q0], [0.0, 0.0], [u1, np.zeros(6)])
    assert np.abs(sysm.velocity_residual(y0)).max() > 0.05
    sol = solve_ivp(sysm.rhs, (0, 3.0), y0, method="DOP853", rtol=1e-10, atol=1e-12, t_eval=[3.0])
    assert np.abs(sysm.velocity_residual(sol.y[:, -1])).max() < 1e-3  # e^(-alpha t) decay
    yp = sysm.project_velocities(y0)
    assert np.abs(sysm.velocity_residual(yp)).max() < 1e-12
