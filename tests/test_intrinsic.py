"""Checks for moyra.intrinsic (intrinsic-modal wing + hinged rigid body, quasi-velocity form).

E1  composite mass matrix at q_w = 0 == moyra Lagrangian (notebook-style) mass matrix, for all theta
E2  rigid hinged body (no wing coupling) == moyra Lagrangian pendulum, full nonlinear incl. gravity
E3  energy conservation of the coupled system (gyroscopic and J-dot terms correct)
E4  symbolic assembly == numeric assembly
"""

import numpy as np
import pytest
import sympy as sym
import sympy.physics.mechanics as me
from sympy.abc import t
from scipy.integrate import solve_ivp

import moyra as ma
from moyra.intrinsic import HingedRigidBody, IntrinsicModalBody, QuasiVelocityModel
from moyra.intrinsic.model import lambdify_plain

RNG = np.random.default_rng(7)


def _fwt_params():
    m = 0.9
    Jc = np.diag([0.031, 0.007, 0.036]) + np.array([[0, 0.002, 0.001], [0.002, 0, 0.0015], [0.001, 0.0015, 0]])
    com = [0.11, 0.37, -0.02]
    hinge_point = [0.0, 0.05, 0.01]
    Lam = 0.31
    axis = [np.cos(Lam), np.sin(Lam), 0.0]
    return m, Jc, com, hinge_point, axis


def _reference_model(Phi, m, Jc, com, hp, axis, sign, gravity=None):
    """moyra Lagrangian model: linear modal wing (hinge pose = X_h + S q, I + [R q]x) + hinged rigid body."""
    Nm = Phi.shape[0]
    p = ma.DynamicModelParameters(Nm + 1)
    q = p.q
    qw = sym.Matrix(q[:Nm])
    theta = q[Nm]
    S = sym.Matrix(Phi[:, :3].T)
    R = sym.Matrix(Phi[:, 3:].T)
    # node at the origin of its own frame; the hinge point sits at `hp` from the node (massless link)
    E_h = ma.frames.HomogenousFrame().Translate(*(S * qw)).Rotate(sym.eye(3) + ma.Wedge(R * qw)).Translate(*hp)
    E_c = E_h.R_rodriguez(axis, sign * theta).Translate(*com)
    Me = ma.elements.MassMatrix(m, *(float(v) for v in (Jc[0, 0], Jc[1, 1], Jc[2, 2], Jc[0, 1], Jc[0, 2], Jc[1, 2])))
    gv = sym.Matrix(gravity) if gravity is not None else sym.zeros(3, 1)
    ele = ma.elements.RigidElement(q, E_c, Me, grav_vec=gv, alt_method=True, simplify=False)
    return ele.to_symbolic_model(), q, Nm


def test_E1_mass_matrix_matches_lagrangian():
    Nm = 4
    Phi = RNG.normal(size=(Nm, 6)) * 0.3
    m, Jc, com, hp, axis = _fwt_params()
    for sign in (+1, -1):
        sm, q, _ = _reference_model(Phi, m, Jc, com, hp, axis, sign)
        body = IntrinsicModalBody(omega=np.ones(Nm), node_modes={0: Phi})
        att = HingedRigidBody(0, axis, m, Jc, com=com, hinge_point=hp, sign=sign)
        model = QuasiVelocityModel(body, [att])
        # modal wing mass: identity block (mass-orthonormal modes)
        M_ref = sm.M.subs({qi: 0 for qi in q[:Nm]})
        M_ref = lambdify_plain(q[Nm], M_ref)
        for th in (0.0, 0.37, -1.1):
            x = np.zeros(2 * Nm + 2)
            x[-1] = th
            M_int, _ = model.mass_and_force(x)
            M_lag = np.array(M_ref(th), dtype=float)
            M_lag[:Nm, :Nm] += np.eye(Nm)
            assert np.allclose(M_int, M_lag, atol=1e-10), (sign, th)


def _eval_lag_rhs(sm, q, th, thd):
    """theta_ddot of a single-DOF Lagrangian model at (theta, thd)."""
    th_s, thd_s = sym.symbols("th_s thd_s")
    sub = lambda e: e.subs({q[0].diff(t): thd_s}).subs({q[0]: th_s})
    M = float(sub(sm.M)[0, 0].subs({th_s: th, thd_s: thd}))
    f = float(sub(sm.f)[0].subs({th_s: th, thd_s: thd}))
    return -f / M


def test_E2_hinged_body_matches_lagrangian_pendulum_with_gravity():
    m, Jc, com, hp, axis = _fwt_params()
    g = [0.3, -0.2, -9.81]
    sign = -1
    # reference: 1-DOF Lagrangian (no wing)
    p = ma.DynamicModelParameters(1)
    q = p.q
    E_c = ma.frames.HomogenousFrame().Translate(*hp).R_rodriguez(axis, sign * q[0]).Translate(*com)
    Me = ma.elements.MassMatrix(m, *(float(v) for v in (Jc[0, 0], Jc[1, 1], Jc[2, 2], Jc[0, 1], Jc[0, 2], Jc[1, 2])))
    ele = ma.elements.RigidElement(q, E_c, Me, grav_vec=sym.Matrix(g), alt_method=True, simplify=False)
    sm = ele.to_symbolic_model()

    # intrinsic: one decoupled dummy mode, Phi = 0
    body = IntrinsicModalBody(omega=[1.0], node_modes={0: np.zeros((1, 6))})
    att = HingedRigidBody(0, axis, m, Jc, com=com, hinge_point=hp, sign=sign, gravity=g)
    model = QuasiVelocityModel(body, [att])
    for th, thd in [(0.2, 0.0), (-0.7, 1.3), (1.1, -2.0)]:
        ref = _eval_lag_rhs(sm, q, th, thd)
        # state: q1, thd, q2, th
        x = np.array([0.0, thd, 0.0, th])
        got = model.rhs(0.0, x)[1]
        assert np.isclose(got, ref, rtol=1e-9, atol=1e-9), (th, thd, got, ref)


def _coupled_model(Nm=5, K=3.0, B=0.0):
    Phi = RNG.normal(size=(Nm, 6)) * 0.4
    omega = np.linspace(2.0, 9.0, Nm)
    m, Jc, com, hp, axis = _fwt_params()
    body = IntrinsicModalBody(omega=omega, node_modes={3: Phi})
    att = HingedRigidBody(3, axis, m, Jc, com=com, hinge_point=hp, stiffness=K, damping=B, theta0=0.1)
    return QuasiVelocityModel(body, [att])


def test_E3_energy_conserved():
    model = _coupled_model()
    Nm = model.Nm
    x0 = RNG.normal(size=model.n + Nm + model.p) * 0.3
    sol = solve_ivp(model.rhs, (0, 4.0), x0, method="DOP853", rtol=1e-11, atol=1e-12, dense_output=False, t_eval=np.linspace(0, 4, 41))
    E = np.array([model.energy(x) for x in sol.y.T])
    assert np.abs(E - E[0]).max() < 1e-8 * max(1.0, abs(E[0]))


def test_E3b_damping_dissipates():
    model = _coupled_model(B=0.5)
    x0 = RNG.normal(size=model.n + model.Nm + model.p) * 0.3
    sol = solve_ivp(model.rhs, (0, 4.0), x0, method="DOP853", rtol=1e-10, atol=1e-12, t_eval=np.linspace(0, 4, 41))
    E = np.array([model.energy(x) for x in sol.y.T])
    assert E[-1] < E[0] and np.all(np.diff(E) < 1e-9)


def test_E4_symbolic_equals_numeric():
    Nm = 3
    Phi = RNG.normal(size=(Nm, 6)) * 0.4
    m, Jc, com, hp, axis = _fwt_params()
    G1 = RNG.normal(size=(Nm,) * 3) * 0.2
    G2 = RNG.normal(size=(Nm,) * 3) * 0.2
    body = IntrinsicModalBody(omega=[2.0, 5.0, 7.0], gamma1=G1, gamma2=G2, node_modes={"h": Phi})
    att = HingedRigidBody("h", axis, m, Jc, com=com, hinge_point=hp, stiffness=2.0, damping=0.1, gravity=[0, 0, -9.81])
    model = QuasiVelocityModel(body, [att])
    s = model.symbolic()
    x = RNG.normal(size=model.n + Nm + 1) * 0.5
    sub = {}
    for i in range(Nm):
        sub[s["q1"][i]] = x[i]
        sub[s["q2"][i]] = x[model.n + i]
    sub[s["thd"][0]] = x[Nm]
    sub[s["th"][0]] = x[-1]
    M_sym = np.array(s["M"].subs(sub).evalf(), dtype=float)
    h_sym = np.array(s["h"].subs(sub).evalf(), dtype=float).reshape(-1)
    M_num, h_num = model.mass_and_force(x)
    F1, F2 = body.wing_force(x[:Nm], x[model.n : model.n + Nm])
    h_num[:Nm] += F1
    assert np.allclose(M_sym, M_num, atol=1e-10)
    assert np.allclose(h_sym, h_num, atol=1e-10)
    F2_sym = np.array(s["q2_dot"].subs(sub).evalf(), dtype=float).reshape(-1)
    assert np.allclose(F2_sym, F2, atol=1e-10)
