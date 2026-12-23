"""Homogenous (SE(3)) frame chain: the double-pendulum frames of the original smoke test plus real checks."""
import numpy as np
import sympy as sym
from sympy.abc import t

import moyra as ma


def _double_pendulum(L1=1.3, L2=0.7):
    p = ma.DynamicModelParameters(2)
    p.L_1 = ma.ModelSymbol(value=L1, string="L_1")  # origin -> first mass
    p.L_2 = ma.ModelSymbol(value=L2, string="L_2")  # first -> second mass
    f1 = ma.frames.HomogenousFrame().R_x(p.q[0]).Translate(0, 0, -p.L_1)
    f2 = f1.R_x(p.q[1]).Translate(0, 0, -p.L_2)
    return p, f1, f2


def _num(expr, p, q, qd=(0.0, 0.0)):
    sub = {p.L_1: p.L_1.value, p.L_2: p.L_2.value, p.q[0]: q[0], p.q[1]: q[1],
           p.qd[0]: qd[0], p.qd[1]: qd[1]}
    return np.array(sym.Matrix(expr).xreplace(sub).evalf().tolist(), dtype=float)


def test_rx_is_active_right_handed_rotation():
    th = 0.37
    R = np.array(ma.frames.HomogenousFrame().R_x(th).A.evalf().tolist(), dtype=float)
    assert np.allclose(R @ [0, 1, 0], [0, np.cos(th), np.sin(th)])
    assert np.allclose(R @ [0, 0, 1], [0, -np.sin(th), np.cos(th)])


def test_double_pendulum_positions():
    p, f1, f2 = _double_pendulum()
    q = (0.4, -0.9)
    L1, L2 = p.L_1.value, p.L_2.value
    r1 = _num(f1.transform_point([0, 0, 0]), p, q)[:, 0]
    assert np.allclose(r1, [0, L1 * np.sin(q[0]), -L1 * np.cos(q[0])])
    r2 = _num(f2.transform_point([0, 0, 0]), p, q)[:, 0]
    s = q[0] + q[1]
    assert np.allclose(r2, [0, L1 * np.sin(q[0]) + L2 * np.sin(s), -L1 * np.cos(q[0]) - L2 * np.cos(s)])


def test_inverse_and_composition():
    p, f1, f2 = _double_pendulum()
    E = np.array(f2.E.xreplace({p.L_1: 1.3, p.L_2: 0.7, p.q[0]: 0.3, p.q[1]: 0.8}).evalf().tolist(), dtype=float)
    Ei = np.array(f2.Inverse().E.xreplace({p.L_1: 1.3, p.L_2: 0.7, p.q[0]: 0.3, p.q[1]: 0.8}).evalf().tolist(), dtype=float)
    assert np.allclose(E @ Ei, np.eye(4), atol=1e-12)
    assert np.allclose(E[:3, :3] @ E[:3, :3].T, np.eye(3), atol=1e-12)
    # f2 == f1 * (R_x(q1) Translate(0, 0, -L2))
    step = ma.frames.HomogenousFrame().R_x(p.q[1]).Translate(0, 0, -p.L_2)
    d = (f1 * step).E - f2.E
    assert all(abs(float(v.xreplace({p.L_1: 1.3, p.L_2: 0.7, p.q[0]: 0.3, p.q[1]: 0.8}))) < 1e-12 for v in d)


def test_body_jacobian_equals_body_velocity():
    """``BodyJacobian(q) q_dot`` is the body-frame twist ``BodyVelocity()`` of the frame chain."""
    p, f1, f2 = _double_pendulum()
    q, qd = (0.45, -0.3), (0.7, 1.9)
    Jb = f2.BodyJacobian(p.q)
    V1 = _num(Jb * p.qd, p, q, qd)[:, 0]
    V2 = _num(f2.BodyVelocity(), p, q, qd)[:, 0]
    assert np.allclose(V1, V2, atol=1e-10)


def test_rodriguez_about_x_equals_rx():
    th = sym.Symbol("th", real=True)
    a = ma.frames.HomogenousFrame().R_rodriguez([1, 0, 0], th).A
    b = ma.frames.HomogenousFrame().R_x(th).A
    assert sym.simplify(a - b) == sym.zeros(3, 3)


def test_pseudo_spatial_frame_keeps_translation_only():
    p, f1, f2 = _double_pendulum()
    ps = f2.PuesdoSpatialFrame()
    assert ps.A == sym.eye(3)
    assert ps.R == f2.R


def test_adjoint_and_velocities():
    """Ad and its inverse, body velocity = body Jacobian times rates, spatial velocity = Ad times body velocity."""
    import sympy as sym
    import moyra as ma

    p = ma.DynamicModelParameters(2)
    F = ma.frames.HomogenousFrame().R_x(p.q[0]).Translate(0, 1, 2).R_z(p.q[1])
    zero = lambda e: sym.simplify(e) == sym.zeros(*e.shape)
    assert zero(F.Adjoint() * F.InvAdjoint() - sym.eye(6))
    assert zero(F.BodyVelocity() - F.BodyJacobian(p.q) * p.qd)
    assert zero(F.SpatialVelocity() - F.Adjoint() * F.BodyVelocity())
