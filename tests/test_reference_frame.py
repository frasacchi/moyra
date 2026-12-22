"""``ReferenceFrame`` (Euler parameters / Euler angles): orthonormality, unit-norm constraint, helper methods."""
import numpy as np
import sympy as sym
from sympy.abc import t

from moyra.frames.reference_frame import ReferenceFrame


def _euler_frame():
    e = sym.Matrix([sym.Function(f"e{i}")(t) for i in range(4)])
    r = sym.Matrix([sym.Function(f"r{i}")(t) for i in range(3)])
    return e, r, ReferenceFrame.EulerParameters(r, e)


def test_euler_parameter_rotation_on_unit_sphere():
    e, r, f = _euler_frame()
    rng = np.random.default_rng(0)
    v = rng.normal(size=4)
    v /= np.linalg.norm(v)
    A = np.array(f.A.xreplace(dict(zip(e, v))).evalf().tolist(), dtype=float)
    assert np.allclose(A @ A.T, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(A), 1.0)
    # rotation by 90 deg about z: e = (cos 45, 0, 0, sin 45): x -> y
    c = np.sqrt(0.5)
    Az = np.array(f.A.xreplace(dict(zip(e, [c, 0, 0, c]))).evalf().tolist(), dtype=float)
    assert np.allclose(Az @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_euler_parameter_norm_is_not_enforced_but_constraint_is_available():
    e, r, f = _euler_frame()
    v = np.array([2.0, 0.0, 0.0, 0.0])  # not unit: A = |v|^2 I
    A = np.array(f.A.xreplace(dict(zip(e, v))).evalf().tolist(), dtype=float)
    assert np.allclose(A, 4.0 * np.eye(3))
    c = ReferenceFrame.unit_norm_constraint(e)
    assert float(c.xreplace(dict(zip(e, v)))) == 3.0
    assert float(c.xreplace(dict(zip(e, [1, 0, 0, 0])))) == 0.0


def test_helpers_keep_the_frame_consistent():
    e, r, f = _euler_frame()
    f2 = f.simplify()
    sub = dict(zip(e, [0.5, 0.5, 0.5, 0.5]))
    assert np.allclose(np.array(f2.A.xreplace(sub).evalf().tolist(), dtype=float), np.array(f.A.xreplace(sub).evalf().tolist(), dtype=float))
    f3 = f.subs(sub)
    assert np.allclose(np.array(f3.A.tolist(), dtype=float), np.array(f.A.xreplace(sub).evalf().tolist(), dtype=float))
    ps = f.PuesdoSpatialFrame()
    assert ps.A == sym.eye(3) and ps.R == f.R
