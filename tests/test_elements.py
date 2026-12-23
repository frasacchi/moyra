"""Element energies / mass matrices: spring, damper, mass-matrix helper, modal element (index regression), rigid element."""
import numpy as np
import pytest
import sympy as sym
from sympy.abc import t

import moyra as ma
from moyra.elements import Damper, MassMatrix, ModalElement, RigidElement, Spring


@pytest.fixture
def p():
    p = ma.DynamicModelParameters(3)
    p.k = ma.ModelSymbol(value=2.5, string="k")
    p.c = ma.ModelSymbol(value=0.4, string="c")
    return p


def test_spring_element(p):
    sp = Spring(p.q, p.q[1], p.k)
    assert sym.simplify(sp.pe - sym.Rational(1, 2) * p.k * p.q[1] ** 2) == 0
    assert sp.ke == 0
    assert sp.rdf == 0
    assert sp.M == sym.zeros(3)


def test_spring_function_stiffness_is_potential(p):
    """A ``sympy.Function`` spring constant is taken to be the potential itself (non-linear spring hook)."""
    U = sym.Function("U")(t)
    assert Spring(p.q, p.q[0], U).pe == U


def test_damper_element(p):
    dp = Damper(p.q, p.qd[2], p.c)
    assert sym.simplify(dp.rdf - sym.Rational(1, 2) * p.c * p.qd[2] ** 2) == 0
    assert dp.ke == 0 and dp.pe == 0
    assert dp.M == sym.zeros(3)


def test_spring_damper_equations_of_motion(p):
    """Spring + damper on one coordinate: ``f = k q + c qd`` and zero mass."""
    sm = Spring(p.q, p.q[1], p.k).to_symbolic_model()
    assert sym.simplify(sm.f[1] - p.k * p.q[1]) == 0
    assert sm.f[0] == 0 and sm.f[2] == 0
    smd = Damper(p.q, p.qd[1], p.c).to_symbolic_model()
    assert sym.simplify(smd.f[1] - p.c * p.qd[1]) == 0


def test_mass_matrix_helper():
    M = MassMatrix(2.0, 1.0, 2.0, 3.0, 0.1, 0.2, 0.3)
    assert M.shape == (6, 6)
    assert M[:3, :3] == 2.0 * sym.eye(3)
    assert np.allclose(np.array(M[3:, 3:].tolist(), dtype=float),
                       [[1.0, 0.1, 0.2], [0.1, 2.0, 0.3], [0.2, 0.3, 3.0]])


def test_modal_element_mass_sits_on_its_own_coordinate(p):
    """Regression: ``M_trace[k]`` belongs on the position of ``q_f[k]`` in ``q`` (not on ``[k, k]``)."""
    q = p.q
    m1, m2 = sym.symbols("m1 m2")
    k1, k2 = sym.symbols("k1 k2")
    el = ModalElement(q, ma.frames.HomogenousFrame(), [q[1], q[2]], [m1, m2], [k1, k2], simplify=False)
    assert list(el.M.diagonal()) == [0, m1, m2]
    assert sym.simplify(el.ke - sym.Rational(1, 2) * (m1 * p.qd[1] ** 2 + m2 * p.qd[2] ** 2)) == 0
    assert sym.simplify(el.pe - sym.Rational(1, 2) * (k1 * q[1] ** 2 + k2 * q[2] ** 2)) == 0
    # interleaved subset (the 2-wing notebook: right wing = even modes, left wing = odd modes)
    p5 = ma.DynamicModelParameters(5)
    ms = sym.symbols("a0 a2 a4")
    ks = sym.symbols("b0 b2 b4")
    even = ModalElement(p5.q, ma.frames.HomogenousFrame(), [p5.q[0], p5.q[2], p5.q[4]], ms, ks, simplify=False)
    assert list(even.M.diagonal()) == [ms[0], 0, ms[1], 0, ms[2]]
    odd_ms = sym.symbols("c1 c3")
    odd = ModalElement(p5.q, ma.frames.HomogenousFrame(), [p5.q[1], p5.q[3]], odd_ms, sym.symbols("d1 d3"), simplify=False)
    assert list(odd.M.diagonal()) == [0, odd_ms[0], 0, odd_ms[1], 0]


def test_modal_element_equations_of_motion(p):
    q = p.q
    m, k = sym.symbols("m k_m")
    sm = ModalElement(q, ma.frames.HomogenousFrame(), [q[2]], [m], [k], simplify=False).to_symbolic_model()
    assert sym.simplify(sm.M[2, 2] - m) == 0
    assert sym.simplify(sm.f[2] - k * q[2]) == 0


def test_pendulum_rigid_element_energy_and_mass():
    p = ma.DynamicModelParameters(1)
    p.m = ma.ModelSymbol(value=1.7, string="m")
    p.L = ma.ModelSymbol(value=0.9, string="L")
    p.g = ma.ModelSymbol(value=9.81, string="g")
    frame = ma.frames.HomogenousFrame().R_x(p.q[0]).Translate(0, 0, -p.L)
    ele = RigidElement.point_mass(p.q, frame, p.m, grav_vec=sym.Matrix([0, 0, -p.g]), simplify=True)
    assert sym.simplify(ele.M[0, 0] - p.m * p.L ** 2) == 0
    # potential m g z with z = -L cos(q), up positive
    assert sym.simplify(ele.pe - (-p.m * p.g * p.L * sym.cos(p.q[0]))) == 0
    sm = ele.to_symbolic_model()
    # m L^2 qdd + m g L sin(q) = 0
    assert sym.simplify(sm.f[0] - p.m * p.g * p.L * sym.sin(p.q[0])) == 0


def test_modal_element_weight_equals_lumped_masses(p):
    """``S_g`` of nodal masses: the potential equals ``-sum m g . (displacement of each centre of mass)``."""
    rng = np.random.default_rng(0)
    m, phi_t, phi_r, off = rng.uniform(1, 2, 5), rng.normal(size=(5, 3, 2)), rng.normal(size=(5, 3, 2)), rng.normal(size=(5, 3))
    S_g = ModalElement.mass_weighted_modes(m, phi_t, phi_r, off)
    g = np.array([0.5, -1.0, 9.81])
    q = p.q
    el = ModalElement(q, ma.frames.HomogenousFrame(), [q[2], q[0]], [1, 1], [0, 0], S_g=S_g, grav_vec=list(g))
    val = np.array([0.3, 0.7, -0.4])
    a = val[[2, 0]]
    ref = -sum(m[n] * g @ (phi_t[n] @ a + np.cross(phi_r[n] @ a, off[n])) for n in range(5))
    assert np.isclose(float(el.pe.subs(dict(zip(q, val)))), ref)
    assert np.allclose(np.array(el.to_symbolic_model().f.tolist(), dtype=float)[[2, 0], 0], -S_g.T @ g)
    assert ModalElement(q, ma.frames.HomogenousFrame(), [q[0]], [1], [0]).grav_pe == 0
    with pytest.raises(ValueError):
        ModalElement(q, ma.frames.HomogenousFrame(), [q[0]], [1], [0], S_g=S_g, grav_vec=list(g))


@pytest.mark.parametrize("expr, value", [("x + 1", 1.5), ({sym.Symbol("x"): sym.Symbol("x") ** 2}, None), ([sym.Symbol("x"), "x"], None)])
def test_lambdify_patch_keeps_unusual_expression_types(expr, value):
    """Regression: strings and dicts were passed to ``cse`` and evaluated to something else."""
    from sympy.utilities.lambdify import _EvaluatorPrinter

    x = sym.Symbol("x")
    patched = _EvaluatorPrinter.doprint
    got = sym.lambdify(x, expr)(0.5)
    try:
        _EvaluatorPrinter.doprint = _EvaluatorPrinter._orig_doprint
        assert got == sym.lambdify(x, expr)(0.5)
    finally:
        _EvaluatorPrinter.doprint = patched
    assert value is None or got == value


def test_numeric_model_with_velocities():
    """``NumericModel`` of a double pendulum: functions of coordinates *and* velocities (the CSE of the lambdify patch must not separate q(t) from its derivative)."""
    from moyra.elements import RigidElement

    p = ma.DynamicModelParameters(2)
    p.L = ma.ModelSymbol(value=0.7, string="L")
    p.m = ma.ModelSymbol(value=1.3, string="m")
    p.g = ma.ModelSymbol(value=9.81, string="g")
    f1 = ma.frames.HomogenousFrame().R_x(p.q[0]).Translate(0, 0, -p.L)
    f2 = f1.R_x(p.q[1]).Translate(0, 0, -p.L)
    gv = sym.Matrix([0, 0, -p.g])
    sm = ma.SymbolicModel.FromElementsAndForces(p.q, [RigidElement.point_mass(p.q, f, p.m, gv) for f in (f1, f2)])
    nm = ma.NumericModel.from_SymbolicModel(p, sm)
    a, b, w, v = 0.4, -0.7, 1.1, 0.6
    acc = nm.deriv([a, b, w, v], p.GetNumericTuple([a, b, w, v], 0), 0)
    L, m, g = 0.7, 1.3, 9.81
    c, s = np.cos(b), np.sin(b)
    M = m * L**2 * np.array([[3 + 2 * c, 1 + c], [1 + c, 1]])
    h = m * L**2 * s * np.array([-(2 * w * v + v**2), w**2]) + m * g * L * np.array([2 * np.sin(a) + np.sin(a + b), np.sin(a + b)])
    assert np.allclose(acc, [w, v, *np.linalg.solve(M, -h)])
