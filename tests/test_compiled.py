"""Compiled models (JAX, C code) against the NumPy models.  Needs JAX; the C code needs gcc as well."""
import pathlib
import shutil
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from moyra.beam.euler_beam import EulerChebyshevBeam  # noqa: E402
from moyra.compiled.ccode import c_function, compile_c  # noqa: E402
from moyra.compiled.multibody import CompiledSystem  # noqa: E402
from moyra.multibody import FloatingBeamBody, GroundBody, Joint, MultibodySystem, RigidBody  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "Examples" / "flag"))
from flag_compiled import compiled_flag  # noqa: E402

gcc = pytest.mark.skipif(shutil.which("gcc") is None, reason="no gcc")
close = lambda a, b, tol: np.abs(np.asarray(a) - np.asarray(b)).max() <= tol * np.abs(np.asarray(b)).max()


def disturbed(system, y, seed=0):
    """Arbitrary state: positions, orientations, shapes and velocities that need not fit the joints."""
    rng, y = np.random.default_rng(seed), y.copy()
    xs, th, _ = system.split(y)
    for b, x in zip(system.bodies, xs):
        k = 0 if isinstance(b, RigidBody) else 3
        x[:k] += rng.standard_normal(k)
        q = rng.standard_normal(4)
        x[k : k + 4] = q / np.linalg.norm(q)
        x[k + 4 :] += 0.4 * rng.standard_normal(x.size - k - 4)
    th += rng.standard_normal(th.size)
    y[system.NX + system.NT :] = 2 * rng.standard_normal(system.NU)
    return y


@pytest.fixture(scope="module", params=["spherical", "fixed"])
def flag(request):
    return compiled_flag(2, request.param)


def test_flag_equations(flag):
    fl, m = flag
    f = jax.jit(m.rhs)
    for seed in range(3):
        y = disturbed(fl.system, fl.initial_state(), seed)
        assert close(f(y, m.vector()), fl.system.rhs(0, y), 1e-10)
    y = fl.initial_state()
    assert np.isclose(m.energy(y, m.vector()).sum(), fl.energy(y), rtol=1e-12)
    assert np.abs(m.gaps(y, m.vector())).max() < 1e-14


def test_parameters_are_those_of_the_model(flag):
    """Changing a parameter of the compiled flag equals a new NumPy model."""
    from flag_moyra import FlexibleFlag

    fl, m = flag
    new = dict(EI=1.3 * m.parameters["EI"], La=0.45, ma=0.02, H=0.35, m=0.004)
    other = FlexibleFlag(2, fl.corners, **{k: float(v) for k, v in new.items()})
    y = disturbed(other.system, other.initial_state())
    assert close(jax.jit(m.rhs)(y, m.vector(**new)), other.system.rhs(0, y), 1e-10)


def wing_with_hinge():
    """Beam clamped to the ground, a rigid body on a flared hinge with spring and damper: the angle of the hinge is a state."""
    beam = FloatingBeamBody(EulerChebyshevBeam(1.0, 1.5, (1e-3, 2e-3, 1e-3), 30.0, 20.0, 300.0, EI12=3.0, n_theta=3, n_psi=2, n_phi=2, n_s=8, n_g=6), (0, 0, -9.81), name="wing")
    c = np.array([0.02, 0.1, 0.0])
    S = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
    tip = RigidBody(np.block([[0.3 * np.eye(3), -0.3 * S], [0.3 * S, np.diag([4e-3, 1e-3, 4.5e-3])]]), (0, 0, -9.81), name="tip")
    joints = [Joint("clamp", GroundBody(), beam, None, {"at": "root"}),
              Joint("revolute", beam, tip, {"at": "tip", "r": [0.01, 0.02, 0.0]}, {"r": [0.0, -0.01, 0.0]}, axis=[np.cos(0.2), np.sin(0.2), 0], stiffness=0.4, damping=0.03, theta0=0.1, name="hinge")]
    s = MultibodySystem([beam, tip], joints)
    return s, s.pack([beam.initial_state(), tip.initial_state()], [0.0], [np.zeros(beam.n_u), np.zeros(6)])


def test_dependent_joints_are_refused():
    from flag_moyra import FlexibleFlag, rod_frame

    fl = FlexibleFlag(2)
    P = [np.array([0.0, 0.0, -h]) for h in (0.5, 1.1, 1.5, 0.9)]  # all legs on one vertical line
    xs = [fl.arm.initial_state(rod_frame(0 * P[0], P[0]))] + [leg.initial_state(P[k], rod_frame(P[k], P[(k + 1) % 4])) for k, leg in enumerate(fl.legs)]
    with pytest.raises(ValueError, match="17 of the 18"):
        CompiledSystem(fl.system, fl.system.pack(xs, [], [np.zeros(b.n_u) for b in fl.system.bodies]))


def test_rod_between_ball_joints_turns_freely():
    """A hanging rod may turn about its own axis: two zero eigenvalues, although joint errors decay.  Such a system is not for continuation codes."""
    from flag_moyra import FlexibleFlag, rod_frame

    fl = FlexibleFlag(2, pivot="hinge")
    s = MultibodySystem([fl.arm, fl.legs[0]], fl.system.joints[:2])
    A, B = np.array([0.0, 0.0, -0.5]), np.array([0.0, 0.0, -1.1])
    y = s.pack([fl.arm.initial_state(rod_frame(0 * A, A)), fl.legs[0].initial_state(A, rod_frame(A, B))], [0.0], [np.zeros(6), np.zeros(fl.legs[0].n_u)])
    m = CompiledSystem(s, y)
    P = m.vector(alpha=20.0, gamma=20.0)
    assert np.abs(jax.jit(m.rhs)(y, P)).max() < 1e-8
    lam = np.sort(np.abs(np.linalg.eigvals(jax.jit(m.jacobian)(y, P))))
    assert lam[1] < 1e-3 and lam[2] > 1.0


def test_hinge_with_spring_and_damper():
    s, y0 = wing_with_hinge()
    m = CompiledSystem(s, y0)
    y = disturbed(s, y0)
    assert close(jax.jit(m.rhs)(y, m.vector()), s.rhs(0, y), 1e-10)
    assert "spin" not in m.parameters  # the position of the tip is not a state
    P = m.vector(alpha=3.0, gamma=2.0, c_mat=1e-3)
    assert close(jax.jit(m.jacobian)(y, P), jax.jit(jax.jacfwd(m.rhs))(y, P), 1e-10)


@pytest.fixture(scope="module")
def spinning():
    return compiled_flag(2, "fixed", "hinge")


SPIN = dict(spin=1.7, alpha=3.0, gamma=5.0, c_mat=1e-3, d_pivot=0.01, d_flag=0.02)


def test_jacobian_with_all_extensions(spinning):
    fl, m = spinning
    y, P = disturbed(fl.system, fl.initial_state()), m.vector(**SPIN)
    assert close(jax.jit(m.jacobian)(y, P), jax.jit(jax.jacfwd(m.rhs))(y, P), 1e-10)


def test_turning_axes(spinning):
    """The motion in the turning axes, turned back, is the motion in fixed axes: here for a pivot that is a ball joint, whose ground cannot be felt."""
    fl, m = compiled_flag(2, "fixed")
    rng = np.random.default_rng(1)
    y0 = fl.initial_state()  # closed joints: otherwise the velocities of the turning axes do not fit them
    y0[m.NX :] += 0.5 * rng.standard_normal(m.NU)
    y0 = fl.system.project_velocities(y0)
    T, Om, out = 0.02, 3.0, []
    from scipy.integrate import solve_ivp

    f = jax.jit(m.rhs)
    for w in (0.0, Om):
        P = m.vector(spin=w)
        out.append(solve_ivp(lambda t, y: f(y, P), (0, T), y0, rtol=1e-9, atol=1e-11, method="DOP853").y[:, -1])
    (xa, _, ua), (xb, _, ub) = (fl.system.split(y) for y in out)
    c, s = np.cos(Om * T), np.sin(Om * T)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    for a, b in zip(xa[1:], xb[1:]):
        assert np.allclose(a[:3], R @ b[:3], atol=1e-8) and np.allclose(a[7:], b[7:], atol=1e-7)
    assert all(np.allclose(a, b, atol=1e-4) for a, b in zip(ua, ub))


def test_errors_of_the_joints_decay(spinning):
    """gamma and alpha: position and velocity errors of the joints fall like exp(-gamma t) and exp(-alpha t)."""
    fl, m = spinning
    y = fl.initial_state([0, 0, 0])
    y = y + 1e-6 * np.random.default_rng(2).standard_normal(y.size)
    for b, x in zip(fl.system.bodies, fl.system.split(y)[0]):
        k = 0 if isinstance(b, RigidBody) else 3
        x[k : k + 4] /= np.linalg.norm(x[k : k + 4])  # the length of the quaternions has its own decay
    y[m.NX + m.NT : m.NX + m.NT + 3] = 0.0  # the pivot point rests: the position of the arm is not a state
    P, f = m.vector(gamma=7.0, alpha=4.0), jax.jit(m.rhs)
    dy = np.asarray(f(y, P))
    g, gd = jax.jvp(lambda q: m.gaps(q, P), (y,), (dy,))
    n = m.m
    # d/dt gap = A u - gamma gap: position errors decay once the velocities fit.  Rotation errors are linearised: remainder of second order
    assert np.abs(g[:n]).max() > 1e-6 and np.allclose(gd[:n], g[n:] - 7.0 * g[:n], rtol=0, atol=5e-9)
    assert np.allclose(gd[n:], -4.0 * g[n:], rtol=0, atol=1e-10)


# ====================================================================== C code
def test_c_code_of_single_operations():
    if shutil.which("gcc") is None:
        pytest.skip("no gcc")
    rng = np.random.default_rng(3)
    A, B, v = rng.standard_normal((4, 3)), rng.standard_normal((3, 5)), rng.standard_normal(3)
    S = np.eye(4) * 5 + (lambda q: q @ q.T)(rng.standard_normal((4, 4)))
    tests = {
        "mix": (lambda A, B, v: (A @ B, A.T, (A * v).sum(0), jnp.einsum("ij,jk,j->ik", A, B, v)), (A, B, v)),
        "shape": (lambda A, B, v: (jnp.concatenate([A[1:3, ::2].T, B[:2, 1:3]]), A.reshape(2, 6)[1], jnp.stack([v, v[::1] * 2, -v]).reshape(-1), jnp.pad(v, (1, 2))), (A, B, v)),
        "fun": (lambda A, v: (jnp.sin(1e3 * A), jnp.cos(A) ** 3, jnp.arctan2(A, v), jnp.sqrt(jnp.abs(A)), jnp.exp(A) / (1 + A**2), jnp.where(A > 0, A, 2.0), jnp.tanh(A), 1 / v**2, jnp.maximum(A, v)), (A, v)),
        "solve": (lambda S, A: (jnp.linalg.cholesky(S), jax.scipy.linalg.cho_solve((jnp.linalg.cholesky(S), True), A), jax.scipy.linalg.solve_triangular(S, A, trans=1), jax.scipy.linalg.solve_triangular(S, A[:, 0], lower=True)), (S, A)),
        "deriv": (lambda S, v: (jax.jacfwd(lambda q: jnp.linalg.cholesky(S + jnp.sum(q**2) * jnp.eye(4)) @ jnp.ones(4))(v), jax.grad(lambda q: jnp.sin(q @ q))(v)), (S, v)),
        "constant": (lambda v: (jnp.eye(3) * 2.0, jnp.zeros(4), v * 0.0 + 1.0), (v,)),
    }
    fs = [c_function(k, f, a) for k, (f, a) in tests.items()]
    lib = compile_c(fs)
    for k, (f, a) in tests.items():
        for got, want in zip(lib.function(k)(*a), f(*a)):
            assert got.shape == want.shape and np.allclose(got, want, rtol=1e-13, atol=1e-14), k


def test_sine_and_cosine():
    """The functions of the C code, over many periods and next to multiples of pi/2."""
    if shutil.which("gcc") is None:
        pytest.skip("no gcc")
    k = np.arange(-300, 300)
    x = np.concatenate([np.linspace(-1e4, 1e4, 4001), k * np.pi / 2, k * np.pi / 2 + 1e-9, k * np.pi / 4, [0.0]])
    s, c = compile_c([c_function("sc", lambda x: (jnp.sin(x), jnp.cos(x)), (x,))]).function("sc")(x)
    assert np.abs(s - np.sin(x)).max() < 3e-16 and np.abs(c - np.cos(x)).max() < 3e-16


def test_unsupported_operations_are_reported():
    with pytest.raises(NotImplementedError):
        c_function("loop", lambda x: jax.lax.while_loop(lambda a: a.sum() < 10, lambda a: 2 * a, x), (np.ones(2),))


@gcc
def test_c_code_of_the_flag(spinning):
    fl, m = spinning
    y, P = disturbed(fl.system, fl.initial_state()), m.vector(**SPIN)
    dP = np.random.default_rng(0).standard_normal(P.size) * np.abs(P)
    fs = [c_function("rhs", m.rhs, (y, P)), c_function("jac", m.jacobian, (y, P)), c_function("dp", m.parameter_derivative, (y, P, dP)), c_function("energy", m.energy, (y, P))]
    lib = compile_c(fs)
    assert close(lib.function("rhs")(y, P), jax.jit(m.rhs)(y, P), 1e-12)
    assert close(lib.function("jac")(y, P), jax.jit(m.jacobian)(y, P), 1e-12)
    assert close(lib.function("dp")(y, P, dP), jax.jit(m.parameter_derivative)(y, P, dP), 1e-11)
    assert close(lib.function("energy")(y, P), jax.jit(m.energy)(y, P), 1e-13)


@gcc
def test_c_code_of_a_wing():
    """Aeroelastic model with folding wingtip: C code against NumPy, Jacobian against complex steps, parameter derivative against differences."""
    from moyra.compiled.wing import CompiledWing
    from moyra.multibody.aero import ffwt_aeroelastic

    ae = ffwt_aeroelastic(3, 2, n_theta=2, n_psi=1, n_phi=1, n_s=4)
    ae.set_values(U_inf=20.0, Aoa=0.05)
    ae.C_s = np.random.default_rng(1).standard_normal(ae.C_s.shape)  # not symmetric: checks the order of the entries
    m = CompiledWing(ae)
    X = 0.1 * np.random.default_rng(0).standard_normal((ae.nX, 1))
    names = ["U_inf", "Aoa", "Sweep_f"]
    F, J, G = m.reference(X, names)
    X, P = X[:, 0], m.vector()
    owner = [k for k, v in m.parameters.items() for _ in range(v.size)]
    lib = compile_c([c_function("rhs", m.rhs, (X, P)), c_function("jac", m.jacobian, (X, P)), c_function("dp", m.parameter_derivative, (X, P, P))])
    assert close(lib.function("rhs")(X, P), F[:, 0], 1e-11)
    assert close(lib.function("jac")(X, P), J[:, :, 0], 1e-11)
    for i, n in enumerate(names):
        assert close(lib.function("dp")(X, P, np.array([float(o == n) for o in owner])), G[:, i, 0], 1e-8)


@gcc
@pytest.mark.parametrize("corners, bound", [("spherical", 2e-8), ("fixed", 1e-10)])
def test_energy_of_the_compiled_flag(corners, bound):
    """Half a second of motion: energy and joints."""
    from flag_compiled import simulate

    t, y, E = simulate(corners, n=2, T=0.5, rtol=1e-8)
    assert np.abs(E.sum(1) - E[0].sum()).max() < bound and np.ptp(E, axis=0).max() > 1e-2
