"""Support joint (plunge, yaw, pitch, roll), fuselage with two wings, trim and stability of a free aircraft."""
import numpy as np
import pytest
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from moyra.multibody import SymbolicJoint, SymbolicMultibodySystem, SymbolicRigidBody, ffwt_aeroelastic, ffwt_system

ALL = ("plunge", "yaw", "pitch", "roll")
WING = dict(L_w=1.0, rho_w=0.6, EIx_w=6.0, GJ_w=4.0, EIz_w=80.0, Irot_w=(1e-4, 4e-4, 4e-4), m_f=0.1, X_f=(0.01, 0.12, 0.0), I_f=(1e-3, 2e-4, 1.2e-3, 1e-4, 0, 0), Lambda=-0.3, m_b=0.9, X_b=(-0.05, 0, 0.01),
            I_b=(3e-3, 1e-2, 1e-2, 0, 0, 0))
SMALL = dict(n_theta=2, n_psi=1, n_phi=1, n_s=6, sides=("R", "L"))


def rigid(free, spring=True, minimal=True, offset=(0.03, 0.0, -0.02)):
    """One rigid body on a support, held at the point ``offset`` of the body."""
    b = SymbolicRigidBody("body", params="b")
    s = SymbolicMultibodySystem([b], [SymbolicJoint("support", "support", None, b, offsetB=offset, free=free, spring=spring, R_rest=sp.Matrix(Rotation.from_euler("y", 0.2).as_matrix()))], minimal=minimal)
    s.set_values(m_b=1.3, X_b=(0.1, 0.02, -0.03), I_b=(0.02, 0.03, 0.04, 1e-3, 2e-3, -1e-3))
    return s


SETS = [(), ("plunge",), ("yaw",), ("pitch",), ("roll",), ("yaw", "pitch"), ("yaw", "roll"), ("pitch", "roll"), ("yaw", "pitch", "roll"), ("plunge", "pitch"), ALL]


@pytest.mark.parametrize("free", SETS)
def test_constraint_right_hand_side(free):
    """``b = -A_dot v - alpha A v`` for motions that respect the joint; rows: six minus the free directions, independent."""
    s = rigid(free, minimal=False)
    s.set_values(alpha=0.7)
    m = rigid(free)
    assert (m.n, m.nc) == (len(free), 6 - len(free))
    rng = np.random.default_rng(1)
    P = s.parameter_vector()
    AbG = s.compile([s.A, s.b, s.xdot])
    # a state on the joint: from the minimal states
    U0 = s.initial_state()
    x = np.concatenate([U0[: s.n], rng.normal(size=s.n)])
    if free:
        z = rng.normal(size=2 * m.n) * 0.4
        pose = m.compile([m.bodies[0].r, m.bodies[0].R, m.v])(z, m.parameter_vector())
        x = np.concatenate([pose[0][:, 0], Rotation.from_matrix(pose[1]).as_rotvec(), pose[2][:, 0]])
        assert np.abs(AbG(x, P)[0] @ x[s.n :]).max() < 1e-13  # the velocities of the minimal states satisfy the rows
    A, b, xd = AbG(x, P)
    h, v = 1e-6, x[s.n :]
    if free:
        dA = (AbG(np.concatenate([x[: s.n] + h * xd[:, 0], v]), P)[0] - AbG(np.concatenate([x[: s.n] - h * xd[:, 0], v]), P)[0]) / (2 * h)
        assert np.allclose(b[:, 0], -dA @ v - 0.7 * A @ v, atol=1e-7)
    assert np.linalg.matrix_rank(A) == 6 - len(free)


@pytest.mark.parametrize("free", [("plunge", "pitch"), ("yaw", "roll"), ("pitch", "roll"), ALL])
def test_minimal_states_against_all_states(free):
    """Same motion from the minimal and from the full set of states, with springs, dampers, loads and weight; the angles are those of the orientation."""
    a, m = rigid(free, minimal=False), rigid(free)
    for s in (a, m):
        s.set_values(**{f"k_{d}": 3.0 + i for i, d in enumerate(free)}, **{f"d_{d}": 0.1 for d in free}, **{f"Q_{d}": 0.3 * (-1) ** i for i, d in enumerate(free)})
    opt = dict(method="DOP853", rtol=1e-10, atol=1e-12)
    ya, ym = (solve_ivp(s.numeric_rhs(), (0, 0.6), s.initial_state(), **opt).y[:, -1] for s in (a, m))
    out = a.compile([a.funcs[f"get_{d}"] for d in free] + [a.funcs[f"get_{d}_dt"] for d in free])(ya, a.parameter_vector())
    assert np.abs(ym).max() > 0.1 and np.allclose(ym, [o[0, 0] for o in out], atol=1e-8)
    R = m.compile([m.bodies[0].R])(ym, m.parameter_vector())[0]
    x = dict(zip(m.joints[0].free, ym))
    assert np.allclose(R, (Rotation.from_euler("ZYX", [x.get(k, 0) for k in ("yaw", "pitch", "roll")]) * Rotation.from_euler("y", 0.2)).as_matrix(), atol=1e-12)


def test_pitch_and_plunge_by_hand():
    """Rigid body, pivot at the origin of the axes, centre of mass at the distance ``c`` ahead (``-x``): the two equations of the typical section."""
    b = SymbolicRigidBody("body", params="b")
    s = SymbolicMultibodySystem([b], [SymbolicJoint("support", "support", None, b, free=("plunge", "pitch"), spring=True)], minimal=True)
    m, c, I, g = 1.4, 0.12, 0.03, 9.81
    kz, kt, dz, dt, Fz, My = 50.0, 4.0, 0.3, 0.02, 1.1, 0.4
    s.set_values(m_b=m, X_b=(-c, 0, 0), I_b=(1, I, 1, 0, 0, 0), k_plunge=kz, k_pitch=kt, d_plunge=dz, d_pitch=dt, Q_plunge=Fz, Q_pitch=My)
    z, th, zd, thd = 0.05, 0.6, -0.4, 1.7
    # centre of mass at x = -c cos(th), height z + c sin(th): nose up is positive
    M = [[m, m * c * np.cos(th)], [m * c * np.cos(th), I + m * c**2]]
    rhs = [Fz - kz * z - dz * zd - m * g + m * c * np.sin(th) * thd**2, My - kt * th - dt * thd - m * g * c * np.cos(th)]
    assert np.allclose(s.rhs(0, [z, th, zd, thd]), [zd, thd, *np.linalg.solve(M, rhs)], rtol=1e-12)


def test_free_aircraft_conserves_energy_and_falls_with_g():
    s = ffwt_system(**SMALL, support=ALL, minimal=True, locked=("L",))
    s.set_values(**WING)
    assert s.n == 4 + 2 * 4 + 1 and "L" not in s.coordinates and "R" in s.coordinates
    rng = np.random.default_rng(3)
    y0 = np.concatenate([0.1 * rng.normal(size=s.n), 0.6 * rng.normal(size=s.n)])
    P, TU = s.parameter_vector(), s.compile([s.T, s.U])
    E = lambda y: sum(e[0, 0] for e in TU(y, P))
    y = solve_ivp(s.numeric_rhs(), (0, 0.1), y0, method="DOP853", rtol=1e-9, atol=1e-11).y[:, -1]
    assert abs(E(y) - E(y0)) < 1e-7 * abs(TU(y0, P)[0][0, 0]) and np.linalg.norm(y - y0) > 0.1
    # released at rest without spanwise bending moments: everything falls freely, nothing deforms
    s.set_values(X_b=(0, 0, 0))
    acc = s.rhs(0, np.zeros(2 * s.n))[s.n :]
    assert np.isclose(acc[s.index("plunge")], -9.81, rtol=1e-9) and np.abs(np.delete(acc, s.index("plunge"))).max() < 1e-6


def test_held_fuselage_is_the_fixed_root_and_sides_mirror():
    fixed, held = ffwt_system(**SMALL, minimal=True), ffwt_system(**SMALL, minimal=True, support=())
    rng = np.random.default_rng(5)
    q = 0.2 * rng.normal(size=5)
    qd = rng.normal(size=5)
    sm = np.array([1, 1, -1, -1])  # chordwise bending and twist change sign between the sides
    for s in (fixed, held):
        s.set_values(**{k: v for k, v in WING.items() if hasattr(s.p, k)})
    y = np.zeros(2 * fixed.n)
    for o, v in ((0, q), (fixed.n, qd)):
        for side, sg in (("R", np.ones(4)), ("L", sm)):
            y[o + np.arange(fixed.coordinates[f"wing_{side}"].start, fixed.coordinates[f"wing_{side}"].stop)] = sg * v[:4]
            y[o + fixed.index(side)] = v[4]
    order = lambda s: np.concatenate([np.r_[s.coordinates[k]] for k in ("wing_R", "R", "wing_L", "L")])
    a, b = fixed.rhs(0, y)[fixed.n :][order(fixed)], None
    yh = np.zeros(2 * held.n)
    for o in (0, held.n):
        yh[o + order(held)] = y[o + order(fixed)]
    b = held.rhs(0, yh)[held.n :][order(held)]
    assert np.allclose(a, b, rtol=1e-9)
    assert np.allclose(a[:4] * sm, a[5:9], rtol=1e-9) and np.isclose(a[4], a[9], rtol=1e-9)


def free_free(free):
    """Uniform beam of length 2 without tips and with a negligible fuselage."""
    ae = ffwt_aeroelastic(2, 1, n_theta=6, n_psi=0, n_phi=0, n_s=10, sides=("R", "L"), support=free, locked=True)
    ae.set_values(L_w=1.0, rho_w=0.6, EIx_w=6.0, Irot_w=(1e-9, 1e-9, 1e-9), m_f=1e-9, I_f=(1e-12, 1e-12, 1e-12, 0, 0, 0), m_b=1e-7, I_b=(1e-9, 1e-9, 1e-9, 0, 0, 0))
    f = ae.wind_off_modes()[0]
    return f[f > 0.1] * 2 * np.pi / np.sqrt(6.0 / (0.6 * 2.0**4))


def test_free_free_frequencies():
    """Free-free beam: 22.373, 120.903 (symmetric, plunge free) and 61.673 (antisymmetric, needs roll).  With roll held the antisymmetric modes are those of
    two clamped beams of half the length, 4 x 3.516 and 4 x 22.034."""
    assert np.allclose(free_free(("plunge",))[:4], [14.0640, 22.3733, 88.1379, 120.9034], rtol=2e-3)
    assert np.allclose(free_free(("plunge", "roll"))[:3], [22.3733, 61.6728, 120.9034], rtol=2e-3)


@pytest.fixture(scope="module")
def aircraft():
    ae = ffwt_aeroelastic(4, 2, **SMALL, support=ALL)
    ae.set_values(**WING, c_root=0.15, c_hinge=0.15, c_tip=0.15, L_f=0.25, x_ea=0.35, U_inf=16.0)
    ae.set_modal_damping(0.01)
    return ae


def test_trim(aircraft):
    ae, s = aircraft, aircraft.system
    X, c = ae.trim()
    assert np.abs(ae.rhs(X, **c)).max() < 1e-8 and set(c) == {"Q_yaw", "Q_pitch", "Q_roll"}
    assert abs(c["Q_yaw"]) < 1e-9 and abs(c["Q_roll"]) < 1e-9 and abs(c["Q_pitch"]) > 1e-4
    # vertical force of the strips = weight
    k = ae.terms(X[:, None], **c)
    F = ae.loads(X, **c)["F"]
    weight = 9.81 * (WING["m_b"] + 2 * (0.6 + 0.1))
    assert np.isclose((k["ez"][0, 2] * F).sum(), weight, rtol=1e-8)
    assert np.isclose(X[s.index("R")], X[s.index("L")], atol=1e-9) and X[s.index("pitch")] > 0.02
    # height and heading are arbitrary, the same trim is found from another height
    X2, c2 = ae.trim(pin=dict(plunge=1.5, yaw=0.0, roll=0.0))
    assert np.isclose(c2["Q_pitch"], c["Q_pitch"], rtol=1e-7) and np.isclose(X2[s.index("pitch")], X[s.index("pitch")], rtol=1e-7)
    lam = np.linalg.eigvals(ae.jacobian(X, **c))
    assert np.abs(lam).min() < 1e-6  # the height


def test_energy_balance_and_jacobian_of_the_free_aircraft(aircraft):
    ae = aircraft
    rng = np.random.default_rng(6)
    X = rng.normal(size=(ae.nX, 3)) * np.r_[np.full(ae.nz, 0.15), np.full(ae.nz, 0.8), np.full(ae.nX - 2 * ae.nz, 0.05)][:, None]
    rate = ae.energy(X + 1e-30j * ae.rhs(X)).sum(0).imag / 1e-30
    air, damping = ae.power(X)
    assert np.allclose(rate, air.sum(0) + damping, rtol=1e-9, atol=1e-9)
    J, h, x = ae.jacobian(X[:, 0]), 1e-6, X[:, 0]
    D = np.stack([(ae.rhs(x + h * e) - ae.rhs(x - h * e)) / (2 * h) for e in np.eye(ae.nX)], 1)
    assert np.allclose(J, D, atol=1e-5 * np.abs(J).max())


def test_film_names_the_joint_coordinates(aircraft):
    """Height in metres, angles of the support and folds in degrees; angles that stand still are left out."""
    from moyra.multibody.visual import joint_traces

    s = aircraft.system
    X = np.zeros((aircraft.nX, 2))
    for name, v in (("plunge", 0.5), ("pitch", 0.1), ("R", 0.2), ("L", 0.3)):
        X[s.index(name), 1] = v
    traces = {label: y[:, 1] for label, _, y in joint_traces(s, np.array([0.0, 1.0]), X)}
    assert set(traces) == {"height [m]", "pitch [deg]", "fold angle [deg]"}
    assert np.allclose(traces["height [m]"], 0.5) and np.allclose(traces["pitch [deg]"], np.degrees(0.1))
    assert np.allclose(sorted(traces["fold angle [deg]"]), np.degrees([0.2, 0.3]))


def test_errors_are_reported():
    b = SymbolicRigidBody("b")
    with pytest.raises(ValueError):
        SymbolicJoint("s", "support", None, b, free=("surge",))
    with pytest.raises(ValueError):
        SymbolicJoint("s", "clamp", None, b, free=("pitch",))
    with pytest.raises(ValueError):
        ffwt_system(sides=("R",), support=("roll",))
