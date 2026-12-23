"""Example of the quick start guide in the report: flag frame of four flexible legs with spherical joints, hanging from one corner.

Every formula and number that the guide asks the reader to derive is checked here."""
import pathlib
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "Examples" / "flag"))
from flag_from_scratch import PROP, Flag  # noqa: E402
from flag_moyra import FlexibleFlag  # noqa: E402
from moyra.beam import section as S  # noqa: E402
from moyra.beam.euler_beam import EulerChebyshevBeam  # noqa: E402
from moyra.multibody.bodies import RigidBody, quaternion_rotation  # noqa: E402
from moyra.multibody.system import udwadia_kalaba  # noqa: E402

G = 9.81


def test_pendulum_four_ways():
    """Lesson 5: multipliers, projection, Gauss and Udwadia-Kalaba give the same acceleration; the multiplier is the string tension."""
    m, l, th, w = 0.7, 1.3, 0.6, 2.1
    r, v = l * np.array([np.sin(th), -np.cos(th)]), l * w * np.array([np.cos(th), np.sin(th)])
    M, f, A, b = m * np.eye(2), m * np.array([0, -G]), r[None], np.array([-v @ v])
    a_lam = np.linalg.solve(np.block([[M, -A.T], [A, np.zeros((1, 1))]]), np.r_[f, b])
    J, abar = l * np.array([np.cos(th), np.sin(th)]), -l * w**2 * np.array([np.sin(th), -np.cos(th)])
    a_min = J * (J @ (f - M @ abar)) / (J @ M @ J) + abar
    assert np.isclose((J @ (f - M @ abar)) / (J @ M @ J), -G / l * np.sin(th))
    a_uk = udwadia_kalaba(M, f, A, b)[0]
    free = f / m
    a_gauss = free + r / l**2 * (b[0] - r @ free)
    for a in (a_min, a_uk, a_gauss):
        assert np.allclose(a, a_lam[:2])
    assert np.isclose(-a_lam[2] * l, m * (l * w**2 + G * np.cos(th)))


def test_rod_described_by_its_end_points():
    """Lesson 9: the mass matrix m/6 [2 1; 1 2] is exact for a thin rigid rod, and the released pinned rod starts with 3/2 g at its tip."""
    rng = np.random.default_rng(1)
    m, h, e = 0.4, 0.9, np.array([0.0, 0, 1])
    vc, w = rng.normal(size=3), np.r_[rng.normal(size=2), 0]
    va, vb = (vc + s * h / 2 * np.cross(w, e) for s in (-1, 1))
    assert np.isclose(m / 6 * (va @ va + va @ vb + vb @ vb), m / 2 * vc @ vc + m * h**2 / 24 * w @ w)
    assert np.isclose((m * G / 2) / (m / 3), 1.5 * G)


def test_rigid_flag_by_hand():
    flag = Flag(1)
    W, H = PROP["W"], PROP["H"]
    acc, lam = flag.accelerations(flag.r0, 0 * flag.r0)
    a = G * (W + H) / (2 * W / 3 + H)
    assert np.isclose(a, 1.25 * G) and np.allclose(acc, [[0, 0, 0], [0, 0, -a], [0, 0, -a], [0, 0, 0]], atol=1e-10)
    assert 3 * flag.free.size - flag.n == 5  # nine coordinates, four lengths
    # Gruebler: four legs, five spherical joints: 24 - 15 = 9, of which four are spins of the legs about themselves
    beams = FlexibleFlag(1)
    A = beams.system.constraint_matrix(beams.system.split(beams.initial_state())[0])
    assert np.linalg.matrix_rank(A) == 15 and 4 * 6 - 15 == 9
    # an undeformed elastic leg has no bending moment yet: free fall of everything that is not held
    soft = Flag(8)
    acc = soft.accelerations(soft.r0, 0 * soft.r0)[0]
    assert np.allclose(acc[[8, 16]], [0, 0, -G], atol=0.02)
    # hanging straight down the four length constraints are dependent
    P = np.array([[0, 0, 0], [0, 0, -W], [0, 0, -W - H], [0, 0, -H]], dtype=float)
    rank = lambda r: np.linalg.matrix_rank(flag.constraints(r, 0 * r)[0].reshape(4, -1))
    assert rank(P) == 3 and rank(flag.r0) == 4


def test_chain_conserves_energy_and_lengths():
    flag, t = Flag(4), np.linspace(0, 1.0, 11)
    r, v = flag.simulate(t)
    E = np.sum(flag.energy(r, v), axis=0)
    assert np.ptp(E) < 1e-9 * np.max(flag.energy(r, v)[0])
    assert np.abs(np.linalg.norm(r[:, flag.b] - r[:, flag.a], axis=2) - flag.h).max() < 1e-8
    e = r[-1][flag.b] - r[-1][flag.a]  # momentum law of the whole flag: weight and the pull of the two legs at corner A
    acc, lam = flag.accelerations(r[-1], v[-1])
    pivot = flag.M[0] @ acc + flag.K[0] @ r[-1] - flag.weight[0] - (lam[-1] * e[-1] - lam[0] * e[0])
    assert np.allclose(flag.M.sum(0) @ acc, flag.weight.sum(0) + pivot, atol=1e-10)


def test_beam_formulas_of_the_guide():
    """Lesson 7: section axis, curvature and the inertia forces of a leg from Jourdain's principle."""
    rng = np.random.default_rng(3)
    th, ps, dth, dps = rng.normal(size=4) * 0.5
    triad = lambda ps, th: Rotation.from_euler("ZX", [-ps, th]).as_matrix()  # psi turns the axis from y towards x
    E = triad(ps, th)
    assert np.allclose(E[:, 1], [np.sin(ps) * np.cos(th), np.cos(ps) * np.cos(th), np.sin(th)])
    assert np.allclose(E[:, 1], S.ey_fn(*np.array([[th], [ps], [0.0]]))[:, 0])
    h = 1e-6
    dE = (triad(ps + h * dps, th + h * dth) - triad(ps - h * dps, th - h * dth)) / (2 * h)
    K = E.T @ dE
    assert np.allclose([K[2, 1], K[0, 2], K[1, 0]], [dth, -dps * np.sin(th), -dps * np.cos(th)], atol=1e-9)
    # M = int rho J^T J, f = int rho J^T a*, J = [I, -p x, P], a* = w x v0 + w x (w x p) + 2 w x p' + p''*
    b = EulerChebyshevBeam(0.6, 0.02, (0, 0, 0), 1, 0, 1, n_theta=2, n_psi=2, n_s=16, n_g=12)
    q, nu = rng.normal(size=4) * 0.3, rng.normal(size=10)
    v0, w0, qd = nu[:3], nu[3:6], nu[6:]
    M, f = np.zeros((10, 10)), np.zeros(10)
    x, wt = np.polynomial.legendre.leggauss(16)
    h = 1e-4
    pos = lambda q_: b.position(q_, 0.3 * (x + 1))
    p, pd, pdd = pos(q), (pos(q + h * qd) - pos(q - h * qd)) / (2 * h), (pos(q + h * qd) - 2 * pos(q) + pos(q - h * qd)) / h**2
    P = np.stack([(pos(q + h * e) - pos(q - h * e)) / (2 * h) for e in np.eye(4)], axis=2)
    for i in range(16):
        J = np.hstack([np.eye(3), -np.array([[0, -p[i, 2], p[i, 1]], [p[i, 2], 0, -p[i, 0]], [-p[i, 1], p[i, 0], 0]]), P[i]])
        a = np.cross(w0, v0) + np.cross(w0, np.cross(w0, p[i])) + 2 * np.cross(w0, pd[i]) + pdd[i]
        M += 0.3 * wt[i] * 0.02 * J.T @ J
        f += 0.3 * wt[i] * 0.02 * J.T @ a
    M1, f1 = b.mass_force_floating(q, nu)
    f1 = f1 - np.r_[np.zeros(6), b.elastic(q)[1]]  # the elastic forces are included there
    assert np.allclose(M, M1, atol=1e-8) and np.allclose(f, f1, atol=1e-7)


def test_position_stations_and_quaternions():
    b = EulerChebyshevBeam(1.2, 1, (1e-3,) * 3, 1, 1, 1, n_theta=3, n_psi=1, n_phi=2)
    q = np.array([0.8, -0.3, 0.1, 0.2, 0.5, -0.2])
    assert np.allclose(b.position(q, b.s_out), b.position(q), atol=1e-11)
    assert np.allclose(b.position(q, [0, b.L]), [np.zeros(3), b.tip(q)[0]], atol=1e-11)
    for R in [*Rotation.random(50, rng=0).as_matrix(), *Rotation.from_rotvec(np.pi * np.eye(3)).as_matrix()]:
        assert np.allclose(quaternion_rotation(RigidBody.initial_state(R)), R, atol=1e-13)


@pytest.mark.parametrize("n, tol", [(2, 0.4e-3), (4, 0.1e-3)])
def test_flexible_flag_agrees_with_the_chain(n, tol):
    """Two independent models: exact beams with Udwadia-Kalaba joints, and point coordinates with constant matrices."""
    t = np.linspace(0, 0.1, 5)
    flag = FlexibleFlag(n)
    Y = flag.simulate(t)
    r = Flag(16).simulate(t)[0]
    assert np.linalg.norm(r[:, ::16] - flag.points(Y, 4)[:, ::4], axis=2).max() < tol
    assert np.ptp([flag.energy(y) for y in Y.T]) < 1e-9 and max(flag.gaps(y).max() for y in Y.T) < 1e-8


def test_flag_on_a_pole():
    flag, t = Flag(4, pole=True), np.linspace(0, 0.5, 6)
    r, v = flag.simulate(t, omega=(0, 0, 2.0))
    E = np.sum(flag.energy(r, v), axis=0)
    assert np.ptp(E) < 1e-8 * np.max(flag.energy(r, v)[0]) and np.allclose(r[:, 12:], flag.r0[12:])
    assert flag.tension(r[0], v[0]).size == 12
