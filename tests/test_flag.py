"""Example of the quick start guide in the report: flag of four flexible legs at the end of a pendulum arm, corners spherical or fixed.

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
from moyra.multibody import GroundBody, Joint, MultibodySystem  # noqa: E402
from moyra.multibody.bodies import RigidBody, quaternion_rotation, skew  # noqa: E402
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


MU, W, H, LA, MA = (PROP[k] for k in ("m", "W", "H", "La", "ma"))


def test_release_of_the_rigid_flag_by_hand():
    """Lesson 9: accelerations of the corners at release from rest, rigid legs, spherical corners."""
    flag = Flag(1)
    acc = flag.accelerations(flag.r0, 0 * flag.r0)[0]
    q = 2 * W / 3 + H
    aA, aB = np.linalg.solve([[MA / 3 + MU * q, MU * W / 3], [MU * W / 3, MU * q]], [G * (MA / 2 + MU * (W + H)), G * MU * (W + H)])
    assert np.allclose(acc[:, 2], [-aA, -aB, -aB, -aA, 0]) and np.allclose(acc[:, :2], 0, atol=1e-10)
    assert np.isclose(aA, 1.277 * G, rtol=1e-3) and np.isclose(aB, 0.931 * G, rtol=1e-3)
    # an undeformed elastic leg has no bending moment yet: corner B falls freely, with both kinds of corners; arm and leg D-A move together
    for corners in ("spherical", "fixed"):
        soft = Flag(16, corners)
        acc = soft.accelerations(soft.r0, 0 * soft.r0)[0]
        assert np.isclose(acc[16, 2], -G, rtol=1e-3) and np.isclose(acc[0, 2], -G * (MA / 2 + MU * H) / (MA / 3 + MU * H), rtol=0.03)


def test_release_of_the_rigid_frame_by_hand():
    """Exercise 5: rigid frame (fixed corners, rigid legs) on the arm, against two rigid bodies in moyra."""
    mf, IA = 2 * MU * (W + H), MU * (2 * W**3 / 3 + 2 * H**3 / 3 + H * W**2 + W * H**2)
    aA, dOm = np.linalg.solve([[MA / 3 + mf, mf * W / 2], [mf * W / 2, IA]], [G * (MA / 2 + mf), G * mf * W / 2])
    six = lambda m, c, J: np.block([[m * np.eye(3), -m * skew(c)], [m * skew(c), J]])
    J = np.zeros((3, 3))
    for a, b in (((0, 0), (W, 0)), ((W, 0), (W, -H)), ((W, -H), (0, -H)), ((0, -H), (0, 0))):
        x, w = np.polynomial.legendre.leggauss(3)
        for xi, wi in zip((x + 1) / 2, w / 2):
            p = np.array([a[0] + xi * (b[0] - a[0]), 0, a[1] + xi * (b[1] - a[1])])
            J += MU * np.hypot(b[0] - a[0], b[1] - a[1]) * wi * (p @ p * np.eye(3) - np.outer(p, p))
    assert np.isclose(J[1, 1], IA)
    arm = RigidBody(six(MA, np.array([LA / 2, 0, 0]), np.diag([1e-9, MA * LA**2 / 3, MA * LA**2 / 3])), (0, 0, -G))
    frame = RigidBody(six(mf, np.array([W / 2, 0, -H / 2]), J), (0, 0, -G))
    s = MultibodySystem([arm, frame], [Joint("spherical", GroundBody(), arm), Joint("spherical", arm, frame, {"r": [LA, 0, 0]})])
    a = s.rhs(0, s.pack([arm.initial_state(), frame.initial_state()], [], [np.zeros(6)] * 2))[8:]
    assert np.isclose(a[8], -aA) and np.isclose(a[10], dOm)  # vertical acceleration of A; rotation about y lowers B
    assert np.isclose(aA, 1.223 * G, rtol=1e-3) and np.isclose(aA + W * dOm, 1.035 * G, rtol=1e-3)


def test_counting():
    flag = Flag(1)
    assert 3 * (flag.n - 1) - flag.n == 7  # twelve coordinates, five lengths
    for corners, rows, n in (("spherical", 18, 1), ("fixed", 30, 2)):
        beams = FlexibleFlag(n, corners)
        A = beams.system.constraint_matrix(beams.system.split(beams.initial_state())[0])
        assert A.shape[0] == rows == np.linalg.matrix_rank(A)
    # rigid legs: columns of the six rigid velocities only; the fourth clamp of a closed ring is redundant
    first = beams.system.ou[:-1]
    assert np.linalg.matrix_rank(A[:, (first[:, None] + np.arange(6)).ravel()]) == 24
    # Gruebler: five bodies, six spherical joints: 30 - 18 = 12, of which five are spins
    # hanging straight down the five length constraints are dependent
    down = np.zeros((5, 3))
    down[:4, 2] = -LA - np.array([0, W, W + H, H])
    rank = lambda r: np.linalg.matrix_rank(flag.constraints(r, 0 * r)[0].reshape(5, -1))
    assert rank(down) == 4 and rank(flag.r0) == 5


@pytest.mark.parametrize("corners", ("spherical", "fixed"))
def test_chain_conserves_energy_and_lengths(corners):
    flag, t = Flag(4, corners), np.linspace(0, 0.6, 7)
    r, v = flag.simulate(t)
    parts = flag.energy(r, v)
    assert np.ptp(np.sum(parts, axis=0)) < 1e-9 * np.max(parts[0]) and np.max(parts[1]) > 1e-3
    assert np.abs(np.linalg.norm(r[:, flag.b] - r[:, flag.a], axis=2) - flag.h).max() < 1e-8
    acc, _ = flag.accelerations(r[-1], v[-1])  # momentum law of the whole flag about the pivot: only the weight has a moment
    x = r[-1]
    H_dot = np.einsum("ni,nm,mj->ij", x, flag.M, acc)
    assert np.allclose(H_dot - H_dot.T, np.einsum("ni,nj->ij", x, flag.weight) - np.einsum("nj,ni->ij", x, flag.weight), atol=1e-9)


def test_corner_energy():
    """Lesson 9: gradient, and no energy in rigid motions."""
    flag = Flag(6, "fixed")
    r = flag.r0 + 0.004 * np.random.default_rng(0).normal(size=flag.r0.shape)
    F, h = flag.internal(r), 1e-6
    V = lambda q: float(flag.energy(q, 0 * q)[1])
    for i, k in ((0, 1), (1, 2), (5, 0), (12, 1), (23, 0)):
        d = np.zeros_like(r)
        d[i, k] = h
        assert np.isclose((V(r + d) - V(r - d)) / (2 * h), F[i, k], rtol=1e-5, atol=1e-8)
    R = Rotation.from_rotvec([0.4, -1.1, 0.7]).as_matrix()
    assert np.isclose(V(r @ R.T + [1, 2, 3]), V(r)) and abs(V(flag.r0)) < 1e-12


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


@pytest.mark.parametrize("corners, n, tol", [("spherical", 2, 0.3e-3), ("spherical", 4, 0.03e-3), ("fixed", 2, 0.8e-3), ("fixed", 3, 0.2e-3)])
def test_flexible_flag_agrees_with_the_chain(corners, n, tol):
    """Two independent models: exact beams with Udwadia-Kalaba joints, and point coordinates with a constant mass matrix."""
    t = np.linspace(0, 0.1, 6)
    flag = FlexibleFlag(n, corners)
    Y = flag.simulate(t)
    r = Flag(16, corners).simulate(t)[0]
    assert np.linalg.norm(r[:, :64:16] - flag.points(Y, 4)[:, :16:4], axis=2).max() < tol
    assert np.ptp([flag.energy(y) for y in Y.T]) < 2e-9
    gap, turn = flag.errors(Y[:, -1])
    assert gap < 1e-7 and turn < 1e-7


def test_joints_stay_exact_at_fast_rotation():
    """``A_dot u`` with legs spinning like skipping ropes (300 rad/s occur in the motion of the flag).  An error here opens the joints and changes the
    energy, however small the tolerance of the integrator is."""
    flag, rng = FlexibleFlag(2), np.random.default_rng(7)
    s = flag.system
    for spin in (3.0, 300.0):
        xs, th, us = s.split(flag.initial_state())
        for x, u in zip(xs[1:], us[1:]):
            x[7:] = 0.4 * rng.normal(size=x.size - 7)
            u[3:] = spin * rng.normal(size=u.size - 3)
        xs, th, us = s.split(s.project_velocities(s.pack(xs, th, us)))
        x, u, x_dot = np.concatenate(xs), np.concatenate(us), np.concatenate([b.xdot(p, v) for b, p, v in zip(s.bodies, xs, us)])
        h = 2e-3 / np.abs(x_dot).max()
        rate = [s.constraint_matrix(s.split(np.r_[x + k * h * x_dot, u])[0]) @ u for k in (1, -1, 2, -2, 3, -3, 4, -4)]
        d = [rate[k] - rate[k + 1] for k in (0, 2, 4, 6)]
        exact = (4 / 5 * d[0] - 1 / 5 * d[1] + 4 / 105 * d[2] - 1 / 280 * d[3]) / h  # eighth order
        assert np.abs(s._constraint_rate(x, x_dot, u) - exact).max() < 1e-10 * np.abs(exact).max()


# ---------------------------------------------------------------------- the geometrically exact beam, derived in the guide
RX, RY, RZ = (lambda a, e=e: Rotation.from_rotvec(a * np.eye(3)[e]).as_matrix() for e in range(3))


def section(a, da, ad):
    """Everything the guide derives for one cross-section: triad, curvature and its matrix, rate matrix and its derivative, axis derivatives."""
    th, ps, ph = a
    c, s = np.cos, np.sin
    E = RZ(-ps) @ RX(th) @ RY(ph)
    H = np.array([[c(ph), c(th) * s(ph), 0], [0, -s(th), 1], [s(ph), -c(th) * c(ph), 0]])
    N = np.column_stack([RZ(-ps)[:, 0], [0, 0, -1], E[:, 1]])
    e1 = np.column_stack([[-s(th) * s(ps), -s(th) * c(ps), c(th)], [c(th) * c(ps), -c(th) * s(ps), 0], np.zeros(3)])  # d e_y / d a
    e2 = -ad[0] ** 2 * E[:, 1] - ad[1] ** 2 * np.array([c(th) * s(ps), c(th) * c(ps), 0]) + 2 * ad[0] * ad[1] * np.array([-s(th) * c(ps), s(th) * s(ps), 0])
    N_dot = np.column_stack([-ad[1] * np.array([s(ps), c(ps), 0]), np.zeros(3), e1 @ ad])
    dkap = np.array([[-da[1] * s(th) * s(ph), 0, da[1] * c(th) * c(ph) - da[0] * s(ph)], [-da[1] * c(th), 0, 0],
                     [da[1] * s(th) * c(ph), 0, da[1] * c(th) * s(ph) + da[0] * c(ph)]])  # d kappa / d a
    return E, H, N, e1, e2, N_dot, dkap


def test_exact_beam_section_formulas():
    rng = np.random.default_rng(5)
    a, da, ad = rng.normal(size=(3, 3)) * 0.6
    E, H, N, e1, e2, N_dot, dkap = section(a, da, ad)
    q = a[:, None]
    assert np.allclose(E, S.E_fn(*q)[:, :, 0]) and np.allclose(N, S.N_fn(*q)[:, :, 0]) and np.allclose(e1, S.dey_fn(*q)[:, :, 0])
    h = 1e-6
    tri = lambda v: section(v, da, ad)[0]
    vee = lambda K: np.array([K[2, 1], K[0, 2], K[1, 0]])
    assert np.allclose(vee(E.T @ (tri(a + h * da) - tri(a - h * da)) / (2 * h)), H @ da, atol=1e-8)
    assert np.allclose(vee((tri(a + h * ad) - tri(a - h * ad)) / (2 * h) @ E.T), N @ ad, atol=1e-8)
    assert np.allclose((section(a + h * ad, da, ad)[2] - section(a - h * ad, da, ad)[2]) / (2 * h), N_dot, atol=1e-8)
    assert np.allclose((section(a + h * ad, da, ad)[3] - section(a - h * ad, da, ad)[3]) / (2 * h) @ ad, e2, atol=1e-8)
    assert np.allclose(np.column_stack([(section(a + h * d, da, ad)[1] - section(a - h * d, da, ad)[1]) @ da / (2 * h) for d in np.eye(3)]), dkap, atol=1e-8)
    Q = Rotation.random(rng=1).as_matrix()  # the curvature does not see a rigid rotation
    assert np.allclose((Q @ E).T @ (Q @ tri(a + h * da)), E.T @ tri(a + h * da))


def test_exact_beam_equations_of_the_guide():
    """Mass matrix, velocity forces, elastic forces and weight of a floating beam, assembled exactly as written in the guide."""
    L, mu, I, K = 0.8, 0.3, (2e-3, 3e-3, 4e-3), np.diag([2.0, 1.1, 3.0])
    beam = EulerChebyshevBeam(L, mu, I, K[0, 0], K[1, 1], K[2, 2], n_theta=2, n_psi=2, n_phi=1, n_s=12, n_g=12)
    from moyra.beam.shapes import shape_set

    rng = np.random.default_rng(6)
    q, nu, g0 = rng.normal(size=5) * 0.3, rng.normal(size=11), rng.normal(size=3)
    v0, w0, qd = nu[:3], nu[3:6], nu[6:]
    x, w = np.polynomial.legendre.leggauss(12)

    def shapes(s):
        B, dB = np.zeros((3, 5)), np.zeros((3, 5))
        for fam, (n, off) in enumerate(((2, 0), (2, 2), (1, 4))):
            b, d = shape_set(n, [s], L)
            B[fam, off : off + n], dB[fam, off : off + n] = b[:, 0], d[:, 0]
        return B, dB

    M, f, dU, Qg = np.zeros((11, 11)), np.zeros(11), np.zeros(5), np.zeros(11)
    for si, Wi in zip(L / 2 * (1 + x), L / 2 * w):
        p, P, pdd = np.zeros(3), np.zeros((3, 5)), np.zeros(3)
        for sj, wj in zip(si / 2 * (1 + x), si / 2 * w):
            B, dB = shapes(sj)
            E, _, _, e1, e2, _, _ = section(B @ q, dB @ q, B @ qd)
            p, P, pdd = p + wj * E[:, 1], P + wj * e1 @ B, pdd + wj * e2
        B, dB = shapes(si)
        ad = B @ qd
        E, H, N, _, _, N_dot, dkap = section(B @ q, dB @ q, ad)
        Jt, Jr = np.hstack([np.eye(3), -skew(p), P]), np.hstack([np.zeros((3, 3)), np.eye(3), N @ B])
        acc = np.cross(w0, v0) + np.cross(w0, np.cross(w0, p)) + 2 * np.cross(w0, P @ qd) + pdd
        alpha, Om, Th = N_dot @ ad + np.cross(w0, N @ ad), w0 + N @ ad, E @ np.diag(I) @ E.T
        M += Wi * (mu * Jt.T @ Jt + Jr.T @ Th @ Jr)
        f += Wi * (mu * Jt.T @ acc + Jr.T @ (Th @ alpha + np.cross(Om, Th @ Om)))
        dU += Wi * (dB.T @ H.T + B.T @ dkap.T) @ K @ H @ dB @ q
        Qg += Wi * mu * Jt.T @ g0
    M1, f1 = beam.mass_force_floating(q, nu)
    assert np.allclose(M, M1, rtol=1e-9, atol=1e-10) and np.allclose(dU, beam.elastic(q)[1], rtol=1e-9)
    assert np.allclose(f + np.r_[np.zeros(6), dU], f1, rtol=1e-8, atol=1e-9) and np.allclose(Qg, beam.gravity_wrench_floating(q, g0), rtol=1e-9)
    M2, f2 = beam.mass_force(q, qd)  # clamped: lower right block, no motion of the frame
    assert np.allclose(M[6:, 6:], M2, rtol=1e-9)


def test_beam_with_one_coordinate():
    """The beam that can be solved by hand: psi = q s / L, a circular arc."""
    L, mu, EI = 1.3, 0.7, 2.0
    m = lambda q: mu * L**3 * (q**2 / 3 + 2 + 2 * np.cos(q) - 4 * np.sin(q) / q) / q**4
    x, w = np.polynomial.legendre.leggauss(30)
    s, W = L / 2 * (1 + x), L / 2 * w
    for q in (0.4, 2.0, 2 * np.pi):
        p = lambda q: np.stack([L / q * (1 - np.cos(q * s / L)), L / q * np.sin(q * s / L)])
        P = (p(q + 1e-5) - p(q - 1e-5)) / 2e-5
        assert np.isclose(mu * W @ (P**2).sum(0), m(q), rtol=1e-8)
    assert np.isclose(m(0.05), mu * L**3 / 20, rtol=1e-3)  # small angles: w = q s^2 / (2 L)
    # an end moment 2 pi EI / L closes the beam to a full circle
    tip = []
    for n in (4, 6, 8):
        b = EulerChebyshevBeam(L, mu, (0, 0, 0), EI, 0, EI, n_theta=0, n_psi=n, n_s=24, n_g=24)
        BL = b.Bmat[1][:, b.i_L]
        qs = np.linalg.solve(b.stiffness_matrix(), 2 * np.pi * EI / L * BL)
        tip.append(np.linalg.norm(b.tip(qs)[0]))
    assert tip[0] > tip[1] > tip[2] and tip[2] < 2e-3 * L


def test_hanging_cantilever_against_nbs_and_the_elastica():
    """Example 1 of the tutorial of the NBS toolbox (Howcroft): the elastica, integrated from the clamp by shooting, and the numbers of NBS.

    NBS solves the same equations with other sums.  With its sums the equations give its printed result to the last digit; NBS itself, run
    with 201, 401 and 801 points and extrapolated to step zero, gives the result of moyra."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    E, Gs, rho, Ix, Iz, J, L = 127e9, 4.670e10, 4430.0, 25 / 3 * 1e-9, 25 / 3 * 1e-7, 3.123e-8, 4.0
    mu, g = rho * 0.1 * 0.01, 9.807
    b = EulerChebyshevBeam(L, mu, (rho * Ix, rho * (Ix + Iz), rho * Iz), E * Ix, Gs * J, E * Iz, n_theta=8, n_psi=2, n_phi=2, n_s=24, n_g=16)
    q = b.solve_static(lambda q: b.gravity_force(q, np.array([0, 0, -g])))
    tip = b.tip(q[0] if isinstance(q, tuple) else q)[0]
    f = lambda s, y: [y[1], mu * g * (L - s) * np.cos(y[0]) / (E * Ix), np.cos(y[0]), np.sin(y[0])]
    end = lambda k: solve_ivp(f, (0, L), [0, k, 0, 0], "DOP853", rtol=1e-12, atol=1e-13).y[:, -1]
    y = end(brentq(lambda k: end(k)[1], -5, 0, xtol=1e-14))
    assert np.allclose(tip, [0, y[2], y[3]], atol=1e-8)

    from moyra.beam.shapes import shape_set

    def with_nbs_rules(points, simpson_position=False):
        s = np.linspace(0, L, points)
        h, (B, dB) = s[1], shape_set(8, s, L)
        w = h / 3 * np.r_[1, np.tile([4, 2], points // 2)[:-1], 1]  # elastic energy: Simpson
        mass = mu * h * np.r_[0.5, np.ones(points - 2), 0.5]  # trapezoid

        def position(y):
            step, a, m, b = np.zeros(y.shape[:-1] + (points - 1,)), y[..., :-2:2], y[..., 1:-1:2], y[..., 2::2]
            step[..., ::2], step[..., 1::2] = ((5 * a + 8 * m - b) / 12, (-a + 8 * m + 5 * b) / 12) if simpson_position else (m, m)
            return h * np.concatenate([np.zeros_like(y[..., :1]), np.cumsum(step, -1)], -1)

        q = np.zeros(8)
        for _ in range(40):
            th = q @ B
            r = E * Ix * (dB * (q @ dB)) @ w + g * position(np.cos(th) * B) @ mass
            K = E * Ix * (dB * w) @ dB.T - g * position(np.sin(th) * B[:, None] * B[None]) @ mass
            q = q - np.linalg.solve(K, r)
        return np.array([position(np.cos(q @ B))[-1], position(np.sin(q @ B))[-1]])

    assert np.allclose(with_nbs_rules(201), [3.782617413135147, -1.215085207173666], rtol=0, atol=5e-14)  # printed in the tutorial
    assert np.allclose(with_nbs_rules(201, True), [3.782632597653869, -1.215018084949550], rtol=0, atol=5e-14)  # NBS with Simpson for the position
    nbs = np.array([[3.782617413135147, -1.215085207173664], [3.782631274161410, -1.215028547403401], [3.782634739052825, -1.215014385038821]])
    first = (4 * nbs[1:] - nbs[:-1]) / 3
    assert np.allclose((16 * first[1] - first[0]) / 15, tip[1:], rtol=0, atol=2e-10)
