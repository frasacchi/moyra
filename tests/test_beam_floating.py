"""Floating-frame (free-free) exact Euler-angle beam: matrices, free-free spectra, conservation laws, rigid supports.

The floating beam is the clamped beam plus a rigid root frame ``nu = (v0, w0, q_dot)``; it must reproduce

* the clamped beam when the root frame is held (block structure, ``clamp`` joint),
* the free-free Euler-Bernoulli / torsion spectra,
* momentum, energy and the centre-of-mass parabola of a free (flying) flexible body,
* a single longer beam when two floating beams are clamped tip-to-root.
"""
import pathlib
import sys

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from moyra.beam.euler_beam import EulerChebyshevBeam
from moyra.intrinsic.chain import quaternion_rotation
from moyra.multibody import BeamBody, FloatingBeamBody, GroundBody, Joint, MultibodySystem, analysis

sys.path.insert(0, str(pathlib.Path(__file__).parent))

RNG = np.random.default_rng(11)
BETA_FREE_FREE = np.array([4.730040745, 7.853204624, 10.995607838, 14.137165491])  # beta L of the free-free beam


def make_beam(L=1.0, n_theta=5, n_psi=2, n_phi=2, rho=1.0, EI=10.0, GJ=20.0, I_rot=(1e-9, 1e-9, 1e-9), **kw):
    return EulerChebyshevBeam(L=L, rho_A=rho, I_rot=I_rot, EIx=EI, GJ=GJ, EIz=EI, n_theta=n_theta, n_psi=n_psi, n_phi=n_phi, **kw)


# ---------------------------------------------------------------------------------------------------- matrices
def test_floating_matrices_derivative_symmetry_and_clamped_block():
    b = make_beam(I_rot=(5e-4, 1e-3, 5e-4))
    q = RNG.normal(size=b.nq) * 0.25
    M, dM = b.floating_matrices(q)
    assert np.abs(M - M.T).max() < 1e-14
    assert np.linalg.eigvalsh(M).min() > 0
    eps = 1e-6
    for k in range(b.nq):
        d = np.zeros(b.nq)
        d[k] = eps
        fd = (b.floating_matrices(q + d)[0] - b.floating_matrices(q - d)[0]) / (2 * eps)
        assert np.abs(fd - dM[k]).max() < 1e-8
    qd = RNG.normal(size=b.nq)
    Mc, fc = b.mass_force(q, qd)
    Mf, ff = b.mass_force_floating(q, np.concatenate([np.zeros(6), qd]))
    assert np.abs(Mf[6:, 6:] - Mc).max() < 1e-13                    # q_dot block == clamped mass matrix
    assert np.abs(ff[6:] - (fc + b.elastic(q)[1])).max() < 1e-12    # and the clamped Coriolis + elastic force


def test_rod_mass_matrix_at_rest():
    """Undeformed beam == straight rod along y: ``m``, ``-m c^`` with ``c = (0, L/2, 0)``, rod inertia about the root."""
    L, rho, I = 1.7, 2.3, (4e-3, 1e-3, 6e-3)
    b = make_beam(L=L, rho=rho, I_rot=I)
    M, _ = b.floating_matrices(np.zeros(b.nq))
    m = rho * L
    c = np.array([0.0, L / 2, 0.0])
    sk = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
    assert np.allclose(M[:3, :3], m * np.eye(3), atol=1e-12)
    assert np.allclose(M[:3, 3:6], -m * sk, atol=1e-12)
    Jo = np.diag([rho * L**3 / 3 + I[0] * L, I[1] * L, rho * L**3 / 3 + I[2] * L])
    assert np.allclose(M[3:6, 3:6], Jo, atol=1e-12)
    assert b.mass() == pytest.approx(m)
    assert np.allclose(b.centre_of_mass(np.zeros(b.nq)), c, atol=1e-13)


# ---------------------------------------------------------------------------------------------------- spectra
def test_free_free_bending_frequencies_match_euler_bernoulli():
    L, rho, EI = 1.3, 0.8, 7.0
    b = make_beam(L=L, rho=rho, EI=EI, n_theta=8, n_psi=8, n_phi=0)
    f = b.free_free_frequencies()
    assert np.abs(f[:6]).max() < 1e-4 * f[6]                                  # six rigid-body modes
    ref = BETA_FREE_FREE**2 / (2 * np.pi * L**2) * np.sqrt(EI / rho)
    elastic = f[6:]
    # two bending planes (theta: normal, psi: chordwise) -> every frequency twice
    assert np.allclose(elastic[0:2], ref[0], rtol=1e-8)     # 8 shapes: 7e-10, 1.8e-5, 6.6e-4
    assert np.allclose(elastic[2:4], ref[1], rtol=1e-4)
    assert np.allclose(elastic[4:6], ref[2], rtol=2e-3)


def test_free_free_torsion_frequencies():
    L, GJ, Iy = 1.1, 20.0, 3e-3
    b = make_beam(L=L, GJ=GJ, I_rot=(1e-9, Iy, 1e-9), n_theta=0, n_psi=0, n_phi=5)
    f = b.free_free_frequencies()
    assert np.abs(f[:6]).max() < 1e-4 * f[6]
    ref = np.arange(1, 3) / (2 * L) * np.sqrt(GJ / Iy)
    assert f[6] == pytest.approx(ref[0], rel=2e-5)           # 5 shapes: 5.8e-6, 1.1e-3
    assert f[7] == pytest.approx(ref[1], rel=3e-3)


# ---------------------------------------------------------------------------------------------------- free flight
def _free_flight(g, T=0.3, **kw):
    b = make_beam(n_theta=3, n_psi=1, n_phi=1, I_rot=(5e-4, 1e-3, 5e-4), EI=6.0, GJ=30.0, n_s=8, n_g=6, **kw)
    body = FloatingBeamBody(b, gravity=g)
    sysm = MultibodySystem([body], [])
    qn = np.array([0.9, 0.2, -0.3, 0.1])
    x0 = body.initial_state(r0=[0.3, -0.2, 0.5], R0=quaternion_rotation(qn / np.linalg.norm(qn)), q=RNG.normal(size=b.nq) * 0.15)
    u0 = np.concatenate([[0.4, -0.3, 0.2], [0.6, -0.5, 0.9], RNG.normal(size=b.nq) * 0.6])
    y0 = sysm.pack([x0], [], [u0])
    sol = solve_ivp(sysm.rhs, (0, T), y0, method="DOP853", rtol=1e-9, atol=1e-11, t_eval=np.linspace(0, T, 13))
    assert sol.status == 0
    return body, sysm, sol


def test_free_flight_conserves_energy_and_momentum():
    body, sysm, sol = _free_flight(np.zeros(3))
    E, P, H = [], [], []
    for y in sol.y.T:
        xs, _, us = sysm.split(y)
        E.append(body.energy(xs[0], us[0]))
        p, h = body.momentum(xs[0], us[0])
        P.append(p)
        H.append(h)
    E, P, H = np.array(E), np.array(P), np.array(H)
    assert np.ptp(E) / abs(E[0]) < 5e-8                                       # observed 7e-9 (1e-11 at rtol 1e-10)
    assert np.abs(P - P[0]).max() / np.linalg.norm(P[0]) < 5e-8
    assert np.abs(H - H[0]).max() / np.linalg.norm(H[0]) < 5e-8
    assert np.abs(np.linalg.norm(sol.y[3:7, -1]) - 1.0) < 1e-6                   # quaternion stays a rotation
    assert np.linalg.norm(H[0]) > 1e-3 and np.ptp(E) >= 0.0


def test_free_fall_centre_of_mass_follows_a_parabola():
    g = np.array([0.0, 0.0, 9.81])
    body, sysm, sol = _free_flight(g)
    xs0, _, us0 = sysm.split(sol.y[:, 0])
    P0, _ = body.momentum(xs0[0], us0[0])
    m = body.beam.mass()
    c0 = body.centre_of_mass(xs0[0])
    for k, tk in enumerate(sol.t):
        xs, _, us = sysm.split(sol.y[:, k])
        assert np.allclose(body.centre_of_mass(xs[0]), c0 + P0 / m * tk + 0.5 * g * tk**2, atol=1e-8)       # observed 1e-10
    # energy including the weight is conserved
    E = np.array([body.energy(sysm.split(y)[0][0], sysm.split(y)[2][0]) for y in sol.y.T])
    assert np.ptp(E) / np.abs(E).max() < 5e-8


# ---------------------------------------------------------------------------------------------------- supports
def _clamped_vs_floating(T=0.25):
    g = np.array([0.0, 0.0, -9.81])
    b = make_beam(n_theta=3, n_psi=1, n_phi=1, I_rot=(5e-4, 1e-3, 5e-4), EI=6.0, GJ=15.0, n_s=8, n_g=6)
    q0 = RNG.normal(size=b.nq) * 0.1
    t = np.linspace(0, T, 11)
    clamped = BeamBody(b, gravity=g)
    s1 = MultibodySystem([clamped], [])
    y1 = s1.pack([q0], [], [np.zeros(b.nq)])
    r1 = solve_ivp(s1.rhs, (0, T), y1, method="DOP853", rtol=1e-9, atol=1e-11, t_eval=t)
    floating = FloatingBeamBody(b, gravity=g)
    joint = Joint("clamp", GroundBody(), floating, anchorB={"at": "root"})
    s2 = MultibodySystem([floating], [joint], alpha=5.0)
    y2 = s2.pack([floating.initial_state(q=q0)], [], [np.zeros(6 + b.nq)])
    r2 = solve_ivp(s2.rhs, (0, T), y2, method="DOP853", rtol=1e-9, atol=1e-11, t_eval=t)
    return b, s1, r1, s2, r2, floating


def test_clamp_joint_on_floating_root_reproduces_the_clamped_beam():
    b, s1, r1, s2, r2, floating = _clamped_vs_floating()
    q_cl = r1.y[: b.nq]
    q_fl = r2.y[7 : 7 + b.nq]
    assert np.abs(q_fl - q_cl).max() < 1e-8                           # observed 2e-10 (|q| up to 0.38)
    assert np.abs(r2.y[:7] - np.array([0, 0, 0, 1, 0, 0, 0])[:, None]).max() < 1e-8           # the root frame never moves
    assert np.abs(np.array([s2.velocity_residual(y) for y in r2.y.T])).max() < 1e-8


def test_two_floating_beams_clamped_tip_to_root_equal_one_long_beam():
    """Beam A clamped to the ground, beam B clamped to A's tip == one beam of twice the length (frequencies)."""
    L, rho, EI = 1.0, 1.0, 10.0
    kw = dict(rho=rho, EI=EI, GJ=1e3, I_rot=(1e-9, 1e-9, 1e-9), n_theta=5, n_psi=0, n_phi=0)
    A = FloatingBeamBody(make_beam(L=L, **kw))
    B = FloatingBeamBody(make_beam(L=L, **kw))
    joints = [Joint("clamp", GroundBody(), A, anchorB={"at": "root"}), Joint("clamp", A, B, anchorA={"at": "tip"}, anchorB={"at": "root"})]
    sysm = MultibodySystem([A, B], joints, alpha=0.0)
    xA = A.initial_state()
    pos, R = A.anchor_pose(xA, at="tip")
    xB = B.initial_state(r0=pos, R0=R)
    y0 = sysm.pack([xA, xB], [], [np.zeros(A.n_u), np.zeros(B.n_u)])
    assert np.abs(sysm.rhs(0.0, y0)).max() < 1e-10
    lam, _ = analysis.eigs(sysm, y0, zero_tol=1e-6)
    f = np.sort(np.abs(lam.imag[lam.imag > 1e-6])) / (2 * np.pi)
    BETA_CANT = np.array([1.875104069, 4.694091133, 7.854757438])
    ref = BETA_CANT**2 / (2 * np.pi * (2 * L) ** 2) * np.sqrt(EI / rho)
    assert f[0] == pytest.approx(ref[0], rel=1e-5)               # observed 2.4e-6
    assert any(abs(fi - ref[1]) < 2e-5 * ref[1] for fi in f)                  # observed 8.6e-6
    assert any(abs(fi - ref[2]) < 3e-4 * ref[2] for fi in f)                  # observed 1.3e-4


def test_floating_ffwt_matches_the_clamped_wing():
    """Flexible wing on a clamp joint + flared sprung hinge + rigid tip: floating-root formulation == clamped formulation."""
    import ffwt_beam_case as F
    from moyra.multibody import RigidBody

    sysm1, y1, beam, wing, tip, d = F.build(3, 1, 1, n_s=8, n_g=6)
    floating = FloatingBeamBody(beam, gravity=wing.gravity, name="wing")
    hinge = Joint("revolute", floating, tip, anchorA={"r": np.zeros(3), "at": "tip"}, anchorB={"r": np.zeros(3)},
                  axis=sysm1.joints[0].axis_loc, stiffness=1.0, damping=0.01)
    support = Joint("clamp", GroundBody(), floating, anchorB={"at": "root"})
    sysm2 = MultibodySystem([floating, tip], [support, hinge], alpha=5.0)
    y2 = sysm2.pack([floating.initial_state(), RigidBody.initial_state()], [0.0], [np.zeros(6 + beam.nq), np.zeros(6)])
    T = 0.25
    t = np.linspace(0, T, 8)
    r1 = solve_ivp(sysm1.rhs, (0, T), y1, method="DOP853", rtol=1e-9, atol=1e-11, t_eval=t)
    r2 = solve_ivp(sysm2.rhs, (0, T), y2, method="DOP853", rtol=1e-9, atol=1e-11, t_eval=t)
    th1 = r1.y[sysm1.NX]
    th2 = r2.y[sysm2.NX]
    assert np.degrees(np.abs(th1).max()) > 3.0                                           # the hinge actually moves
    assert np.abs(th1 - th2).max() < 1e-9                                                # observed 2e-12
    q1 = r1.y[: beam.nq]
    q2 = r2.y[7 : 7 + beam.nq]
    assert np.abs(q1 - q2).max() < 1e-9
