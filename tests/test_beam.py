"""Exact Euler-angle Chebyshev beam (moyra.beam): geometry, quadrature, dynamics, statics against references."""
import numpy as np
import pytest
from scipy.integrate import solve_bvp, solve_ivp

from moyra.beam import section as S
from moyra.beam.euler_beam import EulerChebyshevBeam
from moyra.beam.shapes import shape_set

RNG = np.random.default_rng(3)


def test_shapes_boundary_conditions():
    L, n = 2.0, 6
    B, dB = shape_set(n, np.array([0.0, L]), L)
    assert np.allclose(B[:, 0], 0.0)                                   # B(0) = 0
    assert np.allclose(B[:, 1], (-1.0) ** np.arange(n))                # B(L) = (-1)^(k-1)   (paper eq 14)
    s = np.linspace(0, L, 7)
    B1, _ = shape_set(n, s + 1e-6, L)
    B0, _ = shape_set(n, s - 1e-6, L)
    _, dBa = shape_set(n, s, L)
    assert np.allclose((B1 - B0) / 2e-6, dBa, atol=1e-6)                # analytic derivative


def test_section_kinematics_match_paper():
    a = RNG.normal(size=(3, 6)) * 0.6
    E = S.E_fn(*a)
    assert np.abs(np.einsum("ijp,ikp->jkp", E, E) - np.eye(3)[:, :, None]).max() < 1e-14
    assert np.abs(np.cross(E[:, 0], E[:, 1], axis=0) - E[:, 2]).max() < 1e-14
    # omega map: columns = toolbox varTheta dthVec = (cos psi, -sin psi, 0), dsiVec = (0, 0, -1), dphVec = e_y
    N = S.N_fn(*a)
    th, ps, ph = a
    assert np.allclose(N[:, 0], [np.cos(ps), -np.sin(ps), 0 * ps])
    assert np.allclose(N[:, 1], [0 * ps, 0 * ps, -np.ones_like(ps)])
    assert np.allclose(N[:, 2], S.ey_fn(*a))
    # kappa = vee(E^T E')
    da = RNG.normal(size=(3, 6)) * 0.5
    eps = 1e-6
    Ep = (S.E_fn(*(a + eps * da)) - S.E_fn(*(a - eps * da))) / (2 * eps)
    Sk = np.einsum("jip,jkp->ikp", E, Ep)
    assert np.allclose(S.kappa_fn(*a, *da), [Sk[2, 1], Sk[0, 2], Sk[1, 0]], atol=1e-8)


def _beam(**kw):
    p = dict(L=1.0, rho_A=1.0, I_rot=(5e-4, 1e-3, 5e-4), EIx=10.0, GJ=20.0, EIz=10.0, n_theta=5, n_psi=0, n_phi=0)
    p.update(kw)
    return EulerChebyshevBeam(**p)


def test_planar_position_matches_quadrature_and_arc():
    """p_L from the Gauss rules == adaptive quadrature of the same theta(s); and the exact arc for theta = kappa s."""
    from scipy.integrate import quad
    L, kap = 1.0, 1.3
    b = _beam(n_theta=6, n_g=30)
    q = RNG.normal(size=6) * 0.3
    th = lambda s: (shape_set(6, np.array([s]), L)[0].T @ q)[0]
    pL, E, PL, W = b.tip(q)
    y = quad(lambda s: np.cos(th(s)), 0, L, epsabs=1e-13)[0]
    z = quad(lambda s: np.sin(th(s)), 0, L, epsabs=1e-13)[0]
    assert np.allclose(pL, [0.0, y, z], atol=1e-10)
    assert np.abs(E.T @ E - np.eye(3)).max() < 1e-14
    # constant curvature (fit with the shape set): closed-form arc, limited only by the fit accuracy
    s = np.linspace(0, L, 400)
    B, _ = shape_set(6, s, L)
    qa = np.linalg.lstsq(B.T, kap * s, rcond=None)[0]
    assert np.allclose(b.tip(qa)[0], [0.0, np.sin(kap * L) / kap, (1 - np.cos(kap * L)) / kap], atol=2e-4)
    # tip Jacobian vs finite differences of the tip position
    eps = 1e-6
    PL_fd = np.stack([(b.tip(q + eps * e)[0] - b.tip(q - eps * e)[0]) / (2 * eps) for e in np.eye(6)], axis=1)
    assert np.allclose(PL, PL_fd, atol=1e-8)


def test_cantilever_frequencies_match_euler_bernoulli():
    L, EI, rA = 1.0, 10.0, 1.0
    b = _beam(n_theta=6, I_rot=(0, 0, 0))
    f = b.modal_frequencies()
    beta = np.array([1.8751040687, 4.6940911330, 7.8547574382])
    f_ref = beta**2 * np.sqrt(EI / (rA * L**4)) / (2 * np.pi)
    assert np.allclose(f[:2], f_ref[:2], rtol=1e-4), (f[:2], f_ref[:2])
    assert abs(f[2] / f_ref[2] - 1) < 5e-3                       # third mode limited by 6 shape functions


def test_static_large_deflection_matches_elastica():
    """Tip load F z at alpha = F L^2/EI = 1 and 2.5: compare with the exact elastica (scipy BVP)."""
    L, EI = 1.0, 10.0
    b = _beam(n_theta=6, I_rot=(0, 0, 0))
    for alpha in (1.0, 2.5):
        F = alpha * EI / L**2
        # exact: EI th'' = -F cos(th) with th(0) = 0, th'(L) = 0   (tip load +z, beam along y)
        def rhs(s, y):
            return np.vstack([y[1], -(F / EI) * np.cos(y[0])])
        def bc(ya, yb):
            return np.array([ya[0], yb[1]])
        s = np.linspace(0, L, 101)
        sol = solve_bvp(rhs, bc, s, np.vstack([0.5 * s, 0 * s]), tol=1e-10)
        th = sol.sol(s)[0]
        y_ex = np.trapezoid(np.cos(th), s)
        z_ex = np.trapezoid(np.sin(th), s)
        Q = lambda q: F * b.tip(q)[2][2]          # generalised force of a tip force F e_z:  F dp_z/dq
        q = b.solve_static(Q)
        pL = b.tip(q)[0]
        assert abs(pL[2] - z_ex) < 2e-4 * L and abs(pL[1] - y_ex) < 2e-4 * L, (alpha, pL, y_ex, z_ex)


def test_f_is_the_christoffel_terms_of_M():
    """f(q, qd) from the virtual-work assembly == (dM/dt qd - 1/2 d(qd^T M qd)/dq) for a 3-D beam."""
    b = _beam(n_theta=3, n_psi=2, n_phi=2, I_rot=(5e-4, 1e-3, 5e-4), n_s=10, n_g=8)
    q = RNG.normal(size=b.nq) * 0.25
    qd = RNG.normal(size=b.nq)
    M, f = b.mass_force(q, qd)
    eps = 1e-6
    dM = np.zeros((b.nq, b.nq, b.nq))
    for k in range(b.nq):
        d = np.zeros(b.nq)
        d[k] = eps
        dM[:, :, k] = (b.mass_force(q + d, qd)[0] - b.mass_force(q - d, qd)[0]) / (2 * eps)
    f_ref = np.einsum("ijk,k,j->i", dM, qd, qd) - 0.5 * np.einsum("jki,j,k->i", dM, qd, qd)
    assert np.allclose(f, f_ref, rtol=1e-6, atol=1e-7), np.abs(f - f_ref).max()


def test_free_vibration_conserves_energy_3d():
    b = _beam(n_theta=3, n_psi=2, n_phi=2, I_rot=(5e-4, 1e-3, 5e-4), n_s=10, n_g=8)
    nq = b.nq
    def rhs(t, x):
        q, qd = x[:nq], x[nq:]
        M, f = b.mass_force(q, qd)
        return np.concatenate([qd, np.linalg.solve(M, -f - b.elastic(q)[1])])
    x0 = np.concatenate([RNG.normal(size=nq) * 0.3, np.zeros(nq)])
    ts = np.linspace(0, 1.0, 21)
    sol = solve_ivp(rhs, (0, 1.0), x0, method="DOP853", rtol=1e-11, atol=1e-13, t_eval=ts)
    En = [b.kinetic_energy(x[:nq], x[nq:]) + b.elastic(x[:nq])[0] for x in sol.y.T]
    assert np.abs(np.array(En) - En[0]).max() < 1e-8 * max(1.0, abs(En[0]))
    assert b.elastic(x0[:nq])[0] > 1e-3                      # non-trivial motion
