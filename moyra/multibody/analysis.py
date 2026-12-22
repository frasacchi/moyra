"""Equilibrium and linearisation of a :class:`MultibodySystem` (explicit ODE after elimination of the multipliers).

The system is ``y_dot = f(y)`` (autonomous), so equilibria, Jacobians and eigenvalues -- the ingredients of continuation
and bifurcation analysis -- follow directly.  Redundant states (unit-quaternion norms, hinge-angle integrators of an
unsprung hinge, positions that do not feed back) appear as zero eigenvalues; :func:`eigs` reports how many.
"""

import numpy as np


def jacobian(system, y, eps=1e-7):
    """Central-difference Jacobian ``d f / d y``."""
    y = np.asarray(y, dtype=float)
    J = np.zeros((y.size, y.size))
    for i in range(y.size):
        d = np.zeros(y.size)
        d[i] = eps
        J[:, i] = (system.rhs(0.0, y + d) - system.rhs(0.0, y - d)) / (2 * eps)
    return J


def move(system, y, w, steps=1):
    """Displace the kinematic states of ``y`` along the velocity direction ``w`` *without violating the joints*.

    The joints are velocity-level constraints, so two configurations are compatible only if a motion that satisfies
    ``A(x) u = 0`` connects them.  The kinematic equations are integrated over unit pseudo-time with ``u`` = the part of
    ``w`` allowed by the joints at the current configuration (``steps`` RK4 steps).
    """
    n = system.NX + system.NT

    def rate(z):
        A = system.constraint_matrix(system.split(z)[0])
        u = w - np.linalg.pinv(A, rcond=1e-12) @ (A @ w) if A.shape[0] else w
        return np.concatenate([system.kinematics(np.concatenate([z[:n], u])), np.zeros(system.NU)])

    z, h = np.concatenate([np.asarray(y, dtype=float)[:n], np.zeros(system.NU)]), 1.0 / steps
    for _ in range(steps):
        k1 = rate(z)
        k2 = rate(z + 0.5 * h * k1)
        k3 = rate(z + 0.5 * h * k2)
        k4 = rate(z + h * k3)
        z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return z


def admissible_directions(system, y):
    """Orthonormal basis ``Z`` of the velocities allowed by the joints, ``A(x) Z = 0``."""
    A = system.constraint_matrix(system.split(y)[0])
    if A.shape[0] == 0:
        return np.eye(system.NU)
    _, s, Vt = np.linalg.svd(A)
    return Vt[int(np.sum(s > 1e-10 * s[0])) :].T


def equilibrium(system, y0, tol=1e-9, maxit=60, steps=20, max_step=0.5):
    """Static equilibrium reachable from ``y0`` through motions that satisfy the joints.

    Newton iteration on the accelerations at rest; every update is a :func:`move`, so the assembly of ``y0`` (hinge axes,
    joint positions, hinge angles) is preserved.  Solving for all kinematic states independently is not enough: with
    velocity-level joints any relative pose of the bodies has zero constraint residual at rest.
    ``max_step`` limits the norm of one update.  Raises ``RuntimeError`` without convergence.
    """
    n = system.NX + system.NT
    y = np.concatenate([np.asarray(y0, dtype=float)[:n], np.zeros(system.NU)])
    acc = lambda z: system.rhs(0.0, z)[n:]
    eps = 1e-6
    for _ in range(maxit):
        r = acc(y)
        if np.linalg.norm(r) < tol:
            return y
        Z = admissible_directions(system, y)
        J = np.stack([(acc(move(system, y, eps * z)) - acc(move(system, y, -eps * z))) / (2 * eps) for z in Z.T], axis=1)
        w = Z @ np.linalg.lstsq(J, -r, rcond=1e-10)[0]
        w *= min(1.0, max_step / max(np.linalg.norm(w), 1e-300))
        y = move(system, y, w, steps)
    raise RuntimeError(f"equilibrium: no convergence in {maxit} iterations (acceleration residual {np.linalg.norm(acc(y)):.2e})")


def eigs(system, y, zero_tol=1e-6):
    """Eigenvalues of the linearisation and the number of (numerically) zero ones."""
    lam = np.linalg.eigvals(jacobian(system, y))
    return lam, int(np.sum(np.abs(lam) < zero_tol))


def constrained_jacobian(system, y, eps=1e-5):
    """Linearisation of the constrained motion about an equilibrium ``y``: ``d/dt (eta, zeta) = J (eta, zeta)``.

    ``eta, zeta`` are displacements and velocities along :func:`admissible_directions`, i.e. the minimal ``2 (NU - rank A)``
    states.  :func:`jacobian` of the full state also contains the constraint-violating directions; they form defective
    zero eigenvalues, which finite differences scatter by about ``noise^(1/k)`` (k: Jordan block size) to both sides of the imaginary axis.
    """
    n = system.NX + system.NT
    Z = admissible_directions(system, y)
    m = Z.shape[1]
    rest = np.concatenate([np.asarray(y, dtype=float)[:n], np.zeros(system.NU)])
    acc = lambda z: Z.T @ system.rhs(0.0, z)[n:]
    J = np.zeros((2 * m, 2 * m))
    J[:m, m:] = np.eye(m)
    for i, z in enumerate(Z.T):
        J[m:, i] = (acc(move(system, rest, eps * z)) - acc(move(system, rest, -eps * z))) / (2 * eps)
        dv = np.concatenate([np.zeros(n), eps * z])
        J[m:, m + i] = (acc(rest + dv) - acc(rest - dv)) / (2 * eps)
    return J
