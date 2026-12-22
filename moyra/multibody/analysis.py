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


def equilibrium(system, y0, free=None, tol=1e-11, maxit=40):
    """Newton solve of ``f(y) = 0`` over the ``free`` state indices (default: all velocity-free kinematic states).

    By default the velocities are fixed at zero and the quaternion/hinge/beam states are solved; the quaternion norm is
    renormalised each iteration.
    """
    y = np.asarray(y0, dtype=float).copy()
    if free is None:
        free = np.arange(system.NX + system.NT)           # all kinematic states; velocities stay zero
    free = np.asarray(free)
    for _ in range(maxit):
        r = system.rhs(0.0, y)
        # residual of the acceleration equations (velocity block) - kinematic rows vanish for u = 0 by construction
        res = r[system.NX + system.NT :]
        if np.linalg.norm(res) < tol:
            break
        J = np.zeros((res.size, free.size))
        for k, i in enumerate(free):
            d = np.zeros(y.size)
            d[i] = 1e-7
            J[:, k] = (system.rhs(0.0, y + d)[system.NX + system.NT :] - system.rhs(0.0, y - d)[system.NX + system.NT :]) / 2e-7
        dy = np.linalg.lstsq(J, -res, rcond=None)[0]
        y[free] += dy
        # renormalise quaternions
        for i, b in enumerate(system.bodies):
            if b.n_x == 4 and b.n_u == 6:
                q = y[system.ox[i] : system.ox[i + 1]]
                y[system.ox[i] : system.ox[i + 1]] = q / np.linalg.norm(q)
    return y


def eigs(system, y, zero_tol=1e-6):
    """Eigenvalues of the linearisation and the number of (numerically) zero ones."""
    lam = np.linalg.eigvals(jacobian(system, y))
    return lam, int(np.sum(np.abs(lam) < zero_tol))
