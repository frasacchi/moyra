"""Udwadia-Kalaba assembly of bodies and velocity-level joints (paper eqs. 26-36).

``M u_dot + f = Q`` for the stacked velocity variables ``u`` (block-diagonal ``M``), constraints ``A(x) u = 0``::

    A u_dot = b,        b = -A_dot u - alpha A u            (alpha: velocity-level feedback, paper's ``Phi_v_dot = -Phi_v``)
    R^T R = M,   C = A R^-1
    u_dot = a + R^-1 C^+ (b - A a),   a = M^-1 (Q - f)

State vector ``y = [x_bodies, theta_joints, u_bodies]``; ``x_dot`` from the bodies' kinematic equations and
``theta_dot = a . (w_b - w_a)`` for every revolute joint (hinge angle; spring/damper moments act through it).
"""

import numpy as np
import scipy.linalg as sla

from .bodies import GroundBody


class MultibodySystem:
    def __init__(self, bodies, joints, alpha=0.0):
        self.bodies = [b for b in bodies if not isinstance(b, GroundBody)]
        self.joints = list(joints)
        self.alpha = float(alpha)
        self.ground = GroundBody()
        self.nx = [b.n_x for b in self.bodies]
        self.nu = [b.n_u for b in self.bodies]
        self.ox = np.concatenate([[0], np.cumsum(self.nx)]).astype(int)
        self.ou = np.concatenate([[0], np.cumsum(self.nu)]).astype(int)
        self.NX, self.NU = int(self.ox[-1]), int(self.ou[-1])
        self.rev = [j for j in self.joints if j.kind == "revolute"]
        self.NT = len(self.rev)
        self.n_state = self.NX + self.NT + self.NU
        self._index = {id(b): i for i, b in enumerate(self.bodies)}

    # ------------------------------------------------------------------ packing
    def split(self, y):
        y = np.asarray(y, dtype=float)
        xs = [y[self.ox[i] : self.ox[i + 1]] for i in range(len(self.bodies))]
        th = y[self.NX : self.NX + self.NT]
        us = [y[self.NX + self.NT + self.ou[i] : self.NX + self.NT + self.ou[i + 1]] for i in range(len(self.bodies))]
        return xs, th, us

    def pack(self, xs, th, us):
        return np.concatenate([*xs, np.asarray(th, dtype=float), *us])

    def _xu(self, body, xs, us):
        if isinstance(body, GroundBody):
            return np.zeros(0), np.zeros(0)
        i = self._index[id(body)]
        return xs[i], us[i]

    # ------------------------------------------------------------------ constraint matrix
    def constraint_matrix(self, xs):
        rows = []
        for j in self.joints:
            xA, _ = self._xu(j.A, xs, [None] * len(xs))
            xB, _ = self._xu(j.B, xs, [None] * len(xs))
            AA, AB = j.rows(xA, xB)
            blk = np.zeros((j.nrows, self.NU))
            if not isinstance(j.A, GroundBody):
                i = self._index[id(j.A)]
                blk[:, self.ou[i] : self.ou[i + 1]] = AA
            if not isinstance(j.B, GroundBody):
                i = self._index[id(j.B)]
                blk[:, self.ou[i] : self.ou[i + 1]] += AB
            rows.append(blk)
        return np.vstack(rows) if rows else np.zeros((0, self.NU))

    # ------------------------------------------------------------------ dynamics
    def rhs(self, t, y):
        xs, th, us = self.split(y)
        M = np.zeros((self.NU, self.NU))
        f = np.zeros(self.NU)
        Q = np.zeros(self.NU)
        for i, b in enumerate(self.bodies):
            Mi, fi, Qi = b.mass_force(xs[i], us[i])
            sl = slice(self.ou[i], self.ou[i + 1])
            M[sl, sl] = Mi
            f[sl] = fi
            Q[sl] = Qi
        # hinge angles and spring/damper moments
        th_dot = np.zeros(self.NT)
        for k, j in enumerate(self.rev):
            xA, uA = self._xu(j.A, xs, us)
            xB, uB = self._xu(j.B, xs, us)
            rate, a, JwA, JwB = j.hinge_rate(xA, xB, uA, uB)
            th_dot[k] = rate
            m = -j.stiffness * (th[k] - j.theta0) - j.damping * rate
            if m != 0.0:
                if not isinstance(j.B, GroundBody):
                    i = self._index[id(j.B)]
                    Q[self.ou[i] : self.ou[i + 1]] += JwB.T @ (m * a)
                if not isinstance(j.A, GroundBody):
                    i = self._index[id(j.A)]
                    Q[self.ou[i] : self.ou[i + 1]] -= JwA.T @ (m * a)
        x_dot = np.concatenate([b.xdot(xs[i], us[i]) for i, b in enumerate(self.bodies)])
        u = np.concatenate(us)
        # unconstrained acceleration
        a_free = np.linalg.solve(M, Q - f)
        A = self.constraint_matrix(xs)
        if A.shape[0]:
            eps = 1e-6
            xp = np.concatenate(xs) + eps * x_dot
            xm = np.concatenate(xs) - eps * x_dot
            split = lambda v: [v[self.ox[i] : self.ox[i + 1]] for i in range(len(self.bodies))]
            Adot_u = (self.constraint_matrix(split(xp)) - self.constraint_matrix(split(xm))) @ u / (2 * eps)
            b_rhs = -Adot_u - self.alpha * (A @ u)
            R = np.linalg.cholesky(M).T  # M = R^T R
            C = sla.solve_triangular(R, A.T, trans="T", lower=False).T  # A R^-1
            corr = sla.solve_triangular(R, np.linalg.pinv(C) @ (b_rhs - A @ a_free), lower=False)
            u_dot = a_free + corr
        else:
            u_dot = a_free
        return np.concatenate([x_dot, th_dot, u_dot])

    # ------------------------------------------------------------------ helpers
    def project_velocities(self, y):
        """Remove the constraint-violating part of ``u`` with the smallest kinetic-energy change."""
        xs, th, us = self.split(y)
        M = np.zeros((self.NU, self.NU))
        for i, b in enumerate(self.bodies):
            M[self.ou[i] : self.ou[i + 1], self.ou[i] : self.ou[i + 1]] = b.mass_force(xs[i], us[i])[0]
        A = self.constraint_matrix(xs)
        u = np.concatenate(us)
        if A.shape[0]:
            Minv_At = np.linalg.solve(M, A.T)
            u = u - Minv_At @ np.linalg.solve(A @ Minv_At, A @ u)
        us = [u[self.ou[i] : self.ou[i + 1]] for i in range(len(self.bodies))]
        return self.pack(xs, th, us)

    def velocity_residual(self, y):
        xs, th, us = self.split(y)
        return self.constraint_matrix(xs) @ np.concatenate(us)

    def kinetic_energy(self, y):
        xs, th, us = self.split(y)
        return sum(0.5 * us[i] @ b.mass_force(xs[i], us[i])[0] @ us[i] for i, b in enumerate(self.bodies))
