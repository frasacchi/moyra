"""Bodies of the velocity-level multibody layer.

Every body provides

* ``mass_force(x, u) -> (M, f, Q)`` with ``M u_dot + f = Q`` (``Q``: gravity / external generalised forces; ``f``: velocity
  quadratic and elastic forces),
* ``xdot(x, u)`` the kinematic equations of its state ``x``,
* ``anchor(x, r_off, R_off, at=None) -> (Jv, Jw, R)``: global velocity ``Jv u`` and angular velocity ``Jw u`` of an anchor
  point (offset ``r_off`` in the body/section frame) and the global orientation ``R`` of the anchor frame.  ``at`` picks the
  anchor section of a beam (``"tip"`` / ``"root"``); rigid bodies ignore it.
"""

import numpy as np

from moyra.intrinsic.chain import quaternion_rotation
from moyra.intrinsic.model import quaternion_rate


def skew(a):
    a = np.asarray(a, dtype=float)
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def ad_T(V):
    """``ad_V^T`` for a body twist ``V = (v, w)``."""
    v, w = V[:3], V[3:]
    return np.block([[-skew(w), np.zeros((3, 3))], [-skew(v), -skew(w)]])


class GroundBody:
    """Inertial ground (no states)."""

    n_x = 0
    n_u = 0
    name = "ground"

    def anchor(self, x, r_off=None, R_off=None, at=None):
        R = np.eye(3) if R_off is None else np.asarray(R_off, dtype=float)
        return np.zeros((3, 0)), np.zeros((3, 0)), R


class RigidBody:
    """Free rigid body: ``u`` = body-frame twist ``(v, w)`` of the body-frame origin, ``x`` = unit quaternion.

    ``M6`` is the 6x6 mass matrix about the body-frame origin, ``[[m I, -m c^], [m c^, J_o]]``.
    """

    n_x = 4
    n_u = 6

    def __init__(self, M6, gravity=(0.0, 0.0, 0.0), name="rigid"):
        self.M6 = np.asarray(M6, dtype=float)
        self.gravity = np.asarray(gravity, dtype=float)
        self.name = name

    @staticmethod
    def initial_state(R0=None):
        """Quaternion of a rotation matrix (identity by default)."""
        R = np.eye(3) if R0 is None else np.asarray(R0, dtype=float)
        # Largest column of 4 p p^T, which is linear in R: accurate for every angle, also near 180 deg
        x, y, z = R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]
        P = np.block([[np.array([[1.0 + np.trace(R)]]), np.array([[x, y, z]])],
                      [np.array([[x], [y], [z]]), R + R.T + (1.0 - np.trace(R)) * np.eye(3)]])
        p = P[:, np.argmax(np.diag(P))]
        return p / np.linalg.norm(p) * (1.0 if p[0] >= 0 else -1.0)

    def mass_force(self, x, u):
        R = quaternion_rotation(x)
        M = self.M6
        f = -ad_T(u) @ (M @ u)
        Q = M @ np.concatenate([R.T @ self.gravity, np.zeros(3)])
        return M, f, Q

    def xdot(self, x, u):
        return quaternion_rate(x, u[3:])

    def anchor(self, x, r_off=None, R_off=None, at=None):
        R = quaternion_rotation(x)
        r = np.zeros(3) if r_off is None else np.asarray(r_off, dtype=float)
        Jv = R @ np.hstack([np.eye(3), -skew(r)])
        Jw = R @ np.hstack([np.zeros((3, 3)), np.eye(3)])
        Ra = R if R_off is None else R @ np.asarray(R_off, dtype=float)
        return Jv, Jw, Ra


class BeamBody:
    """Root-clamped :class:`~moyra.beam.euler_beam.EulerChebyshevBeam` (root at the origin, triad = identity at rest).

    ``u = q_dot``, ``x = q``.  The anchor is the tip section (``s = L``); ``r_off`` is expressed in the tip triad.
    """

    def __init__(self, beam, gravity=(0.0, 0.0, 0.0), name="beam", root_position=(0.0, 0.0, 0.0)):
        self.beam = beam
        self.n_x = self.n_u = beam.nq
        self.gravity = np.asarray(gravity, dtype=float)
        self.name = name
        self.root_position = np.asarray(root_position, dtype=float)

    def mass_force(self, x, u):
        M, f = self.beam.mass_force(x, u)
        f = f + self.beam.elastic(x)[1]
        Q = self.beam.gravity_force(x, self.gravity)
        return M, f, Q

    def xdot(self, x, u):
        return np.asarray(u, dtype=float)

    def anchor(self, x, r_off=None, R_off=None, at=None):
        r = np.zeros(3) if r_off is None else np.asarray(r_off, dtype=float)
        if at == "root":  # clamped root: fixed point, fixed frame
            Ra = np.eye(3) if R_off is None else np.asarray(R_off, dtype=float)
            return np.zeros((3, self.n_u)), np.zeros((3, self.n_u)), Ra
        pL, E, PL, W = self.beam.tip(x)
        Jw = W
        Jv = PL - skew(E @ r) @ W
        Ra = E if R_off is None else E @ np.asarray(R_off, dtype=float)
        return Jv, Jw, Ra

    def tip_position(self, x, r_off=None):
        pL, E, _, _ = self.beam.tip(x)
        r = np.zeros(3) if r_off is None else np.asarray(r_off, dtype=float)
        return self.root_position + pL + E @ r


class FloatingBeamBody:
    """Free-free :class:`~moyra.beam.euler_beam.EulerChebyshevBeam`: a rigid root frame that moves freely plus the beam shapes.

    ``x = (r0 [3], quaternion [4], q [nq])`` -- inertial position and orientation of the root frame and the beam coordinates;
    ``u = (v0 [3], w0 [3], q_dot [nq])`` -- body-frame twist of the root frame and the shape rates.  The root section is the
    root frame (``B(0) = 0``), so a rigid support (``clamp`` joint at the root) recovers the clamped :class:`BeamBody`.

    Anchors: ``at="tip"`` (default; ``r_off`` in the tip triad) or ``at="root"`` (``r_off`` in the root frame).
    ``gravity`` is the inertial gravity vector.
    """

    def __init__(self, beam, gravity=(0.0, 0.0, 0.0), name="floating beam"):
        self.beam = beam
        self.nq = beam.nq
        self.n_x = 7 + beam.nq
        self.n_u = 6 + beam.nq
        self.gravity = np.asarray(gravity, dtype=float)
        self.name = name

    # ------------------------------------------------------------------ state helpers
    def initial_state(self, r0=(0.0, 0.0, 0.0), R0=None, q=None):
        quat = RigidBody.initial_state(R0)
        q = np.zeros(self.nq) if q is None else np.asarray(q, dtype=float)
        return np.concatenate([np.asarray(r0, dtype=float), quat, q])

    def split(self, x):
        return x[:3], x[3:7], x[7:]

    # ------------------------------------------------------------------ dynamics
    def mass_force(self, x, u):
        r0, quat, q = self.split(x)
        R0 = quaternion_rotation(quat)
        M, f = self.beam.mass_force_floating(q, u)
        Q = self.beam.gravity_wrench_floating(q, R0.T @ self.gravity)
        return M, f, Q

    def xdot(self, x, u):
        r0, quat, q = self.split(x)
        R0 = quaternion_rotation(quat)
        return np.concatenate([R0 @ u[:3], quaternion_rate(quat, u[3:6]), u[6:]])

    # ------------------------------------------------------------------ anchors
    def _anchor_local(self, q, r_off, R_off, at):
        """Position and frame of the anchor in root-frame components, and the Jacobians ``(3, 6 + nq)`` of its velocity and
        angular velocity (root-frame components) with respect to ``u``."""
        nq = self.nq
        r = np.zeros(3) if r_off is None else np.asarray(r_off, dtype=float)
        if at == "root":
            p, E = np.zeros(3), np.eye(3)
            Pq, Wq = np.zeros((3, nq)), np.zeros((3, nq))
        else:
            p, E, Pq, Wq = self.beam.tip(q)
        Er = E @ r
        Jv = np.hstack([np.eye(3), -skew(p + Er), Pq - skew(Er) @ Wq])
        Jw = np.hstack([np.zeros((3, 3)), np.eye(3), Wq])
        Ra_local = E if R_off is None else E @ np.asarray(R_off, dtype=float)
        return p + Er, Ra_local, Jv, Jw

    def anchor(self, x, r_off=None, R_off=None, at=None):
        r0, quat, q = self.split(x)
        R0 = quaternion_rotation(quat)
        _, Ra, Jv, Jw = self._anchor_local(q, r_off, R_off, at)
        return R0 @ Jv, R0 @ Jw, R0 @ Ra

    def anchor_pose(self, x, r_off=None, R_off=None, at=None):
        """Inertial position and orientation of an anchor (to build consistent initial states of joined bodies)."""
        r0, quat, q = self.split(x)
        R0 = quaternion_rotation(quat)
        pos, Ra, _, _ = self._anchor_local(q, r_off, R_off, at)
        return r0 + R0 @ pos, R0 @ Ra

    # ------------------------------------------------------------------ diagnostics
    def centre_of_mass(self, x):
        r0, quat, q = self.split(x)
        return r0 + quaternion_rotation(quat) @ self.beam.centre_of_mass(q)

    def momentum(self, x, u):
        """Inertial linear momentum and angular momentum about the inertial origin."""
        r0, quat, q = self.split(x)
        R0 = quaternion_rotation(quat)
        M, _ = self.beam.mass_force_floating(q, u)
        mu = M @ u
        P = R0 @ mu[:3]
        H = R0 @ mu[3:6] + np.cross(r0, P)
        return P, H

    def energy(self, x, u):
        """Kinetic + strain + weight energy (weight: ``-m g . r_cm``)."""
        r0, quat, q = self.split(x)
        M, _ = self.beam.mass_force_floating(q, u)
        T = 0.5 * u @ M @ u
        U = self.beam.elastic(q)[0]
        V = -self.beam.mass() * self.gravity @ self.centre_of_mass(x)
        return T + U + V
