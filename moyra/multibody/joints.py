"""Joints as velocity-level (non-holonomic) constraint rows -- paper eqs. (37)-(42).

Rows between anchor ``a`` on body ``A`` and anchor ``b`` on body ``B``:

* spherical  (3):  ``v_a - v_b = 0``                                     (relative linear velocity of the anchors)
* revolute   (5):  spherical + ``n_i . (w_b - w_a) = 0``, i = 1, 2       (relative angular velocity parallel to the hinge)
* clamp      (6):  spherical + ``w_b - w_a = 0``

The hinge axis is fixed in the *anchor frame of body A* (``axis`` in that frame), so on a flexible body it follows the
deformed section triad ``E_L``; ``n_1, n_2`` complete an orthonormal triad with the axis in the same frame (paper eq. 40-41,
FENIAX ``hinge_residual``).  A hinge offset (massless link) enters as ``v + w x (R r_off)`` through the bodies' anchors.
"""

import numpy as np

from .bodies import skew


def _perp_basis(a):
    a = np.asarray(a, dtype=float)
    a = a / np.linalg.norm(a)
    t = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    n1 = np.cross(a, t)
    n1 /= np.linalg.norm(n1)
    n2 = np.cross(a, n1)
    return a, n1, n2


class Joint:
    """``Joint(kind, bodyA, bodyB, anchorA=..., anchorB=..., axis=...)``.

    ``anchorA/B``: dicts ``{"r": offset, "R": rest rotation of the anchor frame, "at": "tip" | "root"}`` (body/section
    frame; ``at`` selects the anchor section of a beam body).
    ``axis``: unit hinge axis in the (rotated) anchor frame of ``A`` (``kind in {"revolute"}``).
    ``stiffness``, ``damping``, ``theta0``: hinge spring/damper about the axis (revolute only); the hinge angle is an
    integrated state of the system.
    """

    NROWS = dict(spherical=3, revolute=5, clamp=6)

    def __init__(self, kind, bodyA, bodyB, anchorA=None, anchorB=None, axis=None, stiffness=0.0, damping=0.0, theta0=0.0, name="joint"):
        assert kind in self.NROWS
        self.kind, self.A, self.B = kind, bodyA, bodyB
        self.aA = anchorA or {}
        self.aB = anchorB or {}
        self.name = name
        self.stiffness, self.damping, self.theta0 = stiffness, damping, theta0
        if kind == "revolute":
            assert axis is not None
            self.axis_loc, self.n1_loc, self.n2_loc = _perp_basis(axis)
        self.nrows = self.NROWS[kind]

    def anchors(self, xA, xB):
        JvA, JwA, RA = self.A.anchor(xA, self.aA.get("r"), self.aA.get("R"), self.aA.get("at"))
        JvB, JwB, RB = self.B.anchor(xB, self.aB.get("r"), self.aB.get("R"), self.aB.get("at"))
        return JvA, JwA, RA, JvB, JwB, RB

    def rows(self, xA, xB):
        """``(A_A, A_B)``: constraint matrices acting on the velocity variables of ``A`` and ``B``."""
        JvA, JwA, RA, JvB, JwB, RB = self.anchors(xA, xB)
        rows_A = [JvA]
        rows_B = [-JvB]
        if self.kind == "revolute":
            n = np.vstack([RA @ self.n1_loc, RA @ self.n2_loc])  # (2, 3) global
            rows_A.append(-n @ JwA)
            rows_B.append(n @ JwB)
        elif self.kind == "clamp":
            rows_A.append(-JwA)
            rows_B.append(JwB)
        return np.vstack(rows_A), np.vstack(rows_B)

    def hinge_axis(self, xA, xB):
        JvA, JwA, RA, JvB, JwB, RB = self.anchors(xA, xB)
        return RA @ self.axis_loc

    def hinge_rate(self, xA, xB, uA, uB):
        """``theta_dot = a . (w_b - w_a)`` and the global axis ``a``."""
        JvA, JwA, RA, JvB, JwB, RB = self.anchors(xA, xB)
        a = RA @ self.axis_loc
        return a @ (JwB @ uB - JwA @ uA), a, JwA, JwB
