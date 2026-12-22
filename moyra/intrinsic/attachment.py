"""Rigid body attached to a node of an intrinsic-modal body through a revolute hinge.

The attachment is built the way MOYRA attaches bodies everywhere else, by
composing homogeneous frames from the parent node to the child centre of mass::

    E_c = E_n(t) . Tr(hinge_point) . Rot(axis, sign*theta) . Tr(com)

``E_n`` is the (deformed) node frame of the flexible body.  Everything that the
dynamics need from the *relative* transform ``T_nf(theta)`` depends on the single
hinge angle, so the rigid body's body-frame twist is

    V_f = Ad(T_nf^-1) V_n + s(theta) theta_dot ,        V_n = Phi_n^T q1

(``V_n`` the node twist from the velocity modes, ``s`` the hinge body-Jacobian
column).  This mirrors FENIAX's velocity-level hinge once its multipliers are
eliminated, and equals MOYRA's own ``J_b`` (``InvAdjoint`` x ``ManipJacobian``).
"""

import sympy as sym

from moyra.frames.homogenous_frame import HomogenousFrame
from moyra.helper_funcs import Wedge


def ad_matrix(V):
    """``ad_V`` for a body twist ``V = (v, w)``: ``[[w^, v^], [0, w^]]``."""
    v, w = V[:3, :], V[3:, :]
    top = Wedge(w).row_join(Wedge(v))
    bottom = sym.zeros(3).row_join(Wedge(w))
    return top.col_join(bottom)


class HingedRigidBody:
    """Rigid body hinged to a node of an :class:`IntrinsicModalBody`.

    Parameters
    ----------
    node : key of ``body.node_modes``
        Attachment node.
    axis : 3-sequence
        Unit hinge axis in the node frame (right-handed positive rotation
        ``sign * theta``).  May contain sympy symbols.
    mass : scalar
    inertia : (3, 3) array or ``(Ixx, Iyy, Izz[, Ixy, Ixz, Iyz])``
        Inertia about the centre of mass, in axes parallel to the node frame at
        ``theta = 0`` (body axes of the child).
    com : 3-sequence
        Centre of mass relative to the hinge point, in the same axes.
    hinge_point : 3-sequence
        Hinge point relative to the node, in the node frame (massless rigid
        link, MBDyn/paper "hinge offset").
    stiffness, damping, theta0 :
        Hinge spring ``-K (theta - theta0)`` and damper ``-B theta_dot``.
    sign : +1 or -1
        Fold angle is ``sign * theta`` about ``axis`` (``-1`` reproduces the
        notebook's ``R_x(-q)`` convention).
    gravity : 3-sequence, optional
        Gravity vector in the node reference frame (e.g. ``[0, 0, -9.81]``).
    mass_matrix : (6, 6), optional
        Full body mass matrix ``[[m I, -m c^], [m c^, J_o]]`` about the body-frame origin (used instead
        of ``mass``/``inertia``; ``com`` then locates that origin).  Gravity acts as ``Mb [R^T g; 0]``.
    R0 : (3, 3), optional
        Constant rotation of the child frame w.r.t. the node frame at ``theta = 0``.
    wrench : callable ``f(t, th, thd, V, R_f) -> (6,)``, optional
        Extra external wrench on the body, body-frame components at the frame origin (numeric path).
    """

    def __init__(
        self,
        node,
        axis,
        mass,
        inertia,
        com=(0, 0, 0),
        hinge_point=(0, 0, 0),
        stiffness=0.0,
        damping=0.0,
        theta0=0.0,
        sign=1,
        gravity=None,
        mass_matrix=None,
        R0=None,
        wrench=None,
        name="fwt",
    ):
        self.node = node
        self.axis = list(axis)
        self.mass = mass
        self.com = list(com)
        self.hinge_point = list(hinge_point)
        self.stiffness = stiffness
        self.damping = damping
        self.theta0 = theta0
        self.sign = sign
        self.gravity = None if gravity is None else sym.Matrix(list(gravity))
        self.name = name
        self.mass_matrix = None if mass_matrix is None else sym.Matrix(mass_matrix)
        self.R0 = None if R0 is None else sym.Matrix(R0)
        self.wrench = wrench
        self.inertia = self._inertia_matrix(inertia) if inertia is not None else None

    @staticmethod
    def _inertia_matrix(inertia):
        inertia = sym.Matrix(inertia)
        if inertia.shape == (3, 3):
            return inertia
        vals = list(inertia) + [0] * (6 - len(inertia))
        Ixx, Iyy, Izz, Ixy, Ixz, Iyz = vals
        return sym.Matrix([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]])

    # ------------------------------------------------------------------ kinematics
    def frame(self, theta):
        """Relative frame ``T_nf(theta)`` from the node to the centre of mass."""
        T = HomogenousFrame().Translate(*self.hinge_point).R_rodriguez(self.axis, self.sign * theta)
        if self.R0 is not None:
            T = T.Rotate(self.R0)
        return T.Translate(*self.com)

    def blocks(self, theta):
        """Small symbolic blocks the assembler needs.

        Returns ``Ad_inv`` (6x6), ``s`` (6x1), their theta-derivatives, the
        child-frame rotation ``A_nf`` (3x3) and the 6x6 body mass matrix.
        """
        T = self.frame(theta)
        Ad_inv = T.InvAdjoint()
        s = T.BodyJacobian([theta])
        A_nf = T.A
        if self.mass_matrix is not None:
            Mb = self.mass_matrix
        else:
            Mb = sym.zeros(6)
            Mb[:3, :3] = self.mass * sym.eye(3)
            Mb[3:, 3:] = self.inertia
        return Ad_inv, s, Ad_inv.diff(theta), s.diff(theta), A_nf, Mb
