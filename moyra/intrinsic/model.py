"""Equations of motion of an intrinsic-modal body with hinged rigid bodies.

State and unknowns (quasi-velocity form, no Lagrange multipliers):

    nu = (q1, thd_1 .. thd_p)        modal velocities and hinge rates
    x  = (nu, q2, th_1 .. th_p)

The rigid bodies are attached the MOYRA way (frame chain, :mod:`attachment`);
Jourdain's principle on the quasi-velocities gives, for body ``k`` with twist
``V_k = J_k nu`` and mass matrix ``Mb_k``::

    (blkdiag(I, 0) + sum_k J_k^T Mb_k J_k) nu_dot
        = [F1(q1,q2) + eta ; 0] + sum_k J_k^T ( W_k + ad(V_k)^T Mb_k V_k - Mb_k Jdot_k nu )
          + hinge spring/damper

``F1`` is the FENIAX modal force (elastic + Gamma couplings + modal damping), ``eta`` the projected
nodal loads (e.g. the wing weight, using the strain-integrated node frames), ``q2_dot = F2`` and
``th_dot = thd``.  ``J_k = [Ad(T_k^-1) Phi_n^T | s_k]`` depends on the hinge angle only, so
``Jdot_k nu`` needs no time derivative of the wing's node rotation.  The node rotation ``R_n(q2)``
enters only through gravity/external loads.
"""

import numpy as np
import sympy as sym

from .attachment import ad_matrix
from .chain import quaternion_rotation


def lambdify_plain(args, expr, cse=False):
    """``sympy.lambdify`` with sympy's own printer.

    ``import moyra`` monkey-patches ``_EvaluatorPrinter.doprint`` (``lambdify_extension``);
    that patch is currently incomplete (undefined ``func_body``/``arg_list``) and breaks every
    ``lambdify`` call, so the numeric path here restores the original printer temporarily.
    """
    from sympy.utilities.lambdify import _EvaluatorPrinter

    patched = _EvaluatorPrinter.doprint
    orig = getattr(_EvaluatorPrinter, "_orig_doprint", None)
    if orig is not None:
        _EvaluatorPrinter.doprint = orig
    try:
        return sym.lambdify(args, expr, "numpy", cse=cse)
    finally:
        _EvaluatorPrinter.doprint = patched


class QuasiVelocityModel:
    """Intrinsic-modal wing + hinged rigid bodies.

    Parameters
    ----------
    body : :class:`IntrinsicModalBody`
    attachments : list of :class:`HingedRigidBody`
    node_rotation : 3x3, optional
        Constant node rotation for gravity/loads when ``body.chain`` is not available
        (identity = small elastic rotation).  With a chain the node frames are strain-integrated.
    wing_load : callable ``f(t, q1, q2, Rab) -> (Nm,)``, optional
        Extra modal force on the wing.
    free_base : bool
        Free-flying body: append the base-node quaternion ``zeta`` (4) to the state; the base angular
        velocity is ``(Phi_0^T q1)[3:6]`` (``body.node_modes[0]`` required) and the node frames start
        from ``R(zeta)``.  State order ``x = (q1, thd, q2, th, zeta)``.
    """

    def __init__(self, body, attachments, node_rotation=None, wing_load=None, free_base=False):
        self.body = body
        self.attachments = list(attachments)
        self.Nm = body.num_modes
        self.p = len(self.attachments)
        self.n = self.Nm + self.p
        self.node_rotation = sym.eye(3) if node_rotation is None else sym.Matrix(node_rotation)
        self.wing_load = wing_load
        self.free_base = bool(free_base)
        if self.free_base and 0 not in body.node_modes:
            raise KeyError("free_base=True needs body.node_modes[0] (velocity modes at the base node)")
        self.num_states = self.n + self.Nm + self.p + (4 if self.free_base else 0)

        self.th = sym.symbols(f"th_0:{self.p}") if self.p else ()
        self._lam_blocks = []
        for k, att in enumerate(self.attachments):
            if att.node not in body.node_modes:
                raise KeyError(f"node {att.node!r} not in body.node_modes")
            Ad_inv, s, dAd, ds, A_nf, Mb = att.blocks(self.th[k])
            args = (self.th[k],)
            self._lam_blocks.append([lambdify_plain(args, e) for e in (Ad_inv, s, dAd, ds, A_nf, Mb)])

    # ------------------------------------------------------------------ numeric core
    def _unpack(self, x):
        x = np.asarray(x, dtype=float)
        Nm, n = self.Nm, self.n
        th = x[n + Nm : n + Nm + self.p]
        return x[:Nm], x[Nm:n], x[n : n + Nm], th  # q1, thd, q2, th

    def base_quaternion(self, x):
        return np.asarray(x, dtype=float)[-4:] if self.free_base else None

    def node_frames(self, q2, zeta=None):
        """Strain-integrated node rotations ``(3,3,Nn)`` (base rotation from ``zeta`` if free) or ``None``."""
        if self.body.chain is None:
            return None
        Rab0 = None if zeta is None else quaternion_rotation(zeta)
        return self.body.chain.rotations(q2, Rab0)

    def _node_R(self, att, Rab):
        if Rab is None:
            return np.array(self.node_rotation.tolist(), dtype=float)
        return Rab[:, :, att.node]

    def mass_and_force(self, x, t=0.0, Rab=None):
        """Return ``(M, h)`` with ``M nu_dot = h + [F1; 0]`` at state ``x`` (numpy)."""
        q1, thd, q2, th = self._unpack(x)
        Nm, p, n = self.Nm, self.p, self.n
        if Rab is None:
            Rab = self.node_frames(q2, self.base_quaternion(x))
        M = np.zeros((n, n))
        M[:Nm, :Nm] = np.eye(Nm)
        h = np.zeros(n)
        nu = np.concatenate([q1, thd])
        for k, att in enumerate(self.attachments):
            Ad_inv, s, dAd, ds, A_nf, Mb = (np.asarray(f(th[k]), dtype=float) for f in self._lam_blocks[k])
            s, ds = s.reshape(6), ds.reshape(6)
            Phi = self.body.node_modes[att.node]  # (Nm, 6)
            J = np.zeros((6, n))
            J[:, :Nm] = Ad_inv @ Phi.T
            J[:, Nm + k] = s
            dJ = np.zeros((6, n))
            dJ[:, :Nm] = dAd @ Phi.T
            dJ[:, Nm + k] = ds
            V = J @ nu
            Jdot_nu = (dJ * thd[k]) @ nu
            R_f = self._node_R(att, Rab) @ A_nf
            W = np.zeros(6)
            if att.gravity is not None:
                g = np.array(att.gravity.tolist(), dtype=float).reshape(3)
                W += Mb @ np.concatenate([R_f.T @ g, np.zeros(3)])
            if att.wrench is not None:
                W += np.asarray(att.wrench(t, th[k], thd[k], V, R_f), dtype=float).reshape(6)
            ad = np.block([[_skew(V[3:]), _skew(V[:3])], [np.zeros((3, 3)), _skew(V[3:])]])
            M += J.T @ Mb @ J
            h += J.T @ (W + ad.T @ (Mb @ V) - Mb @ Jdot_nu)
            h[Nm + k] += -float(att.stiffness) * (th[k] - float(att.theta0)) - float(att.damping) * thd[k]
        return M, h

    def rhs(self, t, x):
        """First-order ODE ``x_dot = f(t, x)`` (numpy)."""
        q1, thd, q2, th = self._unpack(x)
        zeta = self.base_quaternion(x)
        Rab = self.node_frames(q2, zeta)
        F1, F2 = self.body.wing_force(q1, q2)
        if Rab is not None:
            F1 = F1 + self.body.nodal_load_eta(Rab)
        if self.wing_load is not None:
            F1 = F1 + self.wing_load(t, q1, q2, Rab)
        M, h = self.mass_and_force(x, t, Rab)
        h[: self.Nm] += F1
        nu_dot = np.linalg.solve(M, h)
        out = [nu_dot, F2, thd]
        if self.free_base:
            w0 = (self.body.node_modes[0].T @ q1)[3:6]
            out.append(quaternion_rate(zeta, w0))
        return np.concatenate(out)

    def energy(self, x):
        """Total mechanical energy (valid without gravity/external loads): wing + rigid bodies + hinge springs."""
        q1, thd, q2, th = self._unpack(x)
        nu = np.concatenate([q1, thd])
        M, _ = self.mass_and_force(x)
        E = 0.5 * nu @ M @ nu + 0.5 * q2 @ q2
        for k, att in enumerate(self.attachments):
            E += 0.5 * float(att.stiffness) * (th[k] - float(att.theta0)) ** 2
        return E

    # ------------------------------------------------------------------ kinematics output
    def hinge_frames(self, x):
        """Orientation of each attached body ``R_f = R_n(q2) A_nf(theta)`` (list of 3x3)."""
        q1, thd, q2, th = self._unpack(x)
        Rab = self.node_frames(q2, self.base_quaternion(x))
        out = []
        for k, att in enumerate(self.attachments):
            A_nf = np.asarray(self._lam_blocks[k][4](th[k]), dtype=float)
            out.append(self._node_R(att, Rab) @ A_nf)
        return out

    # ------------------------------------------------------------------ linearisation
    def linearise(self, x0=None, eps=1e-6):
        """Central-difference Jacobian ``A = d f / d x`` at ``x0`` (zeros by default)."""
        nx = self.num_states
        if x0 is None:
            x0 = np.zeros(nx)
            if self.free_base:
                x0[-4] = 1.0
        x0 = np.asarray(x0, dtype=float)
        A = np.zeros((nx, nx))
        for i in range(nx):
            d = np.zeros(nx)
            d[i] = eps
            A[:, i] = (self.rhs(0.0, x0 + d) - self.rhs(0.0, x0 - d)) / (2 * eps)
        return A

    def frequencies(self, x0=None, eps=1e-6):
        """Positive natural frequencies [Hz] from the eigenvalues of the linearisation."""
        lam = np.linalg.eigvals(self.linearise(x0, eps))
        f = np.abs(lam.imag) / (2 * np.pi)
        return np.sort(f[lam.imag > 1e-9])

    # ------------------------------------------------------------------ symbolic export
    def symbolic(self, tol=0.0):
        """Full sympy equations ``M nu_dot = h`` (small mode counts, constant node rotation).

        Returns a dict with the symbol vectors and ``M``, ``h`` (including the wing modal force),
        ``q2_dot`` and ``th_dot``.  Uses the same algebra as :meth:`mass_and_force`.
        """
        Nm, p, n = self.Nm, self.p, self.n
        q1 = sym.Matrix(sym.symbols(f"q1_0:{Nm}"))
        q2 = sym.Matrix(sym.symbols(f"q2_0:{Nm}"))
        thd = sym.Matrix(sym.symbols(f"thd_0:{p}")) if p else sym.zeros(0, 1)
        th = list(self.th)
        nu = q1.col_join(thd)
        M = sym.zeros(n)
        M[:Nm, :Nm] = sym.eye(Nm)
        h = sym.zeros(n, 1)
        for k, att in enumerate(self.attachments):
            Ad_inv, s, dAd, ds, A_nf, Mb = att.blocks(th[k])
            R_f = self.node_rotation * A_nf
            Wg = sym.zeros(6, 1)
            if att.gravity is not None:
                Wg = Mb * (R_f.T * att.gravity).col_join(sym.zeros(3, 1))
            Phi = sym.Matrix(self.body.node_modes[att.node])
            J = sym.zeros(6, n)
            J[:, :Nm] = Ad_inv * Phi.T
            J[:, Nm + k] = s
            dJ = sym.zeros(6, n)
            dJ[:, :Nm] = dAd * Phi.T
            dJ[:, Nm + k] = ds
            V = J * nu
            Jdot_nu = (dJ * thd[k]) * nu
            M += J.T * Mb * J
            h += J.T * (Wg + ad_matrix(V).T * (Mb * V) - Mb * Jdot_nu)
            h[Nm + k] += -att.stiffness * (th[k] - att.theta0) - att.damping * thd[k]
        F1, F2 = self.body.wing_force_symbolic(q1, q2, tol)
        h[:Nm, :] += F1
        return dict(q1=q1, q2=q2, thd=thd, th=sym.Matrix(th), M=M, h=h, q2_dot=F2, th_dot=thd)


def quaternion_rate(zeta, w):
    """``zeta_dot`` for body-frame angular velocity ``w`` (FENIAX ``dq_common.f_quaternion``)."""
    z0, zv = zeta[0], zeta[1:]
    return np.concatenate([[-0.5 * w @ zv], 0.5 * (z0 * w - _skew(w) @ zv)])


def _skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
