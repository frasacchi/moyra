"""Clamped (root-fixed) geometrically exact Euler-angle Chebyshev beam.

States ``q = [q_theta (n_th), q_psi (n_ps), q_phi (n_ph)]``: the section angles are
``a(s) = B(s) q`` (``B`` the Chebyshev shape sets of :mod:`moyra.beam.shapes`); the section triad, curvature,
position ``p(s) = int_0^s e_y`` (no shear/extension) and angular velocity follow from :mod:`moyra.beam.section`.
Integrals use Gauss-Legendre rules: ``n_s`` outer stations for the section integrals (strain energy, rotary
inertia, translational inertia) and ``n_g`` inner nodes per station for the position integral.

Equations of motion (Lagrange in ``q``)::

    M(q) q_ddot + f(q, q_dot) + dU/dq = Q_ext

    M  = sum_i w_i [ rho P_i^T P_i + B_i^T K_i B_i ],      P_i = dp(s_i)/dq
    f  = sum_i w_i [ rho P_i^T p_ddot*_i + B_i^T ( (dK a_dot) a_dot - 1/2 (a_dot^T dK_k a_dot)_k ) ]
    p_ddot*_i = int_0^{s_i} d^2 e_y/da^2 : a_dot a_dot ds                 (acceleration without q_ddot)

which is the virtual-work form used by the Howcroft toolbox (``dPi_dq_Kinetic_Translation/Rotation``).

Floating-frame (free-free) beam
-------------------------------
The same shapes with a rigid root frame that moves freely: ``nu = (v0, w0, q_dot)`` with the body-frame twist ``(v0, w0)``
of the root frame.  A section at arc length ``s`` has, in root-frame components,

    v(s) = v0 + w0 x p(s) + P(s) q_dot  = J_t(s) nu,      J_t = [ I, -p^, P ]
    w(s) = w0 + N(a) a_dot             = J_r(s) nu,      J_r = [ 0, I, N B ]

and ``T = 1/2 nu^T M(q) nu`` with ``M = int rho J_t^T J_t + J_r^T Theta J_r``, ``Theta = E I E^T``.  The equations are the
Euler-Poincare / Hamel equations on ``SE(3) x R^nq``::

    M nu_dot + M_dot nu - [ ad_{V0}^T (M nu)_{0:6} ; 1/2 nu^T dM/dq_k nu ] + [ 0 ; dU/dq ] = Q

(:meth:`mass_force_floating`).  Root-frame shapes ``B(0) = 0`` are a complete description of any free-free motion:
the elastic coordinates are measured relative to the root section frame.
"""

import numpy as np

from . import section as S
from .shapes import shape_set


class EulerChebyshevBeam:
    """Parameters (all per unit length, intrinsic axes ``x`` chord, ``y`` along the beam, ``z`` normal)

    L, rho_A : length, mass per length.  I_rot = (Ix, Iy, Iz) rotary inertia per length (about x, y(beam axis), z).
    EIx, GJ, EIz, EI12 : bending (about x -> kappa_x), torsion (about y), chordwise bending (about z), coupling.
    n_theta, n_psi, n_phi : number of shape functions of the angles about x (out-of-plane bending), z (in-plane bending) and y (twist);
    order of the rotations: 3-1-2, i.e. psi, theta, phi.
    """

    def __init__(self, L, rho_A, I_rot, EIx, GJ, EIz, EI12=0.0, n_theta=4, n_psi=0, n_phi=0, n_s=14, n_g=10):
        self.L, self.rho = float(L), float(rho_A)
        self.I_rot = tuple(float(v) for v in I_rot)
        self.Kmat = np.array([[EIx, 0.0, EI12], [0.0, GJ, 0.0], [EI12, 0.0, EIz]], dtype=float)
        self.nfam = (n_theta, n_psi, n_phi)
        self.nq = n_theta + n_psi + n_phi
        self.n_s, self.n_g = n_s, n_g
        xi, wg = np.polynomial.legendre.leggauss(n_g)
        xo, wo = np.polynomial.legendre.leggauss(n_s)
        self.s_out = 0.5 * L * (xo + 1.0)
        self.w_out = 0.5 * L * wo
        self.s_in = 0.5 * self.s_out[:, None] * (xi[None, :] + 1.0)  # (n_s, n_g)
        self.w_in = 0.5 * self.s_out[:, None] * wg[None, :]
        self.s_tip_in = 0.5 * L * (xi + 1.0)
        self.w_tip_in = 0.5 * L * wg
        # all evaluation points: outer stations | inner nodes | tip inner nodes | s = L
        self.s_all = np.concatenate([self.s_out, self.s_in.ravel(), self.s_tip_in, [L]])
        n = self.s_all.size
        self.i_out = slice(0, n_s)
        self.i_in = slice(n_s, n_s + n_s * n_g)
        self.i_tip = slice(n_s + n_s * n_g, n_s + n_s * n_g + n_g)
        self.i_L = n - 1
        # shape matrices: Bmat[i, q, p], dBmat
        self.Bmat = np.zeros((3, self.nq, n))
        self.dBmat = np.zeros((3, self.nq, n))
        off = 0
        for fam, nf in enumerate(self.nfam):
            if nf:
                B, dB = shape_set(nf, self.s_all, L)
                self.Bmat[fam, off : off + nf] = B
                self.dBmat[fam, off : off + nf] = dB
            off += nf

    # ------------------------------------------------------------------ kinematics at all points
    def _angles(self, q, qd=None):
        a = np.einsum("iqp,q->ip", self.Bmat, q)
        da = np.einsum("iqp,q->ip", self.dBmat, q)
        ad = None if qd is None else np.einsum("iqp,q->ip", self.Bmat, qd)
        return a, da, ad

    def _position_jacobians(self, a):
        """``P_i = d p(s_i)/dq`` (n_s, 3, nq) and ``p_i`` (n_s, 3) from the inner Gauss rules; plus tip."""
        n_s, n_g = self.n_s, self.n_g
        sl = self.i_in
        ai = a[:, sl]
        ey = S.ey_fn(*ai).reshape(3, n_s, n_g)
        dey = S.dey_fn(*ai)  # (3, 3, np)
        dP = np.einsum("dkp,kqp->dqp", dey, self.Bmat[:, :, sl]).reshape(3, self.nq, n_s, n_g)
        p = np.einsum("dsg,sg->sd", ey, self.w_in)
        P = np.einsum("dqsg,sg->sdq", dP, self.w_in)
        return p, P

    def _tip_jacobians(self, a):
        sl = self.i_tip
        ai = a[:, sl]
        ey = S.ey_fn(*ai)
        dey = S.dey_fn(*ai)
        dP = np.einsum("dkp,kqp->dqp", dey, self.Bmat[:, :, sl])
        return ey @ self.w_tip_in, dP @ self.w_tip_in

    # ------------------------------------------------------------------ inertia / elastic / gravity
    def mass_force(self, q, qd):
        """``M(q)`` and the velocity-quadratic force ``f(q, qd)`` (inertia only, no elastic/gravity)."""
        q = np.asarray(q, dtype=float)
        qd = np.asarray(qd, dtype=float)
        nq, n_s, n_g = self.nq, self.n_s, self.n_g
        a, da, ad = self._angles(q, qd)
        # translational
        _, P = self._position_jacobians(a)  # (n_s, 3, nq)
        ai = a[:, self.i_in]
        adi = ad[:, self.i_in]
        d2 = S.d2ey_fn(*ai)  # (3, 3, 3, np)
        acc = np.einsum("dklp,kp,lp->dp", d2, adi, adi).reshape(3, n_s, n_g)
        pst = np.einsum("dsg,sg->sd", acc, self.w_in)  # p_ddot* at stations
        rho = self.rho
        M = rho * np.einsum("s,sdq,sdr->qr", self.w_out, P, P)
        f = rho * np.einsum("s,sdq,sd->q", self.w_out, P, pst)
        # rotary
        ao = a[:, self.i_out]
        ado = ad[:, self.i_out]
        Bo = self.Bmat[:, :, self.i_out]
        Ix, Iy, Iz = self.I_rot
        Kt = S.K_fn(*ao, Ix, Iy, Iz)  # (3, 3, n_s)
        dKt = S.dK_fn(*ao, Ix, Iy, Iz)  # (3, 3, 3, n_s)
        M += np.einsum("s,iqs,ijs,jrs->qr", self.w_out, Bo, Kt, Bo)
        Kd = np.einsum("ijks,ks->ijs", dKt, ado)  # sum_k dK_k adot_k
        t1 = np.einsum("ijs,js->is", Kd, ado)
        t2 = 0.5 * np.einsum("is,ijks,js->ks", ado, dKt, ado)  # 1/2 adot^T dK_k adot, component k
        f += np.einsum("s,iqs,is->q", self.w_out, Bo, t1 - t2)
        return M, f

    def kappa(self, q):
        a, da, _ = self._angles(np.asarray(q, dtype=float))
        o = self.i_out
        return S.kappa_fn(*a[:, o], *da[:, o])  # (3, n_s)

    def elastic(self, q):
        """Strain energy ``U`` and ``dU/dq``."""
        q = np.asarray(q, dtype=float)
        a, da, _ = self._angles(q)
        o = self.i_out
        ao, dao = a[:, o], da[:, o]
        kap = S.kappa_fn(*ao, *dao)
        dk_da = S.dkappa_da_fn(*ao, *dao)  # (3, 3, n_s)
        dk_dda = S.dkappa_dda_fn(*ao)  # (3, 3, n_s)
        dkdq = np.einsum("iks,kqs->iqs", dk_da, self.Bmat[:, :, o]) + np.einsum("iks,kqs->iqs", dk_dda, self.dBmat[:, :, o])
        Kk = np.einsum("ij,js->is", self.Kmat, kap)
        U = 0.5 * np.einsum("s,is,is->", self.w_out, kap, Kk)
        dU = np.einsum("s,iqs,is->q", self.w_out, dkdq, Kk)
        return U, dU

    def gravity_force(self, q, g_vec):
        """Generalised force of the weight, ``Q_g = rho sum w_i P_i^T g`` (g_vec = acceleration of gravity vector)."""
        a, _, _ = self._angles(np.asarray(q, dtype=float))
        _, P = self._position_jacobians(a)
        return self.rho * np.einsum("s,sdq,d->q", self.w_out, P, np.asarray(g_vec, dtype=float))

    def gravity_potential(self, q, g_vec):
        """``V = -rho int g . p ds``."""
        a, _, _ = self._angles(np.asarray(q, dtype=float))
        p, _ = self._position_jacobians(a)
        return -self.rho * np.einsum("s,sd,d->", self.w_out, p, np.asarray(g_vec, dtype=float))

    def kinetic_energy(self, q, qd):
        M, _ = self.mass_force(q, qd)
        return 0.5 * qd @ M @ qd

    # ------------------------------------------------------------------ section / tip kinematics
    def position(self, q, s_stations=None):
        """Section positions ``p(s)``, ``(n, 3)``, at the arc lengths ``s_stations`` (default: the outer Gauss stations ``s_out``)."""
        q = np.asarray(q, dtype=float)
        if s_stations is None:
            return self._position_jacobians(self._angles(q)[0])[0]
        s = np.atleast_1d(np.asarray(s_stations, dtype=float))
        x, w = np.polynomial.legendre.leggauss(self.n_g + 2)
        nodes = 0.5 * s[:, None] * (x + 1.0)
        a, off = np.zeros((3, nodes.size)), 0
        for fam, nf in enumerate(self.nfam):
            if nf:
                a[fam] = q[off : off + nf] @ shape_set(nf, nodes.ravel(), self.L)[0]
            off += nf
        return np.einsum("dsg,sg->sd", S.ey_fn(*a).reshape(3, *nodes.shape), 0.5 * s[:, None] * w)

    def tip(self, q):
        """``(p_L, E_L, P_L, W_L)``: tip position, triad, ``dp_L/dq`` (3, nq) and ``omega_L = W_L qd`` (3, nq)."""
        q = np.asarray(q, dtype=float)
        a, _, _ = self._angles(q)
        pL, PL = self._tip_jacobians(a)
        aL = a[:, self.i_L : self.i_L + 1]
        E = S.E_fn(*aL)[:, :, 0]
        Nm = S.N_fn(*aL)[:, :, 0]
        W = Nm @ self.Bmat[:, :, self.i_L]
        return pL, E, PL, W

    # ------------------------------------------------------------------ floating-frame (free-free) beam
    def _position_second_derivative(self, a):
        """``d^2 p(s_i) / dq_k dq_r`` at the outer stations: array ``(n_s, 3, nq, nq)`` indexed ``[i, d, k, r]``."""
        sl = self.i_in
        d2 = S.d2ey_fn(*a[:, sl])  # (3, 3, 3, np) [d, i, j]
        Bi = self.Bmat[:, :, sl]
        t = np.einsum("dijp,ikp,jrp->dkrp", d2, Bi, Bi).reshape(3, self.nq, self.nq, self.n_s, self.n_g)
        return np.einsum("dkrsg,sg->sdkr", t, self.w_in)

    def floating_matrices(self, q):
        """``M(q)`` and ``dM/dq_k`` of the floating beam in the velocity variables ``nu = (v0, w0, q_dot)``.

        Returns ``M`` of shape ``(6 + nq, 6 + nq)`` and ``dM`` of shape ``(nq, 6 + nq, 6 + nq)``.
        """
        q = np.asarray(q, dtype=float)
        nq, n_s = self.nq, self.n_s
        nt = 6 + nq
        a, _, _ = self._angles(q)
        p, P = self._position_jacobians(a)  # (n_s, 3), (n_s, 3, nq)
        d2p = self._position_second_derivative(a)  # (n_s, 3, nq(k), nq(r))
        ao = a[:, self.i_out]
        Bo = self.Bmat[:, :, self.i_out]  # (3, nq, n_s)
        Ix, Iy, Iz = self.I_rot
        N = S.N_fn(*ao)  # (3, 3, n_s)
        dN = S.dN_fn(*ao)  # (3, 3, 3, n_s) [i, j, m]
        Th = np.moveaxis(S.Theta_fn(*ao, Ix, Iy, Iz), -1, 0)  # (n_s, 3, 3)
        dTh = S.dTheta_fn(*ao, Ix, Iy, Iz)  # (3, 3, 3, n_s) [i, j, m]
        eye = np.eye(3)

        def skew_rows(v):  # (n, 3) -> (n, 3, 3)
            z = np.zeros(v.shape[0])
            return np.stack(
                [np.stack([z, -v[:, 2], v[:, 1]], -1), np.stack([v[:, 2], z, -v[:, 0]], -1), np.stack([-v[:, 1], v[:, 0], z], -1)], 1
            )

        Jt = np.zeros((n_s, 3, nt))
        Jt[:, :, :3] = eye
        Jt[:, :, 3:6] = -skew_rows(p)
        Jt[:, :, 6:] = P
        dJt = np.zeros((nq, n_s, 3, nt))
        for k in range(nq):
            dJt[k, :, :, 3:6] = -skew_rows(P[:, :, k])
        dJt[:, :, :, 6:] = np.einsum("sdkr->ksdr", d2p)
        NB = np.einsum("ijs,jrs->sir", N, Bo)  # (n_s, 3, nq)
        Jr = np.zeros((n_s, 3, nt))
        Jr[:, :, 3:6] = eye
        Jr[:, :, 6:] = NB
        dJr = np.zeros((nq, n_s, 3, nt))
        dJr[:, :, :, 6:] = np.einsum("ijms,mks,jrs->ksir", dN, Bo, Bo)
        dTheta = np.einsum("ijms,mks->ksij", dTh, Bo)  # (nq, n_s, 3, 3)
        wr, wt = self.rho * self.w_out, self.w_out
        flat = lambda A: A.reshape(-1, nt)  # (n_s, 3, nt) -> (3 n_s, nt)
        wr3, wt3 = np.repeat(wr, 3)[:, None], np.repeat(wt, 3)[:, None]
        Jt_f, Jr_f = flat(Jt), flat(Jr)
        ThJr = np.matmul(Th, Jr)  # (n_s, 3, nt)
        ThJr_f = flat(ThJr)
        M = Jt_f.T @ (wr3 * Jt_f) + Jr_f.T @ (wt3 * ThJr_f)
        dJt_f = dJt.reshape(nq, -1, nt)
        dJr_f = dJr.reshape(nq, -1, nt)
        X1 = np.matmul(dJt_f.transpose(0, 2, 1), (wr3 * Jt_f)[None])  # dJt^T rho Jt
        X2 = np.matmul(dJr_f.transpose(0, 2, 1), (wt3 * ThJr_f)[None])  # dJr^T Theta Jr
        dThJr = np.matmul(dTheta, Jr[None]).reshape(nq, -1, nt)  # dTheta_k Jr
        X3 = np.matmul(Jr_f.T[None], wt3[None] * dThJr)  # Jr^T dTheta_k Jr
        dM = X1 + X1.transpose(0, 2, 1) + X2 + X2.transpose(0, 2, 1) + X3
        return M, dM

    @staticmethod
    def _ad_T(V):
        """``ad_V^T`` of a body twist ``V = (v, w)``."""
        v, w = V[:3], V[3:]
        sk = lambda a: np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
        return np.block([[-sk(w), np.zeros((3, 3))], [-sk(v), -sk(w)]])

    def mass_force_floating(self, q, nu):
        """``M(q)`` and ``f(q, nu)`` of ``M nu_dot + f = Q`` (Euler-Poincare forces and elastic force, no gravity)."""
        q = np.asarray(q, dtype=float)
        nu = np.asarray(nu, dtype=float)
        M, dM = self.floating_matrices(q)
        mu = M @ nu
        f = np.einsum("k,ktu,u->t", nu[6:], dM, nu)  # M_dot nu
        h = np.zeros_like(f)
        h[:6] = self._ad_T(nu[:6]) @ mu[:6]
        h[6:] = 0.5 * np.einsum("t,ktu,u->k", nu, dM, nu)
        f = f - h
        f[6:] += self.elastic(q)[1]
        return M, f

    def gravity_wrench_floating(self, q, g_body):
        """Generalised force of the weight in ``nu`` coordinates, ``g_body`` = gravity vector in root-frame components."""
        q = np.asarray(q, dtype=float)
        g = np.asarray(g_body, dtype=float)
        a, _, _ = self._angles(q)
        p, P = self._position_jacobians(a)
        Q = np.zeros(6 + self.nq)
        Q[:3] = self.rho * self.L * g
        Q[3:6] = self.rho * np.einsum("s,sd->d", self.w_out, np.cross(p, g))
        Q[6:] = self.rho * np.einsum("s,sdq,d->q", self.w_out, P, g)
        return Q

    def mass(self):
        return self.rho * self.L

    def centre_of_mass(self, q):
        """Centre of mass in root-frame components."""
        a, _, _ = self._angles(np.asarray(q, dtype=float))
        p, _ = self._position_jacobians(a)
        return np.einsum("s,sd->d", self.w_out, p) / self.L

    def free_free_frequencies(self, q0=None):
        """Natural frequencies [Hz] of the free-free beam about ``q0`` (six rigid-body zeros first).

        Generalised eigenproblem ``blkdiag(0, K) v = w^2 M v`` of the floating-frame equations in ``nu = (v0, w0, q_dot)``.
        """
        import scipy.linalg as sla

        q0 = np.zeros(self.nq) if q0 is None else np.asarray(q0, dtype=float)
        M, _ = self.floating_matrices(q0)
        K = np.zeros_like(M)
        K[6:, 6:] = self.stiffness_matrix(q0)
        w2 = np.sort(sla.eigh(K, M, eigvals_only=True))
        return np.sqrt(np.abs(w2)) / (2 * np.pi)

    # ------------------------------------------------------------------ simple analyses
    def stiffness_matrix(self, q0=None, eps=1e-6):
        """Tangent stiffness ``d^2U/dq^2`` at ``q0`` (central differences of the analytic gradient)."""
        q0 = np.zeros(self.nq) if q0 is None else np.asarray(q0, dtype=float)
        K = np.zeros((self.nq, self.nq))
        for j in range(self.nq):
            d = np.zeros(self.nq)
            d[j] = eps
            K[:, j] = (self.elastic(q0 + d)[1] - self.elastic(q0 - d)[1]) / (2 * eps)
        return 0.5 * (K + K.T)

    def modal_frequencies(self, q0=None):
        """Natural frequencies [Hz] about ``q0`` (generalised eigenproblem ``K v = w^2 M v``)."""
        import scipy.linalg as sla

        q0 = np.zeros(self.nq) if q0 is None else q0
        M, _ = self.mass_force(q0, np.zeros(self.nq))
        w2 = sla.eigh(self.stiffness_matrix(q0), M, eigvals_only=True)
        return np.sqrt(np.abs(w2)) / (2 * np.pi)

    def solve_static(self, Q_fun, q0=None, tol=1e-12, maxit=60):
        """Newton solve of ``dU/dq - Q(q) = 0`` with a numerical Jacobian (``Q_fun(q) -> (nq,)``)."""
        q = np.zeros(self.nq) if q0 is None else np.asarray(q0, dtype=float).copy()
        for it in range(maxit):
            res = self.elastic(q)[1] - Q_fun(q)
            if np.linalg.norm(res) < tol:
                break
            J = np.zeros((self.nq, self.nq))
            for j in range(self.nq):
                d = np.zeros(self.nq)
                d[j] = 1e-7
                J[:, j] = ((self.elastic(q + d)[1] - Q_fun(q + d)) - (self.elastic(q - d)[1] - Q_fun(q - d))) / 2e-7
            q = q - np.linalg.solve(J, res)
        else:
            raise RuntimeError(f"solve_static: no convergence in {maxit} iterations (residual {np.linalg.norm(res):.2e})")
        return q
