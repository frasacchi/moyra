"""Closed-form symbolic equations of flexible multibody systems with Udwadia-Kalaba joints, and their code export.

Symbolic counterpart of :mod:`moyra.beam` + :mod:`moyra.multibody`, in the variables of the paper: every body has the
coordinates and velocity states (paper eqs. 1-2, 4)::

    x_i = ( r,     phi,   q )        root position and rotation vector (inertial), beam coordinates
    v_i = ( r_dot, omega, q_dot )    omega: inertial components (a quasi-velocity)
    x_i_dot = G_i(x_i) v_i,          G_i = blkdiag( I, T^-1(phi), I )

Beam coordinates are ``q = [q_theta, q_psi, q_phi]`` as in :class:`~moyra.beam.euler_beam.EulerChebyshevBeam`; rigid bodies
have no ``q``; clamped beams have only ``q``.  The generated functions of the state ``U = [x; v]`` are::

    M(x) v_dot + f(x, v) = Q(x, v)            unconstrained equations (f: inertial + elastic, Q: weight + hinge moments)
    A(x) v_dot = b(x, v)                      joints, b = -A_dot v - alpha A v          (paper eqs. 29-33, 37-42)
    R^T R = M,  C = A R^-1,  a = M^-1 (Q - f)
    v_dot = a + R^-1 C^+ (b - A a)                                                     (paper eqs. 34-36)

Every entry of ``M, f, Q, A, b, G`` is an explicit expression in the states and in named parameters (length, stiffness,
mass, flare angle, gravity, ...), which can therefore serve as continuation parameters without regenerating anything.
``A_dot v`` is differentiated by hand (no finite differences).  Only the Cholesky factorisation and the pseudo-inverse of the
last two lines are numerical operations, as in the paper.

Spatial integrals.  With ``N`` Gauss-Legendre points ``xi_j`` (weights ``w_j``) on ``[0, 1]`` and the integration matrix
``W_ij = int_0^xi_i l_j`` of their Lagrange polynomials, the position integral (paper eqs. 19-20) and the weight are::

    p(xi_i) = L sum_j W_ij e_y(xi_j),     p(L) = L sum_j w_j e_y(xi_j),     sum_i w_i W_ij = w_j (1 - xi_j)

so that the section angles are needed at ``N`` stations only.

Expressions are recorded as a straight-line program (:class:`Tape`: named intermediates), because the fully expanded entries
are very long; :meth:`SymbolicMultibodySystem.closed_form` substitutes the intermediates back when they are wanted.
"""

import math
import os

import numpy as np
import sympy as sp
from sympy.printing.octave import OctaveCodePrinter
from sympy.printing.pycode import PythonCodePrinter

import moyra as ma
from moyra.beam import section as S
from moyra.beam.shapes import shape_set
from moyra.helper_funcs import Wedge

from .system import udwadia_kalaba

ZERO3 = sp.zeros(3, 1)
FAMILIES = 3  # theta, psi, phi


# ====================================================================== straight-line program
class Tape:
    """Record of named intermediate expressions ``w0, w1, ...`` (each one depends on earlier ones only)."""

    def __init__(self, prefix="w"):
        self.prefix = prefix
        self.items = []  # (symbol, expression)
        self._names = {}  # expression -> symbol

    def let(self, expr):
        """Name an expression (scalar or matrix).  Atoms and signed symbols are returned unchanged."""
        if isinstance(expr, sp.MatrixBase):
            return expr.applyfunc(self.let)
        expr = sp.sympify(expr)
        if expr.is_Atom or (-expr).is_Atom:
            return expr
        if expr not in self._names:
            s = sp.Symbol(f"{self.prefix}{len(self.items)}")
            self._names[expr] = s
            self.items.append((s, expr))
        return self._names[expr]

    def required(self, exprs):
        """The items needed by ``exprs``, in evaluation order."""
        need = set().union(*(e.free_symbols for e in exprs)) if exprs else set()
        out = []
        for s, e in reversed(self.items):
            if s in need:
                out.append((s, e))
                need |= e.free_symbols
        return out[::-1]

    def expand(self, expr):
        """Substitute all intermediates back."""
        full = {}
        for s, e in self.required([expr] if not isinstance(expr, sp.MatrixBase) else list(expr)):
            full[s] = e.xreplace(full)
        return expr.xreplace(full)


# ====================================================================== rotation vector (paper eqs. 7, 10-11)
def _rotation_coefficients(tape, phi):
    """``sin(t)/t``, ``(1-cos t)/t^2`` and ``1/t^2 - (1+cos t)/(2 t sin t)`` of ``t = |phi|``.

    Half-angle forms: no cancellation for small ``t``, regular at ``t = pi``.  ``t^2`` is offset by 1e-20, which changes nothing
    in double precision but removes the 0/0 at ``phi = 0`` (the paper starts from a small nonzero ``phi`` instead).
    """
    t2 = tape.let((phi.T * phi)[0] + sp.Float("1e-20"))
    t = tape.let(sp.sqrt(t2))
    sh, ch = tape.let(sp.sin(t / 2)), tape.let(sp.cos(t / 2))
    return tape.let(2 * sh * ch / t), tape.let(2 * sh**2 / t2), tape.let((1 - t * ch / (2 * sh)) / t2)


def rotation_from_vector(tape, phi):
    """``(R, T^-1)``: rotation matrix (eq. 7) and inverse left tangent map, ``phi_dot = T^-1 omega`` (eq. 11)."""
    a, b, c = _rotation_coefficients(tape, phi)
    W = Wedge(phi)
    W2 = tape.let(W * W)
    return tape.let(sp.eye(3) + a * W + b * W2), tape.let(sp.eye(3) - W / 2 + c * W2)


# ====================================================================== parameters
def _symbol(p, name, value, comment=None):
    if not hasattr(p, name):
        setattr(p, name, ma.ModelSymbol(value=value, string=name, comment=comment))
    return getattr(p, name)


def _vector(p, name, value, comment=None):
    if not hasattr(p, name):
        setattr(p, name, ma.ModelVector(value=list(value), length=len(value), string=name, comment=comment))
    return sp.Matrix(getattr(p, name).tolist())


# ====================================================================== bodies
class SymbolicBody:
    """Common part: rigid-body states of the body frame and the generic anchor kinematics.

    ``R0, r0``: constant orientation and position of the root (clamped) or the initial ones (floating); sympy or numbers.
    """

    clamped = False

    def __init__(self, name, R0=None, r0=(0, 0, 0)):
        self.name = name
        self.R0 = sp.eye(3) if R0 is None else sp.Matrix(R0)
        self.r0 = sp.Matrix(list(r0))

    @property
    def n(self):
        return (0 if self.clamped else 6) + self.nq

    def _frame(self, tape, x, v):
        """Body-frame pose, twist and kinematic matrix from the states."""
        if self.clamped:
            self.r, self.R = tape.let(self.r0), tape.let(self.R0)
            self.vr, self.w = ZERO3, ZERO3
            self.G = sp.eye(self.nq)
        else:
            self.r, phi = x[:3, :], x[3:6, :]
            self.vr, self.w = v[:3, :], v[3:6, :]
            self.R, Tinv = rotation_from_vector(tape, phi)
            self.G = sp.diag(sp.eye(3), Tinv, sp.eye(self.nq))
        self.wb = tape.let(self.R.T * self.w)  # body-frame components

    def _pad(self, Jr, Jw, Jq):
        """Jacobian ``(3, n)`` from its rigid (inertial) and elastic blocks."""
        return Jq if self.clamped else sp.Matrix.hstack(Jr, Jw, Jq)

    def anchor(self, tape, at="tip", offset=(0, 0, 0)):
        """Anchor kinematics (paper eqs. 37, 42), inertial components.

        Returns a dict: position ``p``, triad ``E``, velocity ``v = Jv v_i``, angular velocity ``w = Jw v_i`` and the
        accelerations ``dv, dw`` for ``v_i_dot = 0`` (i.e. ``Jv_dot v_i``, ``Jw_dot v_i``).
        """
        key = (at, tuple(offset))
        if key not in self._anchors:
            pb, Eb, Pq, Wq, dpb, dwb = self._local_anchor(tape, at)
            R, w = self.R, self.w
            let = tape.let
            E = let(R * Eb)
            d = let(E * sp.Matrix(list(offset)))  # massless rigid link
            rp = let(R * pb)
            RP, RW = let(R * Pq), let(R * Wq)
            qd = self.qd
            ws = let(w + RW * qd)
            vp = let(RP * qd)  # velocity relative to the body frame
            dws = let(w.cross(let(RW * qd)) + R * dwb)
            arm = let(rp + d)
            v = let(self.vr + w.cross(rp) + vp + ws.cross(d))
            dv = let(w.cross(let(w.cross(rp))) + 2 * w.cross(vp) + R * dpb + dws.cross(d) + ws.cross(let(ws.cross(d))))
            Jv = self._pad(sp.eye(3), -Wedge(arm), RP - Wedge(d) * RW)
            Jw = self._pad(sp.zeros(3), sp.eye(3), RW)
            self._anchors[key] = dict(p=let(self.r + arm), E=E, v=v, w=ws, dv=dv, dw=dws, Jv=let(Jv), Jw=let(Jw))
        return self._anchors[key]


class SymbolicRigidBody(SymbolicBody):
    """Rigid body.  Parameters ``m_<params>``, ``X_<params>`` (centre of mass in body axes), ``I_<params>`` =
    (Ixx, Iyy, Izz, Ixy, Ixz, Iyz) about the centre of mass (inertia-matrix entries).

    ``mirror``: diagonal of a reflection applied to the centre of mass and the inertia (e.g. ``(-1, 1, 1)`` for a left
    wing tip described with the right-hand parameters).  Bodies with the same ``params`` share the parameters.
    """

    nq = 0

    def __init__(self, name, params="f", mirror=(1, 1, 1), R0=None, r0=(0, 0, 0)):
        super().__init__(name, R0, r0)
        self.params, self.mirror = params, sp.diag(*mirror)

    def build(self, tape, p, x, v, g):
        k, let = self.params, tape.let
        self._anchors, self.qd = {}, sp.zeros(0, 1)
        self._frame(tape, x, v)
        m = _symbol(p, f"m_{k}", 1.0, "mass")
        c = self.mirror * _vector(p, f"X_{k}", [0, 0, 0], "centre of mass, body axes")
        I = _vector(p, f"I_{k}", [1, 1, 1, 0, 0, 0], "Ixx Iyy Izz Ixy Ixz Iyz about the centre of mass")
        Ic = self.mirror * sp.Matrix([[I[0], I[3], I[4]], [I[3], I[1], I[5]], [I[4], I[5], I[2]]]) * self.mirror
        R, wb = self.R, self.wb
        cw = let(R * c)
        Jo = let(Ic + m * ((c.T * c)[0] * sp.eye(3) - c * c.T))  # about the body origin
        Jw = let(R * let(Jo * R.T))
        S = m * Wedge(cw)
        M = sp.Matrix(sp.BlockMatrix([[m * sp.eye(3), -S], [S, Jw]]))
        wxc = let(self.w.cross(cw))
        f = sp.Matrix.vstack(m * self.w.cross(wxc), R * let(wb.cross(let(Jo * wb))))
        Q = sp.Matrix.vstack(m * g, m * cw.cross(g))
        self.T = m * ((self.vr.T * self.vr)[0] / 2 + (self.vr.T * wxc)[0]) + (wb.T * let(Jo * wb))[0] / 2
        self.U = -m * (g.T * (self.r + cw))[0]
        return let(M), f, Q

    def _local_anchor(self, tape, at):
        return ZERO3, sp.eye(3), sp.zeros(3, 0), sp.zeros(3, 0), ZERO3, ZERO3


def integration_matrix(N):
    """Gauss-Legendre points and weights on [0, 1] and ``W_ij = int_0^xi_i l_j`` (``l_j``: Lagrange polynomials)."""
    z, wz = np.polynomial.legendre.leggauss(N)
    xi, w = 0.5 * (z + 1), 0.5 * wz
    W = np.zeros((N, N))
    for i in range(N):
        for zk, wk in zip(xi * xi[i], w * xi[i]):  # exact: l_j has degree N - 1
            for j in range(N):
                W[i, j] += wk * np.prod([(zk - xi[m]) / (xi[j] - xi[m]) for m in range(N) if m != j])
    return xi, w, W


# Section tensors of :mod:`moyra.beam.section` in symbols for the cosines/sines of the angles, the angle rates and the slopes
_TRIG = sp.symbols("ct st cs ss cp sp")
_RATE = sp.symbols("rt rs rp")  # a_dot
_SLOPE = sp.symbols("gt gs gp")  # d a / d xi


def _section_templates():
    r = sp.Matrix(_RATE)
    slopes = (S.dth, S.dps, S.dph)
    ddt = lambda X: sum((X.diff(a) * _RATE[k] for k, a in enumerate(S.A)), sp.zeros(*X.shape))  # X_dot
    D = S.ey.jacobian(S.A)
    Kh = S.kappa.jacobian(slopes)  # kappa = Kh a',  angular velocity in section axes = Kh a_dot
    T = dict(ey=S.ey, D=D, acc=ddt(D) * r, E=S.E, Kh=Kh, Khd=ddt(Kh), dkap=S.kappa.jacobian(S.A).xreplace(dict(zip(slopes, _SLOPE))))
    trig = dict(zip([f(a) for a in S.A for f in (sp.cos, sp.sin)], _TRIG))
    return {k: sp.Matrix(v).xreplace(trig) for k, v in T.items()}


SECTION = _section_templates()


class SymbolicBeam(SymbolicBody):
    """Geometrically exact Euler-angle Chebyshev beam (inextensible, unshearable), root-clamped or free-free.

    Parameters ``L, rho, EIx, GJ, EIz, EI12, I_rot`` with the suffix ``_<params>`` (mass per length ``rho``; section axes
    ``x`` chord, ``y`` beam, ``z`` normal).  ``n_theta, n_psi, n_phi``: shape functions of each angle; ``n_s``: Gauss points.
    The weight of the beam is always included (parameters ``g``, ``g_v`` of the system).  ``mirror``: the beam is the mirror
    image (chord axis reversed) of the one described by the parameters; curvature is an axial vector, so ``EI12`` changes sign.
    """

    def __init__(self, name, n_theta=4, n_psi=0, n_phi=0, n_s=12, params="w", clamped=True, R0=None, r0=(0, 0, 0), mirror=False):
        super().__init__(name, R0, r0)
        self.nfam, self.nq = (n_theta, n_psi, n_phi), n_theta + n_psi + n_phi
        self.n_s, self.params, self.clamped, self.mirror = n_s, params, clamped, mirror
        self.fam = [k for k, n in enumerate(self.nfam) for _ in range(n)]  # angle family of every coordinate

    # ------------------------------------------------------------------ section quantities at one station
    def _station(self, tape, q, qd, xi):
        """Shape values ``B``, slopes ``dB`` (per unit xi) and the evaluated section templates at ``xi``."""
        B, dB = [], []
        for nf in self.nfam:
            b, db = shape_set(nf, np.array([xi]), 1.0)
            B += [float(v) for v in b[:, 0]]
            dB += [float(v) for v in db[:, 0]]
        let, idx = tape.let, range(self.nq)
        sum_fam = lambda coef, y: [let(sum((coef[i] * y[i] for i in idx if self.fam[i] == k), sp.S.Zero)) for k in range(FAMILIES)]
        ang, rate, slope = sum_fam(B, q), sum_fam(B, qd), sum_fam(dB, q)
        trig = [let(fn(a)) for a in ang for fn in (sp.cos, sp.sin)]
        rep = dict(zip(_TRIG + _RATE + _SLOPE, trig + rate + slope))
        sec = {k: let(v.xreplace(rep)) for k, v in SECTION.items()}
        sec["DB"] = sp.Matrix(3, self.nq, lambda d, i: let(sec["D"][d, self.fam[i]] * B[i]))  # d e_y / dq
        sec["KB"] = sp.Matrix(3, self.nq, lambda d, i: let(sec["Kh"][d, self.fam[i]] * B[i]))  # local angular velocity map
        sec["rate"], sec["slope"], sec["B"], sec["dB"] = sp.Matrix(rate), sp.Matrix(slope), B, dB
        return sec

    # ------------------------------------------------------------------ equations of motion
    def build(self, tape, p, x, v, g):
        k, let, nq, N = self.params, tape.let, self.nq, self.n_s
        self._anchors = {}
        self._frame(tape, x, v)
        o = 0 if self.clamped else 6
        q, self.qd = x[o:, :], v[o:, :]
        L = self.L = _symbol(p, f"L_{k}", 1.0, "beam length")
        rho = _symbol(p, f"rho_{k}", 1.0, "mass per unit length")
        EIx = _symbol(p, f"EIx_{k}", 1.0, "bending stiffness about the chord (out of plane)")
        GJ = _symbol(p, f"GJ_{k}", 1.0, "torsional stiffness")
        EIz = _symbol(p, f"EIz_{k}", 1.0, "chordwise bending stiffness")
        EI12 = _symbol(p, f"EI12_{k}", 0.0, "bending coupling stiffness") * (-1 if self.mirror else 1)
        Irot = sp.diag(*_vector(p, f"Irot_{k}", [1e-3, 1e-3, 1e-3], "rotary inertia per unit length (chord, beam, normal)"))
        stiff = sp.Matrix([[EIx, 0, EI12], [0, GJ, 0], [EI12, 0, EIz]])
        m, qd, wb, R = let(rho * L), self.qd, self.wb, self.R
        xi, w, W = integration_matrix(N)
        self.xi = xi
        F = lambda c: sp.Float(float(c), 17)
        sec = [self._station(tape, q, qd, s) for s in xi]
        self._sec, self._w = sec, w

        def integral(key, coef):
            """``L sum_j coef_j sec_j[key]``"""
            r, c = sec[0][key].shape
            return sp.Matrix(r, c, lambda i, j: let(L * let(sp.Add(*[F(coef[s]) * sec[s][key][i, j] for s in range(N)]))))

        zero = sp.zeros
        Mqq, fq = zero(nq), zero(nq, 1)  # accumulated as lists of terms to keep the sums flat
        tqq = [[[] for _ in range(nq)] for _ in range(nq)]
        tq = [[] for _ in range(nq)]
        J, Hq, fw, Ttr, Uel = zero(3), zero(3, nq), zero(3, 1), [], []
        # --- translation: rho L sum_i w_i ( ... )_i
        for i in range(N):
            P = integral("DB", W[i])
            acc = integral("acc", W[i])
            mi = let(m * F(w[i]))
            vrel = let(P * qd)
            if not self.clamped:
                pi = integral("ey", W[i])
                wxp = let(wb.cross(pi))
                acc = let(acc + wb.cross(wxp) + 2 * wb.cross(vrel))
                J += mi * ((pi.T * pi)[0] * sp.eye(3) - pi * pi.T)
                Hq += mi * Wedge(pi) * P
                fw += mi * pi.cross(acc)
                vrel = let(vrel + wxp)
            miP = let(mi * P)
            for a in range(nq):
                tq[a].append((miP[:, a].T * acc)[0])
                for b in range(a, nq):
                    tqq[a][b].append((miP[:, a].T * P[:, b])[0])
            Ttr.append(mi * (vrel.T * vrel)[0] / 2)
        # --- section rotation (local axes) and elasticity: L sum_j w_j ( ... )_j
        for j in range(N):
            s, wj = sec[j], let(L * F(w[j]))
            wrel = let(s["Kh"] * s["rate"])  # angular velocity relative to the body frame
            alpha, wloc = let(s["Khd"] * s["rate"]), wrel
            if not self.clamped:
                w0 = let(s["E"].T * wb)
                wloc = let(w0 + wrel)
                alpha = let(alpha + w0.cross(wloc))
            Iw = let(Irot * wloc)
            h = let(Irot * alpha + wloc.cross(Iw))
            IKB = let(wj * Irot * s["KB"])
            wh = let(wj * h)
            kap = let(s["Kh"] * s["slope"] / L)
            mom = let(wj * stiff * kap)
            Uel.append((kap.T * mom)[0] / 2)
            Ttr.append(wj * (wloc.T * Iw)[0] / 2)
            for a in range(nq):
                fam = self.fam[a]
                dkap = let((s["dkap"][:, fam] * F(s["B"][a]) + s["Kh"][:, fam] * F(s["dB"][a])) / L)
                tq[a].append((s["KB"][:, a].T * wh)[0] + (dkap.T * mom)[0])
                for b in range(a, nq):
                    tqq[a][b].append((s["KB"][:, a].T * IKB[:, b])[0])
            if not self.clamped:
                J += wj * s["E"] * let(Irot * s["E"].T)
                Hq += s["E"] * IKB
                fw += s["E"] * wh
        for a in range(nq):
            fq[a] = sp.Add(*tq[a])
            for b in range(a, nq):
                Mqq[a, b] = Mqq[b, a] = let(sp.Add(*tqq[a][b]))
        # --- weight: sum_i w_i W_ij = w_j (1 - xi_j)
        cm = w * (1 - xi)
        gb = let(R.T * g)
        Pc, pc = integral("DB", cm), integral("ey", cm)
        Qq = m * Pc.T * gb
        self.pc = pc  # centre of mass, body axes
        self.U = sp.Add(*Uel) - m * (g.T * (self.r + R * pc))[0]
        if self.clamped:
            self.T = sp.Add(*Ttr)
            return Mqq, fq, Qq
        rc = let(R * pc)
        vc = let(self.w.cross(rc) + R * let(Pc * qd))  # centre-of-mass velocity relative to the root
        self.T = sp.Add(*Ttr) + m * ((self.vr.T * self.vr)[0] / 2 + (self.vr.T * vc)[0])
        Mrq, Mwq = let(m * R * Pc), let(R * let(Hq))
        Mww = let(R * let(let(J) * R.T))
        S0 = let(m * Wedge(rc))
        M = sp.Matrix(sp.BlockMatrix([[m * sp.eye(3), -S0, Mrq], [S0, Mww, Mwq], [Mrq.T, Mwq.T, Mqq]]))
        accc = integral("acc", cm)
        ac = let(wb.cross(let(wb.cross(pc))) + 2 * wb.cross(let(Pc * qd)) + accc)
        f = sp.Matrix.vstack(m * R * ac, R * let(fw), fq)
        Q = sp.Matrix.vstack(m * g, m * rc.cross(g), Qq)
        return M, f, Q

    def _integral_tip(self, tape, key):
        r, c = self._sec[0][key].shape
        return sp.Matrix(r, c, lambda i, j: tape.let(self.L * tape.let(
            sp.Add(*[sp.Float(float(wj), 17) * s[key][i, j] for wj, s in zip(self._w, self._sec)]))))

    def _local_anchor(self, tape, at):
        nq = self.nq
        if at == "root":
            return ZERO3, sp.eye(3), sp.zeros(3, nq), sp.zeros(3, nq), ZERO3, ZERO3
        o = 0 if self.clamped else 6
        s = self._station(tape, self._x[o:, :], self.qd, 1.0)
        E = s["E"]
        Wq = tape.let(E * s["KB"])
        # d/dt (E Kh a_dot) with q_ddot = 0: the local angular acceleration rotated back (w x w vanishes)
        dw = tape.let(E * tape.let(s["Khd"] * s["rate"]))
        return self._integral_tip(tape, "ey"), E, self._integral_tip(tape, "DB"), Wq, self._integral_tip(tape, "acc"), dw


# ====================================================================== joints
class SymbolicJoint:
    """Velocity-level joint between an anchor of body ``A`` (``None``: ground) and an anchor of body ``B``.

    kind : ``"spherical"`` (3 rows), ``"clamp"`` (6, paper eq. 39), ``"revolute"`` (5, paper eqs. 40-41).
    atA, atB : anchor section of a beam (``"tip"``/``"root"``; ignored for rigid bodies).
    offsetA, offsetB : anchor offsets in the section/body axes (massless link, paper eq. 42).
    R_rest : orientation of ``B`` relative to the anchor triad of ``A`` in the assembled, unfolded state (paper eq. 38).
    flare : hinge line ``E_A R_rest R_z(flare) e_x``; default: parameter ``Lambda``.
    spring : adds the moment ``-k_h (theta - theta0_h) - d_h theta_dot`` about the hinge line (parameters shared by all
        joints with the same ``params`` suffix).

    The hinge angle is not a state: it is ``atan2`` of the relative orientation, in ``(-pi, pi]``.
    """

    NROWS = dict(spherical=3, revolute=5, clamp=6)

    def __init__(self, name, kind, A, B, atA="tip", atB="root", offsetA=(0, 0, 0), offsetB=(0, 0, 0), R_rest=None, flare=None,
                 spring=False, params="h"):
        if kind not in self.NROWS:
            raise ValueError(f"unknown joint kind {kind!r}")
        self.name, self.kind, self.A, self.B = name, kind, A, B
        self.atA, self.atB, self.offsetA, self.offsetB = atA, atB, offsetA, offsetB
        self.R_rest = sp.eye(3) if R_rest is None else sp.Matrix(R_rest)
        self.flare, self.spring, self.params = flare, spring, params

    def _anchor(self, tape, body, at, offset):
        if body is None:
            return dict(p=sp.Matrix(list(offset)), E=sp.eye(3), v=ZERO3, w=ZERO3, dv=ZERO3, dw=ZERO3, Jv=None, Jw=None)
        return body.anchor(tape, at, offset)

    def build(self, tape, p, alpha):
        """Constraint blocks ``(A_A, A_B)``, right-hand side ``b`` and hinge moments ``(Q_A, Q_B)``."""
        let = tape.let
        a = self._anchor(tape, self.A, self.atA, self.offsetA)
        c = self._anchor(tape, self.B, self.atB, self.offsetB)
        neg = lambda J: None if J is None else -J
        mul = lambda X, J: None if J is None else X * J
        rows_A, rows_B = [neg(a["Jv"])], [c["Jv"]]
        b = [-(c["dv"] - a["dv"]) - alpha * (c["v"] - a["v"])]
        wrel = let(c["w"] - a["w"])
        dwrel = let(c["dw"] - a["dw"])
        self.gap = c["p"] - a["p"]
        QA = QB = None
        self.U = sp.S.Zero
        if self.kind == "clamp":
            rows_A.append(neg(a["Jw"]))
            rows_B.append(c["Jw"])
            b.append(-dwrel - alpha * wrel)
        elif self.kind == "revolute":
            if self.flare is None:
                self.flare = _symbol(p, "Lambda", 0.3, "flare angle [rad]")
            cl, sl = sp.cos(self.flare), sp.sin(self.flare)
            Rz = sp.Matrix([[cl, -sl, 0], [sl, cl, 0], [0, 0, 1]])
            HA = let(a["E"] * let(self.R_rest * Rz))  # hinge triad [h, n1, n2] carried by A
            HB = let(c["E"] * let(Rz))
            n = HA[:, 1:].T
            dn = sp.Matrix.vstack(*[let(a["w"].cross(HA[:, i])).T for i in (1, 2)])
            rows_A.append(mul(-n, a["Jw"]))
            rows_B.append(mul(n, c["Jw"]))
            b.append(-dn * wrel - n * dwrel - alpha * n * wrel)
            h = HA[:, 0]
            self.theta = let(sp.atan2((HA[:, 2].T * HB[:, 1])[0], (HA[:, 1].T * HB[:, 1])[0]))
            self.theta_dot = let((h.T * wrel)[0])
            if self.spring:
                k = _symbol(p, f"k_{self.params}", 0.0, "hinge stiffness")
                d = _symbol(p, f"d_{self.params}", 0.0, "hinge damping")
                th0 = _symbol(p, f"theta0_{self.params}", 0.0, "unloaded hinge angle [rad]")
                mom = let((-k * (self.theta - th0) - d * self.theta_dot) * h)
                QA = None if self.A is None else -a["Jw"].T * mom
                QB = None if self.B is None else c["Jw"].T * mom
                self.U = k * (self.theta - th0) ** 2 / 2
        stack = lambda rows: None if rows[0] is None else sp.Matrix.vstack(*rows)
        return stack(rows_A), stack(rows_B), sp.Matrix.vstack(*b), QA, QB


# ====================================================================== system
class SymbolicMultibodySystem:
    """Assemble bodies and joints into ``M, f, Q, A, b, G`` (see the module docstring) and export them.

    ``p`` holds the parameters (:class:`moyra.DynamicModelParameters`): the bodies' and joints' ones plus ``g``, ``g_v``
    (magnitude and direction of gravity) and ``alpha`` (constraint velocity feedback).  ``set_values`` assigns numbers.
    """

    def __init__(self, bodies, joints=(), verbose=False):
        self.bodies, self.joints = list(bodies), list(joints)
        if len({b.name for b in self.bodies}) < len(self.bodies) or len({j.name for j in self.joints}) < len(self.joints):
            raise ValueError("bodies and joints need distinct names")
        self.offsets = np.concatenate([[0], np.cumsum([b.n for b in self.bodies])]).astype(int)
        self.n = n = int(self.offsets[-1])
        p = self.p = ma.DynamicModelParameters(n)
        p.g = ma.ModelSymbol(value=9.81, string="g", comment="gravity")
        p.g_v = ma.ModelVector(value=[0, 0, -1], length=3, string="g_v", comment="gravity direction")
        p.alpha = ma.ModelSymbol(value=0.0, string="alpha", comment="constraint velocity feedback [1/s]")
        tape = self.tape = Tape()
        g = tape.let(p.g * sp.Matrix(p.g_v.tolist()))
        x, v = sp.Matrix(list(p.q)), sp.Matrix(list(p.qd))
        self.slices = {b.name: slice(int(self.offsets[i]), int(self.offsets[i + 1])) for i, b in enumerate(self.bodies)}
        self.M, self.f, self.Q = sp.zeros(n), sp.zeros(n, 1), sp.zeros(n, 1)
        self.G = sp.zeros(n)
        self.T = self.U = sp.S.Zero
        for body in self.bodies:
            if verbose:
                print(f"Generating equations of body {body.name} ({body.n} states)")
            s = self.slices[body.name]
            body._x = x[s, :]
            self.M[s, s], self.f[s, :], self.Q[s, :] = body.build(tape, p, x[s, :], v[s, :], g)
            self.G[s, s] = body.G
            self.T += body.T
            self.U += body.U
        self.nc = sum(j.NROWS[j.kind] for j in self.joints)
        self.A, self.b = sp.zeros(self.nc, n), sp.zeros(self.nc, 1)
        row = 0
        for joint in self.joints:
            if verbose:
                print(f"Generating constraints of joint {joint.name} ({joint.kind})")
            AA, AB, b, QA, QB = joint.build(tape, p, p.alpha)
            rows = slice(row, row + b.shape[0])
            self.b[rows, :] = b
            for body, block, Qj in ((joint.A, AA, QA), (joint.B, AB, QB)):
                if body is None:
                    continue
                s = self.slices[body.name]
                self.A[rows, s] = self.A[rows, s] + block
                if Qj is not None:
                    self.Q[s, :] = self.Q[s, :] + Qj
            self.U += joint.U
            row += b.shape[0]
        for name in ("M", "f", "Q", "A", "b", "G"):
            setattr(self, name, tape.let(getattr(self, name)))
        self.xdot = tape.let(self.G * v)
        self._functions()
        self._numeric = None

    # ------------------------------------------------------------------ output functions
    def _functions(self):
        """Additional exported functions: pose of every body, hinge angles and rates, joint gaps, rigid-body helpers."""
        tape = self.tape
        Xi, W = ma.VarVector("Xi", 3, 1), ma.VarVector("W", 6, 1)
        self.Xi, self.W = Xi, W
        Xm, Wm = sp.Matrix(Xi), sp.Matrix(W)
        F = {}
        for body in self.bodies:
            k, s = body.name, self.slices[body.name]
            if isinstance(body, SymbolicBeam):
                tip = body.anchor(tape, "tip")
                F[f"get_pos_{k}"] = tip["p"]
                F[f"get_{k}_A"] = tip["E"]
                F[f"get_{k}_V_global"] = tip["v"]
                continue
            R = body.R
            F[f"get_{k}_A"] = R
            F[f"get_pos_{k}2global"] = body.r + R * Xm
            F[f"get_pos_global2{k}"] = R.T * (Xm - body.r)
            F[f"get_{k}_V_b"] = tape.let(R.T * body.vr) + body.wb.cross(Xm)
            F[f"get_{k}_V_global"] = body.vr + body.w.cross(R * Xm)
            force = R * Wm[:3, :]
            Q = sp.zeros(self.n, 1)
            Q[s, :] = sp.Matrix.vstack(force, (R * Xm).cross(force) + R * Wm[3:, :])
            F[f"get_{k}_Q"] = Q  # generalised force of the wrench W (body axes) applied at the point Xi
        for joint in self.joints:
            if joint.kind == "revolute":
                F[f"get_fold_{joint.name}"] = joint.theta
                F[f"get_fold_dt_{joint.name}"] = joint.theta_dot
            F[f"get_gap_{joint.name}"] = joint.gap
        self.funcs = F

    # ------------------------------------------------------------------ closed form
    def closed_form(self, expr):
        """An expression (or ``"M"``, ``"f"``, ``"Q"``, ``"A"``, ``"b"``, ``"G"``) with all intermediates substituted back."""
        return self.tape.expand(getattr(self, expr) if isinstance(expr, str) else expr)

    def symbolic_model(self):
        """:class:`moyra.SymbolicModel` with the expanded ``M``, ``f``, ``Q``, ``T``, ``U`` (practical for few shape functions)."""
        e = self.closed_form
        return ma.SymbolicModel(self.p.q, e("M"), e("f"), e(self.T), e(self.U), ma.forces.ExternalForce(e("Q")))

    # ------------------------------------------------------------------ parameters
    def set_values(self, **values):
        """Assign parameter values by name; vectors as sequences."""
        for k, val in values.items():
            obj = getattr(self.p, k)
            obj.value = [float(a) for a in np.ravel(val)] if isinstance(obj, ma.ModelVector) else float(val)

    def _parameters(self):
        """``(symbol, python expression)`` of every scalar parameter, in the order of :meth:`parameter_vector`."""
        out = []
        for name, obj in vars(self.p).items():
            if isinstance(obj, ma.ModelVector):
                out += [(e, float(obj.value[i])) for i, e in enumerate(obj)]
            elif isinstance(obj, ma.ModelSymbol):
                out.append((obj, float(obj.value)))
        return out

    def parameter_vector(self):
        return np.array([v for _, v in self._parameters()])

    # ------------------------------------------------------------------ states
    def assembled_poses(self):
        """Symbolic ``{body: (r, R)}`` of the undeformed system assembled along the joints (paper eq. 38).

        Every floating body is placed so that its joint to an already placed body (or the ground) is closed; bodies without
        such a joint are placed at their ``r0, R0``.
        """
        pose = {b.name: (b.r0, b.R0) for b in self.bodies if b.clamped}

        def anchor(body, at, offset):
            """Undeformed anchor in the body frame."""
            tip = isinstance(body, SymbolicBeam) and at != "root"
            return sp.Matrix(list(offset)) + (sp.Matrix([0, getattr(self.p, f"L_{body.params}"), 0]) if tip else ZERO3)

        todo = [b for b in self.bodies if not b.clamped]
        placed = lambda b: b is None or b.name in pose
        while todo:
            for j in self.joints:
                if placed(j.A) == placed(j.B):
                    continue
                oA = sp.Matrix(list(j.offsetA)) if j.A is None else anchor(j.A, j.atA, j.offsetA)
                oB = anchor(j.B, j.atB, j.offsetB)
                if placed(j.A):
                    r, R = (ZERO3, sp.eye(3)) if j.A is None else pose[j.A.name]
                    body, Rn = j.B, R * j.R_rest
                    pose[body.name] = (r + R * oA - Rn * oB, Rn)
                else:
                    r, R = pose[j.B.name]
                    body, Rn = j.A, R * j.R_rest.T
                    pose[body.name] = (r + R * oB - Rn * oA, Rn)
                break
            else:
                body = todo[0]
                pose[body.name] = (body.r0, body.R0)
            todo.remove(body)
        return pose

    def initial_state(self):
        """Undeformed system at rest, ``U = [x; 0]``, assembled with the current parameter values.

        The joints only constrain velocities, so an assembly error in the initial state is kept for all time.  Call this again
        after changing a geometric parameter (length, sweep, flare, offsets).
        """
        from scipy.spatial.transform import Rotation

        values = dict(self._parameters())
        num = lambda e: np.array(e.xreplace(values).evalf().tolist(), dtype=float)
        pose = self.assembled_poses()
        U = np.zeros(2 * self.n)
        for b in self.bodies:
            if not b.clamped:
                r, R = pose[b.name]
                s = self.slices[b.name]
                U[s.start : s.start + 6] = np.concatenate([num(r).ravel(), Rotation.from_matrix(num(R)).as_rotvec()])
        return U

    # ------------------------------------------------------------------ Python evaluation
    def compile(self, outputs):
        """Python function ``fun(U, P) -> list of arrays`` for a dict/list of expressions (``P``: :meth:`parameter_vector`)."""
        exprs = [sp.Matrix(e) if isinstance(e, sp.MatrixBase) else sp.Matrix([e]) for e in outputs]
        rep = {**{self.p.q[i]: sp.Symbol(f"U[{i}]") for i in range(self.n)},
               **{self.p.qd[i]: sp.Symbol(f"U[{self.n + i}]") for i in range(self.n)},
               **{s: sp.Symbol(f"P[{i}]") for i, (s, _) in enumerate(self._parameters())}}
        pr = PythonCodePrinter({"fully_qualified_modules": False, "precision": 17})
        lines = ["def fun(U, P):"]
        for s, e in self.tape.required([x for m in exprs for x in m]):
            lines.append(f"    {s} = {pr.doprint(e.xreplace(rep))}")
        for k, m in enumerate(exprs):
            lines.append(f"    o{k} = [{', '.join(pr.doprint(x.xreplace(rep)) for x in m)}]")
        lines.append(f"    return ({' '.join(f'o{k},' for k in range(len(exprs)))})")
        ns = {k: getattr(math, k) for k in ("sin", "cos", "sqrt", "atan2")}
        exec("\n".join(lines), ns)
        shapes = [m.shape for m in exprs]
        return lambda U, P: [np.array(o, dtype=float).reshape(s) for o, s in zip(ns["fun"]([float(a) for a in U], P), shapes)]

    def evaluate(self, U, P=None):
        """``M, f, Q, A, b, x_dot`` at the state ``U`` (current parameter values, or the vector ``P``)."""
        if self._numeric is None:
            self._numeric = self.compile([self.M, self.f, self.Q, self.A, self.b, self.xdot])
        M, f, Q, A, b, xd = self._numeric(U, list(self.parameter_vector() if P is None else P))
        return M, f[:, 0], Q[:, 0], A, b[:, 0], xd[:, 0]

    def numeric_rhs(self, Q_ext=None):
        """``rhs(t, U)`` with the current parameter values; ``Q_ext(t, U)``: optional additional generalised force."""
        P = self.parameter_vector()

        def rhs(t, U):
            M, f, Q, A, b, xd = self.evaluate(U, P)
            if Q_ext is not None:
                Q = Q + Q_ext(t, U)
            return np.concatenate([xd, udwadia_kalaba(M, Q - f, A, b)[0]])

        return rhs

    # interface of :mod:`moyra.multibody.analysis` (equilibrium, jacobian, eigs), state y = U
    NT = 0
    NX = property(lambda self: self.n)
    NU = property(lambda self: self.n)

    def rhs(self, t, U):
        return self.numeric_rhs()(t, U)

    def split(self, U):
        return [np.asarray(U)[: self.n]], np.zeros(0), [np.asarray(U)[self.n :]]

    def constraint_matrix(self, xs):
        return self.evaluate(np.concatenate([xs[0], np.zeros(self.n)]))[3]

    def kinematics(self, U):
        return self.evaluate(U)[5]

    # ------------------------------------------------------------------ MATLAB export
    def _octave(self, name, outputs, signature, comment=""):
        """Source of one MATLAB function; ``outputs``: list of (variable, expression)."""
        exprs = [(v, sp.Matrix(e) if isinstance(e, sp.MatrixBase) else sp.Matrix([e])) for v, e in outputs]
        items = self.tape.required([x for _, m in exprs for x in m])
        rep = {**{self.p.q[i]: sp.Symbol(f"U({i + 1})") for i in range(self.n)},
               **{self.p.qd[i]: sp.Symbol(f"U({self.n + i + 1})") for i in range(self.n)}}
        pr = OctaveCodePrinter({"precision": 17})
        used = set().union(*(e.free_symbols for _, e in items), *(m.free_symbols for _, m in exprs))
        params = sorted({getattr(s, "_matrix", s.name) for s in used if isinstance(s, ma.ModelSymbol)})
        code = [f"function {signature}", f"\t%{name.upper()} Auto-generated function from moyra (moyra.multibody.symbolic)"]
        code += [f"\t%  {line}" for line in comment.split("\n") if line]
        code += [f"\t{k} = p.{k};" for k in params]
        code += [f"\t{s} = {pr.doprint(e.xreplace(rep))};" for s, e in items]
        point = any(isinstance(a, ma.model_parameters.VarElement) for _, m in exprs for a in m.atoms(sp.matrices.expressions.matexpr.MatrixElement))
        for v, m in exprs:
            r, c = m.shape
            if r == 0 or c == 0 or (c > 1 and m.is_zero_matrix):
                code.append(f"\t{v} = zeros({r},{c});")
            elif c > 1 or (r > 6 and not point):  # matrices: assign the nonzero entries
                code.append(f"\t{v} = zeros({r},{c});")
                code += [f"\t{v}({i + 1},{j + 1}) = {pr.doprint(m[i, j].xreplace(rep))};" for i in range(r) for j in range(c) if m[i, j] != 0]
            else:
                code.append(f"\t{v} = [" + "; ".join(pr.doprint(e.xreplace(rep)) for e in m) + "];")
        return "\n".join(code) + "\nend\n"

    def _octave_initial_state(self):
        poses = self.assembled_poses()
        free = [b for b in self.bodies if not b.clamped]
        out = [(f"{v}{i}", e) for i, b in enumerate(free) for v, e in zip("rR", poses[b.name])]
        src = self._octave("get_U0", out, "U0 = get_U0(p)", "Undeformed system at rest, assembled with the parameters p.\n"
                           "Call it again after changing a geometric parameter (length, sweep, flare, offsets).")
        src = src[: src.rindex("end\n")] + f"\tU0 = zeros({2 * self.n},1);\n"
        for i, b in enumerate(free):
            k = self.slices[b.name].start
            src += f"\tU0({k + 1}:{k + 6}) = [r{i}; rotation_vector(R{i})];\n"
        return src + "end\n" + (MATLAB_ROTVEC if free else "")

    def export_matlab(self, base_dir, class_name, base_class=None):
        """Write the MATLAB class ``@class_name``; returns its folder.

        ``get_system`` evaluates all matrices at once; ``get_dUdt(p, U, Q_ext)`` returns ``U_dot`` of the constrained system
        (Udwadia-Kalaba) and the constraint forces, ready for ``ode15s``; ``get_U0(p)`` the assembled initial state.  ``get_M, get_f, get_Q, get_A, get_b, get_G, get_KE,
        get_PE`` and the functions in ``funcs`` are exported individually.  Parameters are the properties of the class.
        """
        folder = os.path.join(base_dir, f"@{class_name}")
        os.makedirs(folder, exist_ok=True)
        layout = "\n".join(f"U({s.start + 1}:{s.stop}) coordinates, U({self.n + s.start + 1}:{self.n + s.stop}) velocities of {k}"
                           for k, s in self.slices.items())
        files = {"get_system": self._octave(
            "get_system", [("M", self.M), ("f", self.f), ("Q", self.Q), ("A", self.A), ("b", self.b), ("xdot", self.xdot)],
            "[M,f,Q,A,b,xdot] = get_system(p,U)", "M*vdot + f = Q, A*vdot = b, U = [x; v]\n" + layout)}
        single = dict(get_M=self.M, get_f=self.f, get_Q=self.Q, get_A=self.A, get_b=self.b, get_G=self.G, get_KE=self.T, get_PE=self.U)
        for name, expr in {**single, **self.funcs}.items():
            syms = {a.parent.name for a in expr.atoms(sp.matrices.expressions.matexpr.MatrixElement)}
            args = "".join(f",{v}" for v in ("W", "Xi") if v in syms)
            files[name] = self._octave(name, [("out", expr)], f"out = {name}(p,U{args})")
        files["get_dUdt"] = MATLAB_UK
        files["get_U0"] = self._octave_initial_state()
        for name, src in files.items():
            with open(os.path.join(folder, f"{name}.m"), "w") as fh:
                fh.write(src)
        self.p.to_matlab_class(class_name=class_name, file_dir=folder, base_class=base_class)
        return folder


MATLAB_UK = """function [dU,Fc] = get_dUdt(p,U,Q_ext)
\t%GET_DUDT State derivative of the constrained system (Udwadia-Kalaba), U = [x; v]
\t%  Q_ext (optional): additional generalised forces, n x 1
\t%  Fc: generalised constraint forces of the joints
\t[M,f,Q,A,b,xdot] = get_system(p,U);
\tif nargin > 2
\t\tQ = Q + Q_ext;
\tend
\tR = chol(M);                 % M = R'*R
\ta = R\\(R'\\(Q - f));          % unconstrained acceleration
\tC = A/R;                     % mass-orthonormal constraint Jacobian
\tz = pinv(C)*(b - A*a);
\tdU = [xdot; a + R\\z];
\tFc = R'*z;
end
"""

MATLAB_ROTVEC = """
function v = rotation_vector(R)
\t% via the largest quaternion component: regular for all angles up to pi
\tw = [R(3,2)-R(2,3); R(1,3)-R(3,1); R(2,1)-R(1,2)];
\tK = [1+trace(R), w'; w, R+R'+(1-trace(R))*eye(3)];     % 4*q*q'
\t[~,i] = max(diag(K));
\tq = K(:,i)/norm(K(:,i));
\tif q(1) < 0
\t\tq = -q;
\tend
\ts = norm(q(2:4));
\tif s < 1e-12
\t\tv = 2*q(2:4);
\telse
\t\tv = 2*atan2(s,q(1))/s*q(2:4);
\tend
end
"""


# ====================================================================== folding-wingtip model
def _Rz(angle):
    c, s = sp.cos(angle), sp.sin(angle)
    return sp.Matrix([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def ffwt_system(n_theta=4, n_psi=2, n_phi=2, n_s=12, sides=("R",), clamped=True, spring=True, offset=False, verbose=False):
    """Flexible wing(s) with a rigid folding wingtip on a flared hinge, with adjustable wing and wingtip sweep.

    World axes: ``x`` along the freestream direction, ``y`` towards the right wing tip, ``z`` normal to the wing.  The left wing
    is the mirror image of the right one, with the same parameters.

    Planform angles [rad], all absolute, i.e. measured in the world axes and independent of each other (right wing; rotation
    about ``+z``): ``Sweep_w`` of the wing axis, ``Sweep_f`` of the wingtip axis at zero fold, ``Lambda`` (flare) of the hinge line
    from ``x``.  As in the tunnel-model notebook, the flare is therefore relative to the freestream and does not change with
    sweep; equal sweeps give a straight wing, different ones a planform kink at the hinge.  In axes with ``z`` down and ``x``
    forward (``g_v = [0, 0, 1]``) positive sweep is aft and forward sweep negative; with ``z`` up it is the reverse.

    Wing parameters: ``L_w`` (along the swept wing axis: ``semispan / cos(Sweep_w)`` for a fixed span), ``rho_w, EIx_w, GJ_w,
    EIz_w, EI12_w, Irot_w``; tip: ``m_f, X_f, I_f`` in the wingtip's own (swept) axes relative to the hinge point, right-hand
    side; hinge: ``k_h, d_h, theta0_h`` and, with ``offset=True``, the hinge position ``X_h`` in the axes of the wing-tip section.
    A positive fold angle rotates the tip towards ``+z`` on both sides.  ``clamped=False``: floating root frames welded to the
    ground by a joint (paper form); the wing sweep then enters through the initial state only.

    Geometric parameters need no new generation, but a new assembled state: ``initial_state()`` / ``get_U0(p)``.
    """
    bodies, joints = [], []
    lam = ma.ModelSymbol(value=0.3, string="Lambda", comment="flare angle of the hinge line from the x axis [rad]")
    Sw = ma.ModelSymbol(value=0.0, string="Sweep_w", comment="wing sweep, rotation about +z [rad] (z down: positive aft)")
    Sf = ma.ModelSymbol(value=0.0, string="Sweep_f", comment="wingtip sweep at zero fold, absolute, rotation about +z [rad] (z down: positive aft)")
    Xh = ma.ModelVector(value=[0, 0, 0], length=3, string="X_h", comment="hinge point relative to the wing tip section")
    for s in sides:
        right = s == "R"
        sgn = 1 if right else -1
        R0 = _Rz(sgn * Sw) * (sp.eye(3) if right else sp.diag(-1, -1, 1))  # left wing: mirrored sweep, turned by pi about z
        mirror = (sgn, 1, 1)
        wing = SymbolicBeam(f"wing_{s}", n_theta, n_psi, n_phi, n_s=n_s, clamped=clamped, R0=R0, mirror=not right)
        tip = SymbolicRigidBody(f"fwt_{s}", mirror=mirror)
        bodies += [wing, tip]
        if not clamped:
            joints.append(SymbolicJoint(f"root_{s}", "clamp", None, wing, atB="root", R_rest=R0))
        off = tuple(mirror[i] * Xh[i] for i in range(3)) if offset else (0, 0, 0)
        # relative to the wing the tip is turned by Sweep_f - Sweep_w, relative to the tip the hinge line by Lambda - Sweep_f
        joints.append(SymbolicJoint(s, "revolute", wing, tip, offsetA=off, R_rest=_Rz(sgn * (Sf - Sw)), flare=sgn * (lam - Sf), spring=spring))
    system = SymbolicMultibodySystem(bodies, joints, verbose=verbose)
    system.p.Lambda, system.p.Sweep_w, system.p.Sweep_f = lam, Sw, Sf
    if offset:
        system.p.X_h = Xh
    return system
