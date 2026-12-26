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

    p(xi_i) = L sum_j W_ij e_y(xi_j),     p(L) = L sum_j w_j e_y(xi_j)

so that the section angles are needed at ``N`` stations only.  Mass, inertia and stiffness may vary along the span: they are
sampled at the same stations.

Minimal states.  With velocity-level joints the state ``x`` of a floating body is redundant and the Jacobian of the system has
structural zero eigenvalues.  ``SymbolicMultibodySystem(..., minimal=True)`` generates the same matrices as functions of the
independent states ``U = [z; z_dot]``, ``z`` = beam coordinates and hinge angles: position, orientation and velocities of the jointed
bodies are substituted by their kinematics, ``v = v(z, z_dot)``, the acceleration ``v_dot`` is still the Udwadia-Kalaba one, and
``z_ddot = S v_dot + s0`` picks the independent components.  Use this form for equilibria, stability and continuation.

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
        setattr(p, name, ma.ModelSymbol(value=float(value), string=name, comment=comment))
    return getattr(p, name)


def _vector(p, name, value, comment=None):
    if not hasattr(p, name):
        setattr(p, name, ma.ModelVector(value=[float(a) for a in value], length=len(value), string=name, comment=comment))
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

    def _frame(self, tape, rigid):
        """Body-frame pose, twist and kinematic matrix.  ``rigid``: ``(x, v)`` rows of the rigid states, or a dict ``r, R, vr, w``
        that prescribes them (minimal states)."""
        self.G = None
        if self.clamped:
            self.r, self.R = tape.let(self.r0), tape.let(self.R0)
            self.vr, self.w = ZERO3, ZERO3
            self.G = sp.eye(self.nq)
        elif isinstance(rigid, dict):
            self.r, self.R, self.vr, self.w = (rigid[k] for k in ("r", "R", "vr", "w"))
        else:
            x, v = rigid
            self.r, self.vr, self.w = x[:3, :], v[:3, :], v[3:6, :]
            self.R, Tinv = rotation_from_vector(tape, x[3:6, :])
            self.G = sp.diag(sp.eye(3), Tinv, sp.eye(self.nq))
        self.wb = tape.let(self.R.T * self.w)  # body-frame components

    def velocity(self):
        """The full velocity vector ``v_i`` of the body."""
        return self.qd if self.clamped else sp.Matrix.vstack(self.vr, self.w, self.qd)

    def _pad(self, Jr, Jw, Jq):
        """Jacobian ``(3, n)`` from its rigid (inertial) and elastic blocks."""
        return Jq if self.clamped else sp.Matrix.hstack(Jr, Jw, Jq)

    def anchor(self, tape, at="tip", offset=(0, 0, 0)):
        """Anchor kinematics (paper eqs. 37, 42), inertial components.  ``at``: ``"root"``, ``"tip"`` or the span fraction
        ``0 < at <= 1`` of a beam section.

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

    def build(self, tape, p, rigid, q, qd, g):
        k, let = self.params, tape.let
        self._anchors, self.qd = {}, sp.zeros(0, 1)
        self._frame(tape, rigid)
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


def gauss_points(N):
    """Gauss-Legendre points and weights on [0, 1]."""
    z, w = np.polynomial.legendre.leggauss(N)
    return 0.5 * (z + 1), 0.5 * w


def integration_row(s, N):
    """``W_j = int_0^s l_j``, ``l_j``: Lagrange polynomials of the ``N`` Gauss points (exact, ``l_j`` has degree ``N - 1``)."""
    xi, w = gauss_points(N)
    row = np.zeros(N)
    for zk, wk in zip(xi * s, w * s):
        for j in range(N):
            row[j] += wk * np.prod([(zk - xi[m]) / (xi[j] - xi[m]) for m in range(N) if m != j])
    return row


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

    Parameters ``L, rho, EIx, GJ, EIz, EI12, Irot`` with the suffix ``_<params>`` (mass per length ``rho``, rotary inertia per
    length ``Irot`` about the section's centre of mass; section axes ``x`` chord, ``y`` beam, ``z`` normal).  ``n_theta, n_psi, n_phi``:
    shape functions of each angle; ``n_s``: Gauss points.  The weight of the beam is always included (parameters ``g``, ``g_v``).

    distributed : properties vary along the span.  Every property is its scalar parameter times a vector ``dist_<property>_<params>``
        of factors at the Gauss points ``xi`` (exported as ``xi_<params>``); see ``SymbolicMultibodySystem.set_distribution``.  The
        properties should be smooth in ``xi``; use ``masses`` for concentrated ones.
    cg : the centre of mass of the sections is off the beam (elastic) axis by ``Xcg_<params>`` = (chordwise, 0, normal).
    masses : ``{name: xi}`` lumped masses fixed to the section at the span fraction ``xi``: parameters ``m_<name>``, ``X_<name>``
        (offset from the beam axis, section axes) and ``I_<name>`` (Ixx, Iyy, Izz about its own centre of mass).  ``{name: (xi, 6)}``: full
        inertia tensor, ``I_<name>`` = (Ixx, Iyy, Izz, Ixy, Ixz, Iyz), entries of the matrix.
    mirror : the beam is the mirror image (chord axis reversed) of the one described by the parameters; curvature is an axial vector,
        so ``EI12`` changes sign, as do the chordwise offsets.
    """

    def __init__(self, name, n_theta=4, n_psi=0, n_phi=0, n_s=12, params="w", clamped=True, R0=None, r0=(0, 0, 0), mirror=False,
                 distributed=False, cg=False, masses=None):
        super().__init__(name, R0, r0)
        self.nfam, self.nq = (n_theta, n_psi, n_phi), n_theta + n_psi + n_phi
        self.n_s, self.params, self.clamped, self.mirror = n_s, params, clamped, mirror
        self.distributed, self.cg, self.masses = distributed, cg, dict(masses or {})
        self.fam = [k for k, n in enumerate(self.nfam) for _ in range(n)]  # angle family of every coordinate
        self.xi, self._w = gauss_points(n_s)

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

    def _integral(self, tape, key, row):
        """``L sum_j row_j sec_j[key]``"""
        r, c = self._sec[0][key].shape
        F = lambda a: sp.Float(float(a), 17)
        return sp.Matrix(r, c, lambda i, j: tape.let(self.L * tape.let(sp.Add(*[F(a) * s[key][i, j] for a, s in zip(row, self._sec)]))))

    def _section_properties(self, p):
        """Mass, inertia, offset and stiffness at every Gauss point."""
        k, N = self.params, self.n_s
        mir = sp.diag(-1, 1, 1) if self.mirror else sp.eye(3)
        ones = [1.0] * N
        if self.distributed:
            _vector(p, f"xi_{k}", self.xi, "Gauss points (span fraction) of the dist_ vectors")
        dist = lambda name: _vector(p, f"dist_{name}_{k}", ones, f"spanwise factor of {name}_{k}") if self.distributed else sp.Matrix(N, 1, lambda *_: 1)
        prop = lambda name, value, comment: _symbol(p, f"{name}_{k}", value, comment) * dist(name)
        rho = prop("rho", 1.0, "mass per unit length")
        EIx = prop("EIx", 1.0, "bending stiffness about the chord (out of plane)")
        GJ = prop("GJ", 1.0, "torsional stiffness")
        EIz = prop("EIz", 1.0, "chordwise bending stiffness")
        EI12 = prop("EI12", 0.0, "bending coupling stiffness") * (-1 if self.mirror else 1)
        Irot = _vector(p, f"Irot_{k}", [1e-3, 1e-3, 1e-3], "rotary inertia per unit length about the centre of mass (chord, beam, normal)")
        dI = dist("Irot")
        d = [ZERO3] * N
        if self.cg:
            X = _vector(p, f"Xcg_{k}", [0, 0, 0], "centre of mass of the sections relative to the beam axis (chord, 0, normal)")
            dx = dist("Xcg")
            d = [mir * sp.Matrix([X[0], 0, X[2]]) * dx[i] for i in range(N)]
        stiff = [sp.Matrix([[EIx[i], 0, EI12[i]], [0, GJ[i], 0], [EI12[i], 0, EIz[i]]]) for i in range(N)]
        lumped = []
        for name, xi in self.masses.items():
            xi, components = xi if isinstance(xi, tuple) else (xi, 3)
            m = _symbol(p, f"m_{name}", 0.0, f"lumped mass at xi = {xi:g}")
            X = mir * _vector(p, f"X_{name}", [0, 0, 0], "its offset from the beam axis, section axes")
            I = _vector(p, f"I_{name}", [0] * components, "Ixx Iyy Izz about its own centre of mass" + (", Ixy Ixz Iyz" if components == 6 else ""))
            tensor = sp.diag(*I) if components == 3 else mir * sp.Matrix([[I[0], I[3], I[4]], [I[3], I[1], I[5]], [I[4], I[5], I[2]]]) * mir
            lumped.append((float(xi), m, X, tensor))
        return rho, [sp.diag(*Irot) * dI[i] for i in range(N)], d, stiff, lumped

    # ------------------------------------------------------------------ equations of motion
    def build(self, tape, p, rigid, q, qd, g):
        let, nq, N = tape.let, self.nq, self.n_s
        self._anchors, self._stations, self._q, self.qd = {}, {}, q, qd
        self._frame(tape, rigid)
        L = self.L = _symbol(p, f"L_{self.params}", 1.0, "beam length")
        rho, Irot, offset, stiff, lumped = self._section_properties(p)
        wb, R = self.wb, self.R
        F = lambda c: sp.Float(float(c), 17)
        self._sec = [self._station(tape, q, qd, s) for s in self.xi]
        # mass elements: (section, integration row, mass, offset, inertia about the centre of mass in section axes)
        elements = [(self._sec[i], integration_row(self.xi[i], N), let(L * F(self._w[i]) * rho[i]), let(offset[i]), let(L * F(self._w[i]) * Irot[i]))
                    for i in range(N)]
        elements += [(self._at(tape, xi), integration_row(xi, N), m, let(X), let(I)) for xi, m, X, I in lumped]
        tqq = [[[] for _ in range(nq)] for _ in range(nq)]  # sums kept as lists of terms
        tq = [[] for _ in range(nq)]
        J, Hq, fw, kinetic, strain = sp.zeros(3), sp.zeros(3, nq), ZERO3, [], []
        mass, mc, mP, ma_, mv = sp.S.Zero, ZERO3, sp.zeros(3, nq), ZERO3, ZERO3  # sums over the elements: m, m c, m P, m a, m v
        for s, row, mi, d, Ii in elements:
            wrel = let(s["Kh"] * s["rate"])  # angular velocity relative to the body frame, section axes
            arel = let(s["Khd"] * s["rate"])
            # --- centre of mass: position c, P = dc/dq, relative acceleration without q_ddot (body-frame components)
            P, acc = self._integral(tape, "DB", row), self._integral(tape, "acc", row)
            c = self._integral(tape, "ey", row)
            if d != ZERO3:
                E = s["E"]
                P = let(P - E * let(Wedge(d) * s["KB"]))
                acc = let(acc + E * let(arel.cross(d) + wrel.cross(let(wrel.cross(d)))))
                c = let(c + E * d)
            vel = let(P * qd)
            if not self.clamped:
                wxc = let(wb.cross(c))
                acc = let(acc + wb.cross(wxc) + 2 * wb.cross(vel))
                vel = let(vel + wxc)
                J += mi * ((c.T * c)[0] * sp.eye(3) - c * c.T)
                Hq += mi * Wedge(c) * P
                fw += mi * c.cross(acc)
                ma_, mv = ma_ + mi * acc, mv + mi * vel
            miP = let(mi * P)
            mass, mc, mP = mass + mi, mc + mi * c, mP + miP
            kinetic.append(mi * (vel.T * vel)[0] / 2)
            # --- rotation of the section (section axes)
            alpha, wloc = arel, wrel
            if not self.clamped:
                w0 = let(s["E"].T * wb)
                wloc = let(w0 + wrel)
                alpha = let(alpha + w0.cross(wloc))
            Iw = let(Ii * wloc)
            h = let(Ii * alpha + wloc.cross(Iw))
            IKB = let(Ii * s["KB"])
            kinetic.append((wloc.T * Iw)[0] / 2)
            if not self.clamped:
                J += s["E"] * let(Ii * s["E"].T)
                Hq += s["E"] * IKB
                fw += s["E"] * h
            for a in range(nq):
                tq[a] += [(miP[:, a].T * acc)[0], (s["KB"][:, a].T * h)[0]]
                for b in range(a, nq):
                    tqq[a][b] += [(miP[:, a].T * P[:, b])[0], (s["KB"][:, a].T * IKB[:, b])[0]]
        # --- elasticity: L sum_j w_j ( dkappa/dq^T S kappa )_j
        for j, s in enumerate(self._sec):
            kap = let(s["Kh"] * s["slope"] / L)
            mom = let(L * F(self._w[j]) * stiff[j] * kap)
            strain.append((kap.T * mom)[0] / 2)
            for a in range(nq):
                fam = self.fam[a]
                dkap = let((s["dkap"][:, fam] * F(s["B"][a]) + s["Kh"][:, fam] * F(s["dB"][a])) / L)
                tq[a].append((dkap.T * mom)[0])
        fq = sp.Matrix(nq, 1, lambda a, _: sp.Add(*tq[a]))
        Mqq = sp.zeros(nq)
        for a in range(nq):
            for b in range(a, nq):
                Mqq[a, b] = Mqq[b, a] = let(sp.Add(*tqq[a][b]))
        # --- weight
        mass, mc, mP = let(mass), let(mc), let(mP)
        Qq = mP.T * let(R.T * g)
        self.U = sp.Add(*strain) - (g.T * (mass * self.r + R * mc))[0]
        if self.clamped:
            self.T = sp.Add(*kinetic)
            return Mqq, fq, Qq
        rc = let(R * mc)
        self.T = sp.Add(*kinetic) + mass * (self.vr.T * self.vr)[0] / 2 + (self.vr.T * R * let(mv))[0]
        Mrq, Mwq = let(R * mP), let(R * let(Hq))
        Mww = let(R * let(let(J) * R.T))
        M = sp.Matrix(sp.BlockMatrix([[mass * sp.eye(3), -Wedge(rc), Mrq], [Wedge(rc), Mww, Mwq], [Mrq.T, Mwq.T, Mqq]]))
        f = sp.Matrix.vstack(R * let(ma_), R * let(fw), fq)
        Q = sp.Matrix.vstack(mass * g, rc.cross(g), Qq)
        return M, f, Q

    def _at(self, tape, xi):
        """Section quantities at the span fraction ``xi``."""
        if xi not in self._stations:
            self._stations[xi] = self._station(tape, self._q, self.qd, xi)
        return self._stations[xi]

    def _local_anchor(self, tape, at):
        nq = self.nq
        if at == "root":
            return ZERO3, sp.eye(3), sp.zeros(3, nq), sp.zeros(3, nq), ZERO3, ZERO3
        xi = 1.0 if at == "tip" else float(at)
        s, row = self._at(tape, xi), integration_row(xi, self.n_s)
        E = s["E"]
        Wq = tape.let(E * s["KB"])
        # d/dt (E Kh a_dot) with q_ddot = 0: the local angular acceleration rotated back (w x w vanishes)
        dw = tape.let(E * tape.let(s["Khd"] * s["rate"]))
        integral = lambda key: self._integral(tape, key, row)
        return integral("ey"), E, integral("DB"), Wq, integral("acc"), dw


# ====================================================================== joints
class SymbolicJoint:
    """Velocity-level joint between an anchor of body ``A`` (``None``: ground) and an anchor of body ``B``.

    kind : ``"spherical"`` (3 rows), ``"clamp"`` (6, paper eq. 39), ``"revolute"`` (5, paper eqs. 40-41), ``"support"`` (6 minus the number of
        directions in ``free``): holds body ``B`` to the ground and leaves it free in some of the directions ``plunge`` (along ``z``), ``yaw``,
        ``pitch`` and ``roll`` (rotations about ``z``, the turned ``y`` and the turned ``x`` axis, in this order; positive pitch is nose up).
    atA, atB : anchor section of a beam (``"tip"``/``"root"``; ignored for rigid bodies).
    offsetA, offsetB : anchor offsets in the section/body axes (massless link, paper eq. 42).
    R_rest : orientation of ``B`` relative to the anchor triad of ``A`` in the assembled, unfolded state (paper eq. 38).
    flare : hinge line ``E_A R_rest R_z(flare) e_x``; default: parameter ``Lambda``.
    spring : adds the moment ``-k_h (theta - theta0_h) - d_h theta_dot`` about the hinge line (parameters shared by all
        joints with the same ``params`` suffix).  Support: springs and dampers ``k_<direction>, d_<direction>``.
    free : free directions of a support.  Each one has a constant generalised load ``Q_<direction>`` (zero by default), e.g. the pitching
        moment of an elevator, which :meth:`~moyra.multibody.aero.AeroelasticSystem.trim` can find.

    The hinge angle is ``atan2`` of the relative orientation, in ``(-pi, pi]``, or a state of the system with minimal states.
    """

    NROWS = dict(spherical=3, revolute=5, clamp=6, support=6)
    DIRECTIONS = ("plunge", "yaw", "pitch", "roll")

    def __init__(self, name, kind, A, B, atA="tip", atB="root", offsetA=(0, 0, 0), offsetB=(0, 0, 0), R_rest=None, flare=None,
                 spring=False, params="h", free=()):
        if kind not in self.NROWS:
            raise ValueError(f"unknown joint kind {kind!r}")
        if set(free) - set(self.DIRECTIONS) or (free and kind != "support") or (kind == "support" and A is not None):
            raise ValueError("free: directions of a support, which holds a body to the ground: " + ", ".join(self.DIRECTIONS))
        self.free = tuple(d for d in self.DIRECTIONS if d in free)
        self.nrows = self.NROWS[kind] - len(self.free)
        self.ncoord = 1 if kind == "revolute" else len(self.free)  # coordinates of the joint with minimal states
        self.name, self.kind, self.A, self.B = name, kind, A, B
        self.atA, self.atB, self.offsetA, self.offsetB = atA, atB, offsetA, offsetB
        self.R_rest = sp.eye(3) if R_rest is None else sp.Matrix(R_rest)
        self.flare, self.spring, self.params = flare, spring, params
        self._angle = None  # (theta, theta_dot) as states

    def _anchor(self, tape, body, at, offset):
        if body is None:
            return dict(p=sp.Matrix(list(offset)), E=sp.eye(3), v=ZERO3, w=ZERO3, dv=ZERO3, dw=ZERO3, Jv=None, Jw=None)
        return body.anchor(tape, at, offset)

    def _hinge(self, tape, p, a):
        """Hinge triad ``[h, n1, n2]`` carried by ``A`` (paper eq. 40) and its constant part in ``B``."""
        if self.flare is None:
            self.flare = _symbol(p, "Lambda", 0.3, "flare angle [rad]")
        cl, sl = sp.cos(self.flare), sp.sin(self.flare)
        Rz = tape.let(sp.Matrix([[cl, -sl, 0], [sl, cl, 0], [0, 0, 1]]))
        return tape.let(a["E"] * tape.let(self.R_rest * Rz)), Rz

    def _gimbal(self, tape, c):
        """Coordinates of a support, their rates and what is needed to project on them (``c``: anchor of ``B``).

        ``E_B = R_z(yaw) R_y(pitch) R_x(roll) R_rest``.  Row ``k`` of ``dual`` picks the rate of angle ``k`` (yaw, pitch, roll) from the angular velocity:
        ``dual_k . axis_j = delta_kj``.  ``normals``: directions about which ``B`` cannot turn, and their time derivatives."""
        let = tape.let
        if self._angle is not None:
            x, xd = (dict(zip(self.free, v)) for v in self._angle)
            z, zd = x.pop("plunge", sp.S.Zero), xd.pop("plunge", sp.S.Zero)
            ang = [x.get(k, sp.S.Zero) for k in self.DIRECTIONS[1:]]
        else:
            z, zd, D = c["p"][2] - self.offsetA[2], c["v"][2], let(c["E"] * self.R_rest.T)
            ang = [let(sp.atan2(D[1, 0], D[0, 0])), let(sp.atan2(-D[2, 0], sp.sqrt(D[0, 0] ** 2 + D[1, 0] ** 2))), let(sp.atan2(D[2, 1], D[2, 2]))]
            ang = [a if k in self.free else sp.S.Zero for k, a in zip(self.DIRECTIONS[1:], ang)]
        cy, sy, cp, s_p = let(sp.cos(ang[0])), let(sp.sin(ang[0])), let(sp.cos(ang[1])), let(sp.sin(ang[1]))
        F1 = sp.Matrix([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])  # after yaw
        F2 = let(F1 * sp.Matrix([[cp, 0, s_p], [0, 1, 0], [-s_p, 0, cp]]))  # after yaw and pitch
        axes = [F1[:, 2], F1[:, 1], F2[:, 0]]
        dual = [let(F2[:, 2] / cp), F2[:, 1], let(F2[:, 0] + F2[:, 2] * s_p / cp)]
        if self._angle is not None:
            rate = [xd.get(k, sp.S.Zero) for k in self.DIRECTIONS[1:]]
        else:
            rate = [let((dual[k].T * c["w"])[0]) if d in self.free else sp.S.Zero for k, d in enumerate(self.DIRECTIONS[1:])]
        # angular velocities of the frames before and after pitch, and the derivatives of the axes
        w1 = let(axes[0] * rate[0])
        w2 = let(w1 + axes[1] * rate[1])
        daxes = [ZERO3, let(w1.cross(axes[1])), let(w2.cross(axes[2]))]
        turning = tuple(d for d in self.free if d != "plunge")
        cols = {(): [(F1, 0), (F1, 1), (F1, 2)], ("yaw",): [(sp.eye(3), 0), (sp.eye(3), 1)], ("pitch",): [(F1, 0), (F1, 2)], ("roll",): [(F1, 1), (F1, 2)],
                ("yaw", "pitch"): [(F1, 0)], ("yaw", "roll"): [(F1, 1)], ("pitch", "roll"): [(F2, 2)], ("yaw", "pitch", "roll"): []}[turning]
        spin = {id(F1): w1, id(F2): w2}
        normals = [(F[:, i], let(spin[id(F)].cross(F[:, i])) if id(F) in spin else ZERO3) for F, i in cols]
        return dict(z=z, zd=zd, angles=ang, rates=rate, axes=axes, daxes=daxes, dual=dual, normals=normals, F2=F2)

    def place(self, tape, p, angle):
        """Pose and twist of body ``B`` (attached at its frame) from those of ``A`` and the coordinates of the joint and their rates, ``angle = (x, x_dot)``:
        the hinge angle, or the vector of the free directions of a support."""
        let = tape.let
        a = self._anchor(tape, self.A, self.atA, self.offsetA)
        v = a["v"]
        if self.kind == "clamp":
            R, w, r = let(a["E"] * self.R_rest), a["w"], a["p"]
        elif self.kind == "support":
            self._angle = angle or ((), ())
            s = self._gimbal(tape, None)
            c_, s_ = let(sp.cos(s["angles"][2])), let(sp.sin(s["angles"][2]))
            R = let(let(s["F2"] * sp.Matrix([[1, 0, 0], [0, c_, -s_], [0, s_, c_]])) * self.R_rest)
            w = let(sum((x * r_ for x, r_ in zip(s["axes"], s["rates"])), ZERO3))
            r, v = a["p"] + sp.Matrix([0, 0, s["z"]]), sp.Matrix([0, 0, s["zd"]])
        else:
            self._angle, r = angle, a["p"]
            HA, Rz = self._hinge(tape, p, a)
            c, s = let(sp.cos(angle[0][0])), let(sp.sin(angle[0][0]))
            R = let(let(HA * sp.Matrix([[1, 0, 0], [0, c, -s], [0, s, c]])) * Rz.T)
            w = let(a["w"] + angle[1][0] * HA[:, 0])
        d = let(R * sp.Matrix(list(self.offsetB)))
        return dict(r=let(r - d), R=R, vr=let(v - w.cross(d)), w=w)

    def _build_support(self, tape, p, alpha):
        """Rows for the locked directions, and the loads of springs, dampers and constant forces along the free ones."""
        let = tape.let
        c = self._anchor(tape, self.B, self.atB, self.offsetB)
        s = self._gimbal(tape, c)
        rows, b = [], []
        for i in range(3):
            if i < 2 or "plunge" not in self.free:
                rows.append(c["Jv"][i, :])
                b.append(-c["dv"][i] - alpha * c["v"][i])
        for n, dn in s["normals"]:
            rows.append(n.T * c["Jw"])
            b.append(-(n.T * c["dw"] + dn.T * c["w"] + alpha * n.T * c["w"])[0])
        value = dict(zip(self.DIRECTIONS, [s["z"], *s["angles"]]))
        rate = dict(zip(self.DIRECTIONS, [s["zd"], *s["rates"]]))
        self.gap = sp.Matrix([c["p"][i] - self.offsetA[i] - (s["z"] if i == 2 and "plunge" in self.free else 0) for i in range(3)])
        self.values, self.rates = [value[d] for d in self.free], [rate[d] for d in self.free]
        # x_ddot = J v_dot + bias:  w_dot = sum(axis_k rate_dot_k + axis_dot_k rate_k)
        dw = let(c["dw"] - sum((da * r for da, r in zip(s["daxes"], s["rates"])), ZERO3))
        J, bias, load, moment = [], [], sp.S.Zero, ZERO3
        self.U = sp.S.Zero
        for d in self.free:
            k = self.DIRECTIONS.index(d)
            unit = "[N]" if k == 0 else "[N m]"
            Q = _symbol(p, f"Q_{d}", 0.0, f"constant generalised load on the {d} of the support {unit}")
            self.U -= Q * value[d]
            if self.spring:
                ks = _symbol(p, f"k_{d}", 0.0, f"{d} stiffness of the support")
                self.U += ks * value[d] ** 2 / 2
                Q = Q - ks * value[d] - _symbol(p, f"d_{d}", 0.0, f"{d} damping of the support") * rate[d]
            if k == 0:
                J.append(c["Jv"][2, :])
                bias.append(c["dv"][2])
                load = Q
            else:
                J.append(s["dual"][k - 1].T * c["Jw"])
                bias.append((s["dual"][k - 1].T * dw)[0])
                moment += Q * s["dual"][k - 1]  # does the work Q x_dot_k and none along the other angles
        if self.free:
            self.accel = (None, sp.Matrix.vstack(*J), sp.Matrix(bias))
        QB = let(c["Jv"][2, :].T * load + c["Jw"].T * let(moment)) if self.free else None
        return None, sp.Matrix.vstack(*rows), sp.Matrix(b), None, QB

    def build(self, tape, p, alpha):
        """Constraint blocks ``(A_A, A_B)``, right-hand side ``b`` and hinge moments ``(Q_A, Q_B)``."""
        if self.kind == "support":
            return self._build_support(tape, p, alpha)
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
            HA, Rz = self._hinge(tape, p, a)
            n = HA[:, 1:].T
            dn = sp.Matrix.vstack(*[let(a["w"].cross(HA[:, i])).T for i in (1, 2)])
            rows_A.append(mul(-n, a["Jw"]))
            rows_B.append(mul(n, c["Jw"]))
            b.append(-dn * wrel - n * dwrel - alpha * n * wrel)
            h = HA[:, 0]
            if self._angle is not None:
                self.theta, self.theta_dot = (v[0] for v in self._angle)
            else:
                n1B = let(c["E"] * Rz[:, 1])
                self.theta = let(sp.atan2((HA[:, 2].T * n1B)[0], (HA[:, 1].T * n1B)[0]))
                self.theta_dot = let((h.T * wrel)[0])
            # theta_ddot = h . (d w_B/dt - d w_A/dt), as h_dot is normal to the relative angular velocity
            self.accel = (mul(-h.T, a["Jw"]), mul(h.T, c["Jw"]), h.T * dwrel)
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

    def __init__(self, bodies, joints=(), verbose=False, minimal=False):
        self.bodies, self.joints, self.minimal = list(bodies), list(joints), minimal
        self.links = {}  # see link
        if len({b.name for b in self.bodies}) < len(self.bodies) or len({j.name for j in self.joints}) < len(self.joints):
            raise ValueError("bodies and joints need distinct names")
        self.offsets = np.concatenate([[0], np.cumsum([b.n for b in self.bodies])]).astype(int)
        self.slices = {b.name: slice(int(self.offsets[i]), int(self.offsets[i + 1])) for i, b in enumerate(self.bodies)}
        self.nv = n = int(self.offsets[-1])  # length of the velocity vector v
        order, links = self._tree() if minimal else (self.bodies, {})
        # self.n: number of coordinates; U = [coordinates; their velocities]
        if minimal:
            self.coordinates, k = {}, 0
            for body in order:
                if body.name in links and links[body.name].ncoord:
                    joint = links[body.name]
                    self.coordinates[joint.name] = slice(k, k + joint.ncoord)
                    k += joint.ncoord
                if body.nq:
                    self.coordinates[body.name] = slice(k, k + body.nq)
                    k += body.nq
            self.n = k
        else:
            self.coordinates, self.n = self.slices, n
        p = self.p = ma.DynamicModelParameters(self.n)
        p.g = ma.ModelSymbol(value=9.81, string="g", comment="gravity")
        p.g_v = ma.ModelVector(value=[0, 0, -1], length=3, string="g_v", comment="gravity direction")
        p.alpha = ma.ModelSymbol(value=0.0, string="alpha", comment="constraint velocity feedback [1/s]")
        tape = self.tape = Tape()
        g = tape.let(p.g * sp.Matrix(p.g_v.tolist()))
        x, v = sp.Matrix(list(p.q)), sp.Matrix(list(p.qd))
        self.M, self.f, self.Q = sp.zeros(n), sp.zeros(n, 1), sp.zeros(n, 1)
        self.T = self.U = sp.S.Zero
        for body in order:
            if verbose:
                print(f"Generating equations of body {body.name} ({body.n} states)")
            s = self.slices[body.name]
            if minimal:
                k = self.coordinates.get(body.name, slice(0, 0))
                q, qd, rigid = x[k, :], v[k, :], None
                if body.name in links:
                    joint = links[body.name]
                    i = self.coordinates.get(joint.name)
                    rigid = joint.place(tape, p, None if i is None else (x[i, :], v[i, :]))
            else:
                o = 0 if body.clamped else 6
                xb, vb = x[s, :], v[s, :]
                q, qd, rigid = xb[o:, :], vb[o:, :], (xb[:6, :], vb[:6, :])
            self.M[s, s], self.f[s, :], self.Q[s, :] = body.build(tape, p, rigid, q, qd, g)
            self.T += body.T
            self.U += body.U
        self.nc = sum(j.nrows for j in self.joints)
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
        names = ["M", "f", "Q", "A", "b"]
        if minimal:
            self.xdot = v
            self.v = sp.Matrix.vstack(*[b.velocity() for b in self.bodies])  # velocities of all bodies
            self.S, self.s0 = sp.zeros(self.n, n), sp.zeros(self.n, 1)  # z_ddot = S v_dot + s0
            for body in order:
                if body.nq:
                    k, s = self.coordinates[body.name], self.slices[body.name]
                    self.S[k, slice(s.stop - body.nq, s.stop)] = sp.eye(body.nq)
                if body.name in links and links[body.name].ncoord:
                    joint = links[body.name]
                    i = self.coordinates[joint.name]
                    rA, rB, self.s0[i, :] = joint.accel
                    self.S[i, self.slices[body.name]] = rB
                    if rA is not None:
                        self.S[i, self.slices[joint.A.name]] = rA
            names += ["S", "s0", "v"]
        else:
            self.G = sp.zeros(n)
            for body in self.bodies:
                self.G[self.slices[body.name], self.slices[body.name]] = body.G
            self.xdot, self.v = self.G * v, v
            names += ["G", "xdot"]
        for name in names:
            setattr(self, name, tape.let(getattr(self, name)))
        self._functions()
        self._numeric = {}

    def _tree(self):
        """Bodies from the ground outwards and the joint ``{body: joint}`` that places each floating one."""
        order, links, todo = [b for b in self.bodies if b.clamped], {}, [b for b in self.bodies if not b.clamped]
        while todo:
            for j in self.joints:
                if j.B in todo and (j.A is None or j.A in order):
                    break
            else:
                raise ValueError(f"minimal states need every floating body as body B of a joint to a supported body: {[b.name for b in todo]}")
            if j.kind == "spherical" or (isinstance(j.B, SymbolicBeam) and j.atB != "root"):
                raise NotImplementedError("minimal states: clamp, revolute and support joints at the frame of body B only")
            links[j.B.name] = j
            order.append(j.B)
            todo.remove(j.B)
        if len(links) < len(self.joints):
            raise ValueError("minimal states: closed loops are not supported")
        return order, links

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
            Q = sp.zeros(self.nv, 1)
            Q[s, :] = sp.Matrix.vstack(force, (R * Xm).cross(force) + R * Wm[3:, :])
            F[f"get_{k}_Q"] = Q  # generalised force of the wrench W (body axes) applied at the point Xi
        for joint in self.joints:
            if joint.kind == "revolute":
                F[f"get_fold_{joint.name}"] = joint.theta
                F[f"get_fold_dt_{joint.name}"] = joint.theta_dot
            for d, x, xd in zip(joint.free, *((joint.values, joint.rates) if joint.free else ((), ()))):
                F[f"get_{d}"], F[f"get_{d}_dt"] = x, xd
            F[f"get_gap_{joint.name}"] = joint.gap
        self.funcs = F

    # ------------------------------------------------------------------ closed form
    def closed_form(self, expr):
        """An expression (or ``"M"``, ``"f"``, ``"Q"``, ``"A"``, ``"b"``, ``"G"``) with all intermediates substituted back."""
        return self.tape.expand(getattr(self, expr) if isinstance(expr, str) else expr)

    def symbolic_model(self):
        """:class:`moyra.SymbolicModel` (one clamped beam) with the expanded ``M``, ``f``, ``Q``, ``T``, ``U`` (practical for few shape functions)."""
        e = self.closed_form
        return ma.SymbolicModel(self.p.q, e("M"), e("f"), e(self.T), e(self.U), ma.forces.ExternalForce(e("Q")))

    # ------------------------------------------------------------------ parameters
    def set_values(self, **values):
        """Assign parameter values by name; vectors as sequences."""
        for k, val in values.items():
            obj = getattr(self.p, k)
            obj.value = [float(a) for a in np.ravel(val)] if isinstance(obj, ma.ModelVector) else float(val)
        if self.links:
            values = iter(self.apply_links([v for _, v in self._parameters()], np))
            for obj in vars(self.p).values():
                if isinstance(obj, ma.ModelVector):
                    obj.value = [float(next(values)) for _ in obj]
                elif isinstance(obj, ma.ModelSymbol):
                    obj.value = float(next(values))

    def link(self, name, value, fun, uses=(), comment=None):
        """Add the scalar parameter ``name`` that determines other parameters, e.g. an angle that changes length, centre of mass and inertia of a body together.

        ``fun(xp, v, ...)`` returns ``{parameter: value}``, vectors as lists of scalars; ``v`` is the value of ``name``, followed by those of the scalar parameters ``uses``.  It has
        to be written with the functions of ``xp`` (``numpy`` or ``jax.numpy``) and without branches, because it is also evaluated with arrays, complex steps and in the compiled
        model, whose derivative with respect to ``name`` is exact.  The determined parameters cannot be set on their own any more.  The MATLAB functions that are not compiled (:meth:`export_matlab`) do not know the link: they use the stored values."""
        if hasattr(self.p, name):
            raise ValueError(f"the parameter {name} exists already")
        _symbol(self.p, name, value, comment)
        self.links[name] = fun, tuple(uses)
        self.set_values()

    def apply_links(self, P, xp):
        """Parameter list ``P`` (order of :meth:`parameter_vector`) with the parameters determined by :meth:`link` replaced."""
        at = {s.name: i for i, (s, _) in enumerate(self._parameters())}
        for name, (fun, uses) in self.links.items():
            for key, val in fun(xp, *[P[at[k]] for k in (name, *uses)]).items():
                if isinstance(val, (list, tuple)):
                    for i, v in enumerate(val):
                        P[at[f"{key}_{i}"]] = v
                else:
                    P[at[key]] = val
        return P

    def index(self, name):
        """Position of a coordinate among the minimal states: name of a hinge, or a free direction of the support (``"plunge"``, ``"pitch"``, ...)."""
        for j in self.joints:
            if name in j.free:
                return self.coordinates[j.name].start + j.free.index(name)
        return self.coordinates[name].start

    def set_distribution(self, beam, **functions):
        """Spanwise-varying properties of a ``distributed`` beam (given by name), e.g. ``rho=lambda xi: 2 - xi``.

        Each value is a function of the span fraction ``xi`` or an array at the Gauss points; it is stored as the root-most value
        in the scalar parameter and the ratios to it in ``dist_...``, so the scalar scales the whole distribution.  ``Irot`` and
        ``Xcg`` take one function per component; their components must share one spanwise shape.
        """
        beam = next(b for b in self.bodies if b.name == beam)
        if not beam.distributed:
            raise ValueError(f"beam {beam.name} was generated with distributed=False")
        for name, fun in functions.items():
            val = lambda f: np.array([float(f(x)) for x in beam.xi]) if callable(f) else np.broadcast_to(np.asarray(f, dtype=float), beam.xi.shape)
            rows = np.array([val(f) for f in fun]) if name in ("Irot", "Xcg") else val(fun)[None]
            ref = rows[np.argmax(np.abs(rows[:, 0]))]
            factor = ref / ref[0] if ref[0] != 0 else np.ones(beam.n_s)
            scale = rows[:, 0]
            if not np.allclose(rows, scale[:, None] * factor, rtol=1e-10, atol=1e-14 * (1 + np.abs(rows).max())):
                raise ValueError(f"the components of {name} need proportional spanwise distributions with nonzero root value")
            self.set_values(**{f"{name}_{beam.params}": scale if len(scale) > 1 else scale[0], f"dist_{name}_{beam.params}": factor})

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

        U = np.zeros(2 * self.n)
        if self.minimal:  # assembled by construction
            return U
        values = dict(self._parameters())
        num = lambda e: np.array(e.xreplace(values).evalf().tolist(), dtype=float)
        pose = self.assembled_poses()
        for b in self.bodies:
            if not b.clamped:
                r, R = pose[b.name]
                s = self.slices[b.name]
                U[s.start : s.start + 6] = np.concatenate([num(r).ravel(), Rotation.from_matrix(num(R)).as_rotvec()])
        return U

    # ------------------------------------------------------------------ Python evaluation
    def compile(self, outputs, vectorised=False):
        """Python function ``fun(U, P) -> list of arrays`` for a list of expressions (``P``: :meth:`parameter_vector`).

        ``vectorised``: ``U`` is ``(2 n, K)``, entries of ``P`` are scalars or arrays of length ``K``; results get a leading axis ``K``.
        """
        lib = dict(sin=np.sin, cos=np.cos, sqrt=np.sqrt, atan2=np.arctan2, tan=np.tan) if vectorised else vars(math)
        run, shapes = self.straight_line(outputs, lib)
        if not vectorised:
            return lambda U, P: [np.array(o, dtype=float).reshape(s) for o, s in zip(run([float(a) for a in U], P), shapes)]

        def fun(U, P):
            out = []
            for o, s in zip(run(U, P), shapes):
                a = np.zeros((len(o), U.shape[1]), dtype=np.result_type(U, float, *(np.asarray(v).dtype for v in P)))
                for i, val in enumerate(o):
                    a[i] = val
                out.append(np.moveaxis(a, 0, -1).reshape((U.shape[1],) + s))
            return out

        return fun

    def straight_line(self, outputs, lib):
        """``(fun, shapes)``: ``fun(U, P)`` returns the entries of every expression as a list (row by row), evaluated with the elementary functions in the
        dictionary ``lib`` -- of ``math``, NumPy or JAX."""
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
        ns = {k: lib[k] for k in ("sin", "cos", "tan", "sqrt", "atan2") if k in lib}
        exec("\n".join(lines), ns)
        return ns["fun"], [m.shape for m in exprs]

    def _function(self, key, outputs, vectorised=False):
        if (key, vectorised) not in self._numeric:
            self._numeric[key, vectorised] = self.compile(outputs, vectorised)
        return self._numeric[key, vectorised]

    def evaluate(self, U, P=None):
        """``M, f, Q, A, b, x_dot`` at the state ``U`` (current parameter values, or the vector ``P``)."""
        fun = self._function("system", [self.M, self.f, self.Q, self.A, self.b, self.xdot])
        M, f, Q, A, b, xd = fun(U, list(self.parameter_vector() if P is None else P))
        return M, f[:, 0], Q[:, 0], A, b[:, 0], xd[:, 0]

    def accelerations(self, U, v_dot, P=None):
        """Accelerations of the coordinates from those of the bodies (``z_ddot = S v_dot + s0`` with minimal states)."""
        if not self.minimal:
            return v_dot
        S_, s0 = self._function("select", [self.S, self.s0])(U, list(self.parameter_vector() if P is None else P))
        return S_ @ v_dot + s0[:, 0]

    def numeric_rhs(self, Q_ext=None):
        """``rhs(t, U)`` with the current parameter values; ``Q_ext(t, U)``: optional additional generalised force."""
        P = list(self.parameter_vector())

        def rhs(t, U):
            M, f, Q, A, b, xd = self.evaluate(U, P)
            if Q_ext is not None:
                Q = Q + Q_ext(t, U)
            return np.concatenate([xd, self.accelerations(U, udwadia_kalaba(M, Q - f, A, b)[0], P)])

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
        if self.minimal:
            return np.zeros((0, self.n))
        return self.evaluate(np.concatenate([xs[0], np.zeros(self.n)]))[3]

    def kinematics(self, U):
        return self.evaluate(U)[5]

    # ------------------------------------------------------------------ MATLAB export
    def _octave(self, name, outputs, signature, comment="", columns="size(U,2)"):
        """Source of one MATLAB function; ``outputs``: list of (variable, expression).

        The code is elementwise: ``U`` may have ``K`` columns and scalar parameters may be ``1 x K``.  Column vectors are returned as
        ``r x K``, matrices as ``r x c x K``.
        """
        exprs = [(v, sp.Matrix(e) if isinstance(e, sp.MatrixBase) else sp.Matrix([e])) for v, e in outputs]
        items = self.tape.required([x for _, m in exprs for x in m])
        rep = {**{self.p.q[i]: sp.Symbol(f"U({i + 1},:)") for i in range(self.n)},
               **{self.p.qd[i]: sp.Symbol(f"U({self.n + i + 1},:)") for i in range(self.n)}}
        pr = OctaveCodePrinter({"precision": 17})
        used = set().union(*(e.free_symbols for _, e in items), *(m.free_symbols for _, m in exprs))
        params = sorted({getattr(s, "_matrix", s.name) for s in used if isinstance(s, ma.ModelSymbol)})
        code = [f"function {signature}", f"\t%{name.upper()} Auto-generated function from moyra (moyra.multibody.symbolic)"]
        code += [f"\t%  {line}" for line in comment.split("\n") if line]
        code += [f"\t{k} = p.{k};" for k in params]
        code += [f"\t{s} = {pr.doprint(e.xreplace(rep))};" for s, e in items]
        code.append(f"\tK = {columns};")
        for v, m in exprs:
            r, c = m.shape
            code.append(f"\t{v} = zeros({r},{'K' if c == 1 else f'{c},K'});")
            for i in range(r):
                for j in range(c):
                    if m[i, j] != 0:
                        code.append(f"\t{v}({i + 1},{':' if c == 1 else f'{j + 1},:'}) = {pr.doprint(m[i, j].xreplace(rep))};")
        return "\n".join(code) + "\nend\n"

    def _octave_dual(self, name, outputs, arguments="p,U"):
        """MATLAB function with the values of ``outputs`` and their exact derivatives along every state direction.

        Forward-mode differentiation of the tape.  For ``K`` states the results have ``2 n K`` columns/pages, state direction running
        fastest: ``value + 1i*1e-30*derivative``, i.e. what the plain function returns for complex steps, but the long part of the code is real
        (MATLAB recompiles functions of this length again and again when complex intermediates turn real).
        """
        exprs = [(v, sp.Matrix(e) if isinstance(e, sp.MatrixBase) else sp.Matrix([e])) for v, e in outputs]
        items = self.tape.required([x for _, m in exprs for x in m])
        ns = 2 * self.n
        states = {s: i for i, s in enumerate([*self.p.q, *self.p.qd])}
        rep = {s: sp.Symbol(f"U({i + 1},:)") for s, i in states.items()}
        pr = OctaveCodePrinter({"precision": 17})
        text = lambda e: pr.doprint(e.xreplace(rep))
        active = set()  # intermediates that depend on the states

        def tangent(e):
            """Code of the derivative of ``e`` (``2 n x K``), or None."""
            deps = sorted((e.free_symbols & active) | (e.atoms(sp.Function, sp.Derivative) & states.keys()), key=str)
            terms = []
            for a in deps:
                d = e.diff(a)
                if d == 0:
                    continue
                seed = f"I(:,{states[a] + 1})" if a in states else f"d{a}"
                terms.append(seed if d == 1 else f"-{seed}" if d == -1 else f"({text(d)}).*{seed}")
            return " + ".join(terms) if terms else None

        used = set().union(*(e.free_symbols for _, e in items), *(m.free_symbols for _, m in exprs))
        params = sorted({getattr(s, "_matrix", s.name) for s in used if isinstance(s, ma.ModelSymbol)})
        code = [f"function [{','.join(v for v, _ in exprs)}] = {name}({arguments})",
                f"\t%{name.upper()} Auto-generated function from moyra (moyra.multibody.symbolic)",
                f"\t%  value + 1i*1e-30*derivative along the {ns} states; columns/pages: direction fastest, then the columns of U"]
        code += [f"\t{k} = p.{k};" for k in params]
        code += [f"\tK = size(U,2);  I = eye({ns});"]
        for s, e in items:
            t = tangent(e)
            code.append(f"\t{s} = {text(e)};")
            if t is not None:
                active.add(s)
                code.append(f"\td{s} = {t};")
        for v, m in exprs:
            r, c = m.shape
            code.append(f"\t{v} = complex(zeros({r},{f'{ns}*K' if c == 1 else f'{c},{ns}*K'}));")
            for i in range(r):
                for j in range(c):
                    if m[i, j] != 0:
                        code.append(f"\t{v}({i + 1},{':' if c == 1 else f'{j + 1},:'}) = dual({text(m[i, j])},{tangent(m[i, j]) or '0'});")
        code += ["", "\tfunction v = dual(w,dw)", f"\t\tO = zeros({ns},K);", "\t\tv = reshape(complex(w + O,1e-30*dw + O),1,[]);", "\tend"]
        return "\n".join(code) + "\nend\n"

    def _octave_initial_state(self):
        if self.minimal:
            return (f"function U0 = get_U0(p) %#ok<INUSD>\n\t%GET_U0 Undeformed system at rest: the minimal states are zero for all parameters\n"
                    f"\tU0 = zeros({2 * self.n},1);\nend\n")
        poses = self.assembled_poses()
        free = [b for b in self.bodies if not b.clamped]
        out = [(f"{v}{i}", e) for i, b in enumerate(free) for v, e in zip("rR", poses[b.name])]
        src = self._octave("get_U0", out, "U0 = get_U0(p)", "Undeformed system at rest, assembled with the parameters p.\n"
                           "Call it again after changing a geometric parameter (length, sweep, flare, offsets).", columns="1")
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
                           for k, s in self.coordinates.items())
        S_, s0 = (self.S, self.s0) if self.minimal else (sp.eye(self.nv), sp.zeros(self.nv, 1))
        files = {"get_system": self._octave(
            "get_system", [("M", self.M), ("f", self.f), ("Q", self.Q), ("A", self.A), ("b", self.b), ("xdot", self.xdot), ("S", S_), ("s0", s0)],
            "[M,f,Q,A,b,xdot,S,s0] = get_system(p,U)",
            "M*vdot + f = Q, A*vdot = b; Udot = [xdot; S*vdot + s0]\nU may have several columns (results: one page/column each)\n" + layout)}
        single = dict(get_M=self.M, get_f=self.f, get_Q=self.Q, get_A=self.A, get_b=self.b, get_KE=self.T, get_PE=self.U)
        if not self.minimal:
            single["get_G"] = self.G
        for name, expr in {**single, **self.funcs}.items():
            syms = {a.parent.name for a in expr.atoms(sp.matrices.expressions.matexpr.MatrixElement)}
            args = "".join(f",{v}" for v in ("W", "Xi") if v in syms)
            files[name] = self._octave(name, [("out", expr)], f"out = {name}(p,U{args})",
                                       columns="max(size(U,2),size(Xi,2))" if "Xi" in syms else "size(U,2)")
        files["get_dUdt"] = MATLAB_UK
        files["get_U0"] = self._octave_initial_state()
        for name, src in files.items():
            with open(os.path.join(folder, f"{name}.m"), "w") as fh:
                fh.write(src)
        self.p.to_matlab_class(class_name=class_name, file_dir=folder, base_class=base_class)
        return folder


MATLAB_UK = """function [dU,Fc] = get_dUdt(p,U,Q_ext)
\t%GET_DUDT State derivative of the constrained system (Udwadia-Kalaba)
\t%  U: one state per column; Q_ext (optional): additional generalised forces, one column per state
\t%  Fc: generalised constraint forces of the joints
\t[M,f,Q,A,b,xdot,S,s0] = get_system(p,U);
\tif nargin > 2
\t\tQ = Q + Q_ext;
\tend
\tFc = zeros(size(Q));
\tacc = zeros(size(s0));
\tfor k = 1:size(U,2)
\t\tR = chol(M(:,:,k));                 % M = R'*R
\t\ta = R\\(R'\\(Q(:,k) - f(:,k)));      % unconstrained acceleration
\t\tC = A(:,:,k)/R;                    % mass-orthonormal constraint Jacobian
\t\tz = pinv(C)*(b(:,k) - A(:,:,k)*a);
\t\tFc(:,k) = R'*z;
\t\tacc(:,k) = S(:,:,k)*(a + R\\z) + s0(:,k);
\tend
\tdU = [xdot; acc];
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


def ffwt_system(n_theta=4, n_psi=2, n_phi=2, n_s=12, sides=("R",), clamped=True, spring=True, offset=False, verbose=False,
                minimal=False, locked=False, distributed=False, cg=False, masses=None, support=None, support_spring=False, tip=None, tip_n_s=8, connector=False, tip_masses=None):
    """Flexible wing(s) with a rigid or flexible folding wingtip on a flared hinge, with adjustable wing and wingtip sweep.

    World axes: ``x`` along the freestream direction, ``y`` towards the right wing tip, ``z`` normal to the wing.  The left wing
    is the mirror image of the right one, with the same parameters.

    Planform angles [rad], all absolute, i.e. measured in the world axes and independent of each other (right wing; rotation
    about ``+z``): ``Sweep_w`` of the wing axis, ``Sweep_f`` of the wingtip axis at zero fold, ``Lambda`` (flare) of the hinge line
    from ``x``.  As in the tunnel-model notebook, the flare is therefore relative to the freestream and does not change with
    sweep; equal sweeps give a straight wing, different ones a planform kink at the hinge.  In axes with ``z`` down and ``x``
    forward (``g_v = [0, 0, 1]``) positive sweep is aft and forward sweep negative; with ``z`` up it is the reverse.

    ``Aoa``: angle of attack of the wing root [rad], nose up for either direction of ``z``; it turns the whole planform about ``y``.

    Wing parameters: ``L_w`` (along the swept wing axis: ``semispan / cos(Sweep_w)`` for a fixed span), ``rho_w, EIx_w, GJ_w,
    EIz_w, EI12_w, Irot_w``; tip: ``m_f, X_f, I_f`` in the wingtip's own (swept) axes relative to the hinge point, right-hand
    side; hinge: ``k_h, d_h, theta0_h`` and, with ``offset=True``, the hinge position ``X_h`` in the axes of the wing-tip section.
    A positive fold angle rotates the tip towards ``+z`` on both sides.  ``clamped=False``: floating root frames welded to the
    ground by a joint (paper form); the wing sweep then enters through the initial state only.

    Geometric parameters need no new generation, but a new assembled state: ``initial_state()`` / ``get_U0(p)``.  With
    ``minimal=True`` (states: beam coordinates and fold angle) every state is assembled.

    ``support``: the wings are clamped to a rigid fuselage (``m_b, X_b, I_b``, about the point where the wing axes meet) that is free in the given
    directions, e.g. ``("plunge", "pitch")`` or additionally ``"roll", "yaw"``; ``()`` holds it.  ``Aoa`` is then the setting angle of the wing on the fuselage.
    ``support_spring``: springs and dampers along the free directions, see :class:`SymbolicJoint`.  ``None``: no fuselage, wings fixed to the ground.

    ``connector``: the wing root sits at the end of an unswept beam of length ``L_c`` that sticks out of the plane of symmetry (centre wing box inside the fuselage).  It is a
    rigid link (``m_b, X_b, I_b`` about its middle) with springs in the middle, ``k_roll = EI/L_c`` for bending and ``k_pitch = GJ/L_c`` for torsion: exact for moments at its end, and
    for the slope due to a force.  One wing only.

    ``tip``: numbers of shape functions ``(n_theta, n_psi, n_phi)`` of a flexible wingtip with ``tip_n_s`` Gauss points: a second beam with the parameters
    ``L_f, rho_f, EIx_f, GJ_f, ...`` and spanwise distributions, in place of ``m_f, X_f, I_f``.  ``tip_masses``: lumped masses on it, as ``masses`` on the wing.

    ``locked``: hinge locked at zero fold, ``True`` or the locked sides, e.g. ``("L",)``.  ``distributed, cg, masses``: see :class:`SymbolicBeam`; chordwise offsets are positive along
    ``+x`` for the right wing.
    """
    bodies, joints = [], []
    lam = ma.ModelSymbol(value=0.3, string="Lambda", comment="flare angle of the hinge line from the x axis [rad]")
    Sw = ma.ModelSymbol(value=0.0, string="Sweep_w", comment="wing sweep, rotation about +z [rad] (z down: positive aft)")
    Sf = ma.ModelSymbol(value=0.0, string="Sweep_f", comment="wingtip sweep at zero fold, absolute, rotation about +z [rad] (z down: positive aft)")
    aoa = ma.ModelSymbol(value=0.0, string="Aoa", comment="angle of attack of the wing root [rad]")
    ca, sa = sp.cos(aoa), sp.sin(aoa)
    pitch = sp.Matrix([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    Xh = ma.ModelVector(value=[0, 0, 0], length=3, string="X_h", comment="hinge point relative to the wing tip section")
    middle = (0, 0, 0)
    if connector:
        if support is not None or len(sides) > 1:
            raise ValueError("connector: one wing, fixed to the plane of symmetry")
        middle = (0, ma.ModelSymbol(value=1.0, string="L_c", comment="length of the connector from the plane of symmetry to the wing root") / 2, 0)
        fuselage = SymbolicRigidBody("fuselage", params="b")
        bodies.append(fuselage)
        joints.append(SymbolicJoint("support", "support", None, fuselage, offsetA=middle, R_rest=pitch, free=("pitch", "roll"), spring=True))
        support = ("pitch", "roll")
    elif support is not None:
        if len(sides) == 1 and {"roll", "yaw"} & set(support):
            raise ValueError("a single half wing stands for symmetric motion: roll and yaw need sides=('R', 'L')")
        fuselage = SymbolicRigidBody("fuselage", params="b")
        bodies.append(fuselage)
        joints.append(SymbolicJoint("support", "support", None, fuselage, free=support, spring=support_spring))
    is_locked = lambda s: locked if isinstance(locked, bool) else s in locked
    for s in sides:
        right = s == "R"
        sgn = 1 if right else -1
        R0 = pitch * _Rz(sgn * Sw) * (sp.eye(3) if right else sp.diag(-1, -1, 1))  # left wing: mirrored sweep, turned by pi about z
        mirror = (sgn, 1, 1)
        wing = SymbolicBeam(f"wing_{s}", n_theta, n_psi, n_phi, n_s=n_s, clamped=clamped and support is None, R0=R0, mirror=not right,
                            distributed=distributed, cg=cg, masses=masses)
        if tip is None:
            outer = SymbolicRigidBody(f"fwt_{s}", mirror=mirror)
        else:
            outer = SymbolicBeam(f"fwt_{s}", *tip, n_s=tip_n_s, params="f", clamped=False, mirror=not right, distributed=True, masses=tip_masses)
        bodies += [wing, outer]
        if support is not None:
            joints.append(SymbolicJoint(f"root_{s}", "clamp", fuselage, wing, atB="root", offsetA=middle, R_rest=pitch.T * R0 if connector else R0))
        elif not clamped:
            joints.append(SymbolicJoint(f"root_{s}", "clamp", None, wing, atB="root", R_rest=R0))
        off = tuple(mirror[i] * Xh[i] for i in range(3)) if offset else (0, 0, 0)
        # relative to the wing the tip is turned by Sweep_f - Sweep_w, relative to the tip the hinge line by Lambda - Sweep_f
        joints.append(SymbolicJoint(s, "clamp" if is_locked(s) else "revolute", wing, outer, offsetA=off, R_rest=_Rz(sgn * (Sf - Sw)), flare=sgn * (lam - Sf), spring=spring))
    system = SymbolicMultibodySystem(bodies, joints, verbose=verbose, minimal=minimal)
    system.p.Lambda, system.p.Sweep_w, system.p.Sweep_f, system.p.Aoa = lam, Sw, Sf, aoa
    if offset:
        system.p.X_h = Xh
    if connector:
        system.p.L_c = 2 * middle[1]
    return system
