"""Unsteady lifting line on the exact geometry of a :class:`~moyra.multibody.symbolic.SymbolicMultibodySystem` (paper section V).

Every strip ``j`` has three states: two lag states of the Wagner function (R.T. Jones) and the bound circulation, whose trailing
filaments, parallel to the freestream, induce the downwash of the whole wing on the deformed, folded geometry (paper eqs. 44-56)::

    alpha_0 = atan(v_z / v_x)                     relative flow at the 3/4 chord in strip axes (e_x along the chord, e_z normal)
    alpha   = alpha_0 + w / v_x,                  w = A D Gamma
    x_i'    = alpha - beta^2 v_x / b n_i x_i,     alpha_eff = Phi_0 alpha + beta^2 v_x / b sum m_i n_i x_i
    Gamma'  = c_na v_x^2 / 2 ( alpha_eff - Gamma / (c_na v_x b) )
    c_n     = c_na alpha_eff + pi b theta_dot / v_x,          c_m = -pi/2 b theta_dot / v_x   (about the 1/4 chord)

Limits of the model (as in the paper): attached flow with a linear lift curve, forces normal to the chord (no leading-edge suction, no
drag), no apparent-mass accelerations, straight wake filaments.

The strip kinematics and the projection of the strip loads on the generalised forces are closed-form expressions on the tape of the
system; only the influence matrix ``A`` and the state equations are array code (:func:`lifting_line`, and its MATLAB twin).
:class:`AeroelasticSystem` combines both into ``X' = F(X)``, ``X = [z, z_dot, x_1, x_2, Gamma]``.
"""

import os

import numpy as np
import sympy as sp

import moyra as ma

from . import analysis
from .symbolic import SymbolicBeam, _Rz, _symbol, _vector, ffwt_system

M_I, N_I = np.array([0.165, 0.335]), np.array([0.0455, 0.3])  # Jones' approximation of the Wagner function
PHI_0 = 1.0 - M_I.sum()


class Segment:
    """Part of a lifting surface carried by one body: strips between the span fractions ``nodes`` of the body's ``y`` axis.

    planform : 3x3 orientation of the undeformed body in the world axes without the root angle of attack (sympy).
    length, chord_in, chord_out : sympy expressions; the chord is linear in between.
    hinge : the revolute joint at the outboard end, whose flared line bounds the last strip and the first one of the next segment.
    start : ``y`` of the inboard end in the axes of a rigid body.
    """

    def __init__(self, body, planform, nodes, length, chord_in, chord_out, hinge=None, start=0):
        self.start = start
        self.body, self.planform, self.nodes = body, sp.Matrix(planform), [float(a) for a in nodes]
        self.length, self.chord_in, self.chord_out, self.hinge = length, chord_in, chord_out, hinge

    def chord(self, s):
        return self.chord_in + (self.chord_out - self.chord_in) * sp.Float(s)

    def anchor(self, tape, s):
        if isinstance(self.body, SymbolicBeam):
            return self.body.anchor(tape, "root" if s == 0 else ("tip" if s == 1 else s))
        return self.body.anchor(tape, "tip", (0, self.start + self.length * sp.Float(s), 0))


class LiftingLine:
    """Strips and trailing filaments of one or two half wings.

    surfaces : list of ``(side, [segments from the root outwards])`` with ``side`` = +1 (right, towards +y) or -1 (left).
    image : reflect the wake at the plane ``y = 0`` (tunnel wall / symmetric flow); use it for a single half wing.
    induced : ``False`` gives two-dimensional strip theory.
    bound : also count the bound vortices, which matter for swept and kinked wings.  The downwash is then that of the complete horseshoe vortices at the 3/4 chord less the part of
        the strip's own two-dimensional section, ``Gamma / (pi c)``: in steady flow this is Weissinger's method.  Needs ``cna = 2 pi`` and ``kappa_a = 1``.

    Parameters: ``U_inf, rho_inf, a_inf``, ``u_v`` (direction of the flow, unit vector along ``x``: ``(1, 0, 0)`` with ``z`` up), ``x_ea``
    (beam axis as fraction of the chord from the leading edge), ``k_ea`` (0: that fraction everywhere; 1: the distance ``x_ea c_root``
    everywhere, i.e. leading edge parallel to the beam axis), ``cna`` (lift-curve slope) and ``kappa_a`` (one factor per strip on
    it, the planform factors of paper eq. 60).

    ``outputs``: quantities needed by the equations; ``mesh``: leading edge, trailing edge and beam axis at the strip boundaries,
    for plots only (:meth:`AeroelasticSystem.mesh`).
    """

    def __init__(self, system, surfaces, image=True, induced=True, bound=False):
        self.system, self.surfaces, self.image, self.induced, self.bound = system, surfaces, image, induced, bound and induced
        p, tape = system.p, system.tape
        let = tape.let
        U = _symbol(p, "U_inf", 10.0, "airspeed")
        self.rho = _symbol(p, "rho_inf", 1.225, "air density")
        self.a = _symbol(p, "a_inf", 340.0, "speed of sound")
        u = self.u = _vector(p, "u_v", [1, 0, 0], "direction of the freestream (unit vector along x)")
        xea = _symbol(p, "x_ea", 0.25, "beam axis, fraction of the chord")
        k_ea = _symbol(p, "k_ea", 0.0, "0: beam axis at the fraction x_ea of every chord, 1: at the distance x_ea*c_root from the leading edge")
        cna = _symbol(p, "cna", 2 * np.pi, "sectional lift-curve slope")
        self.N = N = sum(len(g.nodes) - 1 for _, seg in surfaces for g in seg)
        kappa = _vector(p, "kappa_a", [1.0] * N, "planform factor of the lift-curve slope of every strip")
        flow = U * u
        out = {k: [] for k in ("ez", "Pm", "Pn", "Pc", "vx", "vz", "V2", "rate", "c", "xle", "ds", "cn", "QF", "QM")}
        mesh = {k: [] for k in ("LE", "TE", "EA")}
        rows, j0, k0 = [], 0, 0
        nn = N + len(surfaces)
        D = np.zeros((nn, N))
        for side, segments in surfaces:
            out_dir = sp.Matrix([0, side, 0])
            j_start, shift_in, q_in = j0, sp.S.Zero, None
            c_ref = segments[0].chord_in
            for i_seg, seg in enumerate(segments):
                flat = sp.diag(1, 1, 0) * let(seg.planform.T * u)
                ex_loc = let(flat / let(sp.sqrt(let((flat.T * flat)[0]))))  # chord: along the flow in the undeformed planform (eq. 45)
                axis_y = let((seg.planform[:, 1].T * out_dir)[0])  # spanwise extent per unit length of the body axis
                xle = lambda s: let(xea * (seg.chord(s) + k_ea * (c_ref - seg.chord(s))))  # leading edge to beam axis
                point = lambda x, s, a: let(a["p"] + (x * seg.chord(s) - xle(s)) * (a["E"] * ex_loc))  # at the chord fraction x
                front = lambda s: seg.chord(s) / 4 - xle(s)  # beam axis to quarter chord, negative ahead of the axis
                r_axis = {0: sp.S.Zero, 1: sp.S.Zero}  # from the ends of the axis to where the quarter-chord line meets the hinge lines

                def node(s, a):
                    # Quarter-chord point of a strip or strip boundary.  The quarter-chord line of the segment ends on the hinge lines, not
                    # abreast of the ends of the beam axis: the points move along the axis in proportion, so that their spacing stays regular.
                    r = let((1 - sp.Float(s)) * r_axis[0] + sp.Float(s) * r_axis[1])
                    return let(a["p"] + r * a["E"][:, 1] + (front(s) + (front(1.0) - front(0.0)) / seg.length * r) * (a["E"] * ex_loc))

                def on_hinge_line(x, h0):  # distance from the hinge point at which the line x(s) meets the hinge line
                    slope = (x(1.0) - x(0.0)) / seg.length
                    r_q = (h0.T * out_dir)[0] / (seg.planform[:, 1].T * out_dir)[0]
                    return let(x(1.0) / ((h0.T * u)[0] - r_q * ((seg.planform[:, 1].T * u)[0] + slope)))

                def edges(a, s, line=None):  # points of the plots; line: where the flared hinge line meets the edges
                    for key, x in (("LE", lambda s: -xle(s)), ("TE", lambda s: seg.chord(s) - xle(s))):
                        if line is None:
                            mesh[key].append(let(a["p"] + x(s) * a["E"] * ex_loc))
                        else:  # edge: p + r axis + (x + x' r) u;  hinge line: p + q h
                            mesh[key].append(let(a["p"] + on_hinge_line(x, h0) * line))
                    mesh["EA"].append(a["p"])

                shift_out = sp.S.Zero
                if q_in is not None:
                    r_axis[0] = let(q_in / axis_y)
                if seg.hinge is not None:
                    nxt = segments[i_seg + 1]
                    h0 = nxt.planform * _Rz(seg.hinge.flare)[:, 0]  # hinge line in the planform
                    h0x = let((h0.T * u)[0])
                    shift_out = let((seg.chord(1.0) / 2 - xle(1.0)) * (h0.T * out_dir)[0] / h0x)  # mean width change
                    q_hinge = on_hinge_line(front, h0)
                    q_in = let(q_hinge * (h0.T * out_dir)[0])
                    r_axis[1] = let(q_in / axis_y)
                if i_seg == 0:
                    a0 = seg.anchor(tape, seg.nodes[0])
                    out["Pn"].append(node(seg.nodes[0], a0))
                    edges(a0, seg.nodes[0])
                for s0, s1 in zip(seg.nodes[:-1], seg.nodes[1:]):
                    sm, last = 0.5 * (s0 + s1), s1 == seg.nodes[-1]
                    a, c = seg.anchor(tape, sm), let(seg.chord(sm))
                    ex, ez = let(a["E"] * ex_loc), a["E"][:, 2]
                    ey = let(ez.cross(ex))
                    arm = let(sp.Rational(3, 4) * c - xle(sm))
                    V = let(flow - a["v"] - a["w"].cross(let(arm * ex)))
                    width = seg.length * sp.Float(s1 - s0) * axis_y
                    if s0 == seg.nodes[0]:
                        width -= shift_in
                    if last:
                        width += shift_out
                    out["ez"].append(ez)
                    out["Pm"].append(node(sm, a))
                    out["Pc"].append(let(out["Pm"][-1] + c / 2 * ex))
                    out["vx"].append(let((V.T * ex)[0]))
                    out["vz"].append(let((V.T * ez)[0]))
                    out["V2"].append(let((V.T * V)[0]))
                    out["rate"].append(let((a["w"].T * ey)[0]))
                    out["c"].append(c)
                    out["xle"].append(xle(sm))
                    out["ds"].append(let(width))
                    out["cn"].append(let(cna * kappa[j0]))
                    for key, J, e in (("QF", a["Jv"], ez), ("QM", a["Jw"], ey)):
                        q = sp.zeros(system.nv, 1)
                        q[system.slices[seg.body.name], :] = let(J.T * e)
                        out[key].append(q)
                    if last and seg.hinge is not None:  # on the hinge line, hence common to both bodies
                        a1 = seg.anchor(tape, s1)
                        h = seg.hinge._hinge(tape, p, a1)[0][:, 0]
                        out["Pn"].append(let(a1["p"] + q_hinge * h))
                        edges(a1, s1, h)
                    else:
                        a1 = seg.anchor(tape, s1)
                        out["Pn"].append(node(s1, a1))
                        edges(a1, s1)
                    j0 += 1
                shift_in = shift_out
            # filament k takes Gamma_(k-1) - Gamma_k; the root filament cancels with its image (paper eq. 53)
            for j in range(j_start, j0):
                D[k0 + j - j_start, j] -= side
                D[k0 + j - j_start + 1, j] += side
            if image:
                D[k0, :] = 0.0
            k0 += j0 - j_start + 1
        self.D = D
        cols = lambda v: sp.Matrix.hstack(*v)
        col = lambda v: sp.Matrix(v)
        self.outputs = dict(QF=cols(out["QF"]), QM=cols(out["QM"]), ez=cols(out["ez"]), Pm=cols(out["Pm"]), Pn=cols(out["Pn"]),
                            **{k: col(out[k]) for k in ("vx", "vz", "V2", "rate", "c", "xle", "ds", "cn")},
                            u=u, rho=sp.Matrix([self.rho]), a=sp.Matrix([self.a]))
        # strip j lies between the filament origins ends[0][j] and ends[1][j], ordered towards +y
        first = np.concatenate([np.arange(sum(len(g.nodes) - 1 for g in seg)) + sum(sum(len(g.nodes) - 1 for g in s2) + 1 for _, s2 in surfaces[:i]) for i, (_, seg) in enumerate(surfaces)])
        side = np.concatenate([np.full(sum(len(g.nodes) - 1 for g in seg), s) for s, seg in surfaces])
        self.ends = np.where(side > 0, first, first + 1), np.where(side > 0, first + 1, first)
        if self.bound:
            self.outputs["Pc"] = cols(out["Pc"])
        self.mesh = {k: cols(v) for k, v in mesh.items()}
        self.halves = [sum(len(g.nodes) - 1 for g in seg) + 1 for _, seg in surfaces]  # strip boundaries of every half wing
        self.hinges = []  # those on hinge lines
        for first, (_, seg) in zip(np.cumsum([0, *self.halves]), surfaces):
            ends = first + np.cumsum([len(g.nodes) - 1 for g in seg])
            self.hinges += [int(e) for e, g in zip(ends, seg) if g.hinge is not None]
        self.n_states = 3 * N


def influence_matrix(ez, Pm, Pn, u, image=True):
    """``A_jk``: normal velocity at the 1/4-chord midpoints per unit strength of the filaments (paper eqs. 55-56).

    Shapes ``ez, Pm (K, 3, N)``, ``Pn (K, 3, Nn)``, ``u (K, 3)``; result ``(K, N, Nn)``.
    """

    def normal_velocity(P):
        r = Pm[:, :, :, None] - P[:, :, None, :]
        d = np.sqrt((r**2).sum(1))
        ur = np.einsum("ka,kajn->kjn", u, r)
        # e_z . (u x r) = (e_z x u) . r
        exu = np.cross(ez, u[:, :, None], axis=1)
        return np.einsum("kaj,kajn->kjn", exu, r) / (4 * np.pi * d * (d - ur))

    A = normal_velocity(Pn)
    if image:
        A = A - normal_velocity(Pn * np.array([1.0, -1.0, 1.0])[None, :, None])
    return A


def bound_matrix(ez, Pc, Pn, ends, c, image=True):
    """Normal velocity at the 3/4-chord points ``Pc`` per unit circulation of the bound vortices between the origins ``ends`` of the filaments, less the velocity
    ``-1/(pi c)`` of the strip's own section in two-dimensional flow.  Shapes as in :func:`influence_matrix`; result ``(K, N, N)``."""

    def segment(a, b):
        r1, r2 = Pc[:, :, :, None] - a[:, :, None, :], Pc[:, :, :, None] - b[:, :, None, :]
        d1, d2 = np.sqrt((r1**2).sum(1)), np.sqrt((r2**2).sum(1))
        n = (ez[:, :, :, None] * np.cross(r1, r2, axis=1)).sum(1)
        return n * (d1 + d2) / (4 * np.pi * d1 * d2 * (d1 * d2 + (r1 * r2).sum(1)))

    a, b = Pn[:, :, ends[0]], Pn[:, :, ends[1]]
    B = segment(a, b)
    if image:
        flip = np.array([1.0, -1.0, 1.0])[None, :, None]
        B = B + segment(b * flip, a * flip)
    return B + np.eye(c.shape[1]) / (np.pi * c[:, :, None])


def flap_coefficients(E):
    """Trailing-edge flap with the chord fraction ``E``, thin airfoil in steady flow: incidence per flap angle and moment coefficient about the quarter chord per flap angle
    (flap down positive: more lift, nose-down moment).  ``T_10/pi`` and ``-(T_4 + T_10)/2`` of Theodorsen."""
    h = np.arccos(1.0 - 2.0 * E)
    return (h + np.sin(h)) / np.pi, -0.5 * np.sin(h) * (1.0 + np.cos(h))


def lifting_line(k, xa, D, image=True, induced=True, flap=None, ends=None):
    """Strip loads and state derivatives.  ``k``: dict of the kinematic arrays (leading axis ``K``), ``xa``: ``(K, 3 N)``.

    flap : ``(incidence, moment coefficient about the quarter chord)`` of a deflected flap on every strip, ``(N,)`` or ``(K, N)``.  The lift takes part in the
    induced flow and in the lag of the wing; the loads from the flap rate and acceleration are left out.

    ends : filament origins of the bound vortices, see :func:`bound_matrix`; ``None``: trailing filaments only.

    Returns ``(F, M, xa_dot, extra)``: normal force and moment about the beam axis of every strip, ``(K, N)``.
    """
    N = k["c"].shape[1]
    c, vx, V2, cn_a = k["c"], k["vx"], k["V2"], k["cn"]
    x1, x2, G = xa[:, :N], xa[:, N : 2 * N], xa[:, 2 * N :]
    b = c / 2
    w = np.zeros_like(c)
    if induced:
        A = influence_matrix(k["ez"], k["Pm"] if ends is None else k["Pc"], k["Pn"], k["u"], image)
        w = np.einsum("kjn,nm,km->kj", A, D, G) * k["u"][:, :1]
        if ends is not None:
            w = w + np.einsum("kjn,kn->kj", bound_matrix(k["ez"], k["Pc"], k["Pn"], ends, c, image), G)
    alpha = np.arctan(k["vz"] / vx) + w / vx  # vx > 0
    if flap is not None:
        alpha = alpha + flap[0]
    beta2 = 1.0 - V2 / k["a"] ** 2
    lag = beta2 * vx / b
    a_eff = PHI_0 * alpha + lag * (M_I[0] * N_I[0] * x1 + M_I[1] * N_I[1] * x2)
    x_dot = np.concatenate([alpha - lag * N_I[0] * x1, alpha - lag * N_I[1] * x2, cn_a * vx**2 / 2 * a_eff - vx / (2 * b) * G], axis=1)
    red = b * k["rate"] / vx
    q = 0.5 * k["rho"] * V2 * c * k["ds"]
    F = q * (cn_a * a_eff + np.pi * red)
    M = -q * c * np.pi / 2 * red + (k["xle"] - 0.25 * c) * F
    if flap is not None:
        M = M + q * c * flap[1]
    return F, M, x_dot, dict(alpha=alpha, a_eff=a_eff, w=w)


def _uk_batch(M, F, A, b):
    """Udwadia-Kalaba accelerations of ``K`` systems at once (independent constraint rows)."""
    solve = lambda B: np.linalg.solve(M, B)
    a = solve(F[..., None])[..., 0]
    if A.shape[1] == 0:
        return a
    MA = solve(np.swapaxes(A, 1, 2))  # R^-1 C^+ = M^-1 A^T (A M^-1 A^T)^-1 for full row rank
    lam = np.linalg.solve(A @ MA, (b - np.einsum("kij,kj->ki", A, a))[..., None])
    return a + (MA @ lam)[..., 0]


class AeroelasticSystem:
    """``X' = F(X)`` of a multibody system with minimal states and a lifting line, ``X = [z, z_dot, x_1, x_2, Gamma]``.

    ``C_s``: structural damping matrix on the beam coordinates, ``Q_q = -C_s q_dot`` (zero by default, see :meth:`set_modal_damping`).
    """

    def __init__(self, system, aero):
        if not system.minimal:
            raise ValueError("the aeroelastic system needs minimal=True")
        self.system, self.aero, self.p = system, aero, system.p
        self.nz, self.nX = system.n, 2 * system.n + aero.n_states
        flexible = [b for b in system.bodies if b.nq]
        self.iz = np.concatenate([np.arange(system.coordinates[b.name].start, system.coordinates[b.name].stop) for b in flexible])
        self.iv = np.concatenate([np.arange(system.slices[b.name].stop - b.nq, system.slices[b.name].stop) for b in flexible])
        self.C_s = np.zeros((self.iz.size, self.iz.size))
        self._structure = dict(M=system.M, f=system.f, Q=system.Q, A=system.A, b=system.b, S=system.S, s0=system.s0)
        self._names = list(self._structure) + list(aero.outputs)
        self._fun, self._mesh, self._energy, self._velocity = {}, None, None, {}
        self._ends = aero.ends if aero.bound else None

    def set_values(self, **values):
        self.system.set_values(**values)

    # ------------------------------------------------------------------ evaluation
    def _parameters(self, over):
        """Parameter list with the entries ``over`` (name: scalar or ``(K,)`` array) replaced."""
        P = list(self.system.parameter_vector())
        if over:
            index = {getattr(s, "name", None): i for i, (s, _) in enumerate(self.system._parameters())}
            for name, val in over.items():
                P[index[name]] = val
            if self.system.links:
                P = self.system.apply_links(P, np)
        return P

    def terms(self, X, **over):
        P = self._parameters(over)
        scalar = X.shape[1] == 1 and not np.iscomplexobj(X) and all(np.ndim(v) == 0 for v in over.values())
        if scalar not in self._fun:
            self._fun[scalar] = self.system.compile([*self._structure.values(), *self.aero.outputs.values()], vectorised=not scalar)
        if scalar:  # plain floats: about ten times faster than arrays of length one
            k = {n: v[None] for n, v in zip(self._names, self._fun[True](X[: 2 * self.nz, 0], [float(v) for v in P]))}
        else:
            k = dict(zip(self._names, self._fun[False](X[: 2 * self.nz], P)))
        return {n: (v[:, :, 0] if n not in ("M", "A", "S", "QF", "QM", "ez", "Pm", "Pn", "Pc") else v) for n, v in k.items()}

    def rhs(self, X, work=False, flap=None, **over):
        """``F(X)`` for one state or for ``K`` states in columns; ``over``: parameter values, scalars or one per column.

        ``work``: append two rows, the power of the air loads and of the structural damping (see :meth:`power`).  ``flap``: see :func:`lifting_line`."""
        X = np.asarray(X)
        single = X.ndim == 1
        X = X[:, None] if single else X
        k = self.terms(X, **over)
        F, Mo, xa_dot, _ = lifting_line(k, X[2 * self.nz :].T, self.aero.D, self.aero.image, self.aero.induced, flap, self._ends)
        zd = X[self.nz : 2 * self.nz].T
        Q = k["Q"] - k["f"] + np.einsum("kij,kj->ki", k["QF"], F) + np.einsum("kij,kj->ki", k["QM"], Mo)
        Q[:, self.iv] -= zd[:, self.iz] @ self.C_s.T
        acc = _uk_batch(k["M"], Q, k["A"], k["b"])
        out = np.concatenate([zd, np.einsum("kij,kj->ki", k["S"], acc) + k["s0"], xa_dot], axis=1).T
        if work:
            air, damping = self._power(X, k, F, Mo, over)
            out = np.vstack([out, air.sum(0), damping])
        return out[:, 0] if single else out

    def loads(self, X, **over):
        """Strip loads ``F, M`` and angles of attack at one state."""
        X = np.asarray(X, dtype=float)[:, None]
        k = self.terms(X, **over)
        F, Mo, _, extra = lifting_line(k, X[2 * self.nz :].T, self.aero.D, self.aero.image, self.aero.induced, ends=self._ends)
        return dict(F=F[0], M=Mo[0], y=k["Pm"][0, 1], c=k["c"][0], ds=k["ds"][0], **{n: v[0] for n, v in extra.items()})

    def energy(self, X, **over):
        """Kinetic and potential energy (strain, weight, hinge springs) of the structure, ``(2, K)`` for states in columns, ``(2,)`` for one."""
        if self._energy is None:
            self._energy = self.system.compile([self.system.T, self.system.U], vectorised=True)
        X = np.asarray(X)
        E = np.array([e[:, 0, 0] for e in self._energy(X[: 2 * self.nz].reshape(2 * self.nz, -1), self._parameters(over))])
        return E[:, 0] if X.ndim == 1 else E

    def power(self, X, **over):
        """Power of the air loads on every strip, ``(N, K)``, and of the structural damping, ``(K,)``; without ``K`` for one state.

        Joints do no work, so the energy balance ``d/dt sum(energy) = sum(air) + damping`` holds along every motion if the hinge has no damper.
        """
        X = np.asarray(X)
        Y = X.reshape(self.nX, -1)
        k = self.terms(Y, **over)
        F, Mo, _, _ = lifting_line(k, Y[2 * self.nz :].T, self.aero.D, self.aero.image, self.aero.induced, ends=self._ends)
        air, damping = self._power(Y, k, F, Mo, over)
        return (air[:, 0], damping[0]) if X.ndim == 1 else (air, damping)

    def _power(self, X, k, F, Mo, over):
        P = self._parameters(over)
        scalar = X.shape[1] == 1 and not np.iscomplexobj(X) and all(np.ndim(v) == 0 for v in over.values())
        if scalar not in self._velocity:
            self._velocity[scalar] = self.system.compile([self.system.v], vectorised=not scalar)
        if scalar:
            v = self._velocity[True](X[: 2 * self.nz, 0], [float(p) for p in P])[0].T
        else:
            v = self._velocity[False](X[: 2 * self.nz], P)[0][:, :, 0]
        air = (F * np.einsum("ki,kij->kj", v, k["QF"]) + Mo * np.einsum("ki,kij->kj", v, k["QM"])).T
        qd = X[self.nz : 2 * self.nz][self.iz]
        return air, -np.einsum("ik,ij,jk->k", qd, self.C_s, qd)

    def mesh(self, X, **over):
        """Strip boundaries for plots: leading edge ``LE``, trailing edge ``TE``, beam axis ``EA`` and origins ``QC`` of the trailing
        filaments, each ``(3, Nn)`` for one state or ``(K, 3, Nn)`` for states in columns.  See :mod:`moyra.multibody.visual`."""
        X = np.asarray(X, dtype=float)
        if self._mesh is None:
            self._mesh = self.system.compile([*self.aero.mesh.values(), self.aero.outputs["Pn"]], vectorised=True)
        out = self._mesh(X[: 2 * self.nz].reshape(2 * self.nz, -1), self._parameters(over))
        return {k: (v[0] if X.ndim == 1 else v) for k, v in zip([*self.aero.mesh, "QC"], out)}

    def simulate(self, X0, t, rtol=1e-4, atol=1e-6, **over):
        """Time integration from ``X0``; returns the states at the times ``t`` in columns.

        Implicit Runge-Kutta: multistep methods (BDF) need tiny steps for the lightly damped high-frequency modes.
        """
        from scipy.integrate import solve_ivp

        t = np.asarray(t, dtype=float)
        sol = solve_ivp(lambda _, x: self.rhs(x, **over), (t[0], t[-1]), np.asarray(X0, dtype=float), method="Radau", t_eval=t, rtol=rtol,
                        atol=atol, jac=lambda _, x: self.jacobian(x, **over))
        if not sol.success:
            raise RuntimeError(f"simulate: {sol.message}")
        return sol.y

    def jacobian(self, X, **over):
        """``dF/dX`` by complex steps, exact to round-off."""
        X = np.asarray(X, dtype=float)
        h = 1e-30
        return self.rhs(X[:, None] + 1j * h * np.eye(X.size), **over).imag / h

    def scaling(self, z0=None, weightless=None):
        """Matrix ``T`` of the well-scaled states ``Y``, ``X = T Y``, for continuation codes.

        ``z`` and ``z_dot`` are expressed in the wind-off modes, the rates divided by the modal frequencies, and the aerodynamic states are
        divided by their steady values per radian at the current airspeed.  The Jacobian in ``Y`` is of
        the order of the highest frequency instead of its square, which matters for equations with ``J^2`` (Hopf curves).
        """
        f, Phi, _ = self.wind_off_modes(z0, weightless)
        n = self.nz
        T = np.eye(self.nX)
        T[:n, :n] = Phi
        T[n : 2 * n, n : 2 * n] = Phi * (2 * np.pi * np.maximum(np.abs(f), 1.0))
        k = self.terms(np.zeros((self.nX, 1)))
        b, v = k["c"][0] / 2, float(np.sqrt(k["V2"][0].mean()))
        steady = np.concatenate([b / (v * N_I[0]), b / (v * N_I[1]), k["cn"][0] * v * b])  # steady states per unit angle of attack
        T[2 * n :, 2 * n :] = np.diag(steady)
        return T

    # ------------------------------------------------------------------ analyses
    def _free(self):
        """Free directions of the support (empty without one)."""
        return next((j.free for j in self.system.joints if j.kind == "support"), ())

    def trim(self, X0=None, controls=None, pin=None, tol=1e-9, maxit=60, max_step=0.3, **over):
        """Steady state of an aircraft on a free support: ``(X, {control: value})``.

        The motion does not depend on the height, nor on other directions that nothing holds: ``F(X) = 0`` alone has no isolated solution.  Every such coordinate is
        pinned to a value, and one load or parameter takes its place among the unknowns of Newton's method.

        pin : ``{coordinate: value}``, see ``SymbolicMultibodySystem.index``.  Default: all free directions but the pitch, at zero.
        controls : as many scalar parameters.  Default: ``Q_<direction>`` of all free directions but the plunge.  The pitch angle then makes the lift
            equal to the weight, and ``Q_pitch``, the moment of an elevator, makes the pitching moment zero.
        """
        free = self._free()
        if controls is None or pin is None:
            if not {"plunge", "pitch"} <= set(free):
                raise ValueError("trim: pass pin and controls unless plunge and pitch are both free")
        pin = {d: 0.0 for d in free if d != "pitch"} if pin is None else dict(pin)
        controls = [f"Q_{d}" for d in free if d != "plunge"] if controls is None else list(controls)
        if len(pin) != len(controls):
            raise ValueError("trim: as many controls as pinned coordinates are needed")
        X = np.zeros(self.nX) if X0 is None else np.array(X0, dtype=float)
        X[self.nz : 2 * self.nz] = 0.0
        for name, value in pin.items():
            X[self.system.index(name)] = value
        c = {k: float(over.pop(k, getattr(self.p, k).value)) for k in controls}
        cols, h = [self.system.index(k) for k in pin], 1e-30
        for _ in range(maxit):
            r = self.rhs(X, **c, **over)
            if np.abs(r).max() < tol:
                return X, c
            J = self.jacobian(X, **c, **over)
            for i, k in zip(cols, controls):
                J[:, i] = self.rhs(X[:, None] + 0j, **{**c, k: np.array([c[k] + 1j * h])}, **over)[:, 0].imag / h
            d = np.linalg.solve(J, -r)
            s = min(1.0, max_step / max(np.abs(np.delete(d[: self.nz], cols)).max(initial=0.0), 1e-300))
            for i, k in zip(cols, controls):
                c[k] += s * d[i]
            small = np.abs(d).max() < 1e-10 * max(1.0, np.abs(X).max())  # see equilibrium
            d[cols] = 0.0
            X = X + s * d
            if small:
                return X, c
        raise RuntimeError(f"trim: no convergence in {maxit} iterations (residual {np.abs(r).max():.2e})")

    def _steady(self, X, trim, **over):
        """Equilibrium, or trimmed state if ``trim`` is ``True`` or a dictionary of arguments: ``(X, parameters)``."""
        if trim is False:
            return self.equilibrium(X, **over), over
        X, c = self.trim(X, **({} if trim is True else trim), **over)
        return X, {**over, **c}

    def equilibrium(self, X0=None, tol=1e-9, maxit=60, max_step=0.3, **over):
        """Static equilibrium by Newton's method: residual below ``tol``, or corrections below 1e-10 of the state (the round-off of stiff models can exceed ``tol``)."""
        X = np.zeros(self.nX) if X0 is None else np.array(X0, dtype=float)
        X[self.nz : 2 * self.nz] = 0.0
        for _ in range(maxit):
            r = self.rhs(X, **over)
            if np.abs(r).max() < tol:
                return X
            dX = np.linalg.solve(self.jacobian(X, **over), -r)
            X = X + dX * min(1.0, max_step / max(np.abs(dX[: self.nz]).max(), 1e-300))
            if np.abs(dX).max() < 1e-10 * max(1.0, np.abs(X).max()):
                return X
        raise RuntimeError(f"equilibrium: no convergence in {maxit} iterations (residual {np.abs(r).max():.2e})")

    def stability(self, name, values, X0=None, trim=False, **over):
        """Equilibria and eigenvalues for the ``values`` of the parameter ``name``: arrays ``(nv, nX)`` and ``(nv, nX)``.

        ``trim``: ``True`` or a dictionary of arguments of :meth:`trim` for an aircraft on a free support.  Its eigenvalues contain a zero for the height."""
        Xs, lam, X = [], [], X0
        for v in values:
            X, par = self._steady(X, trim, **{name: v}, **over)
            Xs.append(X)
            lam.append(np.linalg.eigvals(self.jacobian(X, **par)))
        return np.array(Xs), np.array(lam)

    def hopf(self, name, lo, hi, X0=None, tol=1e-7, trim=False, **over):
        """Bisection for the value of ``name`` between ``lo`` (stable) and ``hi`` (unstable) with an imaginary pair; returns
        ``(value, omega, X)``.  ``trim``: see :meth:`stability`."""

        def growth(v, X):
            X, par = self._steady(X, trim, **{name: v}, **over)
            lam = np.linalg.eigvals(self.jacobian(X, **par))
            lam = lam[np.abs(lam.imag) > 1e-3]
            i = np.argmax(lam.real)
            return lam[i].real, abs(lam[i].imag), X

        g0, _, X = growth(lo, X0)
        if g0 > 0 or growth(hi, X)[0] < 0:
            raise ValueError("the interval does not bracket a change of stability")
        while hi - lo > tol * max(1.0, abs(hi)):
            mid = 0.5 * (lo + hi)
            g, om, Xm = growth(mid, X)
            if g < 0:
                lo, X = mid, Xm
            else:
                hi = mid
        return mid, om, Xm

    def wind_off_modes(self, z0=None, weightless=None):
        """Modes about the static equilibrium without air loads: ``(frequencies [Hz], modes, z)``, mass-normalised columns.

        ``z0``: initial guess of the coordinates; a free hinge needs one below the horizontal (the tip hangs).
        ``weightless``: modes about ``z0`` itself (default: undeformed) without gravity and constant loads.  Default for an aircraft on a free support, which has no
        static equilibrium without air: it falls.  Free directions and free hinges then have the frequency zero.
        """
        s, n = self.system, self.nz
        y = np.zeros(2 * n)
        if z0 is not None:
            y[:n] = z0
        if bool(self._free()) if weightless is None else weightless:
            loads = ["g"] + [f"Q_{d}" for d in self._free()]
            old = {k: getattr(s.p, k).value for k in loads}
            s.set_values(**dict.fromkeys(loads, 0.0))
            try:
                return self._modes(y)
            finally:
                s.set_values(**old)
        return self._modes(analysis.equilibrium(s, y))

    def _modes(self, y):
        s, n = self.system, self.nz
        K_M = -analysis.constrained_jacobian(s, y)[n:, :n]  # M^-1 K
        P = list(s.parameter_vector())
        velocity = s.compile([s.v])
        M = s.compile([s.M])(y, P)[0]
        V = np.stack([velocity(np.concatenate([y[:n], e]), P)[0][:, 0] for e in np.eye(n)], axis=1)  # v = V z_dot
        Mz = V.T @ M @ V
        K = Mz @ K_M
        import scipy.linalg as sla

        w2, Phi = sla.eigh(0.5 * (K + K.T), Mz)
        return np.sqrt(np.abs(w2)) / (2 * np.pi) * np.sign(w2), Phi, y[:n]

    def set_modal_damping(self, zeta, z0=None, weightless=None):
        """Structural damping of paper eq. 24, ``C_s = Phi_q^-T diag(2 zeta omega) Phi_q^-1`` about the wind-off equilibrium.

        One mode is retained per beam coordinate, those with the largest share of their energy in the beams: rigid motion, free hinges and stiff springs of
        hinges or of the support are left out.  ``zeta``: scalar or one
        value per retained mode.  ``z0, weightless``: see :meth:`wind_off_modes`.  Returns the wind-off frequencies of the retained modes.
        """
        f, Phi, _ = self.wind_off_modes(z0, weightless)
        hinge = np.setdiff1d(np.arange(self.nz), self.iz)
        keep = np.arange(self.nz)
        if hinge.size:
            w2, inv = (2 * np.pi * f) ** 2 * np.sign(f), np.linalg.inv(Phi)
            K = (inv.T * w2) @ inv
            share = np.einsum("im,ij,jm->m", Phi[self.iz], K[np.ix_(self.iz, self.iz)], Phi[self.iz]) / (np.abs(w2) + 1e-8 * np.abs(w2).max())
            keep = np.sort(np.argsort(-share)[: self.iz.size])
        Pq = np.linalg.inv(Phi[np.ix_(self.iz, keep)])
        self.C_s = Pq.T @ np.diag(2 * np.broadcast_to(zeta, keep.shape) * 2 * np.pi * np.abs(f[keep])) @ Pq
        return f[keep]

    # ------------------------------------------------------------------ MATLAB export
    def export_matlab(self, base_dir, class_name, base_class=None):
        """Export the multibody class (see ``SymbolicMultibodySystem.export_matlab``) and the aeroelastic functions:

        ``get_dXdt(p, X, names, values)`` with one state per column and, optionally, parameter values per column (the calling
        convention of continuation codes), its derivatives ``get_dFdX`` and ``get_dFdP``, ``get_strip_loads(p, X)`` and, for plots,
        ``[LE, TE, EA, QC] = get_mesh(p, X)`` (see :meth:`mesh`) and ``animate(p, t, X, file)``.
        """
        p, s = self.p, self.system
        for name, val, comment in (("C_s", self.C_s, "structural damping matrix on the beam coordinates"),
                                   ("D_a", self.aero.D, "bound circulation to filament strength")):
            setattr(p, name, ma.ModelMatrix(size=val.shape, string=name, comment=comment, value=val.tolist()))
        try:
            folder = s.export_matlab(base_dir, class_name, base_class)
        finally:
            del p.C_s, p.D_a
        outs = {**self._structure, **self.aero.outputs}
        idx = lambda a: "[" + " ".join(str(i + 1) for i in a) + "]"
        rep = dict(N=self.aero.N, NZ=self.nz, NX=self.nX, IZ=idx(self.iz), IV=idx(self.iv), IMAGE=int(self.aero.image),
                   INDUCED=int(self.aero.induced), OUT=",".join(outs), EXTRA=",Pc,c" if self.aero.bound else "", END1=idx(self.aero.ends[0]), END2=idx(self.aero.ends[1]))
        nodes = np.split(np.arange(sum(self.aero.halves)), np.cumsum(self.aero.halves)[:-1])
        rep.update(HALVES="{" + ",".join(idx(h) for h in nodes) + "}", HINGES=idx(self.aero.hinges))
        files = {"get_aeroelastic_terms": s._octave("get_aeroelastic_terms", list(outs.items()), f"[{','.join(outs)}] = get_aeroelastic_terms(p,U)",
                                                    "Structural matrices and strip kinematics, one page/column per column of U"),
                 "get_mesh": s._octave("get_mesh", [*self.aero.mesh.items(), ("QC", self.aero.outputs["Pn"])], "[LE,TE,EA,QC] = get_mesh(p,U)",
                                       "Leading edge, trailing edge, beam axis and filament origins at the strip boundaries, 3 x n x size(U,2)"),
                 "get_aeroelastic_terms_dual": s._octave_dual("get_aeroelastic_terms_dual", list(outs.items()))}
        for name, src in (("get_dXdt", MATLAB_DXDT), ("get_dFdX", MATLAB_DFDX), ("get_dFdP", MATLAB_DFDP), ("set_parameters", MATLAB_SET), ("get_strip_loads", MATLAB_LOADS), ("private/lifting_line", MATLAB_LL),
                          ("downwash_matrix", MATLAB_W), ("animate", MATLAB_ANIMATE), ("private/constrained_solve", MATLAB_SOLVE), ("private/state_derivative", MATLAB_STATE)):
            for k, v in rep.items():
                src = src.replace(f"<{k}>", str(v))
            files[name] = src
        os.makedirs(os.path.join(folder, "private"), exist_ok=True)  # helpers without the class object as argument
        for name, src in files.items():
            with open(os.path.join(folder, f"{name}.m"), "w") as fh:
                fh.write(src)
        return folder


MATLAB_LL = """function [F,Mo,xadot,alpha,aeff,w] = lifting_line(W,xa,vx,vz,V2,rate,c,xle,ds,cn,rho,a)
\t%LIFTING_LINE Unsteady lifting line, <N> strips; one state per column (moyra.multibody.aero)
\t%  W: normal velocity per unit bound circulation, see downwash_matrix
\tN = <N>;  K = size(xa,2);
\tm = [0.165 0.335];  n = [0.0455 0.3];
\tx1 = xa(1:N,:);  x2 = xa(N+1:2*N,:);  G = xa(2*N+1:3*N,:);
\tb = c/2;
\tw = reshape(pagemtimes(W,reshape(G,N,1,K)),N,K);
\talpha = atan(vz./vx) + w./vx;
\tlag = (1 - V2./a.^2).*vx./b;
\taeff = (1-sum(m))*alpha + lag.*(m(1)*n(1)*x1 + m(2)*n(2)*x2);
\txadot = [alpha - lag.*n(1).*x1; alpha - lag.*n(2).*x2; cn.*vx.^2/2.*aeff - vx./(2*b).*G];
\tred = b.*rate./vx;
\tq = 0.5*rho.*V2.*c.*ds;
\tF = q.*(cn.*aeff + pi*red);
\tMo = -q.*c*pi/2.*red + (xle - 0.25*c).*F;
end
"""

MATLAB_W = """function W = downwash_matrix(p,ez,Pm,Pn,u,Pc,c)
\t%DOWNWASH_MATRIX Normal velocity at the 1/4-chord midpoints per unit bound circulation, <N> x <N> x K
\t%  With Pc, c: at the 3/4-chord points Pc, including the bound vortices, without the part -1/(pi c) of the strip's own section
\tN = <N>;  K = size(ez,3);
\tif nargin > 5, Pm = Pc; end
\tif ~<INDUCED>
\t\tW = zeros(N,N,K);
\t\treturn
\tend
\tu3 = reshape(u,3,1,K);
\tux = u3(1,:,:);  uy = u3(2,:,:);  uz = u3(3,:,:);
\tex = ez(1,:,:);  ey = ez(2,:,:);  e3 = ez(3,:,:);
\tcu = [ey.*uz - e3.*uy; e3.*ux - ex.*uz; ex.*uy - ey.*ux];  % e_z x u:  e_z.(u x r) = (e_z x u).r
\tW = influence(Pn);
\tif <IMAGE>
\t\tW = W - influence(Pn.*[1;-1;1]);                      % mirror image at y = 0
\tend
\tW = pagemtimes(W,p.D_a).*ux;
\tif nargin > 5
\t\ta = Pn(:,<END1>,:);  b = Pn(:,<END2>,:);
\t\tW = W + bound(a,b) + eye(N)./(pi*reshape(c,N,1,K));
\t\tif <IMAGE>
\t\t\tW = W + bound(b.*[1;-1;1],a.*[1;-1;1]);
\t\tend
\tend

\tfunction B = bound(a,b)
\t\tr1 = reshape(Pm,3,N,1,K) - reshape(a,3,1,N,K);  r2 = reshape(Pm,3,N,1,K) - reshape(b,3,1,N,K);
\t\td1 = sqrt(sum(r1.^2,1));  d2 = sqrt(sum(r2.^2,1));
\t\tn = [r1(2,:,:,:).*r2(3,:,:,:)-r1(3,:,:,:).*r2(2,:,:,:); r1(3,:,:,:).*r2(1,:,:,:)-r1(1,:,:,:).*r2(3,:,:,:); r1(1,:,:,:).*r2(2,:,:,:)-r1(2,:,:,:).*r2(1,:,:,:)];
\t\tB = sum(reshape(ez,3,N,1,K).*n,1).*(d1+d2)./(4*pi*d1.*d2.*(d1.*d2 + sum(r1.*r2,1)));
\t\tB = reshape(B,N,N,K);
\tend

\tfunction A = influence(P)
\t\tM = size(P,2);
\t\tr = reshape(Pm,3,N,1,K) - reshape(P,3,1,M,K);
\t\td = sqrt(sum(r.^2,1));
\t\tA = sum(reshape(cu,3,N,1,K).*r,1)./(4*pi*d.*(d - sum(reshape(u3,3,1,1,K).*r,1)));
\t\tA = reshape(A,N,M,K);
\tend
end
"""

MATLAB_DXDT = """function dX = get_dXdt(p,X,names,values)
\t%GET_DXDT Aeroelastic state derivative; X = [z; zdot; x1; x2; Gamma], one state per column
\t%  names, values (optional): scalar parameters that replace those of p, one row of values per name, one column per
\t%  state.  An entry of names may be a cell array of names that share the value.
\tif nargin > 2
\t\tp = set_parameters(p,names,values);
\tend
\t[<OUT>] = get_aeroelastic_terms(p,X(1:2*<NZ>,:));
\tdX = state_derivative(p,X,<OUT>);
end
"""

MATLAB_STATE = """function dX = state_derivative(p,X,<OUT>)
\t%STATE_DERIVATIVE Air loads, structural damping and constrained accelerations from the generated terms
\tnz = <NZ>;  iz = <IZ>;  iv = <IV>;                       % beam coordinates in z and in the body velocities
\tW = downwash_matrix(p,ez,Pm,Pn,u<EXTRA>);
\t[F,Mo,xadot] = lifting_line(W,X(2*nz+1:end,:),vx,vz,V2,rate,c,xle,ds,cn,rho,a);
\tK = size(X,2);  nv = size(M,1);  N = <N>;
\trhs = Q - f + reshape(pagemtimes(QF,reshape(F,N,1,K)) + pagemtimes(QM,reshape(Mo,N,1,K)),nv,K);
\trhs(iv,:) = rhs(iv,:) - p.C_s*X(nz+iz,:);
\tacc = constrained_solve(M,A,reshape(rhs,nv,1,K),reshape(b,[],1,K));
\tdX = [X(nz+1:2*nz,:); reshape(pagemtimes(S,acc),nz,K) + s0; xadot];
end
"""

MATLAB_SOLVE = """function acc = constrained_solve(M,A,F,b)
\t%CONSTRAINED_SOLVE Udwadia-Kalaba accelerations: M*acc = F + constraint forces, A*acc = b (page by page)
\t%  For independent rows R^-1 C^+ = M^-1 A' (A M^-1 A')^-1, with M = R'R and C = A R^-1.
\tif size(A,1) == 0
\t\tacc = pagemldivide(M,F);
\t\treturn
\tend
\tn = size(F,2);
\tY = pagemldivide(M,cat(2,F,pagetranspose(A)));
\ta0 = Y(:,1:n,:);  MA = Y(:,n+1:end,:);
\tacc = a0 + pagemtimes(MA,pagemldivide(pagemtimes(A,MA),b - pagemtimes(A,a0)));
end
"""

MATLAB_SET = """function p = set_parameters(p,names,values)
\t%SET_PARAMETERS Replace scalar parameters by the rows of values (see get_dXdt)
\tfor i = 1:numel(names)
\t\tfor name = cellstr(names{i})
\t\t\tp.(name{1}) = values(i,:);
\t\tend
\tend
end
"""

MATLAB_DFDX = """function J = get_dFdX(p,X,names,values)
\t%GET_DFDX Exact Jacobian of get_dXdt with respect to X, one page per column of X
\t%  Structural states: generated derivatives, carried through the remaining operations as complex steps.
\t%  Aerodynamic states: F is linear in them, the derivative is assembled directly.
\tif nargin < 3
\t\tnames = {};  values = zeros(0,size(X,2));
\tend
\t[nX,K] = size(X);
\tnz = <NZ>;  ns = 2*nz;  N = <N>;  h = 1e-30;
\tJ = zeros(nX,nX,K);
\tq = set_parameters(p,names,values);
\t[<OUT>] = get_aeroelastic_terms_dual(q,X(1:ns,:));
\tE = zeros(nX,ns);  E(1:ns,1:ns) = 1i*h*eye(ns);
\tR = state_derivative(q,repelem(X,1,ns) + repmat(E,1,K),<OUT>);
\tJ(:,1:ns,:) = reshape(imag(R)/h,nX,ns,K);
\t[<OUT>] = get_aeroelastic_terms(q,X(1:ns,:)); %#ok<ASGLU>
\tcol = @(v) reshape(v,N,1,K);                             % N x K -> column on every page
\tcv = col(c);  vxp = col(vx);  b2 = cv/2;
\tm = [0.165 0.335];  n = [0.0455 0.3];
\tI = repmat(eye(N),1,1,K);  O = zeros(N,N,K);
\tlag = (1 - col(V2)./reshape(a,1,1,K).^2).*vxp./b2;
\tda = [O O downwash_matrix(q,ez,Pm,Pn,u<EXTRA>)./vxp];           % d alpha / d(x1,x2,Gamma)
\tde = (1-sum(m))*da + [m(1)*n(1)*lag.*I m(2)*n(2)*lag.*I O];
\tdF = 0.5*reshape(rho,1,1,K).*col(V2).*cv.*col(ds).*col(cn).*de;
\tdM = (col(xle) - 0.25*cv).*dF;
\tdQ = pagemtimes(QF,dF) + pagemtimes(QM,dM);
\tJ(nz+1:ns,ns+1:end,:) = pagemtimes(S,constrained_solve(M,A,dQ,zeros(size(A,1),3*N,K)));
\tJ(ns+1:end,ns+1:end,:) = [da - [n(1)*lag.*I O O]; da - [O n(2)*lag.*I O]; col(cn).*vxp.^2/2.*de - [O O vxp./cv.*I]];
end
"""

MATLAB_DFDP = """function J = get_dFdP(p,X,names,values)
\t%GET_DFDP Derivative of get_dXdt with respect to the parameters names (central differences), n x numel(names) x size(X,2)
\tJ = zeros(size(X,1),numel(names),size(X,2));
\tfor i = 1:numel(names)
\t\th = 1e-5*max(1,abs(values(i,:)));
\t\tvp = values;  vp(i,:) = vp(i,:) + h;
\t\tvm = values;  vm(i,:) = vm(i,:) - h;
\t\tJ(:,i,:) = (get_dXdt(p,X,names,vp) - get_dXdt(p,X,names,vm))./(2*h);
\tend
end
"""

MATLAB_LOADS = """function s = get_strip_loads(p,X)
\t%GET_STRIP_LOADS Normal force, moment about the beam axis and angles of attack of the strips (one column per state)
\t[<OUT>] = get_aeroelastic_terms(p,X(1:2*<NZ>,:)); %#ok<ASGLU>
\tW = downwash_matrix(p,ez,Pm,Pn,u<EXTRA>);
\t[F,Mo,~,alpha,aeff,w] = lifting_line(W,X(2*<NZ>+1:end,:),vx,vz,V2,rate,c,xle,ds,cn,rho,a);
\ts = struct('F',F,'M',Mo,'alpha',alpha,'alpha_eff',aeff,'w',w,'c',c,'ds',ds,'P',Pm);
end
"""

MATLAB_ANIMATE = """function animate(p,t,X,file,speed,name)
\t%ANIMATE Film of the wing with its aerodynamic strips, written to file (.gif)
\t%  t, X: times and states (one column per time), e.g. a solution of ode15s or a periodic orbit of a continuation code
\t%  speed: seconds of motion per second of film (default 1; 0.1 shows a fast oscillation ten times slower);  name: title
\t%  Colour of the strips: effective angle of attack.  Parameters are those of p (see set_parameters).
\tif nargin < 5 || isempty(speed), speed = 1; end
\tif nargin < 6, name = ''; end
\tfps = 20;  K = max(2,round((t(end)-t(1))/speed*fps));  tf = t(1) + (0:K-1)/K*(t(end)-t(1));   % last frame precedes the first one of the next loop
\t[tu,k] = unique(t(:));  X = interp1(tu,X(:,k).',tf).';
\t[LE,TE,EA] = get_mesh(p,X);  s = get_strip_loads(p,X);  val = rad2deg(s.alpha_eff);
\t[L0,T0] = get_mesh(p,zeros(size(X,1),1));
\tflow = p.u_v(:);  up = -p.g_v(:);  up = up - (up'*flow)*flow;                              % upright picture
\tif norm(up) < 1e-6, up = [0;0;1]; end
\tup = up/norm(up);  R = [flow, cross(up,flow), up]';
\tLE = pagemtimes(R,LE);  TE = pagemtimes(R,TE);  EA = pagemtimes(R,EA);  L0 = R*L0;  T0 = R*T0;
\thalves = <HALVES>;  hinges = <HINGES>;  n = size(LE,2);  faces = zeros(0,4);
\tfor h = halves, j = h{1}(1:end-1)';  faces = [faces; j j+1 n+j+1 n+j]; end %#ok<AGROW>
\tP = [reshape(LE,3,[]) reshape(TE,3,[])];  P = [P L0 T0];  lo = min(P,[],2);  hi = max(P,[],2);  len = max(hi-lo);  wake = 0.25*len;
\thi(1) = hi(1) + wake;  m = (lo+hi)/2;  d = 1.04*max((hi-lo)/2,0.12*len);  lim = ceil(max(abs(val(:))));
\tf = figure('Visible','off','Color','w','Position',[100 100 700 600]);  closing = onCleanup(@() close(f));
\tax = axes(f,'Position',[0.02 0.14 0.96 0.78]);  hold(ax,'on')
\tfor h = halves, i = h{1};  l0 = [L0(:,i) T0(:,fliplr(i)) L0(:,i(1))];  h0 = plot3(ax,l0(1,:),l0(2,:),l0(3,:),'--','Color',0.55*[1 1 1]); end
\tw = plot3(ax,NaN,NaN,NaN,'-','Color',0.83*[1 1 1]);
\tstrips = patch(ax,'Vertices',[LE(:,:,1) TE(:,:,1)]','Faces',faces,'FaceVertexCData',val(:,1),'FaceColor','flat','EdgeColor',0.75*[1 1 1]);
\tfor i = numel(halves):-1:1, beam(i) = plot3(ax,NaN,NaN,NaN,'k-','LineWidth',2.5); end
\thinge = gobjects(1,0);  for i = numel(hinges):-1:1, hinge(i) = plot3(ax,NaN,NaN,NaN,'-','Color',[0.95 0.65 0],'LineWidth',3); end
\tc = interp1(linspace(-1,1,7),[15 74 150; 51 140 237; 157 200 247; 239 239 239; 245 176 168; 235 98 99; 163 32 31]/255,linspace(-1,1,128));
\tcolormap(ax,c);  clim(ax,[-lim lim]);  cb = colorbar(ax,'southoutside');  cb.Label.String = 'effective angle of attack [deg]';
\taxis(ax,'equal','off');  axis(ax,[m-d m+d]');  view(ax,35,18);  ax.SortMethod = 'childorder';
\ttitle(ax,name,'FontWeight','normal','Visible','on')
\tkeys = [beam(1) hinge(1:min(1,end)) h0];  words = {'beam axis','hinge line','undeformed'};
\tif isempty(hinge), words(2) = []; end
\tlegend(ax,keys,words,'Box','off','Location','northeast')
\tfor k = 1:K
\t\tset(strips,'Vertices',[LE(:,:,k) TE(:,:,k)]','FaceVertexCData',val(:,k))
\t\tq = cat(3,TE(:,:,k),TE(:,:,k)+[wake;0;0],nan(3,n));  q = reshape(permute(q,[1 3 2]),3,[]);
\t\tset(w,'XData',q(1,:),'YData',q(2,:),'ZData',q(3,:))
\t\tfor i = 1:numel(halves), e = EA(:,halves{i},k);  set(beam(i),'XData',e(1,:),'YData',e(2,:),'ZData',e(3,:)); end
\t\tfor i = 1:numel(hinges), e = [LE(:,hinges(i),k) TE(:,hinges(i),k)];  set(hinge(i),'XData',e(1,:),'YData',e(2,:),'ZData',e(3,:)); end
\t\t[A,map] = rgb2ind(print(f,'-RGBImage','-r80'),128);
\t\tif k == 1
\t\t\timwrite(A,map,file,'gif','LoopCount',Inf,'DelayTime',1/fps)
\t\telse
\t\t\timwrite(A,map,file,'gif','WriteMode','append','DelayTime',1/fps)
\t\tend
\tend
end
"""


# ====================================================================== models
def wing_lifting_line(system, n_strips=10, image=True, induced=True, side=1):
    """Lifting line of a single clamped wing ``bodies[0]`` along ``y``; chords ``c_root, c_tip``."""
    p, wing = system.p, system.bodies[0]
    c0, c1 = _symbol(p, "c_root", 1.0, "root chord"), _symbol(p, "c_tip", 1.0, "tip chord")
    seg = Segment(wing, sp.eye(3), np.linspace(0, 1, n_strips + 1), _symbol(p, f"L_{wing.params}", 1.0), c0, c1)
    return LiftingLine(system, [(side, [seg])], image=image, induced=induced)


def graded_strips(n_wing, n_tip, ratio, taper=0.5):
    """Strip boundaries of inner wing and wingtip whose widths vary linearly on each of them and are continuous across the hinge.

    ratio : length of the wingtip over that of the inner wing.  taper : width of the outermost strip over that at the hinge.
    """
    w_h = 2 * ratio / (n_tip * (1 + taper))
    widths = lambda n, a, b: a + (b - a) * (np.arange(n) + 0.5) / n
    wing, tip = widths(n_wing, 2 / n_wing - w_h, w_h), widths(n_tip, w_h, taper * w_h)
    if wing.min() <= 0:
        raise ValueError("too few strips on the wingtip")
    return tuple(np.concatenate([[0.0], np.cumsum(w) / w.sum()]) for w in (wing, tip))


def ffwt_aeroelastic(n_wing=8, n_tip=4, induced=True, sides=("R",), bound=False, n_connector=1, **kw):
    """:func:`ffwt_system` with minimal states and the lifting line; keyword arguments as there.

    Additional parameters: chords ``c_root, c_hinge, c_tip`` (streamwise, linear in between), span ``L_f`` of the wingtip along its axis and
    those of :class:`LiftingLine`.  One side: the wall/symmetry plane ``y = 0`` is modelled by images; two sides: both half wings
    interact and may move independently.  ``n_wing, n_tip``: number of equal strips, or the span fractions ``0 ... 1`` of the strip
    boundaries.  Jumps of the strip width across the hinge cost accuracy: use :func:`graded_strips`.  ``bound``: see :class:`LiftingLine`; advisable for swept or raked wings.
    A ``connector`` carries ``n_connector`` strips with the root chord, as wide as the first ones of the wing if possible.
    """
    s = ffwt_system(sides=sides, minimal=True, **kw)
    p = s.p
    cr, ch, ct = (_symbol(p, n, v, c) for n, v, c in (("c_root", 0.15, "root chord"), ("c_hinge", 0.12, "chord at the hinge"), ("c_tip", 0.1, "tip chord")))
    Lf = _symbol(p, "L_f", 0.3, "wingtip length along its axis")
    body = {b.name: b for b in s.bodies}
    joint = {j.name: j for j in s.joints}
    boundaries = lambda n: np.linspace(0, 1, n + 1) if np.ndim(n) == 0 else np.asarray(n, dtype=float)
    surfaces = []
    center = [Segment(body["fuselage"], sp.eye(3), np.linspace(0, 1, n_connector + 1), p.L_c, cr, cr, start=-p.L_c / 2)] if kw.get("connector") else []
    for side in sides:
        sgn = 1 if side == "R" else -1
        flip = sp.eye(3) if sgn == 1 else sp.diag(-1, -1, 1)
        hinge = joint[side] if joint[side].kind == "revolute" else None
        surfaces.append((sgn, center + [
            Segment(body[f"wing_{side}"], _Rz(sgn * p.Sweep_w) * flip, boundaries(n_wing), p.L_w, cr, ch, hinge),
            Segment(body[f"fwt_{side}"], _Rz(sgn * p.Sweep_f) * flip, boundaries(n_tip), Lf, ch, ct)]))
    return AeroelasticSystem(s, LiftingLine(s, surfaces, image=len(sides) == 1, induced=induced, bound=bound))
