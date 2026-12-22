"""Symbolic, parametric equation set for an intrinsic-modal wing pair with hinged rigid tips.

This is the intrinsic-formulation counterpart of the ``RC_ROM2-2wings`` notebook: every physical
quantity is a moyra ``ModelSymbol``/``ModelVector``/``ModelMatrix`` so that the generated equations
(and MATLAB class) are parameter-driven, and the numbers are supplied at run time.

Layout (matches the ``U = [q; qd]`` convention of ``SymbolicModel._gen_octave``), ``n = sum_s (Nm_s + 1)``::

    q  = [ q2_R(Nm), q2_L(Nm), th_R, th_L ]       "position-like" states: modal forces and fold angles
    qd = [ q1_R(Nm), q1_L(Nm), thd_R, thd_L ]     quasi-velocities: modal velocities and fold rates

NOTE: ``qd`` is *not* ``d q / dt`` here.  The generated model is::

    M(q) qd_dot + f(q, qd) = Q                      (quasi-velocity equations, ``get_M``, ``get_f``, ``get_Q``)
    q_dot = get_kin(q, qd)                          (kinematic equations: ``[F2_R; F2_L; thd_R; thd_L]``)

so a driver integrates ``[q; qd]`` with ``q_dot = kin`` and ``qd_dot = M^-1 (Q - f)``.

Right wing: hinge axis ``a_R = (cos Lambda, sin Lambda, 0)`` and fold ``Rot(a_R, -th_R)`` (positive fold lifts the
tip for z-down axes, as in the notebook); left wing: ``a_L = (cos Lambda, -sin Lambda, 0)``, ``Rot(a_L, +th_L)``,
mirrored hinge position and centre of mass.  Hinge-node rotation / position enter gravity and the kinematic output
functions through the first-order mode maps ``Th_s`` (rotation vector per unit ``q2``, in the node frame) and ``Sx_s`` (position per unit
``q2``), orthonormalised with the Cayley map when ``exact_node_rotation=True``; ``Rn0_s`` is the rest-frame
rotation of the hinge node (identity when the node frame is the reference frame): ``R_n = Rn0 Cayley(Th q2)``.
"""

import numpy as np
import sympy as sym
import sympy.physics.mechanics as me
from sympy.abc import t

import moyra as ma
from moyra.helper_funcs import Wedge

from .attachment import HingedRigidBody, ad_matrix
from .model import lambdify_plain


def cayley(rot_vec):
    """Orthonormal rotation matrix from a rotation vector (Cayley/Gibbs map, ``g = phi/2``)."""
    g = sym.Matrix(rot_vec) / 2
    W = Wedge(g)
    return sym.eye(3) + 2 / (1 + (g.T * g)[0]) * (W + W * W)


def exp_map(rot_vec, order=4):
    """Rodrigues exponential map with the ``sinc``-type coefficients replaced by even power series (no 0/0).

    ``sin(x)/x = sum (-1)^k x^(2k)/(2k+1)!`` and ``(1-cos x)/x^2 = sum (-1)^k x^(2k)/(2k+2)!`` truncated after
    ``order`` terms (error < 1e-8 up to ``|phi| ~ 0.8`` rad for the default ``order = 4``); the matrix is then
    orthonormal to the same accuracy.  Polynomial in ``phi``: safe at ``phi = 0`` in generated MATLAB/C++.
    """
    phi = sym.Matrix(rot_vec)
    W = Wedge(phi)
    x2 = (phi.T * phi)[0]
    a = sum((-1) ** k * x2**k / sym.factorial(2 * k + 1) for k in range(order))
    b = sum((-1) ** k * x2**k / sym.factorial(2 * k + 2) for k in range(order))
    return sym.eye(3) + a * W + b * (W * W)


def attachment_block(Ad_inv, s, dAd, ds, Mb, PhiT, q1, thd, Wg):
    """Mass block and force vector of one hinged body in local ``nu = (q1, thd)`` (size ``Nm + 1``).

    ``PhiT`` is the (6 x Nm) transpose of the node velocity-mode slice.  Same algebra as the numeric engine.
    """
    Nm = PhiT.shape[1]
    n = Nm + 1
    nu = q1.col_join(sym.Matrix([thd]))
    J = sym.zeros(6, n)
    J[:, :Nm] = Ad_inv * PhiT
    J[:, Nm] = s
    dJ = sym.zeros(6, n)
    dJ[:, :Nm] = dAd * PhiT
    dJ[:, Nm] = ds
    V = J * nu
    Jdot_nu = (dJ * thd) * nu
    M = J.T * Mb * J
    h = J.T * (Wg + ad_matrix(V).T * (Mb * V) - Mb * Jdot_nu)
    return M, h, J, V


def values_from_body(body, node, side, eps=1e-6):
    """Parameter values of one wing side from an :class:`IntrinsicModalBody` (e.g. built from FENIAX data).

    Returns the dict accepted by :meth:`IntrinsicFFWTSymbolic.set_values`: ``Om, zeta, Phi, G1, G2`` and, when the
    body has a strain chain, the first-order node maps ``Rn0`` (rest rotation of ``node``), ``Th`` (rotation vector in
    the node frame per unit ``q2``), ``Sx`` (position per unit ``q2``) and the linearised wing-weight modal load
    ``eta0 + Dg q2`` (central differences of the exact chain, step ``eps``).  Also returns ``X_node`` (rest position).
    """
    Nm = body.num_modes
    v = {f"Om_{side}": body.omega, f"zeta_{side}": body.zeta, f"Phi_{side}": body.node_modes[node].T}
    if body.gamma1 is not None:
        v[f"G1_{side}"] = body.gamma1
    if body.gamma2 is not None:
        v[f"G2_{side}"] = body.gamma2
    X_node = None
    if body.chain is not None:
        ch = body.chain
        R0, r0 = ch.rotations_positions(np.zeros(Nm))
        Rn0, X_node = R0[:, :, node], r0[:, node]
        Th = np.zeros((3, Nm)); Sx = np.zeros((3, Nm)); Dg = np.zeros((Nm, Nm))
        eta = lambda q2: body.nodal_load_eta(ch.rotations(q2))
        for j in range(Nm):
            e = np.zeros(Nm); e[j] = eps
            Rp, rp = ch.rotations_positions(e)
            Rm, rm = ch.rotations_positions(-e)
            dR = Rn0.T @ (Rp[:, :, node] - Rm[:, :, node]) / (2 * eps)  # = [dphi]x for R = Rn0 (I + [phi]x)
            Th[:, j] = [dR[2, 1], dR[0, 2], dR[1, 0]]
            Sx[:, j] = (rp[:, node] - rm[:, node]) / (2 * eps)
            Dg[:, j] = (eta(e) - eta(-e)) / (2 * eps)
        v.update({f"Rn0_{side}": Rn0, f"Th_{side}": Th, f"Sx_{side}": Sx, f"eta0_{side}": eta(np.zeros(Nm)), f"Dg_{side}": Dg})
    return v, X_node


class IntrinsicFFWTSymbolic:
    """Build the parametric symbolic set for ``sides`` wings (default right + left), each with ``Nm`` modes.

    Parameters
    ----------
    Nm : modes per wing.
    nonlinear : include the FENIAX ``Gamma1``/``Gamma2`` couplings as parameter matrices ``G1_<s>_<i>``, ``G2_<s>_<i>``.
    wing_weight : include the linearised wing-weight modal load ``eta0_<s> + Dg_<s> q2``.
    exact_node_rotation : hinge-node rotation map: ``"exp"`` (default: Rodrigues exponential map, series-safe at zero,
        matches the FENIAX frame chain for rotations about a fixed axis), ``True``/``"cayley"`` (orthonormal Cayley, angle
        error O(phi^3)) or ``False``/``"linear"`` (``I + [Th q2]x``).
    """

    def __init__(self, Nm=6, sides=("R", "L"), nonlinear=True, wing_weight=True, exact_node_rotation="exp", verbose=True):
        self.Nm = Nm
        self.sides = tuple(sides)
        self.nonlinear = nonlinear
        self.wing_weight = wing_weight
        self.exact_node_rotation = exact_node_rotation
        self.ns = len(self.sides)
        self.n = self.ns * (Nm + 1)
        self.p = ma.DynamicModelParameters(self.n)
        self._create_parameters()
        self._map_states()
        self._build_equations(verbose)

    # ------------------------------------------------------------------ parameters
    def _vec(self, name, length, **kw):
        v = ma.ModelVector(value=[0] * length, length=length, string=name, **kw)
        setattr(self.p, name, v)
        return sym.Matrix(v.tolist())  # plain Matrix for algebra (the symbols are the registered model symbols)

    def _mat(self, name, rows, cols):
        m = ma.ModelMatrix(size=(rows, cols), string=name, real=True)
        setattr(self.p, name, m)
        return sym.Matrix(m.tolist())  # plain Matrix for algebra (ModelMatrix arithmetic breaks on recent sympy)

    def _create_parameters(self):
        p, Nm = self.p, self.Nm
        p.DoFs = ma.ModelSymbol(value=self.n, string="DoFs")
        p.g = ma.ModelSymbol(value=9.81, string="g")
        p.g_v = ma.ModelVector(value=[0, 0, -1], length=3, string="g_v")
        p.Lambda = ma.ModelSymbol(value=0.3, string="Lambda")
        p.X_h = ma.ModelVector(value=[0, 1, 0], length=3, string="X_h")
        p.k_h = ma.ModelSymbol(value=0, string="k_h")
        p.d_h = ma.ModelSymbol(value=0, string="d_h")
        p.m_f = ma.ModelSymbol(value=0, string="m_f")
        p.I_f = ma.ModelVector(value=[0] * 6, length=6, string="I_f")  # Ixx Iyy Izz Ixy Ixz Iyz about the c.o.m.
        p.X_f = ma.ModelVector(value=[1, 1, 0], length=3, string="X_f")  # c.o.m. relative to the hinge (right side)
        self.par = {}
        for s in self.sides:
            self.par[s] = dict(
                Om=self._vec(f"Om_{s}", Nm),
                zeta=self._vec(f"zeta_{s}", Nm),
                Phi=self._mat(f"Phi_{s}", 6, Nm),
                Th=self._mat(f"Th_{s}", 3, Nm),
                Sx=self._mat(f"Sx_{s}", 3, Nm),
                Rn0=self._mat(f"Rn0_{s}", 3, 3),
            )
            getattr(self.p, f"Rn0_{s}").value = np.eye(3).tolist()  # node frame aligned with the reference axes by default
            if self.nonlinear:
                self.par[s]["G1"] = [self._mat(f"G1_{s}_{i}", Nm, Nm) for i in range(Nm)]
                self.par[s]["G2"] = [self._mat(f"G2_{s}_{i}", Nm, Nm) for i in range(Nm)]
            if self.wing_weight:
                self.par[s]["eta0"] = self._vec(f"eta0_{s}", Nm)
                self.par[s]["Dg"] = self._mat(f"Dg_{s}", Nm, Nm)

    # ------------------------------------------------------------------ state mapping
    def _map_states(self):
        p, Nm, ns = self.p, self.Nm, self.ns
        self.q1, self.q2, self.th, self.thd = {}, {}, {}, {}
        for k, s in enumerate(self.sides):
            self.q2[s] = sym.Matrix([p.q[k * Nm + j] for j in range(Nm)])
            self.q1[s] = sym.Matrix([p.qd[k * Nm + j] for j in range(Nm)])
            self.th[s] = p.q[ns * Nm + k]
            self.thd[s] = p.qd[ns * Nm + k]
        self.idx = {s: [k * Nm + j for j in range(Nm)] + [ns * Nm + k] for k, s in enumerate(self.sides)}

    # ------------------------------------------------------------------ side geometry helpers
    def _hinge_data(self, s):
        p = self.p
        if s == "R":
            axis, sign, mir = [sym.cos(p.Lambda), sym.sin(p.Lambda), 0], -1, sym.diag(1, 1, 1)
        else:
            axis, sign, mir = [sym.cos(p.Lambda), -sym.sin(p.Lambda), 0], +1, sym.diag(1, -1, 1)
        Xf = mir * sym.Matrix(p.X_f.tolist())
        Xh = mir * sym.Matrix(p.X_h.tolist())
        return axis, sign, Xf, Xh

    def _inertia(self):
        I = self.p.I_f.tolist()
        I = [e[0] for e in I]
        return sym.Matrix([[I[0], I[3], I[4]], [I[3], I[1], I[5]], [I[4], I[5], I[2]]])

    def node_R(self, s):
        Th = self.par[s]["Th"] * self.q2[s]
        mode = self.exact_node_rotation
        mode = "cayley" if mode is True else ("linear" if mode is False else mode)
        R = {"cayley": cayley, "exp": exp_map, "linear": lambda v: sym.eye(3) + Wedge(v)}[mode](Th)
        return self.par[s]["Rn0"] * R

    def node_pos(self, s):
        _, _, _, Xh = self._hinge_data(s)
        return Xh + self.par[s]["Sx"] * self.q2[s]

    def _wing_force(self, s):
        P, q1, q2, Nm = self.par[s], self.q1[s], self.q2[s], self.Nm
        F1 = sym.Matrix([P["Om"][i] * q2[i] - 2 * P["zeta"][i] * P["Om"][i] * q1[i] for i in range(Nm)])
        F2 = sym.Matrix([-P["Om"][i] * q1[i] for i in range(Nm)])
        if self.nonlinear:
            for i in range(Nm):
                F1[i] -= (q1.T * P["G1"][i] * q1)[0] + (q2.T * P["G2"][i] * q2)[0]
            for j in range(Nm):
                F2 += q1[j] * (P["G2"][j] * q2)  # F2_i = sum_j q1_j sum_k Gamma2[j,i,k] q2_k  (G2_j[i,k] = Gamma2[j,i,k])
        if self.wing_weight:
            F1 += P["eta0"] + P["Dg"] * q2
        return F1, F2

    # ------------------------------------------------------------------ equations
    def _build_equations(self, verbose):
        p, Nm, n = self.p, self.Nm, self.n
        M = sym.zeros(n)
        h = sym.zeros(n, 1)
        kin = sym.zeros(n, 1)
        self.side = {}
        gv = sym.Matrix([e[0] * p.g for e in p.g_v.tolist()])
        for k, s in enumerate(self.sides):
            if verbose:
                print(f"Generating EoM for side {s}")
            axis, sign, Xf, Xh = self._hinge_data(s)
            th, thd, q1, q2 = self.th[s], self.thd[s], self.q1[s], self.q2[s]
            att = HingedRigidBody(None, axis, p.m_f, self._inertia(), com=list(Xf), sign=sign)
            th_loc = sym.Symbol("th_loc")
            Ad_inv, sj, dAd, ds, A_nf, Mb = att.blocks(th_loc)
            sub = {th_loc: th}
            Ad_inv, sj, dAd, ds, A_nf = (e.subs(sub) for e in (Ad_inv, sj, dAd, ds, A_nf))
            # derivative blocks: d/dth evaluated symbolically in th_loc then substituted (done above)
            R_n = self.node_R(s)
            R_f = R_n * A_nf
            Wg = Mb * (R_f.T * gv).col_join(sym.zeros(3, 1))
            Mloc, hloc, J, V = attachment_block(Ad_inv, sj, dAd, ds, Mb, self.par[s]["Phi"], q1, thd, Wg)
            F1, F2 = self._wing_force(s)
            hloc = hloc.copy()
            hloc[:Nm, :] += F1
            hloc[Nm] += -p.k_h * th - p.d_h * thd
            Mloc = Mloc.copy()
            for i in range(Nm):
                Mloc[i, i] += 1
            idx = self.idx[s]
            for a, ia in enumerate(idx):
                h[ia] += hloc[a]
                for b, ib in enumerate(idx):
                    M[ia, ib] += Mloc[a, b]
            for j in range(Nm):
                kin[idx[j]] = F2[j]
            kin[idx[Nm]] = thd
            self.side[s] = dict(J=J, V=V, A_nf=A_nf, R_n=R_n, R_f=R_f, Xf=Xf, Xh=Xh, Mb=Mb, axis=axis, sign=sign)
        self.M, self.h, self.kin = M, h, kin
        nu = sym.Matrix([p.qd[i] for i in range(n)])
        self.f = -h
        self.T = sym.Rational(1, 2) * (nu.T * M * nu)[0]
        # strain energy 1/2 q2^T q2 + hinge spring (gravity potential not represented in the quasi-velocity form)
        q2_all = sym.Matrix([p.q[i] for i in range(self.ns * Nm)])
        self.U = sym.Rational(1, 2) * (q2_all.T * q2_all)[0] + sym.Rational(1, 2) * p.k_h * sum(self.th[s] ** 2 for s in self.sides)
        self.sm = ma.SymbolicModel(p.q, M, self.f, self.T, self.U, None, None)
        self._build_functions()

    # ------------------------------------------------------------------ MATLAB helper functions (as in the notebook)
    def _build_functions(self):
        p, n = self.p, self.n
        Xi = ma.VarVector("Xi", 3, 1)
        W = ma.VarVector("W", 6, 1)
        self.Xi, self.W = Xi, W
        funcs = [("get_kin", self.kin), ("get_body_A", sym.eye(3))]
        for s in self.sides:
            d = self.side[s]
            R_f, R_n, Xf = d["R_f"], d["R_n"], d["Xf"]
            Xi_m = sym.Matrix(Xi)
            V = d["V"]
            r_rel = Xi_m - Xf
            V_pt = V[:3, :] + Wedge(V[3:, :]) * r_rel  # velocity of point Xi, FWT body axes
            pos_h = self.node_pos(s)
            idx = self.idx[s]
            A_rot = d["A_nf"]
            funcs += [
                (f"get_fwt_V_b_{s}", V_pt),
                (f"get_fwt_V_global_{s}", R_f * V_pt),
                (f"get_pos_global2fwt_{s}", A_rot.T * R_n.T * (sym.Matrix(Xi) - pos_h)),
                (f"get_pos_fwt2global_{s}", pos_h + R_n * A_rot * Xi_m),
                (f"get_fwt_A_{s}", R_f),
                (f"get_hda_{s}", (self.par[s]["Th"] * self.q2[s])[0]),
                (f"get_fold_{s}", self.th[s]),
                (f"get_fold_dt_{s}", self.thd[s]),
                (f"get_fwt_normal_{s}", R_f * sym.Matrix([0, 0, -1])),
            ]
            # generalised force of an arbitrary wrench W (FWT axes, at point Xi) on the quasi-velocity coordinates
            Wm = sym.Matrix(W)
            Fm = Wm[:3, :]
            Wc = Fm.col_join(Wm[3:, :] + Wedge(r_rel) * Fm)
            Qloc = d["J"].T * Wc
            Qfull = sym.zeros(n, 1)
            for a, ia in enumerate(idx):
                Qfull[ia] = Qloc[a]
            funcs.append((f"get_fwt_Q_{s}", Qfull))
        self.funcs = funcs

    # ------------------------------------------------------------------ numeric values / verification helpers
    def set_values(self, **vals):
        """Assign numeric defaults to the parameter objects (used by the MATLAB class export).

        Keys: global ``g, g_v, Lambda, X_h, k_h, d_h, m_f, I_f, X_f`` and per-side ``Om_R, Phi_R, G1_R (Nm,Nm,Nm), ...``.
        """
        for k, v in vals.items():
            if k.startswith(("G1_", "G2_")) and k.count("_") == 1:
                s = k.split("_")[1]
                key = k.split("_")[0]
                arr = np.asarray(v, dtype=float)
                for i in range(self.Nm):
                    getattr(self.p, f"{key}_{s}_{i}").value = arr[i].tolist()  # registered ModelMatrix objects
                continue
            obj = getattr(self.p, k)
            arr = np.asarray(v, dtype=float)
            if isinstance(obj, ma.ModelMatrix):
                obj.value = arr.tolist()
            elif isinstance(obj, ma.ModelVector):
                obj.value = arr.reshape(-1).tolist()
            else:
                obj.value = float(arr)

    def substitutions(self):
        """Dictionary parameter symbol -> current numeric value."""
        sub = {}
        for name, obj in vars(self.p).items():
            if isinstance(obj, ma.ModelMatrix):
                v = np.asarray(obj.value, dtype=float).reshape(obj.shape)
                for i in range(obj.shape[0]):
                    for j in range(obj.shape[1]):
                        sub[obj[i, j]] = v[i, j]
            elif isinstance(obj, ma.ModelVector):
                for i, e in enumerate(obj):
                    sub[e] = float(obj.value[i])
            elif isinstance(obj, ma.ModelSymbol):
                sub[obj] = float(obj.value)
        return sub

    def numeric_rhs(self):
        """Callable ``rhs(t, U)`` on ``U = [q; qd]`` from the symbolic set and the current parameter values."""
        n = self.n
        sub = self.substitutions()
        Us = sym.symbols(f"u_0:{2 * n}")
        rep = {**{self.p.qd[i]: Us[n + i] for i in range(n)}, **{self.p.q[i]: Us[i] for i in range(n)}}

        rep_all = {**{sym.Symbol if False else k: float(v) for k, v in sub.items()},
                   **{self.p.qd[i]: Us[n + i] for i in range(n)}, **{self.p.q[i]: Us[i] for i in range(n)}}

        def prep(expr):
            # xreplace is structural (fast); .subs on these expressions takes minutes
            return sym.Matrix(expr).xreplace(rep_all)

        # one lambdified function with common-subexpression elimination for M, f and kin
        fall = lambdify_plain(Us, [prep(self.M), prep(self.f), prep(self.kin)], cse=True)

        def rhs(tt, U):
            U = np.asarray(U, dtype=float)
            M, f, kin = fall(*U)
            M = np.array(M, dtype=float)
            f = np.array(f, dtype=float).reshape(-1)
            kin = np.array(kin, dtype=float).reshape(-1)
            return np.concatenate([kin, np.linalg.solve(M, -f)])

        return rhs

    def export_matlab(self, base_dir, class_name, base_class=None):
        """Write the MATLAB class (``get_M``, ``get_f``, ``get_Q``, ``get_KE``, ``get_PE``, helper functions, parameters)."""
        self.sm.to_matlab_class(self.p, base_dir, class_name, base_class, additional_funcs=self.funcs)
