"""Intrinsic-modal flexible body (FENIAX formulation), clamped base.

The body is described, as in FENIAX, by mass-orthonormal *velocity* modes
``phi1`` (``x1(s) = sum_j phi1_j(s) q1_j``, components ``[v, w]`` in the local
material frame) with the modal states

``q1`` modal velocities, ``q2`` modal internal forces.

Without external loading the modal equations are (Hodges' intrinsic beam
equations, Galerkin projected; FENIAX ``dq_common.f_12``)::

    dq1_i/dt =  Omega_i q2_i - Gamma1^{ijk} q1_j q1_k - Gamma2^{ijk} q2_j q2_k + eta_i
    dq2_i/dt = -Omega_i q1_i + Gamma2^{jik} q1_j q2_k

Only the data needed by MOYRA is stored: the natural frequencies, the (optional)
coupling tensors, and the 6-component velocity-mode slices at the nodes where
rigid bodies are attached.
"""

import json

import numpy as np
import sympy as sym

from .chain import StrainChain


class IntrinsicModalBody:
    """Clamped intrinsic-modal body.

    Parameters
    ----------
    omega : (Nm,) array
        Natural frequencies [rad/s].
    gamma1, gamma2 : (Nm, Nm, Nm) arrays, optional
        FENIAX coupling tensors ``Gamma1[i, j, k]``, ``Gamma2[i, j, k]``.
        ``None`` means no nonlinear coupling (linear modal wing).
    node_modes : dict ``{node: (Nm, 6) array}``
        Velocity-mode slice ``phi1[:, :, node]`` at each attachment node
        (translation in columns 0-2, rotation in columns 3-5, local frame).
    chain : :class:`~moyra.intrinsic.chain.StrainChain`, optional
        Strain-integrated node frames/positions (needed for gravity and for the exact node rotation).
    phi1l : (Nm, 6, Nn), optional
        Velocity modes at *all* nodes (needed to project nodal loads such as the wing weight).
    nodal_force : (6, Nn), optional
        Dead nodal loads in the inertial frame (force, moment) -- e.g. FENIAX's ``force_gravity``.
    zeta : (Nm,) or float, optional
        Modal damping ratios; adds ``-2 zeta Omega q1`` to the modal force (mass-orthonormal modes).
    """

    def __init__(
        self,
        omega,
        gamma1=None,
        gamma2=None,
        node_modes=None,
        name="wing",
        chain=None,
        phi1l=None,
        nodal_force=None,
        zeta=0.0,
    ):
        self.omega = np.asarray(omega, dtype=float).reshape(-1)
        self.num_modes = len(self.omega)
        Nm = self.num_modes
        self.gamma1 = None if gamma1 is None else np.asarray(gamma1, dtype=float)
        self.gamma2 = None if gamma2 is None else np.asarray(gamma2, dtype=float)
        for g in (self.gamma1, self.gamma2):
            if g is not None and g.shape != (Nm, Nm, Nm):
                raise ValueError(f"coupling tensor must have shape {(Nm, Nm, Nm)}, got {g.shape}")
        self.node_modes = {}
        for k, v in (node_modes or {}).items():
            v = np.asarray(v, dtype=float)
            if v.shape != (Nm, 6):
                raise ValueError(f"node_modes[{k!r}] must have shape {(Nm, 6)}, got {v.shape}")
            self.node_modes[k] = v
        self.name = name
        self.chain = chain
        self.phi1l = None if phi1l is None else np.asarray(phi1l, dtype=float)
        self.nodal_force = None if nodal_force is None else np.asarray(nodal_force, dtype=float)
        self.zeta = np.broadcast_to(np.asarray(zeta, dtype=float), (Nm,)).copy()

    @classmethod
    def from_feniax_npz(cls, path, prefix="b0", nodes=None, zeta=0.0, num_modes=None, **kw):
        """Build from the arrays exported by ``tests/data/export_feniax_ffwt.py`` (FENIAX modes/couplings).

        ``nodes`` lists the attachment nodes whose velocity-mode slices are kept (default: last node);
        ``num_modes`` keeps only the first modes (mass-orthonormal sets stay orthonormal when truncated).
        """
        d = np.load(path)
        g = lambda k: d[f"{prefix}_{k}"]
        comp = json.loads(str(g("comp")))
        N = g("omega").shape[0] if num_modes is None else int(num_modes)
        phi1l = g("phi1l")[:N]
        Nn = phi1l.shape[2]
        nodes = [Nn - 1] if nodes is None else list(nodes)
        chain = StrainChain(g("psi2l")[:N], g("X_xdelta"), g("C0ab"), comp["nodes"], comp["father"])
        fg = g("force_gravity")
        return cls(
            omega=g("omega")[:N],
            gamma1=g("gamma1")[:N, :N, :N],
            gamma2=g("gamma2")[:N, :N, :N],
            node_modes={n: phi1l[:, :, n] for n in nodes},
            chain=chain,
            phi1l=phi1l,
            nodal_force=fg[-1],
            zeta=zeta,
            name=prefix,
            **kw,
        )

    # ------------------------------------------------------------------ numeric
    def wing_force(self, q1, q2):
        """Right-hand sides ``(F1, F2)`` of the modal equations (no external load)."""
        q1 = np.asarray(q1, dtype=float)
        q2 = np.asarray(q2, dtype=float)
        F1 = self.omega * q2 - 2.0 * self.zeta * self.omega * q1
        F2 = -self.omega * q1
        if self.gamma1 is not None:
            F1 = F1 - np.einsum("ijk,j,k->i", self.gamma1, q1, q1)
        if self.gamma2 is not None:
            F1 = F1 - np.einsum("ijk,j,k->i", self.gamma2, q2, q2)
            F2 = F2 + np.einsum("jik,j,k->i", self.gamma2, q1, q2)
        return F1, F2

    def nodal_load_eta(self, Rab):
        """Modal force of the dead nodal loads ``nodal_force`` (inertial frame) given node rotations ``Rab`` (3,3,Nn).

        ``eta_j = sum_n phi1l_j(n)^T blkdiag(R_n^T, R_n^T) f_n`` (FENIAX ``xloads.eta_pointdead_const``).
        """
        if self.nodal_force is None:
            return np.zeros(self.num_modes)
        if self.phi1l is None:
            raise ValueError("phi1l (all nodes) is required to project nodal loads")
        f = self.nodal_force
        f_loc = np.empty_like(f)
        for n in range(f.shape[1]):
            f_loc[:3, n] = Rab[:, :, n].T @ f[:3, n]
            f_loc[3:, n] = Rab[:, :, n].T @ f[3:, n]
        return np.einsum("jsn,sn->j", self.phi1l, f_loc)

    # ----------------------------------------------------------------- symbolic
    def wing_force_symbolic(self, q1, q2, tol=0.0):
        """Same as :meth:`wing_force` with sympy symbols; couplings below ``tol * max|Gamma|`` are dropped.

        Intended for small mode counts (the number of terms grows as ``Nm^3``);
        for larger bases use the numeric path of :class:`QuasiVelocityModel`.
        """
        Nm = self.num_modes
        F1 = sym.Matrix([self.omega[i] * q2[i] - 2 * self.zeta[i] * self.omega[i] * q1[i] for i in range(Nm)])
        F2 = sym.Matrix([-self.omega[i] * q1[i] for i in range(Nm)])

        def entries(g):
            thr = tol * np.abs(g).max() if tol > 0 else 0.0
            for i, j, k in zip(*np.nonzero(np.abs(g) > thr)):
                yield i, j, k, float(g[i, j, k])

        if self.gamma1 is not None:
            for i, j, k, v in entries(self.gamma1):
                F1[i] -= v * q1[j] * q1[k]
        if self.gamma2 is not None:
            for i, j, k, v in entries(self.gamma2):
                F1[i] -= v * q2[j] * q2[k]
                F2[j] += v * q1[i] * q2[k]  # Gamma2^{jik} q1_j q2_k -> output index i (renamed)
        return F1, F2
