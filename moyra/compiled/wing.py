"""An :class:`~moyra.multibody.aero.AeroelasticSystem` as JAX functions of ``X`` and one parameter vector ``P``.

The structural matrices and the strip kinematics are the closed-form expressions of the model, evaluated with JAX; lifting line and constrained accelerations are
written out for a single state.  ``P`` holds the scalar parameters in the order of the MATLAB class, then the damping matrix ``C_s`` by columns.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

import moyra as ma
from moyra.multibody.aero import M_I, N_I, PHI_0


class CompiledWing:
    """``X' = F(X, P)`` with exact derivatives, see :meth:`rhs`, :meth:`jacobian`, :meth:`parameter_derivative`."""

    def __init__(self, ae):
        self.ae, s = ae, ae.system
        outs = {**ae._structure, **ae.aero.outputs}
        lib = dict(sin=jnp.sin, cos=jnp.cos, tan=jnp.tan, sqrt=jnp.sqrt, atan2=jnp.arctan2)
        self._fun, shapes = s.straight_line(list(outs.values()), lib)
        self._names = list(zip(outs, shapes))
        self.n, self.nz, self.N = ae.nX, ae.nz, ae.aero.N
        # layout of P: properties of the MATLAB class
        self.parameters = {}
        for name, obj in vars(ae.p).items():
            if isinstance(obj, ma.ModelVector):
                self.parameters[name] = np.array([float(v) for v in obj.value])
            elif isinstance(obj, ma.ModelSymbol):
                self.parameters[name] = np.array(float(obj.value))
        self.n_scalar = sum(v.size for v in self.parameters.values())
        assert self.n_scalar == len(s._parameters())
        self.parameters["C_s"] = np.array(ae.C_s)

    def vector(self, **over):
        bad = set(over) - set(self.parameters)
        if bad:
            raise KeyError(f"unknown parameters {sorted(bad)}")
        return np.concatenate([np.broadcast_to(over.get(k, v), v.shape).ravel(order="F") for k, v in self.parameters.items()]).astype(float)

    # ------------------------------------------------------------------ parts
    def terms(self, zz, P):
        k = {}
        P = self.ae.system.apply_links([P[i] for i in range(self.n_scalar)], jnp)
        for (name, shape), v in zip(self._names, self._fun([zz[i] for i in range(2 * self.nz)], P)):
            a = jnp.stack([jnp.asarray(e, dtype=float) for e in v]).reshape(shape) if v else jnp.zeros(shape)
            k[name] = a if name in ("M", "A", "S", "QF", "QM", "ez", "Pm", "Pn", "Pc") else a[:, 0]
        return k

    def downwash(self, k):
        """Normal velocity at the quarter-chord points per unit bound circulation, ``(N, N)``; with bound vortices see :func:`~moyra.multibody.aero.bound_matrix`."""
        aero = self.ae.aero
        if not aero.induced:
            return jnp.zeros((self.N, self.N))
        e, u = k["ez"], k["u"]
        exu = jnp.stack([e[1] * u[2] - e[2] * u[1], e[2] * u[0] - e[0] * u[2], e[0] * u[1] - e[1] * u[0]])

        at = k["Pc"] if aero.bound else k["Pm"]

        def influence(P):
            r = [at[a][:, None] - P[a][None, :] for a in range(3)]
            d = jnp.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2)
            return sum(exu[a][:, None] * r[a] for a in range(3)) / (4 * np.pi * d * (d - sum(u[a] * r[a] for a in range(3))))

        A = influence(k["Pn"])
        if aero.image:
            A = A - influence([k["Pn"][0], -k["Pn"][1], k["Pn"][2]])
        W = u[0] * (A @ aero.D)
        if not aero.bound:
            return W

        def segment(a, b):
            r1, r2 = ([at[i][:, None] - q[i][None, :] for i in range(3)] for q in (a, b))
            d1, d2 = (jnp.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2) for r in (r1, r2))
            n = [r1[1] * r2[2] - r1[2] * r2[1], r1[2] * r2[0] - r1[0] * r2[2], r1[0] * r2[1] - r1[1] * r2[0]]
            return sum(e[i][:, None] * n[i] for i in range(3)) * (d1 + d2) / (4 * np.pi * d1 * d2 * (d1 * d2 + sum(r1[i] * r2[i] for i in range(3))))

        pick = [np.eye(k["Pn"].shape[1])[j] for j in aero.ends]
        a, b = ([S @ k["Pn"][i] for i in range(3)] for S in pick)
        W = W + segment(a, b) + np.eye(self.N) * (1 / (np.pi * k["c"]))[:, None]
        if aero.image:
            W = W + segment([b[0], -b[1], b[2]], [a[0], -a[1], a[2]])
        return W

    def strips(self, k, W, xa):
        """Forces and moments of the strips and the rates of the aerodynamic states."""
        N = self.N
        x1, x2, G = xa[:N], xa[N : 2 * N], xa[2 * N :]
        c, vx, V2 = k["c"], k["vx"], k["V2"]
        b, w = c / 2, W @ G
        alpha = jnp.arctan(k["vz"] / vx) + w / vx
        lag = (1.0 - V2 / k["a"] ** 2) * vx / b
        a_eff = PHI_0 * alpha + lag * (M_I[0] * N_I[0] * x1 + M_I[1] * N_I[1] * x2)
        red = b * k["rate"] / vx
        q = 0.5 * k["rho"] * V2 * c * k["ds"]
        F = q * (k["cn"] * a_eff + np.pi * red)
        M = -q * c * np.pi / 2 * red + (k["xle"] - 0.25 * c) * F
        return F, M, jnp.concatenate([alpha - lag * N_I[0] * x1, alpha - lag * N_I[1] * x2, k["cn"] * vx**2 / 2 * a_eff - vx / (2 * b) * G])

    def _force(self, k, W, X, P):
        """Generalised forces on the bodies and rates of the aerodynamic states."""
        ae, nz = self.ae, self.nz
        F, M, xd = self.strips(k, W, X[2 * nz :])
        C = P[self.n_scalar :].reshape(ae.C_s.shape[::-1]).T
        Q = k["Q"] - k["f"] + k["QF"] @ F + k["QM"] @ M
        pick = np.zeros((k["M"].shape[0], ae.iv.size))
        pick[ae.iv, np.arange(ae.iv.size)] = 1.0
        return Q - pick @ (C @ jnp.stack([X[nz + i] for i in ae.iz])), xd

    @staticmethod
    def _factorise(M, A):
        L = jnp.linalg.cholesky(M, symmetrize_input=False)
        if A.shape[0] == 0:
            return L, None, None
        V = solve_triangular(L, A.T, lower=True)
        return L, V, jnp.linalg.cholesky(V.T @ V, symmetrize_input=False)

    @staticmethod
    def _solve(fac, r1, r2):
        """``[M A^T; A 0] [a; lam] = [r1; r2]``."""
        L, V, LS = fac
        z = solve_triangular(L, r1, lower=True)
        if V is None:
            return solve_triangular(L, z, lower=True, trans=1), jnp.zeros_like(r2)
        lam = solve_triangular(LS, solve_triangular(LS, V.T @ z - r2, lower=True), lower=True, trans=1)
        return solve_triangular(L, z - V @ lam, lower=True, trans=1), lam

    def reference(self, states, names):
        """``F``, ``dF/dX`` and ``dF/d(names)`` for states in columns from the NumPy model: complex steps, and differences of eighth order for the parameters."""
        ae, X = self.ae, np.asarray(states, dtype=float)
        c = {1: 4 / 5, 2: -1 / 5, 3: 4 / 105, 4: -1 / 280}
        G = []
        for n in names:
            v = float(self.parameters[n])
            h = 1e-2 * max(1.0, abs(v))  # truncation about h^8; a smaller step only adds round-off
            G.append(sum(w / h * (ae.rhs(X, **{n: v + k * h}) - ae.rhs(X, **{n: v - k * h})) for k, w in c.items()))
        return ae.rhs(X), np.stack([ae.jacobian(x) for x in X.T], 2), np.stack(G, 1)

    # ------------------------------------------------------------------ results
    def rhs(self, X, P):
        nz = self.nz
        k = self.terms(X[: 2 * nz], P)
        Q, xd = self._force(k, self.downwash(k), X, P)
        acc, _ = self._solve(self._factorise(k["M"], k["A"]), Q, k["b"])
        return jnp.concatenate([X[nz : 2 * nz], k["S"] @ acc + k["s0"], xd])

    def jacobian(self, X, P):
        """``dF/dX``, exact.  Structural states: residuals of the linear equations at the known solution; aerodynamic states: the geometry stays fixed."""
        nz, n = self.nz, self.n
        k = self.terms(X[: 2 * nz], P)
        W = self.downwash(k)
        Q, _ = self._force(k, W, X, P)
        fac = self._factorise(k["M"], k["A"])
        acc, lam = self._solve(fac, Q, k["b"])

        def structure(zz):
            q = self.terms(zz, P)
            Q, xd = self._force(q, self.downwash(q), jnp.concatenate([zz, X[2 * nz :]]), P)
            return Q - q["M"] @ acc - q["A"].T @ lam, q["b"] - q["A"] @ acc, q["S"] @ acc + q["s0"], xd

        r1, r2, dz, dxz = jax.jacfwd(structure)(X[: 2 * nz])
        dQa, dxa = jax.jacfwd(lambda xa: self._force(k, W, jnp.concatenate([X[: 2 * nz], xa]), P))(X[2 * nz :])
        dacc, _ = self._solve(fac, jnp.concatenate([r1, dQa], 1), jnp.concatenate([r2, jnp.zeros((r2.shape[0], n - 2 * nz))], 1))
        top = np.zeros((nz, n))
        top[:, nz : 2 * nz] = np.eye(nz)
        return jnp.concatenate([top, k["S"] @ dacc + jnp.concatenate([dz, jnp.zeros((nz, n - 2 * nz))], 1), jnp.concatenate([dxz, dxa], 1)])

    def parameter_derivative(self, X, P, dP):
        """``dF/dP dP`` for one direction ``dP``, exact."""
        return jax.jvp(lambda q: self.rhs(X, q), (P,), (dP,))[1]
