"""A :class:`~moyra.multibody.system.MultibodySystem` as JAX functions ``F(y, P)`` with exact derivatives.

Same states, equations and quadrature as the NumPy classes, arranged for speed: the inertia forces are the accelerations of the Gauss points projected
on the coordinates (d'Alembert), so that no derivative of the mass matrix is needed, the mass matrices are factorised body by body, and
``A_dot u`` is an exact directional derivative.

The Jacobian does not differentiate the solution of the linear equations.  With ``K = [M A^T; A 0]`` and ``K s = r``, ``ds = K^-1 (dr - dK s)``:
the bracket is assembled body by body and joint by joint, and ``K`` has been factorised already.

The joint equations have to be independent (Cholesky factorisation instead of the pseudo-inverse of the NumPy class).  Loops can lose this in special positions,
e.g. when all legs of the flag lie on one line; there the result is NaN, and close to them the accuracy suffers.

Extensions for continuation codes, all inactive by default (parameters ``spin``, ``gamma``, ``alpha``, ``c_mat``):

* ``spin``: the ground turns with this rate about the vertical through the origin, and positions and orientations are described in the turning axes.
  The velocities ``u`` stay absolute.  A steady whirl is then an equilibrium.
* ``gamma``, ``alpha``: a violation of the joints decays with ``exp(-gamma t)`` (positions) and ``exp(-alpha t)`` (velocities).  The motion on the joints does
  not change, but the redundant states get the eigenvalues ``-gamma`` and ``-alpha`` instead of zero, and equilibria and cycles are isolated solutions.
* ``c_mat``: material damping, bending and twisting moments ``K (kappa + c_mat kappa_dot)``.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

from moyra.multibody.bodies import FloatingBeamBody, GroundBody, RigidBody

BEAM = ("L", "rho", "Ix", "Iy", "Iz", "EIx", "GJ", "EIz", "EI12")
vec = lambda *a: jnp.stack(a)


def cross(a, b):
    """Cross product along the first axis."""
    return vec(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def skew(a):
    return jnp.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def rotation(q):
    a, b, c, d = q
    return jnp.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (a * c + b * d)],
                      [2 * (a * d + b * c), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                      [2 * (b * d - a * c), 2 * (a * b + c * d), a * a - b * b - c * c + d * d]])


def quaternion_rate(q, w):
    return 0.5 * jnp.concatenate([-(w @ q[1:])[None], q[0] * w - cross(w, q[1:])])


# ====================================================================== bodies
class Ground:
    n_x = n_u = 0

    def anchor(self, x, d, r, at):
        return r, jnp.eye(3), None

    def velocity(self, geo, u):
        return jnp.zeros(3), jnp.zeros(3)


class Rigid:
    """``x``: quaternion.  The position of the origin is not a state.  It is known, and zero, if the body is ``pinned`` with its origin to that of the ground; for other
    bodies ``spin`` and the energy are not available."""

    n_x, n_u = 4, 6

    def __init__(self, body):
        self.defaults, self.pinned = dict(M6=np.array(body.M6)), False

    def inertia(self, x, d):
        return d["M6"]

    def forces(self, x, u, d, g, c_mat, acc=None):
        """``f - Q``, plus ``M acc`` if ``acc`` is given."""
        a = jnp.concatenate([cross(u[3:], u[:3]) - rotation(x).T @ g, jnp.zeros(3)])  # acceleration of the turning axes, weight
        mu = d["M6"] @ jnp.concatenate([jnp.zeros(3), u[3:]])
        a = a if acc is None else a + acc
        return d["M6"] @ a + jnp.concatenate([cross(u[3:], mu[:3]), cross(u[3:], mu[3:])])

    def kinematics(self, x, u):
        return quaternion_rate(x, u[3:])

    def carried(self, x, om):
        """Velocities ``u`` of the body when it turns with ``om`` about the origin."""
        return jnp.concatenate([jnp.zeros(3), rotation(x).T @ om])

    def times_inertia(self, x, d, a):
        return d["M6"] @ a

    def anchor(self, x, d, r, at):
        """Position and axes of an anchor, and the geometry needed by the three functions below."""
        R = rotation(x)
        return R @ r, R, (R, r)

    def matrices(self, geo):
        """Velocity and angular velocity per unit ``u``."""
        R, r = geo
        return jnp.hstack([R, -R @ skew(r)]), jnp.hstack([jnp.zeros((3, 3)), R])

    def velocity(self, geo, u):
        R, r = geo
        return R @ (u[:3] + cross(u[3:], r)), R @ u[3:]

    def reaction(self, geo, f, m):
        """Generalised force of a force ``f`` and a moment ``m`` at the anchor."""
        R, r = geo
        f, m = f @ R, m @ R
        return jnp.concatenate([f, cross(r, f) + m])

    def energy(self, x, u, d, g):
        M = d["M6"]
        centre = -jnp.array([M[2, 4], M[0, 5], M[1, 3]])  # m c, from the block -m c^ at the upper right
        return 0.5 * u @ M @ u, 0.0, -(rotation(x) @ centre) @ g


class Beam:
    """:class:`~moyra.multibody.bodies.FloatingBeamBody`: ``x = (r0, quaternion, q)``, ``u = (v0, w0, q_dot)``."""

    def __init__(self, body):
        b = body.beam
        self.nfam, self.nq, self.n_x, self.n_u = b.nfam, b.nq, body.n_x, body.n_u
        self.defaults = dict(zip(BEAM, (b.L, b.rho, *b.I_rot, b.Kmat[0, 0], b.Kmat[1, 1], b.Kmat[2, 2], b.Kmat[0, 2])))
        sets = np.cumsum([0, *b.nfam])
        fam = [slice(i, j) for i, j in zip(sets[:-1], sets[1:])]
        shape = lambda k, points: b.Bmat[k, fam[k]][:, points].T  # (points, functions of the angle k)
        inner = (b.n_s, b.n_g)
        self.fam = fam
        self.Bo = [shape(k, b.i_out) for k in range(3)]
        self.dBo = [b.L * b.dBmat[k, fam[k]][:, b.i_out].T for k in range(3)]
        self.Bi = [shape(k, b.i_in).reshape(*inner, -1) for k in range(2)]
        self.Bt = [shape(k, b.i_tip) for k in range(2)]
        self.BL = [shape(k, slice(b.i_L, b.i_L + 1)) for k in range(3)]
        self.wo, self.wi, self.wt = b.w_out / b.L, b.w_in / b.L, b.w_tip_in / b.L  # weights per unit length: L stays a parameter

    # ------------------------------------------------------------------ geometry
    def _axis(self, q, B, w, L, qd=None):
        """Positions ``p`` along the beam, ``P = dp/dq`` by family, and with ``qd`` also ``p_dot`` and ``p_ddot`` for constant ``q_dot``; leading axis: x, y, z."""
        th, ps = (B[k] @ q[self.fam[k]] for k in range(2))
        ct, st, cs, ss = jnp.cos(th), jnp.sin(th), jnp.cos(ps), jnp.sin(ps)
        wl = w * L
        total = lambda e: (e * wl).sum(-1)
        p = total(vec(ct * ss, ct * cs, st))
        d_th, d_ps = vec(-st * ss, -st * cs, ct), vec(ct * cs, -ct * ss)  # derivatives of the direction of the axis; the last one has no z component
        P_th = jnp.einsum("d...g,...gq->d...q", d_th * wl, B[0])
        P_ps = jnp.einsum("d...g,...gq->d...q", d_ps * wl, B[1])
        P_ps = jnp.concatenate([P_ps, jnp.zeros((1,) + P_ps.shape[1:])])
        P = jnp.concatenate([P_th, P_ps, jnp.zeros(P_th.shape[:-1] + (self.nfam[2],))], -1)
        if qd is None:
            return p, P
        a, b = (B[k] @ qd[self.fam[k]] for k in range(2))
        s, m = a * a + b * b, 2 * a * b
        pdd = total(vec(-s * ct * ss - m * st * cs, -s * ct * cs + m * st * ss, -a * a * st))
        return p, P, P @ qd, pdd

    @staticmethod
    def _section(a):
        """Rotation ``E`` of a section, ``(3, 3, ...)`` with the section axes in the columns, and cosines and sines of the three angles."""
        ct, cs, cp, st, ss, sp = *(jnp.cos(v) for v in a), *(jnp.sin(v) for v in a)
        E = vec(vec(cs * cp + st * ss * sp, ct * ss, cs * sp - st * ss * cp), vec(-ss * cp + st * cs * sp, ct * cs, -ss * sp - st * cs * cp),
                vec(-ct * sp, st, ct * cp))
        return E, (ct, cs, cp, st, ss, sp)

    def _rates(self, t, B):
        """``N`` with angular velocity ``N q_dot`` of the sections in section axes, ``(3, stations, nq)``; with ``dB/ds``: curvatures."""
        ct, _, cp, st, _, sp = (v[..., None] for v in t)
        o = jnp.zeros_like(B[0]), jnp.zeros_like(B[2])
        return vec(jnp.concatenate([cp * B[0], ct * sp * B[1], o[1]], -1), jnp.concatenate([o[0], -st * B[1], B[2]], -1),
                   jnp.concatenate([sp * B[0], -ct * cp * B[1], o[1]], -1))

    # ------------------------------------------------------------------ dynamics
    def inertia(self, x, d):
        q = x[7:]
        p, P = self._axis(q, self.Bi, self.wi, d["L"])
        E, t = self._section([self.Bo[k] @ q[self.fam[k]] for k in range(3)])
        Jt = self._translation(p, P)
        Jr = jnp.concatenate([jnp.zeros(P.shape[:-1] + (3,)), jnp.moveaxis(E, 0, -1), self._rates(t, self.Bo)], -1)
        w = self.wo * d["L"]
        I = vec(d["Ix"], d["Iy"], d["Iz"])
        flat = lambda J: J.reshape(-1, self.n_u)
        return flat(Jt).T @ flat((d["rho"] * w)[:, None] * Jt) + flat(Jr).T @ flat((I[:, None] * w)[:, :, None] * Jr)

    def times_inertia(self, x, d, a):
        """``M a`` without the matrix ``M``."""
        q = x[7:]
        p, P = self._axis(q, self.Bi, self.wi, d["L"])
        F = (d["rho"] * d["L"] * self.wo) * self._point_velocity(p, P, a)
        E, t = self._section([self.Bo[k] @ q[self.fam[k]] for k in range(3)])
        N = self._rates(t, self.Bo)
        T = (d["L"] * self.wo) * (vec(d["Ix"], d["Iy"], d["Iz"])[:, None] * (N @ a[6:] + jnp.einsum("ijs,i->js", E, a[3:6])))
        return jnp.concatenate([F.sum(1), cross(p, F).sum(1) + jnp.einsum("ijs,js->i", E, T), jnp.einsum("dsq,ds->q", P, F) + jnp.einsum("dsq,ds->q", N, T)])

    @staticmethod
    def _point_velocity(p, P, u):
        return u[:3, None] + cross(jnp.broadcast_to(u[3:6, None], p.shape), p) + P @ u[6:]

    @staticmethod
    def _translation(p, P):
        """Velocity of the points per unit ``u``, ``(3, points, 6 + nq)``."""
        o, e = jnp.zeros_like(p[0]), jnp.ones_like(p[0])
        rigid = vec(jnp.stack([e, o, o, o, p[2], -p[1]], -1), jnp.stack([o, e, o, -p[2], o, p[0]], -1), jnp.stack([o, o, e, p[1], -p[0], o], -1))
        return jnp.concatenate([rigid, P], -1)

    def _moments(self, a, da, t, d, c_mat, ad=None, dad=None):
        """Curvatures (twist in the middle), their derivatives with respect to the angles and the moments ``K (kappa + c_mat kappa_dot)``."""
        ct, _, cp, st, _, sp = t
        turn = lambda v: vec(v[1] * ct * sp + v[0] * cp, v[2] - v[1] * st, -v[1] * ct * cp + v[0] * sp)
        kap = turn(da)
        k_th = vec(-da[1] * st * sp, -da[1] * ct, da[1] * st * cp)
        k_ph = vec(da[1] * ct * cp - da[0] * sp, jnp.zeros_like(cp), da[1] * ct * sp + da[0] * cp)
        e = kap if ad is None else kap + c_mat * (k_th * ad[0] + k_ph * ad[2] + turn(dad))
        return kap, k_th, k_ph, vec(d["EIx"] * e[0] + d["EI12"] * e[2], d["GJ"] * e[1], d["EI12"] * e[0] + d["EIz"] * e[2])

    def forces(self, x, u, d, g, c_mat, acc=None):
        """``f - Q``, plus ``M acc`` if ``acc`` is given."""
        q, v0, w0, qd, L = x[7:], u[:3], u[3:6], u[6:], d["L"]
        gb = rotation(x[3:7]).T @ g
        col = lambda v: v[:, None]
        # translation: acceleration of the points minus gravity
        p, P, pd, pdd = self._axis(q, self.Bi, self.wi, L, qd)
        W = jnp.broadcast_to(col(w0), p.shape)
        A = cross(W, col(v0) + cross(W, p) + 2 * pd) + pdd - col(gb)
        if acc is not None:
            A = A + self._point_velocity(p, P, acc)
        F = (d["rho"] * L * self.wo) * A
        out = jnp.concatenate([F.sum(1), cross(p, F).sum(1), jnp.einsum("dsq,ds->q", P, F)])
        # rotation, in section axes
        a, da, ad = ([B[k] @ v[self.fam[k]] for k in range(3)] for B, v in ((self.Bo, q), (self.dBo, q / L), (self.Bo, qd)))
        E, t = self._section(a)
        ct, _, cp, st, _, sp = t
        N = self._rates(t, self.Bo)
        w_rel, w_root = N @ qd, jnp.einsum("ijs,i->js", E, w0)
        om = w_rel + w_root
        al = vec(ad[1] * (ct * cp * ad[2] - st * sp * ad[0]) - ad[0] * sp * ad[2], -ad[1] * ct * ad[0],
                 ad[1] * (st * cp * ad[0] + ct * sp * ad[2]) + ad[0] * cp * ad[2]) + cross(w_root, w_rel)
        if acc is not None:
            al = al + N @ acc[6:] + jnp.einsum("ijs,i->js", E, acc[3:6])
        I = col(vec(d["Ix"], d["Iy"], d["Iz"]))
        T = (L * self.wo) * (I * al + cross(om, I * om))
        # elastic moments
        dad = [self.dBo[k] @ (qd[self.fam[k]] / L) for k in range(3)]
        _, k_th, k_ph, m = self._moments(a, da, t, d, c_mat, ad, dad)
        m = (L * self.wo) * m
        el = [self.Bo[0].T @ (k_th * m).sum(0), jnp.zeros(self.nfam[1]), self.Bo[2].T @ (k_ph * m).sum(0)]
        elastic = jnp.concatenate(el) + jnp.einsum("dsq,ds->q", self._rates(t, self.dBo), m) / L
        return out + jnp.concatenate([jnp.zeros(3), jnp.einsum("ijs,js->i", E, T), jnp.einsum("dsq,ds->q", N, T) + elastic])

    def kinematics(self, x, u):
        return jnp.concatenate([rotation(x[3:7]) @ u[:3], quaternion_rate(x[3:7], u[3:6]), u[6:]])

    def carried(self, x, om):
        R = rotation(x[3:7])
        return jnp.concatenate([R.T @ cross(om, x[:3]), R.T @ om, jnp.zeros(self.nq)])

    def anchor(self, x, d, r, at):
        R0 = rotation(x[3:7])
        if at == "root":
            p, E, P, W = jnp.zeros(3), jnp.eye(3), jnp.zeros((3, self.nq)), jnp.zeros((3, self.nq))
        else:
            q = x[7:]
            p, P = self._axis(q, self.Bt, self.wt, d["L"])
            E, t = self._section([self.BL[k] @ q[self.fam[k]] for k in range(3)])
            E = E[..., 0]
            W = E @ self._rates(t, self.BL)[:, 0]
        Er = E @ r
        return x[:3] + R0 @ (p + Er), R0 @ E, (R0, p + Er, Er, P, W)

    def matrices(self, geo):
        R0, pr, Er, P, W = geo
        return R0 @ jnp.hstack([jnp.eye(3), -skew(pr), P - skew(Er) @ W]), R0 @ jnp.hstack([jnp.zeros((3, 3)), jnp.eye(3), W])

    def velocity(self, geo, u):
        R0, pr, Er, P, W = geo
        rel = W @ u[6:]
        return R0 @ (u[:3] + cross(u[3:6], pr) + P @ u[6:] + cross(rel, Er)), R0 @ (u[3:6] + rel)

    def reaction(self, geo, f, m):
        R0, pr, Er, P, W = geo
        f, m = f @ R0, m @ R0
        return jnp.concatenate([f, cross(pr, f) + m, f @ P + (cross(Er, f) + m) @ W])

    def energy(self, x, u, d, g):
        q, L = x[7:], d["L"]
        p = self._axis(q, self.Bi, self.wi, L)[0]
        a, da = ([B[k] @ v[self.fam[k]] for k in range(3)] for B, v in ((self.Bo, q), (self.dBo, q / L)))
        kap, _, _, m = self._moments(a, da, self._section(a)[1], d, 0.0)
        centre = x[:3] + rotation(x[3:7]) @ (p @ self.wo)
        return 0.5 * u @ self.inertia(x, d) @ u, 0.5 * L * (self.wo * (kap * m).sum(0)).sum(), -d["rho"] * L * centre @ g

    def position(self, x, d, s):
        """Points of the axis at the fractions ``s`` (constants) of the length, ``(3, len(s))``."""
        from moyra.beam.shapes import shape_set

        z, w = np.polynomial.legendre.leggauss(8)
        nodes = 0.5 * np.outer(s, z + 1.0)
        B = [np.moveaxis(shape_set(n, nodes, 1.0)[0], 0, -1).reshape(*nodes.shape, n) for n in self.nfam[:2]]
        return x[:3, None] + rotation(x[3:7]) @ self._axis(x[7:], B, 0.5 * np.outer(s, w), d["L"])[0]


# ====================================================================== system
class CompiledSystem:
    """``F(y, P)`` of a :class:`~moyra.multibody.system.MultibodySystem`, ``y = [x_bodies, theta_joints, u_bodies]``.

    y0 : state that satisfies the joints; the angles of clamps and hinges at rest are taken from it.
    parameters : ``{name: value}`` (scalars or arrays) of the parameters that stay free in the compiled functions, in addition to those of ``COMMON``.
    bind : ``bind(p) -> {name of a body or joint: {attribute: value}}``: data of the model from the parameters ``p``.  Attributes: ``L, rho, Ix, Iy, Iz, EIx, GJ,
        EIz, EI12`` of a beam, ``M6`` of a rigid body, ``rA, rB, stiffness, damping, theta0`` of a joint (ball joints: ``damping`` only).  Everything else is constant.
    """

    COMMON = dict(g_v=(0.0, 0.0, -9.81), spin=0.0, c_mat=0.0, alpha=0.0, gamma=0.0)
    COMMENT = dict(g_v="acceleration of gravity [m/s^2]", spin="turning rate of the ground about the vertical [rad/s]", c_mat="material damping, moments K*(kappa + c_mat*kappa_dot) [s]",
                   alpha="decay rate of velocity errors in the joints [1/s]", gamma="decay rate of position errors in the joints [1/s]")

    def __init__(self, system, y0, parameters=None, bind=None, comments=None):
        self.system, self.bind = system, bind or (lambda p: {})
        self.bodies, self.names = [], [b.name for b in system.bodies]
        for b in system.bodies:
            if isinstance(b, FloatingBeamBody):
                self.bodies.append(Beam(b))
            elif isinstance(b, RigidBody):
                self.bodies.append(Rigid(b))
            else:
                raise NotImplementedError(f"{type(b).__name__}: use a floating beam that is clamped to the ground")
        index = {id(b): i for i, b in enumerate(system.bodies)}
        self.joints = []
        for k, j in enumerate(system.joints):
            iA, iB = (None if isinstance(b, GroundBody) else index[id(b)] for b in (j.A, j.B))
            fixed = [np.eye(3) if a.get("R") is None else np.asarray(a["R"], dtype=float) for a in (j.aA, j.aB)]
            self.joints.append(dict(kind=j.kind, A=iA, B=iB, atA=j.aA.get("at"), atB=j.aB.get("at"), RA=fixed[0], RB=fixed[1], nrows=j.nrows, name=j.name if j.name != "joint" else f"joint {k}",
                                    axes=np.array([j.axis_loc, j.n1_loc, j.n2_loc]) if j.kind == "revolute" else None,
                                    data=dict(rA=np.zeros(3) if j.aA.get("r") is None else np.asarray(j.aA["r"], dtype=float), rB=np.zeros(3) if j.aB.get("r") is None else np.asarray(j.aB["r"], dtype=float),
                                              stiffness=j.stiffness, damping=j.damping, theta0=j.theta0)))
        self.n, self.NX, self.NT, self.NU = system.n_state, system.NX, system.NT, system.NU
        self.ox, self.ou = [int(i) for i in system.ox], [int(i) for i in system.ou]
        self.m = sum(j["nrows"] for j in self.joints)
        for j in self.joints:
            i = j["B"] if j["A"] is None else j["A"]
            if None in (j["A"], j["B"]) and isinstance(self.bodies[i], Rigid) and not np.any(j["data"]["rA"]) and not np.any(j["data"]["rB"]):
                self.bodies[i].pinned = True
        self.loose = [n for n, b in zip(self.names, self.bodies) if isinstance(b, Rigid) and not b.pinned]
        common = {**self.COMMON, "g_v": tuple(system.bodies[0].gravity), "alpha": system.alpha}
        if self.loose:
            del common["spin"]
        self.parameters = {k: np.asarray(v, dtype=float) for k, v in {**(parameters or {}), **common}.items()}
        self.comments = {**(comments or {}), **self.COMMENT}
        self.ground = Ground()
        self.y0 = np.array(y0, dtype=float)
        rank = np.linalg.matrix_rank(system.constraint_matrix(system.split(self.y0)[0])) if self.joints else 0
        if rank < self.m:
            raise ValueError(f"only {rank} of the {self.m} joint equations are independent in the state y0: remove redundant joints or choose another state")
        # relative rotation of the bodies at every joint in the reference state
        x, d = self.split(self.y0)[0], self.data(self.vector())
        for j in self.joints:
            (_, RA, _), (_, RB, _) = self._anchors(j, x, d)
            j["rest"] = np.asarray(RA.T @ RB)

    # ------------------------------------------------------------------ parameters and states
    def vector(self, **over):
        """Vector ``P`` of all parameters, with the values ``over`` replaced."""
        bad = set(over) - set(self.parameters)
        if bad:
            raise KeyError(f"unknown parameters {sorted(bad)}")
        return np.concatenate([np.broadcast_to(over.get(k, v), v.shape).ravel() for k, v in self.parameters.items()]).astype(float)

    def unpack(self, P):
        p, i = {}, 0
        for k, v in self.parameters.items():
            p[k], i = P[i : i + v.size].reshape(v.shape), i + v.size
        return p

    def data(self, P):
        p = self.unpack(P)
        new = self.bind(p)
        d = {n: {**b.defaults, **new.pop(n, {})} for n, b in zip(self.names, self.bodies)}
        d.update({j["name"]: {**j["data"], **new.pop(j["name"], {})} for j in self.joints})
        if new:
            raise KeyError(f"bind: no body or joint called {sorted(new)}")
        d[""] = p
        return d

    def split(self, y):
        k = self.NX + self.NT
        return ([y[a:b] for a, b in zip(self.ox[:-1], self.ox[1:])], y[self.NX : k], [y[k + a : k + b] for a, b in zip(self.ou[:-1], self.ou[1:])])

    # ------------------------------------------------------------------ joints
    def _anchors(self, j, x, d):
        """``(position, axes, geometry)`` of the anchors on both bodies."""
        out = []
        for i, at, r, R in ((j["A"], j["atA"], "rA", "RA"), (j["B"], j["atB"], "rB", "RB")):
            p, Ra, geo = (self.ground if i is None else self.bodies[i]).anchor(None if i is None else x[i], None if i is None else d[self.names[i]], d[j["name"]][r], at)
            out.append((p, Ra @ j[R], geo))
        return out

    def _sides(self, j):
        """``(index of the body, side)`` of the moving bodies."""
        return [(i, s) for i, s in ((j["A"], 0), (j["B"], 1)) if i is not None]

    @staticmethod
    def _normals(j, anchors):
        """Two directions perpendicular to the hinge axis, and the axis, in columns."""
        RA = anchors[0][1]
        return RA @ j["axes"][1:].T, RA @ j["axes"][0]

    def _rows(self, j, anchors):
        """Matrices of the joint: ``A u`` is the relative velocity ``v_A - v_B`` and the relative rotation ``w_B - w_A`` that the joint suppresses."""
        out = {}
        for i, s in self._sides(j):
            Jv, Jw = self.bodies[i].matrices(anchors[s][2])
            sign = 1.0 if s == 0 else -1.0
            if j["kind"] == "spherical":
                out[s] = sign * Jv
            else:
                out[s] = jnp.vstack([sign * Jv, -sign * (Jw if j["kind"] == "clamp" else self._normals(j, anchors)[0].T @ Jw)])
        return out

    def _slip(self, j, anchors, u):
        """``A u``, and the relative angular velocity ``w_B - w_A``."""
        v, w = [jnp.zeros(3)] * 2, [jnp.zeros(3)] * 2
        for i, s in self._sides(j):
            v[s], w[s] = self.bodies[i].velocity(anchors[s][2], u[i])
        rel = w[1] - w[0]
        if j["kind"] == "spherical":
            return v[0] - v[1], rel
        return jnp.concatenate([v[0] - v[1], rel if j["kind"] == "clamp" else rel @ self._normals(j, anchors)[0]]), rel

    def _reaction(self, j, anchors, lam, extra=None):
        """``A^T lam`` by body; ``extra``: further moment on ``B``, and opposite on ``A``."""
        m = jnp.zeros(3) if j["kind"] == "spherical" else (lam[3:] if j["kind"] == "clamp" else self._normals(j, anchors)[0] @ lam[3:])
        m = m if extra is None else m + extra
        return {i: self.bodies[i].reaction(anchors[s][2], lam[:3] if s == 0 else -lam[:3], -m if s == 0 else m) for i, s in self._sides(j)}

    def _gap(self, j, anchors):
        """Violation of the joint on position level; its rate is ``A u``."""
        (pA, RA, _), (pB, RB, _) = anchors
        gap = pA - pB
        if any(self.names[i] in self.loose for i, _ in self._sides(j)):
            gap = jnp.zeros(3)  # no position to correct
        if j["kind"] == "spherical":
            return gap
        rest = RA @ j["rest"]  # orientation of B's anchor without rotation in the joint
        if j["kind"] == "clamp":
            D = RB @ rest.T
            return jnp.concatenate([gap, 0.5 * vec(D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1])])
        n1, n2 = (RA @ a for a in j["axes"][1:])
        b = RB @ (j["rest"].T @ j["axes"][0])
        return jnp.concatenate([gap, vec(-n2 @ b, n1 @ b)])

    def _angle(self, j, anchors):
        """Hinge angle from the orientation of the two bodies, between -pi and pi."""
        (_, RA, _), (_, RB, _) = anchors
        n1 = RB @ (j["rest"].T @ j["axes"][1])
        return jnp.arctan2(n1 @ (RA @ j["axes"][2]), n1 @ (RA @ j["axes"][1]))

    def _om(self, p):
        """Angular velocity of the ground: about the upward vertical."""
        g = p["g_v"]
        return -p.get("spin", 0.0) * g / jnp.sqrt(g @ g)

    def _hinge(self, j, anchors, th, rel, d):
        """Moment vector on ``B`` and rate of a hinge; the integrated angle returns to the one of the two bodies with the rate ``gamma``."""
        jd, axis = d[j["name"]], self._normals(j, anchors)[1]
        rate = axis @ rel
        return (-jd["stiffness"] * (th - jd["theta0"]) - jd["damping"] * rate) * axis, rate - d[""]["gamma"] * jnp.sin(th - self._angle(j, anchors))

    @staticmethod
    def _friction(j, d):
        """Ball joints may have friction, a moment ``-damping (w_B - w_A)``, if ``bind`` returns a ``damping`` for them."""
        return j["kind"] == "spherical" and d[j["name"]]["damping"] is not j["data"]["damping"]

    def _relative(self, i, xi, ui, p):
        """Velocities relative to the turning ground."""
        return ui - self.bodies[i].carried(xi, self._om(p))

    def _joint_rhs(self, j, x, u, xd, d):
        """``-d/dt (A u_rel) - alpha A u_rel`` for constant ``u``."""
        used = [i for i, _ in self._sides(j)]

        def slip(xs):
            full = dict(zip(used, xs))
            return self._slip(j, self._anchors(j, full, d), {i: self._relative(i, full[i], u[i], d[""]) for i in used})[0]

        c, cd = jax.jvp(slip, ([x[i] for i in used],), ([xd[i] for i in used],))
        return -cd - d[""]["alpha"] * c

    # ------------------------------------------------------------------ state derivative
    def _solve_kkt(self, fac, r1, r2):
        """``[M A^T; A 0] [a; lam] = [r1; r2]`` for blocks ``r1`` by body; one or several right-hand sides."""
        Ls, V, LS, rows = fac
        tri = lambda L, b, t: solve_triangular(L, b, lower=True, trans=t)
        z = [tri(L, r, 0) for L, r in zip(Ls, r1)]
        s = -r2
        parts = [jnp.zeros_like(r2[a : a + n]) for a, n in rows]
        for i, body in enumerate(V):
            for k, Vk in body.items():
                parts[k] = parts[k] + Vk.T @ z[i]
        lam = tri(LS, tri(LS, s + jnp.concatenate(parts), 0), 1) if rows else s
        out = []
        for i, body in enumerate(V):
            zi = z[i]
            for k, Vk in body.items():
                a, n = rows[k]
                zi = zi - Vk @ lam[a : a + n]
            out.append(tri(Ls[i], zi, 1))
        return out, lam

    def _factorise(self, x, d, A):
        """Cholesky factors of the mass matrices and of ``A M^-1 A^T`` (joint blocks)."""
        Ls = [jnp.linalg.cholesky(b.inertia(xi, d[n]), symmetrize_input=False) for b, xi, n in zip(self.bodies, x, self.names)]
        V = [{} for _ in self.bodies]
        start = np.cumsum([0] + [j["nrows"] for j in self.joints])
        rows = [(int(a), j["nrows"]) for a, j in zip(start, self.joints)]
        for k, (j, a) in enumerate(zip(self.joints, A)):
            for i, s in self._sides(j):
                V[i][k] = V[i].get(k, 0.0) + solve_triangular(Ls[i], a[s].T, lower=True)
        S = [[None] * len(rows) for _ in rows]
        for body in V:
            for k, Vk in body.items():
                for l, Vl in body.items():
                    if l <= k:
                        blk = Vk.T @ Vl
                        S[k][l] = blk if S[k][l] is None else S[k][l] + blk
        full = [[(S[k][l] if l <= k else None) for l in range(len(rows))] for k in range(len(rows))]
        full = [[jnp.zeros((rows[k][1], rows[l][1])) if full[k][l] is None else full[k][l] for l in range(len(rows))] for k in range(len(rows))]
        LS = jnp.linalg.cholesky(jnp.block(full), symmetrize_input=False) if rows else None
        return Ls, V, LS, rows

    def _state(self, y, P):
        """Everything that ``rhs`` and ``jacobian`` share."""
        d = self.data(P)
        p = d[""]
        x, th, u = self.split(y)
        anchors = [self._anchors(j, x, d) for j in self.joints]
        fac = self._factorise(x, d, [self._rows(j, a) for j, a in zip(self.joints, anchors)])
        w = [jnp.zeros(b.n_u) for b in self.bodies]  # velocities that let position errors decay
        mu = None
        if self.joints:
            w, mu = self._solve_kkt(fac, w, -p["gamma"] * jnp.concatenate([self._gap(j, a) for j, a in zip(self.joints, anchors)]))
        xd = [self._x_dot(i, x[i], u[i], w[i], p) for i in range(len(x))]
        r1 = [-b.forces(xi, ui, d[n], p["g_v"], p["c_mat"]) for b, xi, ui, n in zip(self.bodies, x, u, self.names)]
        r2, thd = [], []
        for j, a in zip(self.joints, anchors):
            if j["kind"] == "revolute" or self._friction(j, d):
                rel = self._slip(j, a, {i: self._relative(i, x[i], u[i], p) for i, _ in self._sides(j)})[1]
                if j["kind"] == "revolute":
                    m, rate = self._hinge(j, a, th[len(thd)], rel, d)
                    thd.append(rate)
                else:
                    m = -d[j["name"]]["damping"] * rel
                for i, f in self._reaction(j, a, jnp.zeros(j["nrows"]), m).items():
                    r1[i] = r1[i] + f
            r2.append(self._joint_rhs(j, x, u, xd, d))
        acc, lam = self._solve_kkt(fac, r1, jnp.concatenate(r2) if r2 else jnp.zeros(0))
        return dict(d=d, x=x, th=th, u=u, w=w, mu=mu, xd=xd, thd=thd, acc=acc, lam=lam, fac=fac)

    def _x_dot(self, i, xi, ui, wi, p):
        b = self.bodies[i]
        k = 0 if isinstance(b, Rigid) else 3
        quat = xi[k : k + 4]
        decay = -0.5 * p["gamma"] * (quat @ quat - 1.0) * quat  # back to unit length
        return b.kinematics(xi, self._relative(i, xi, ui, p) + wi) + jnp.concatenate([jnp.zeros(k), decay, jnp.zeros(b.n_x - k - 4)])

    def rhs(self, y, P):
        s = self._state(y, P)
        return jnp.concatenate([*s["xd"], *(t[None] for t in s["thd"]), *s["acc"]])

    # ------------------------------------------------------------------ derivatives
    def parameter_derivative(self, y, P, dP):
        """``dF/dP dP`` for one direction ``dP``, exact."""
        return jax.jvp(lambda q: self.rhs(y, q), (P,), (dP,))[1]

    def jacobian(self, y, P):
        """``dF/dy``, exact: residuals of the linear equations, differentiated body by body and joint by joint at the known solution, then one solve."""
        s = self._state(y, P)
        d, p, x, th, u = s["d"], s["d"][""], s["x"], s["th"], s["u"]
        k0 = self.NX + self.NT
        ix = lambda i: (self.ox[i], self.ox[i + 1])
        iu = lambda i: (k0 + self.ou[i], k0 + self.ou[i + 1])

        def place(J, spans):
            """Columns ``J`` of the states ``spans`` in a matrix with a column for every state."""
            off, cols, at = np.cumsum([0] + [b - a for a, b in spans]), [], 0
            for q in sorted(range(len(spans)), key=lambda q: spans[q][0]):
                a, b = spans[q]
                cols += [jnp.zeros((J.shape[0], a - at)), J[:, off[q] : off[q + 1]]]
                at = b
            return jnp.concatenate([*cols, jnp.zeros((J.shape[0], self.n - at))], 1)

        R1, R3, Xd = [], [], []  # accelerations, velocity corrections, kinematics
        for i, (b, name) in enumerate(zip(self.bodies, self.names)):
            def body(z, b=b, i=i, name=name):
                xi, ui = z[: b.n_x], z[b.n_x :]
                return jnp.concatenate([-b.forces(xi, ui, d[name], p["g_v"], p["c_mat"], acc=s["acc"][i]), -b.times_inertia(xi, d[name], s["w"][i]),
                                        self._x_dot(i, xi, ui, s["w"][i], p)])

            J = place(jax.jacfwd(body)(jnp.concatenate([x[i], u[i]])), [ix(i), iu(i)])
            R1.append(J[: b.n_u])
            R3.append(J[b.n_u : 2 * b.n_u])
            Xd.append(J[2 * b.n_u :])
        R2, R4, Td = [], [], []
        for (a0, nr), j in zip(s["fac"][3], self.joints):
            used, k, hinge = [i for i, _ in self._sides(j)], len(Td), j["kind"] == "revolute"
            off = np.cumsum([0] + [self.bodies[i].n_x for i in used] + [self.bodies[i].n_u for i in used])
            lam, mu = s["lam"][a0 : a0 + nr], s["mu"][a0 : a0 + nr]

            def joint(z, j=j, used=used, off=off, lam=lam, mu=mu, hinge=hinge):
                part = [z[a:b] for a, b in zip(off[:-1], off[1:])]
                xs, us = dict(zip(used, part)), dict(zip(used, part[len(used) :]))
                a = self._anchors(j, xs, d)
                xd = {i: self._x_dot(i, xs[i], us[i], s["w"][i], p) for i in used}
                r2 = self._joint_rhs(j, xs, us, xd, d) - self._slip(j, a, s["acc"])[0]
                r4 = -p["gamma"] * self._gap(j, a) - self._slip(j, a, s["w"])[0]
                m, rate = None, []
                if hinge or self._friction(j, d):
                    rel = self._slip(j, a, {i: self._relative(i, xs[i], us[i], p) for i in used})[1]
                    if hinge:
                        m, r = self._hinge(j, a, z[-1], rel, d)
                        rate = [r[None]]
                    else:
                        m = -d[j["name"]]["damping"] * rel
                f1, f3 = self._reaction(j, a, -lam, m), self._reaction(j, a, -mu)
                return jnp.concatenate([r2, r4, *rate, *(v for i in used for v in (f1[i], f3[i]))])

            z0 = jnp.concatenate([x[i] for i in used] + [u[i] for i in used] + ([th[k : k + 1]] if hinge else []))
            J = place(jax.jacfwd(joint)(z0), [ix(i) for i in used] + [iu(i) for i in used] + ([(self.NX + k, self.NX + k + 1)] if hinge else []))
            R2.append(J[:nr])
            R4.append(J[nr : 2 * nr])
            at = 2 * nr
            if hinge:
                Td.append(J[at : at + 1])
                at += 1
            for i in used:
                nu = self.bodies[i].n_u
                R1[i], R3[i] = R1[i] + J[at : at + nu], R3[i] + J[at + nu : at + 2 * nu]
                at += 2 * nu
        if self.joints:
            dw = self._solve_kkt(s["fac"], R3, jnp.concatenate(R4))[0]
            for i in range(len(x)):  # the corrections w change x_dot, and with it the rates of the joint equations
                dxd = jax.jacfwd(lambda w, i=i: self._x_dot(i, x[i], u[i], w, p))(s["w"][i]) @ dw[i]
                Xd[i] = Xd[i] + dxd
                for q, j in enumerate(self.joints):
                    if i in [e for e, _ in self._sides(j)]:
                        R2[q] = R2[q] + jax.jacfwd(lambda v, i=i, j=j: self._joint_rhs(j, x, u, {**dict(enumerate(s["xd"])), i: v}, d))(s["xd"][i]) @ dxd
        dacc = self._solve_kkt(s["fac"], R1, jnp.concatenate(R2) if R2 else jnp.zeros((0, self.n)))[0]
        return jnp.concatenate([*Xd, *Td, *dacc])

    def reference(self, states, names):
        """``F``, ``dF/dy`` and ``dF/d(names)`` for states in columns, by plain differentiation of ``rhs`` with JAX: a check of :meth:`jacobian` and of the C code."""
        P = self.vector()
        owner = [k for k, v in self.parameters.items() for _ in range(v.size)]
        J = jax.jit(lambda y: (self.rhs(y, P), jax.jacfwd(self.rhs)(y, P), jax.jacfwd(self.rhs, 1)(y, P)))
        F, J, G = (np.stack(v, -1) for v in zip(*(J(y) for y in np.asarray(states).T)))
        return F, J, G[:, [owner.index(n) for n in names]]

    # ------------------------------------------------------------------ further outputs
    def energy(self, y, P):
        """Kinetic, elastic and weight energy (without hinge springs)."""
        if self.loose:
            raise NotImplementedError(f"weight energy: the positions of {self.loose} are not states")
        d = self.data(P)
        x, _, u = self.split(y)
        return jnp.stack([jnp.stack([jnp.asarray(e, dtype=float) for e in b.energy(xi, ui, d[n], d[""]["g_v"])]) for b, xi, ui, n in zip(self.bodies, x, u, self.names)]).sum(0)

    def gaps(self, y, P):
        """Position and velocity errors of the joints."""
        d = self.data(P)
        x, _, u = self.split(y)
        rel = [self._relative(i, x[i], u[i], d[""]) for i in range(len(x))]
        anchors = [self._anchors(j, x, d) for j in self.joints]
        return jnp.concatenate([self._gap(j, a) for j, a in zip(self.joints, anchors)] + [self._slip(j, a, rel)[0] for j, a in zip(self.joints, anchors)])
