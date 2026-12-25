"""Can feedback remove flutter and dynamic divergence of the forward-swept tunnel wing?

    python control.py               # tables and figures
    python control.py study         # table: first instability with changed delay, flap loads and lift, and without single signals
    python control.py design free   # search for the gains (about one minute on 25 processor cores); also: locked
    python control.py map time      # figures, see plots.py; map needs the results of coco_fsw.m

Control surfaces of the model as drawn in Fig. 7 of the paper: the aileron on panels 8 and 9 of the inner wing, the tab on the wingtip.  Every law moves one of them:

    flap angle = (30/U)^2 (gains . signals),   U in m/s, not less than 15;   flap down is positive

Signals: bending of the root (slope of the bending angle over the span fraction [rad], from the strain gauge at the root), speed of the carriage and of the wing at the accelerometer in panel 7 [m/s],
fold angle [rad] and its rate [rad/s] from the encoder of the hinge; all positive upwards.  Actuator of second order (60 rad/s, damping 0.7) and a delay of 10 ms, as for the BAH wing.
"""
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")  # many small matrices: faster, and several processes do not get in each other's way
import numpy as np

from fsw_wing import WING, wing
from moyra.beam.shapes import shape_set
from moyra.multibody.aero import flap_coefficients, graded_strips

SURFACES = dict(aileron=(0, 0.715, 0.955, 0.24), tab=(1, 0.227, 1.0, 0.37))  # inner wing or wingtip, from and to (fraction of its length), fraction of the chord
SENSOR = 0.643  # accelerometer, fraction of the inner wing
SIGNALS = ("root bending", "carriage speed", "outboard speed", "fold angle", "fold rate")
LAW = dict(locked=("tab", np.array([-0.86, 0.25, -0.45, 0.0, 0.0])), free=("aileron", np.array([-0.53, 0.14, 0.0, 0.16, 0.020])))
SCALE = np.array([1.0, 0.3, 0.3, 1.0, 0.1])  # of the gains, for the search only
ACTUATOR, DAMPING, DELAY = 60.0, 0.7, 0.010
LIMIT = np.deg2rad(10.0)  # of the flap angle, for the simulation
MASSES = (0.5, 1.0, 2.0, 5.0, 50.0, np.inf)  # carriage / wing
VARIANTS = (("nominal", {}), ("delay 5 ms", dict(delay=0.005)), ("delay 20 ms", dict(delay=0.02)), ("flap loads x 0.7", dict(power=0.7)), ("flap loads x 1.3", dict(power=1.3)),
            ("all air loads x 0.85", dict(lift=0.85)))


def schedule(U):
    return (30.0 / np.maximum(U, 15.0)) ** 2


class Wing:
    """Linear equations ``x' = A x + B flap`` and signals ``C x`` of the out-of-plane motion about the steady state; bending in the plane of the wing is not coupled to it.
    ``mass``: carriage / wing, infinite: root fixed.  The position of the carriage, which does not matter, is left out."""

    POW = np.arange(-1, 6)  # the matrices are polynomials of the airspeed; the carriage mass adds a matrix of rank one to the mass matrix, hence 1/(1 + k mass)

    def __init__(self, kind, **size):
        self.kind = kind
        self.ae, self.X = ae, X = wing(kind == "locked", **size)
        n, beam = ae.nz, ae.system.bodies[1]
        (nt, ny, _), (e_w, e_t) = beam.nfam, graded_strips(size.get("n_wing", 10), size.get("n_tip", 6), 0.2316 / 0.926)
        self.flap = {}
        for name, (part, a, b, E) in SURFACES.items():
            cover = [np.clip(np.minimum(e[1:], b) - np.maximum(e[:-1], a), 0, None) / np.diff(e) * (i == part) for i, e in enumerate((np.asarray(e_w), np.asarray(e_t)))]
            self.flap[name] = [v * np.concatenate(cover) for v in flap_coefficients(E)]  # incidence and moment coefficient of every strip per flap angle
        q0 = ae.system.coordinates["wing_R"].start
        self.plunge = ae.system.index("plunge")
        psi = q0 + nt + np.arange(ny)
        self.keep = np.setdiff1d(np.arange(ae.nX), np.r_[self.plunge, psi, n + psi])
        k = ae.terms(X[:, None] + 1e-30j * np.eye(ae.nX), U_inf=20.0)
        j = int(np.argmin(abs((np.asarray(e_w)[1:] + np.asarray(e_w)[:-1]) / 2 - SENSOR)))
        C = np.zeros((5, ae.nX))
        C[0, q0 : q0 + nt] = shape_set(nt, np.array([0.0]), 1.0)[1][:, 0]
        C[1, n + self.plunge] = 1.0
        arm = 0.75 * k["c"].real[0, j] - k["xle"].real[0, j]  # the model gives the normal velocity at three quarters of the chord
        C[2, n : 2 * n] = (arm * k["rate"].imag[:, j] - k["vz"].imag[:, j])[n : 2 * n] / 1e-30
        if kind == "free":
            i = ae.system.index("R")
            C[3, i] = C[4, n + i] = 1.0
        self.C_full, self.C = C, C[:, self.keep]
        self.poly = {}

    def _exact(self, U, mass, lift=1.0):
        over = dict(U_inf=U, m_b=mass * WING, cna=2 * np.pi * lift)
        A, r = self.ae.jacobian(self.X, **over), self.ae.rhs(self.X, **over)
        B = [(self.ae.rhs(self.X, flap=tuple(1e-3 * v[None] for v in f), **over) - r) / 1e-3 for f in self.flap.values()]
        return np.column_stack([A[:, self.keep], *B])[self.keep]

    def _fit(self, lift):
        us, m = np.linspace(8.0, 72.0, 7), (0.5, 1.0, 3.0)
        V = np.linalg.inv((us[:, None] / 30) ** self.POW.astype(float))
        P = [np.tensordot(V, np.array([self._exact(u, a, lift) for u in us]), 1) for a in m]
        a, b = P[0] - P[1], P[1] - P[2]
        r = (a * b).sum() / (b * b).sum() * (m[2] - m[1]) / (m[1] - m[0])
        k = (r - 1) / (m[2] - r * m[0])
        D = (P[0] - P[2]) / (1 / (1 + k * m[0]) - 1 / (1 + k * m[2]))
        self.poly[lift] = P[0] - D / (1 + k * m[0]), D, k
        for u, e in ((25.0, 0.7), (60.0, 20.0)):
            M = self._exact(u, e, lift)
            assert abs(np.column_stack([v[0] for v in self.matrices(u, e, lift)]) - M).max() < 1e-7 * abs(M).max()

    def matrices(self, U, mass, lift=1.0):
        """``A (K, n, n)``, ``B (K, n, 2)`` for ``K`` pairs of airspeed [m/s] and mass ratio."""
        if lift not in self.poly:
            self._fit(lift)
        U, mass = np.broadcast_arrays(np.atleast_1d(np.asarray(U, float)), mass)
        P, D, k = self.poly[lift]
        V = (U[:, None] / 30) ** self.POW.astype(float)
        M = np.tensordot(V, P, 1) + np.tensordot(V / (1 + k * mass)[:, None], D, 1)
        return M[:, :, :-2], M[:, :, -2:]

    def friction(self, mass):
        """Matrix to add to ``A`` per N s/m of friction between carriage and ground; the same at all airspeeds."""
        A = [self.ae.jacobian(self.X, U_inf=30.0, m_b=mass * WING, d_plunge=d) for d in (0.0, 1.0)]
        return (A[1] - A[0])[np.ix_(self.keep, self.keep)]

    def loop(self, U, mass, surface, delay=DELAY, power=1.0, lift=1.0):
        """Wing, actuator and delay (Pade): ``(F, G, H)`` of ``x' = F x + G (gains . H x)``; ``power``: factor on the loads of the flap, ``lift``: on the lift-curve slope."""
        U = np.atleast_1d(np.asarray(U, float))
        A, B = self.matrices(U, mass, lift)
        B, C = B[:, :, list(SURFACES).index(surface)], self.C
        K, n = B.shape
        F, G, H = np.zeros((K, n + 3, n + 3)), np.zeros((K, n + 3)), np.zeros((5, n + 3))
        F[:, :n, :n], F[:, :n, n], H[:, :n] = A, B * power, C
        if np.ndim(mass) == 0 and np.isinf(mass):  # the speed of the carriage stays zero: a damped root instead of a zero
            i = int(np.flatnonzero(C[1])[0])
            F[:, i, :], F[:, i, i] = 0.0, -100.0
        F[:, n, n + 1] = 1.0
        F[:, n + 1, n : n + 3] = -(ACTUATOR**2), -2 * DAMPING * ACTUATOR, 4 / delay * ACTUATOR**2
        F[:, n + 2, n + 2] = -2 / delay
        G[:, n + 1], G[:, n + 2] = -(ACTUATOR**2) * schedule(U), schedule(U)
        return F, G, H

    def roots(self, U, mass, control=True, law=None, **kw):
        surface, gains = law or LAW[self.kind]
        F, G, H = self.loop(U, mass, surface, **kw)
        return np.linalg.eigvals(F + np.einsum("ki,j->kij", G, control * np.asarray(gains) @ H))

    def limit(self, mass, control=True, start=4.0, end=75.0, step=1.0, **kw):
        """First airspeed at which a root is unstable; infinite if there is none up to ``end``."""
        U = np.arange(start, end + step / 2, step)
        for fine in (False, True):
            g = self.roots(U, mass, control, **kw).real.max(-1)
            bad = np.flatnonzero(g > 1e-6)
            if not bad.size or bad[0] == 0:
                return U[0] if bad.size else np.inf
            i = bad[0]
            if fine:
                return U[i - 1] - g[i - 1] / (g[i] - g[i - 1]) * (U[i] - U[i - 1])
            U = np.linspace(U[i - 1], U[i], 11)


def study(kind):
    w = Wing(kind)
    surface, gains = LAW[kind]
    out = [f"wingtip {kind}, {surface}; first instability [m/s] for carriage mass / wing mass" + "".join(f"{m:8g}" for m in MASSES)]
    row = lambda name, **kw: out.append(f"{name:73s}" + "".join(f"{w.limit(m, **kw):8.1f}" for m in MASSES))
    row("no control", control=False)
    for name, kw in VARIANTS:
        row("with control, " + name, **kw)
    for i, s in enumerate(SIGNALS):
        if gains[i]:
            row(f"with control, without {s}", law=(surface, gains * (np.arange(5) != i)))
    return "\n".join(out)


# ---------------------------------------------------------------------- search for the gains
def _cost(x, F, G, H):
    """Largest growth rate plus the margin wanted (0.3 1/s; less for slow roots, none above 60 rad/s) and its derivative.  The slow decay of the climb of a heavy carriage is left alone."""
    l, V = np.linalg.eig(F + np.einsum("ki,kj->kij", G, np.einsum("s,ksj->kj", x, H)))
    a = np.abs(l)
    c = np.where((a < 0.15) & (l.real < -1e-5), -9.0, l.real + np.where(a > 60, 0.0, np.where(a > 2, 0.3, 0.05 * a + 0.02)))
    k, i = np.unravel_index(c.argmax(), c.shape)
    return c[k, i], np.real((np.linalg.inv(V[k])[i] @ G[k]) * (H[k] @ V[k][:, i]))


def _search(job, seconds=40):
    import time

    from scipy.optimize import minimize

    kind, seed, top = job
    w, (surface, gains), rng, t0 = _WING[kind], LAW[kind], np.random.default_rng(seed), time.time()
    on = gains != 0
    data = [w.loop(np.array([12.0, 20, 30, top - 14, top - 6, top]), m, surface, **kw) for m in (0.5, 2.0, np.inf) for name, kw in VARIANTS if name != "delay 5 ms"]
    F, G = (np.concatenate([d[i] for d in data]) for i in (0, 1))
    H = np.tile(data[0][2][on] * SCALE[on, None], (F.shape[0], 1, 1))

    def stop(_):
        if time.time() - t0 > seconds:
            raise StopIteration

    x, best = (gains / SCALE)[on] * (1 + 0.5 * rng.normal(size=on.sum())), None
    while time.time() - t0 < seconds:
        r = minimize(_cost, x, args=(F, G, H), jac=True, method="BFGS", options=dict(maxiter=15), callback=stop)
        if best is None or r.fun < best[0]:
            best = r.fun, r.x
        x = best[1] + 0.1 * abs(best[1]).max() * rng.normal(size=x.size)
    out = np.zeros(5)
    out[on] = best[1]
    return best[0], out * SCALE


_WING = {}


def _prepare(kind, fitted):
    _WING[kind] = w = Wing(kind)
    w.poly = fitted


def design(kind):
    """Gains with the smallest largest growth rate over airspeeds up to ``top``, three masses and the variants."""
    from multiprocessing import Pool

    w, top = Wing(kind), dict(locked=50.0, free=54.0)[kind]
    for lift in (1.0, 0.85):
        w.matrices(20.0, 1.0, lift)
    with Pool(min(24, max(os.cpu_count() - 4, 1)), _prepare, (kind, w.poly)) as p:
        for f, x in sorted(p.map(_search, [(kind, s, top) for s in range(24)], chunksize=1), key=lambda r: r[0])[:4]:
            print(f"wingtip {kind}: largest growth rate + margin {f:+.3f} 1/s, gains {np.round(x, 4).tolist()}")


# ---------------------------------------------------------------------- gust, large deflections
def simulate(job, dt=0.005):
    """Up gust (1 - cos, 25 mean chords long, same incidence on every strip) of ``gust`` [m/s] on the exact beam with limited flap.  Returns time, states, signals and flap angle [deg].

    Implicit integration with error control (BDF, relative tolerance 1e-5).  Fixed steps of 0.5 ms with the exponential scheme of the BAH wing are too coarse here: a folded wingtip changes the mass matrix.
    Ends at a slope of 60 deg of the wing."""
    from scipy.integrate import solve_ivp

    kind, U, mass, gust, control, end = job
    w = Wing(kind)
    ae, n, C, X0 = w.ae, w.ae.nX, w.C_full, w.X
    surface, gains = LAW[kind]
    f_i, f_m = w.flap[surface]
    length = 25 * 0.14 / U  # [s]
    k = schedule(U) * control * gains
    over = dict(U_inf=U, m_b=mass * WING)
    L = np.zeros((n + 3, n + 3))  # actuator and delay
    L[n, n + 1] = 1.0
    L[n + 1, :n], L[n + 1, n:] = -(ACTUATOR**2) * k @ C, (-(ACTUATOR**2), -2 * DAMPING * ACTUATOR, 4 / DELAY * ACTUATOR**2)
    L[n + 2, :n], L[n + 2, n + 2] = k @ C, -2 / DELAY

    def loads(x, flap, g=0.0):
        return ae.rhs(X0 + x[:n], flap=((g + flap * f_i)[None], (flap * f_m)[None]), **over)

    def rhs(t, x):
        g = 0.5 * gust / U * (1 - np.cos(2 * np.pi * t / length)) if t < length else 0.0
        return L @ x + np.r_[loads(x, np.clip(x[n], -LIMIT, LIMIT), g), 0, 0, 0]

    def jac(t, x):
        J = L.copy()
        J[:n, :n] = ae.jacobian(X0 + x[:n], **over)
        if abs(x[n]) < LIMIT:
            J[:n, n] = (loads(x, 1e-4) - loads(x, 0.0)) / 1e-4
        return J

    beam = ae.system.coordinates["wing_R"]
    lost = lambda t, x: 1.0 - abs(x[beam]).max()
    lost.terminal = True
    r = solve_ivp(rhs, (0, end), np.zeros(n + 3), method="BDF", jac=jac, t_eval=np.arange(0, end + dt / 2, dt), rtol=1e-5, atol=1e-7, max_step=0.01, events=lost)
    return r.t, X0[:, None] + r.y[:n], C @ r.y[:n], np.rad2deg(np.clip(r.y[n], -LIMIT, LIMIT))


if __name__ == "__main__":
    steps = sys.argv[1:] or ["study", "map", "time"]
    if "design" in steps:
        for word in ("locked", "free"):
            if word in steps:
                design(word)
    if "study" in steps:
        from multiprocessing import Pool

        with Pool(2) as pool:
            print("\n\n".join(pool.map(study, ("locked", "free"))))
    if set(steps) & {"map", "time"}:
        import plots

        for word in ("map", "time"):
            if word in steps:
                getattr(plots, word + "_")()
