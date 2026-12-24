"""Can feedback to the aileron remove flutter and dynamic divergence of the BAH wing?

    python control.py               # all of the following
    python control.py map time      # figures: stability with and without control; answer to a gust, large deflections and limited flap
    python control.py study rule    # tables: robustness, importance of every signal; what rate signals cannot do
    python control.py design        # search for the gains (one minute on 25 processor cores)

Aileron of the published wing: 74 to 97.4 % of the span, last quarter of the chord (HA144B).  Thin-airfoil loads of the flap in steady flow, with the induced flow and the lag of the wing.
Actuator of second order (60 rad/s, damping 0.7) and a delay of 10 ms.  The law has three constant gains (the twist rate turned out to be superfluous); only the dynamic pressure enters as a schedule:

    flap = -(1500/U)^2 (twist, its rate, vertical speed of the fuselage, vertical speed of the beam axis outboard) . LAW,   U in ft/s, not less than 1000

Flap down is positive, twist nose up, speeds upwards.  All signals are taken as measured without error at 79 % of the span and at the fuselage.
"""
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")  # many small matrices: faster, and several processes do not get in each other's way
import numpy as np

import bah_data as d
from bah_wing import FT, bah_wing
from moyra.multibody.aero import flap_coefficients
from plots import Straight

SPAN, CHORD, SENSOR = (0.74, 0.974), 0.25, 0.79  # aileron along the span, as fraction of the chord; position of the outboard sensor
SIGNALS = ("twist", "twist rate", "heave rate", "outboard rate")
LAW = np.array([-0.643, 0.0, 0.00487, 0.00577])  # [rad/rad, s, rad/(m/s), rad/(m/s)]; the search gave -0.0066 for the twist rate, which changes nothing and is left out
BRITTLE = np.array([-1.768, 0.00522, 0.00847, 0.00793])  # best with exactly the assumed flap and delay
SCALE = np.array([1.0, 0.05, 0.01, 0.01])  # of the gains, for the search only
ACTUATOR, DAMPING, DELAY = 60.0, 0.7, 0.010
LIMIT = np.deg2rad(10.0)  # of the flap angle, for the simulation
GUSTS = [(1800.0, 10.0, g, law, end, 0.0005) for g, law, end in ((10.0, 0 * LAW, 5.5), (10.0, LAW, 5.5), (60.0, LAW, 3.0), (80.0, LAW, 3.0), (100.0, LAW, 3.0))]


def schedule(U):
    return (1500.0 / np.maximum(U, 1000.0)) ** 2


class Wing:
    """Linear equations ``x' = A x + B flap`` and signals ``C x`` of the straight wing; the height, which does not matter, is left out.  ``mass`` infinite: fuselage held."""

    def __init__(self, **size):
        self.ae = ae = bah_wing(**size)
        n, self.N = ae.nz, ae.aero.N
        e = np.linspace(0, 1, self.N + 1)
        cover = np.clip(np.minimum(e[1:], SPAN[1]) - np.maximum(e[:-1], SPAN[0]), 0, None) * self.N  # part of every strip that carries the aileron
        self.flap = [v * cover for v in flap_coefficients(CHORD)]
        self.keep = np.delete(np.arange(ae.nX), ae.system.index("plunge"))
        k = ae.terms(1e-30j * np.eye(ae.nX), U_inf=100.0)
        j = int(SENSOR * self.N)
        rate = k["rate"].imag[:, j] / 1e-30
        arm = 0.75 * k["c"].real[0, j] - k["xle"].real[0, j]
        C = np.zeros((4, ae.nX))
        C[0, :n], C[1] = rate[n : 2 * n], rate
        C[2, n + ae.system.index("plunge")] = 1.0
        C[3, n : 2 * n] = (arm * rate - k["vz"].imag[:, j] / 1e-30)[n : 2 * n]
        self.C_full, self.C = C, C[:, self.keep]
        self.held = np.flatnonzero(self.C[2] == 0)
        self.straight = None

    def matrices(self, U, mass):
        """``A (K, n, n)``, ``B (K, n)`` for ``K`` pairs of airspeed [ft/s] and mass ratio."""
        U, mass = np.broadcast_arrays(np.atleast_1d(np.asarray(U, float)), np.minimum(mass, 1e12))
        if self.straight is None:
            self.straight = Straight(self.ae)
        A = np.array([self.straight(u, 1 / m) for u, m in zip(U, mass)])
        flap = [1e-3 * np.tile(v, (U.size, 1)) for v in self.flap]
        B = self.ae.rhs(np.zeros((self.ae.nX, U.size)), flap=flap, U_inf=U * FT, m_b=mass * d.FUSELAGE)[self.keep].T / 1e-3
        return A, B

    def loop(self, U, mass, delay=DELAY, power=1.0, plant=None):
        """Wing, actuator and delay (Pade): ``(F, G, H)`` of ``x' = F x - G (gains . H x)``; ``power``: factor on the loads of the flap."""
        U = np.atleast_1d(np.asarray(U, float))
        A, B = plant or self.matrices(U, mass)
        C = self.C
        if np.ndim(mass) == 0 and np.isinf(mass):  # the speed of the fuselage is no state
            A, B, C = A[:, self.held][:, :, self.held], B[:, self.held], C[:, self.held]
        K, n = B.shape
        F, G, H = np.zeros((K, n + 3, n + 3)), np.zeros((K, n + 3)), np.zeros((4, n + 3))
        F[:, :n, :n], F[:, :n, n], H[:, :n] = A, B * power, C
        F[:, n, n + 1] = 1.0
        F[:, n + 1, n : n + 3] = -(ACTUATOR**2), -2 * DAMPING * ACTUATOR, 4 / delay * ACTUATOR**2
        F[:, n + 2, n + 2] = -2 / delay
        G[:, n + 1], G[:, n + 2] = -(ACTUATOR**2) * schedule(U), schedule(U)
        return F, G, H

    def roots(self, U, mass, law=LAW, **kw):
        F, G, H = self.loop(U, mass, **kw)
        return np.linalg.eigvals(F - np.einsum("ki,j->kij", G, np.asarray(law) @ H))


def limit(w, mass, law=LAW, step=25.0, **kw):
    """First airspeed at which the controlled wing is unstable: coarse steps, then the last one again with a twenty-fifth of it."""
    U = np.arange(600.0, 2601.0, step)
    a = first_unstable(U, w.roots(U, mass, law, **kw))
    if not np.isfinite(a) or a <= U[0]:
        return a
    U = np.linspace(a // step * step, a // step * step + step, 26)
    return min(first_unstable(U, w.roots(U, mass, law, **kw)), U[-1])


def first_unstable(U, roots):
    """Airspeed at which the largest growth rate becomes positive, linear between the points."""
    g = np.where(np.abs(roots) > 1e-6, roots.real, -1.0).max(-1)  # a root zero is the steady climb of a free fuselage
    i = int(np.argmax(g > 1e-7)) if (g > 1e-7).any() else None
    return np.inf if i is None else (0.0 if i == 0 else U[i - 1] - g[i - 1] / (g[i] - g[i - 1]) * (U[i] - U[i - 1]))


MASSES = (0.35, 1.0, 3.0, 10.0, 1000.0, np.inf)


def study(w):
    U = np.arange(100.0, 2601.0, 25.0)
    plants = {m: w.matrices(U, m) for m in MASSES}
    edge = lambda law, m, **kw: first_unstable(U, w.roots(U, m, law, plant=plants[m], **kw))
    row = lambda name, law, **kw: print(f"{name:34s}" + "".join(f"{edge(law, m, **kw):9.0f}" for m in MASSES))
    print(f"{'first instability [ft/s], mass':34s}" + "".join(f"{m:9g}" for m in MASSES))
    row("no control", 0 * LAW)
    for name, law in (("robust law", LAW), ("brittle law", BRITTLE)):
        row(name, law)
        for t in (0.001, 0.005, 0.02, 0.03):
            row(f"   delay {1e3 * t:.0f} ms", law, delay=t)
        for p in (0.5, 0.7, 1.3, 1.6):
            row(f"   flap loads x {p}", law, power=p)
    for i, s in enumerate(SIGNALS):
        if LAW[i]:
            row(f"robust law without {s}", LAW * (np.arange(4) != i))


def rule(w, n=2000):
    """Fuselage held: signals that vanish in a steady state cannot remove static divergence, because they leave det(A), and with it the number of positive real roots modulo two, as it is."""
    U = np.array([1600.0, 1700.0, 1750.0, 1800.0, 2000.0])
    for m, idx in ((np.inf, (1, 3)), (np.inf, (0, 1, 3)), (10.0, (1, 2, 3))):
        F, G, H = w.loop(U, m)
        rng, good = np.random.default_rng(1), np.zeros(U.size, int)
        for _ in range(n):
            x = np.zeros(4)
            x[list(idx)] = rng.normal(size=len(idx)) * rng.choice([0.3, 1, 3]) * SCALE[list(idx)]
            good += np.linalg.eigvals(F - np.einsum("ki,j->kij", G, x @ H)).real.max(-1) < 1e-9
        print(f"mass {m:g}, {', '.join(SIGNALS[i] for i in idx)}: of {n} random laws stable at", dict(zip(U.astype(int).tolist(), good.tolist())))


# ---------------------------------------------------------------------- search for the gains
def _build(speeds, masses, variants):
    w, out = Wing(), []
    for m in masses:
        plant = w.matrices(speeds, m)
        for power, delay in variants:
            F, G, H = w.loop(speeds, m, delay, power, plant)
            p = w.C.shape[1] + 3 - F.shape[1]  # held: one state less, filled up
            F = np.pad(F, ((0, 0), (0, p), (0, p)))
            F[:, F.shape[1] - p :, F.shape[1] - p :] = -100 * np.eye(p)
            out.append((F, np.pad(G, ((0, 0), (0, p))), np.tile(np.pad(H * SCALE[:, None], ((0, 0), (0, p))), (F.shape[0], 1, 1))))
    return [np.concatenate(v) for v in zip(*out)]


def _cost(x, F, G, H):
    """Largest growth rate plus the margin wanted (0.3 1/s; less for very slow roots, none above 60 rad/s) and its derivative."""
    l, V = np.linalg.eig(F - np.einsum("ki,kj->kij", G, np.einsum("s,ksj->kj", x, H)))
    a = np.abs(l)
    c = l.real + np.where(a > 60, 0.0, np.where(a > 2, 0.3, 0.05 * a))
    k, i = np.unravel_index(c.argmax(), c.shape)
    return c[k, i], -np.real((np.linalg.inv(V[k])[i] @ G[k]) * (H[k] @ V[k][:, i]))


def _search(seed, data=[]):  # noqa: B006 (kept between the calls in one process)
    from scipy.optimize import minimize

    if not data:
        data.extend(_build(np.arange(800.0, 1801.0, 200.0), MASSES, ((1.0, 0.01), (0.7, 0.01), (1.3, 0.01), (1.0, 0.005), (1.0, 0.02))))
    rng = np.random.default_rng(seed)
    start = (LAW, BRITTLE, np.array([-0.5, 0.0, 0.005, 0.005]))[seed % 3] / SCALE
    r = minimize(_cost, start + 0.3 * rng.normal(size=4), args=tuple(data), jac=True, method="BFGS", options=dict(maxiter=40))
    return r.fun, r.x * SCALE


def design():
    from multiprocessing import Pool

    with Pool(min(25, max(os.cpu_count() - 4, 1))) as p:
        for f, x in sorted(p.map(_search, range(25), chunksize=1), key=lambda r: r[0])[:4]:
            print(f"largest growth rate + margin {f:+.3f} 1/s, gains {np.round(x, 5).tolist()}")


# ---------------------------------------------------------------------- gust, large deflections
def simulate(job):
    """Up gust (1 - cos, 25 mean chords long, same incidence on every strip) of ``gust`` [ft/s]; exact beam with chordwise bending, limited flap.  Returns time, twist, vertical speed, flap.

    Exponential integration: the equations linearised about the straight wing are solved exactly, the rest with two stages per step ``h``.  Large deflections need
    0.5 ms: with 2 ms the chordwise modes blow up at a twist of about 10 deg, which looks like a loss of control but is not.  Ends at a twist of 20 deg."""
    from scipy.linalg import expm

    U, mass, gust, law, end, h = job
    w = Wing(n_psi=6)
    ae, n, C = w.ae, w.ae.nX, w.C_full
    length = 25 * 0.5 * (d.C_ROOT + d.C_TIP) / FT / U  # [s]
    k = schedule(U) * np.asarray(law)
    over = dict(U_inf=U * FT, m_b=mass * d.FUSELAGE)

    def rhs(t, x):
        flap = np.clip(x[n], -LIMIT, LIMIT)
        g = 0.5 * gust / U * (1 - np.cos(2 * np.pi * t / length)) if t < length else 0.0
        dx = ae.rhs(x[:n], flap=(g + flap * w.flap[0], flap * w.flap[1]), **over)
        return np.r_[dx, x[n + 1], ACTUATOR**2 * (4 / DELAY * x[n + 2] + k @ (C @ x[:n]) - x[n]) - 2 * DAMPING * ACTUATOR * x[n + 1], -k @ (C @ x[:n]) - 2 / DELAY * x[n + 2]]

    L = np.zeros((n + 3, n + 3))
    L[:n, :n] = ae.jacobian(np.zeros(n), **over)
    for j, e in ((n, 1e-4), (n + 1, 1.0), (n + 2, 1.0)):
        L[:, j] = rhs(9.0, e * np.eye(n + 3)[j]) / e
    L[n + 1, :n], L[n + 2, :n] = ACTUATOR**2 * k @ C, -k @ C
    N, one, zero = n + 3, np.eye(n + 3), np.zeros((n + 3, n + 3))
    E = expm(np.block([[L * h, one * h, zero], [zero, zero, one], [zero, zero, zero]]))
    E, P1, P2 = E[:N, :N], E[:N, N : 2 * N], E[:N, 2 * N :]
    x, X, t = np.zeros(N), [np.zeros(N)], h * np.arange(int(round(end / h)) + 1)
    r = rhs(0.0, x)
    for s in t[1:]:
        a = E @ x + P1 @ r
        x = a + P2 @ (rhs(s, a) - L @ a - r)
        X.append(x)
        if not abs(C[0] @ x[:n]) < np.deg2rad(20):
            break
        r = rhs(s, x) - L @ x
    X = np.array(X).T
    return t[: X.shape[1]], np.rad2deg(C[0] @ X[:n]), C[2] @ X[:n] / FT, np.rad2deg(np.clip(X[n], -LIMIT, LIMIT))


if __name__ == "__main__":
    steps = sys.argv[1:] or ["study", "rule", "map", "time"]
    if "design" in steps:
        design()
    wing = Wing() if set(steps) & {"study", "rule", "map"} else None
    if "study" in steps:
        study(wing)
    if "rule" in steps:
        rule(wing)
    if set(steps) & {"map", "time"}:
        import control_plots

        for s in ("map", "time"):
            if s in steps:
                getattr(control_plots, s + "_")(wing)
