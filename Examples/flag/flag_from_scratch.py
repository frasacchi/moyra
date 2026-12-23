"""Flexible flag frame swinging from one corner, from first principles (report, section "Quick start guide", lessons 9 and 10).

    python flag_from_scratch.py               # checks, printed
    python flag_from_scratch.py --film        # results/flag.gif

Four thin rods A-B, B-C, C-D, D-A joined by spherical joints at the four corners; corner A is held by a fifth spherical joint.  Only numpy and
scipy are used.  Every rod is a chain of N rigid segments, the unknowns are the positions r of the nodes:

    M r'' + K r = f + G^T lam          M, K constant;  f: weight
    g_k = (|r_b - r_a|^2 - h^2)/2 = 0  one per segment: G r'' = -|v_b - v_a|^2

A corner is one node shared by two rods, which is what a spherical joint does; no bending energy is stored there.  N = 1 gives rigid rods.
"""
import argparse
import pathlib

import numpy as np
from scipy.integrate import solve_ivp

# nylon rods, 2 mm diameter
D, E, RHO = 2e-3, 2.5e9, 1140.0
PROP = dict(W=0.6, H=0.4, m=RHO * np.pi * D**2 / 4, EI=E * np.pi * D**4 / 64)
G_V = np.array([0.0, 0.0, -9.81])
CORNERS = lambda W, H: np.array([[0, 0, 0], [W, 0, 0], [W, 0, -H], [0, 0, -H]], dtype=float)  # A, B, C, D: vertical plane, A top left
OMEGA0 = np.array([0.0, 0.0, 2.0])  # initial rigid rotation about the vertical through A [rad/s]


class Flag:
    """``pole=False``: pendulum, only corner A is held.  ``pole=True``: the whole leg D-A is held.

    (Holding the corners D and A alone would leave a straight leg of fixed length between two fixed points: its constraints are dependent.)
    """

    def __init__(self, N=8, pole=False, g=G_V, W=0.6, H=0.4, m=PROP["m"], EI=PROP["EI"]):
        self.N, self.g, n = N, np.asarray(g, dtype=float), 4 * N  # node N*c is corner c
        P = CORNERS(W, H)
        s = np.arange(N) / N
        self.r0 = np.concatenate([(1 - s)[:, None] * P[c] + s[:, None] * P[(c + 1) % 4] for c in range(4)])
        self.a, self.b = np.arange(n), (np.arange(n) + 1) % n  # segment k runs from node a_k to node b_k
        self.h = np.linalg.norm(self.r0[self.b] - self.r0[self.a], axis=1)
        M, K = np.zeros((n, n)), np.zeros((n, n))  # one scalar matrix serves x, y and z
        for a, b, h in zip(self.a, self.b, self.h):
            M[np.ix_([a, b], [a, b])] += m * h / 6 * np.array([[2, 1], [1, 2]])
        for i in range(n):
            if i % N:  # inside a rod: V = EI/(2 h^3) |r_(i-1) - 2 r_i + r_(i+1)|^2;  corners store nothing
                j, d = [i - 1, i, (i + 1) % n], np.array([1.0, -2.0, 1.0])
                K[np.ix_(j, j)] += EI / self.h[i] ** 3 * np.outer(d, d)
        held = np.r_[0, 3 * N : n] if pole else [0]
        self.free = np.setdiff1d(np.arange(n), held)
        self.active = np.isin(self.a, self.free) | np.isin(self.b, self.free)  # segments that can move
        self.M, self.K, self.n = M, K, n
        f = self.free
        self.Mi = np.linalg.inv(M[np.ix_(f, f)])
        self.weight = M.sum(1)[:, None] * self.g

    def constraints(self, r, v):
        """``G`` as an array ``(segment, node, 3)`` and the right-hand side ``b = -|v_b - v_a|^2`` of ``G r'' = b``."""
        e, k = r[self.b] - r[self.a], np.arange(self.n)
        G = np.zeros((self.n, self.n, 3))
        G[k, self.b], G[k, self.a] = e, -e
        return G[self.active][:, self.free], -((v[self.b] - v[self.a]) ** 2).sum(1)[self.active]

    def accelerations(self, r, v, stabilise=0.0):
        """Unconstrained accelerations, then the constraint forces that make them admissible."""
        G, b = self.constraints(r, v)
        if stabilise:  # Baumgarte
            e = r[self.b] - r[self.a]
            b = b - 2 * stabilise * np.einsum("kni,ni->k", G, v[self.free]) - stabilise**2 * ((e**2).sum(1) - self.h**2)[self.active] / 2
        a = self.Mi @ (self.weight - self.K @ r)[self.free]
        MiG = np.einsum("nm,kmi->kni", self.Mi, G)
        S = np.einsum("kni,lni->kl", G, MiG)  # G M^-1 G^T
        lam = np.linalg.solve(S, b - np.einsum("kni,ni->k", G, a))
        acc = np.zeros((self.n, 3))
        acc[self.free] = a + np.einsum("k,kni->ni", lam, MiG)
        return acc, lam

    def simulate(self, t, omega=OMEGA0, rtol=1e-8, atol=1e-10, stabilise=0.0):
        r0, v0 = self.r0, np.cross(omega, self.r0)
        shape = (self.n, 3)

        def rhs(_, y):
            r, v = y[: 3 * self.n].reshape(shape), y[3 * self.n :].reshape(shape)
            return np.concatenate([v.ravel(), self.accelerations(r, v, stabilise)[0].ravel()])

        sol = solve_ivp(rhs, (t[0], t[-1]), np.concatenate([r0.ravel(), v0.ravel()]), "DOP853", t, rtol=rtol, atol=atol)
        r, v = np.split(sol.y.T.reshape(len(t), 2, *shape), 2, axis=1)
        return r[:, 0], v[:, 0]

    def energy(self, r, v):
        """Kinetic, bending and weight energy."""
        q = lambda A, x: 0.5 * np.einsum("...ni,nm,...mi->...", x, A, x)
        return q(self.M, v), q(self.K, r), -np.einsum("...ni,ni->...", r, self.weight)

    def tension(self, r, v):
        """Axial force of the segments: ``lam_k (r_b - r_a)`` pushes node b outwards, hence the minus sign for tension."""
        return -self.accelerations(r, v)[1] * self.h[self.active]


def film(t, lines, file, title="", pivots=((0, 0, 0),), fps=25):
    """Film of the frame; ``lines``: (frames, points, 3), closed polygon with the corners at every quarter."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(projection="3d")
    n = lines.shape[1] // 4
    col = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
    legs = [ax.plot([], [], [], "-", color=c, lw=2.5, label=k)[0] for c, k in zip(col, ("A-B", "B-C", "C-D", "D-A"))]
    dots = ax.plot([], [], [], "o", color="k", ms=5)[0]
    trace = ax.plot([], [], [], "-", color="0.7", lw=0.8)[0]
    ax.plot(*np.array(pivots, dtype=float).T, "^", color="k", ms=9)
    size = 1.0
    ax.set(xlim=(-size, size), ylim=(-size, size), zlim=(-1.5 * size, 0.5 * size), xlabel="x [m]", ylabel="y [m]", zlabel="z [m]")
    ax.view_init(12, -65)
    ax.legend(loc="upper left", fontsize=8)
    label = ax.set_title("")

    def draw(k):
        p = lines[k]
        for c, leg in enumerate(legs):
            q = p[np.r_[c * n : (c + 1) * n, ((c + 1) * n) % (4 * n)]]
            leg.set_data_3d(*q.T)
        dots.set_data_3d(*p[::n].T)
        trace.set_data_3d(*lines[: k + 1, 2 * n].T)
        label.set_text(f"{title}  t = {t[k]:.2f} s")

    pathlib.Path(file).parent.mkdir(exist_ok=True)
    FuncAnimation(fig, draw, len(t)).save(file, PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    return str(file)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--film", action="store_true")
    ap.add_argument("--N", type=int, default=8, help="segments per rod (1: rigid rods)")
    ap.add_argument("--time", type=float, default=1.5)
    ap.add_argument("--pole", action="store_true", help="hold the leg D-A")
    a = ap.parse_args()
    flag = Flag(a.N, a.pole)
    t = np.linspace(0, a.time, int(50 * a.time) + 1)
    r, v = flag.simulate(t, omega=(0, 0, 2.0))
    en = np.array(flag.energy(r, v))
    e = np.linalg.norm(r[:, flag.b] - r[:, flag.a], axis=2)
    n, c = 3 * flag.free.size, flag.active.sum()
    print(f"N = {a.N}: {n} coordinates, {c} constraints, {n - c} degrees of freedom")
    print(f"energy: kinetic up to {en[0].max():.4f} J, bending up to {en[1].max():.5f} J; change of the sum {np.ptp(en.sum(0)):.1e} J")
    print(f"largest change of a segment length {np.abs(e - flag.h).max():.1e} m;  corner C at the end {r[-1, 2 * a.N].round(4)}")
    if a.film:
        print("written", film(t, r, pathlib.Path(__file__).parent / "results" / f"flag{'_pole' if a.pole else ''}_N{a.N}.gif", f"N = {a.N}",
                              [flag.r0[a.N * c] for c in ((0, 3) if a.pole else (0,))]))
