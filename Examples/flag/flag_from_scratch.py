"""Flexible flag at the end of a pendulum arm, from first principles (report, section "Quick start guide", lesson 9).

    python flag_from_scratch.py                       # spherical corners: numbers of the checks
    python flag_from_scratch.py --corners fixed       # corners rigidly connected (90 deg)
    python flag_from_scratch.py --film                # results/flag_spherical.gif, or flag_fixed.gif

O ---- arm ---- A ------ B       O: spherical joint on the ground.  The arm is rigid, a spherical joint at A holds the flag.
                |        |       Flag: four thin round rods A-B, B-C, C-D, D-A that bend (and twist, if the corners are fixed).
                D ------ C       Corners: "spherical" (each rod turns freely) or "fixed" (the rods keep their right angle, like a welded frame).

Only numpy and scipy are used.  Every rod is a chain of N rigid segments, the unknowns are the positions r of the nodes:

    M r'' + dV/dr = f + G^T lam          M constant;  f: weight
    g_k = (|r_b - r_a|^2 - h_k^2)/2 = 0  one per segment (the arm is one segment): G r'' = -|v_b - v_a|^2

Rods that meet in a corner share its node.  That is a spherical joint; V then contains only the bending of the rods, V = r^T K r / 2 with constant K.
Fixed corners add the energy of the corners and of the twist of the rods (``corner_energy``).
"""
import argparse
import pathlib

import numpy as np
from scipy.integrate import solve_ivp

# nylon rods, 2 mm diameter; arm: 0.5 m, 10 g
D, E, NU, RHO = 2e-3, 2.5e9, 0.39, 1140.0
PROP = dict(W=0.6, H=0.4, m=RHO * np.pi * D**2 / 4, EI=E * np.pi * D**4 / 64, GJ=E / (1 + NU) * np.pi * D**4 / 64, La=0.5, ma=0.010)
G_V = np.array([0.0, 0.0, -9.81])
OMEGA0 = np.array([0.0, 0.0, 2.0])  # initial rigid rotation about the vertical through O [rad/s]


def corner_points(La, W, H):
    """O, A, B, C, D at release: arm horizontal, flag spread in the vertical plane."""
    return np.array([[0, 0, 0], [La, 0, 0], [La + W, 0, 0], [La + W, 0, -H], [La, 0, -H]], dtype=float)


class Flag:
    """Nodes: ``N c`` is corner ``c`` (A, B, C, D = 0, 1, 2, 3), the last node is the pivot O."""

    def __init__(self, N=8, corners="spherical", g=G_V, W=0.6, H=0.4, m=PROP["m"], EI=PROP["EI"], GJ=PROP["GJ"], La=PROP["La"], ma=PROP["ma"]):
        assert corners in ("spherical", "fixed")
        self.N, self.corners, self.g, self.EI, self.GJ = N, corners, np.asarray(g, dtype=float), EI, GJ
        P, s, n = corner_points(La, W, H), np.arange(N) / N, 4 * N
        self.r0 = np.vstack([*((1 - s)[:, None] * P[1 + c] + s[:, None] * P[1 + (c + 1) % 4] for c in range(4)), P[:1]])
        self.a, self.b = np.r_[np.arange(n), n], np.r_[(np.arange(n) + 1) % n, 0]  # segments; the last one is the arm O-A
        self.h = np.linalg.norm(self.r0[self.b] - self.r0[self.a], axis=1)
        self.n, self.legs = n + 1, (W, H, W, H)
        mass = np.r_[m * self.h[:n], ma]
        M, K = np.zeros((n + 1, n + 1)), np.zeros((n + 1, n + 1))  # one scalar matrix serves x, y and z
        for a, b, mk in zip(self.a, self.b, mass):
            M[np.ix_([a, b], [a, b])] += mk / 6 * np.array([[2, 1], [1, 2]])
        for i in range(n):
            if i % N:  # inside a rod: V = EI/(2 h^3) |r_(i-1) - 2 r_i + r_(i+1)|^2
                j, d = [i - 1, i, (i + 1) % n], np.array([1.0, -2.0, 1.0])
                K[np.ix_(j, j)] += EI / self.h[i] ** 3 * np.outer(d, d)
        self.M, self.K = M, K
        self.Mi = np.linalg.inv(M[:-1, :-1])  # all nodes but the pivot
        self.weight = M.sum(1)[:, None] * self.g

    def constraints(self, r, v):
        """``G`` as an array ``(segment, node, 3)`` and the right-hand side ``b = -|v_b - v_a|^2`` of ``G r'' = b``."""
        e, k = r[self.b] - r[self.a], np.arange(self.n)
        G = np.zeros((self.n, self.n, 3))
        G[k, self.b], G[k, self.a] = e, -e
        return G[:, :-1], -((v[self.b] - v[self.a]) ** 2).sum(1)

    def corner_energy(self, r):
        """Energy of fixed corners, for states ``(..., node, 3)``; real or complex.

        At corner ``c`` the last segment of rod ``c-1`` (direction ``p``) and the first one of rod ``c`` (direction ``q``) keep a right angle:
        springs of the two half segments next to the corner in series.  ``p x q`` is the normal of the corner.  A rod is twisted by the
        angle between the normals of its two corners, the first one carried along the bent rod without turning about it.  The torque of the
        twist bends the half segments of the two neighbouring rods out of the plane: compliances in series again.
        """
        N = self.N
        t = (r[..., self.b[:-1], :] - r[..., self.a[:-1], :]) / self.h[:-1, None]
        cross = lambda a, b: np.stack([a[..., i] * b[..., j] - a[..., j] * b[..., i] for i, j in ((1, 2), (2, 0), (0, 1))], -1)
        dot = lambda a, b: (a * b).sum(-1)
        first, last = [t[..., N * c, :] for c in range(4)], [t[..., N * c - 1, :] for c in range(4)]
        V, h = 0.0, self.h[N * np.arange(4)]
        normal = [cross(last[c], first[c]) for c in range(4)]
        for c in range(4):
            V = V + self.EI / (h[c - 1] + h[c]) * dot(last[c], first[c]) ** 2
            d = normal[c]
            for i in range(N * c, N * c + N - 1):  # smallest rotation that turns t_i into t_(i+1); d is normal to t_i
                w, s = t[..., i + 1, :], t[..., i, :] + t[..., i + 1, :]
                d = d - (2 * dot(d, w) / dot(s, s))[..., None] * s
            end, axis = normal[(c + 1) % 4], last[(c + 1) % 4]
            twist = np.arctan(dot(cross(d, end), axis) / dot(d, end))
            V = V + 0.5 * twist**2 / (self.legs[c] / self.GJ + (h[c - 1] + h[(c + 1) % 4]) / (2 * self.EI))
        return V

    def internal(self, r):
        """``dV/dr``.  Bending of the rods: ``K r``; corners: derivative by complex steps."""
        F = self.K @ r
        if self.corners == "fixed":
            k = np.arange(3 * (self.n - 1))
            z = np.tile(r.astype(complex), (k.size, 1, 1))
            z[k, k // 3, k % 3] += 1e-30j
            F[:-1] += self.corner_energy(z).imag.reshape(-1, 3) / 1e-30
        return F

    def accelerations(self, r, v, stabilise=0.0):
        """Accelerations as if there were no constraints, then the constraint forces that make them admissible."""
        G, b = self.constraints(r, v)
        if stabilise:  # Baumgarte
            e = r[self.b] - r[self.a]
            b = b - 2 * stabilise * np.einsum("kni,ni->k", G, v[:-1]) - stabilise**2 * ((e**2).sum(1) - self.h**2) / 2
        a = self.Mi @ (self.weight - self.internal(r))[:-1]
        MiG = np.einsum("nm,kmi->kni", self.Mi, G)
        S = np.einsum("kni,lni->kl", G, MiG)  # G M^-1 G^T
        lam = np.linalg.solve(S, b - np.einsum("kni,ni->k", G, a))
        return np.vstack([a + np.einsum("k,kni->ni", lam, MiG), np.zeros(3)]), lam

    def simulate(self, t, omega=OMEGA0, rtol=1e-8, atol=1e-10, stabilise=0.0):
        shape = (self.n, 3)

        def rhs(_, y):
            r, v = y[: 3 * self.n].reshape(shape), y[3 * self.n :].reshape(shape)
            return np.concatenate([v.ravel(), self.accelerations(r, v, stabilise)[0].ravel()])

        y0 = np.concatenate([self.r0.ravel(), np.cross(omega, self.r0).ravel()])
        sol = solve_ivp(rhs, (t[0], t[-1]), y0, "DOP853", t, rtol=rtol, atol=atol)
        y = sol.y.T.reshape(len(t), 2, *shape)
        return y[:, 0], y[:, 1]

    def energy(self, r, v):
        """Kinetic, elastic and weight energy."""
        q = lambda A, x: 0.5 * np.einsum("...ni,nm,...mi->...", x, A, x)
        V = q(self.K, r) + (self.corner_energy(r) if self.corners == "fixed" else 0.0)
        return q(self.M, v), V, -np.einsum("...ni,ni->...", r, self.weight)

    def tension(self, r, v):
        """Axial force of the segments, the last one is the arm: ``lam_k (r_b - r_a)`` pushes node b outwards, hence the minus sign."""
        return -self.accelerations(r, v)[1] * self.h


def film(t, lines, file, title="", fps=25):
    """Film.  ``lines``: (frames, 4 n + 1, 3): closed polygon with the corners at every quarter, then the pivot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(projection="3d")
    n, O = lines.shape[1] // 4, lines[0, -1]
    col = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
    arm = ax.plot([], [], [], "-", color="0.25", lw=4, label="arm O-A")[0]
    legs = [ax.plot([], [], [], "-", color=c, lw=2.5, label=k)[0] for c, k in zip(col, ("A-B", "B-C", "C-D", "D-A"))]
    dots = ax.plot([], [], [], "o", color="k", ms=4)[0]
    trace = ax.plot([], [], [], "-", color="0.7", lw=0.8)[0]
    ax.plot(*O[:, None], "^", color="k", ms=9)
    ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), zlim=(-1.6, 0.6), xlabel="x [m]", ylabel="y [m]", zlabel="z [m]")
    ax.view_init(12, -65)
    ax.legend(loc="upper left", fontsize=8)
    label = ax.set_title("")

    def draw(k):
        p = lines[k]
        arm.set_data_3d(*np.stack([O, p[0]], 1))
        for c, leg in enumerate(legs):
            leg.set_data_3d(*p[np.r_[c * n : (c + 1) * n, ((c + 1) * n) % (4 * n)]].T)
        dots.set_data_3d(*p[: 4 * n : n].T)
        trace.set_data_3d(*lines[: k + 1, 2 * n].T)
        label.set_text(f"{title}  t = {t[k]:.2f} s")

    pathlib.Path(file).parent.mkdir(exist_ok=True)
    FuncAnimation(fig, draw, len(t)).save(file, PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    return str(file)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corners", default="spherical", choices=("spherical", "fixed"))
    ap.add_argument("--N", type=int, default=8, help="segments per rod (1: rigid rods)")
    ap.add_argument("--time", type=float, default=1.5)
    ap.add_argument("--film", action="store_true")
    a = ap.parse_args()
    flag, t = Flag(a.N, a.corners), np.linspace(0, a.time, int(25 * a.time) + 1)
    r, v = flag.simulate(t)
    en = np.array(flag.energy(r, v))
    e = np.linalg.norm(r[:, flag.b] - r[:, flag.a], axis=2)
    n, c = 3 * (flag.n - 1), flag.n
    print(f"{a.corners} corners, N = {a.N}: {n} coordinates, {c} constraints, {n - c} degrees of freedom")
    print(f"energy: kinetic up to {en[0].max():.4f} J, elastic up to {en[1].max():.5f} J; change of the sum {np.ptp(en.sum(0)):.1e} J")
    print(f"largest change of a segment length {np.abs(e - flag.h).max():.1e} m;  corner C at the end {r[-1, 2 * a.N].round(4)}")
    if a.film:
        print("written", film(t, r, pathlib.Path(__file__).parent / "results" / f"flag_{a.corners}.gif", f"{a.corners} corners"))
