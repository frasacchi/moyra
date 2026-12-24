"""How dynamic divergence of the BAH wing is born: figures and film.

    python plots.py            # all; 'birth' and 'swap' and 'film' need Python only, 'map' and 'motion' the results of coco_bah.m
    python plots.py birth map swap motion film
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import bah_data as d
from bah_wing import FT, K_WING, bah_wing

HERE = pathlib.Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, INK, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#333333", "#9a9a9a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False})
# MSC Nastran, doublet lattice 24 x 12 boxes, fuselage free: (published fuselage mass / fuselage mass, dynamic divergence [ft/s], [rad/s]); fuselage held: static divergence
NASTRAN = ((1.0, 1836.8, 9.81), (1 / 3, 1703.8, 6.42), (0.1, 1650.0, 3.76), (0.0, 1624.9, 0.0))


class Straight:
    """Linear matrix of the straight wing as exact function of the airspeed [ft/s] and ``eps`` = published fuselage mass / fuselage mass, without the height.

    Airspeed: polynomial with the powers -1 ... 3.  Mass: ``J(m) = J_inf + D/(1 + k m)``, because ``m_b`` adds a matrix of rank one to the mass matrix."""

    POW = np.arange(-1, 4)

    def __init__(self, ae):
        J = lambda U, m: ae.jacobian(np.zeros(ae.nX), U_inf=U * FT, m_b=m * d.FUSELAGE)
        us, m = np.array([600.0, 1000.0, 1600.0, 2300.0, 3000.0]), (1.0, 2.0, 5.0)
        V = np.linalg.inv((us[:, None] / 1000) ** self.POW)
        P = [np.tensordot(V, np.array([J(u, a) for u in us]), 1) for a in m]
        a, b = P[0] - P[1], P[1] - P[2]
        r = (a * b).sum() / (b * b).sum() * (m[2] - m[1]) / (m[1] - m[0])
        self.k = k = (r - 1) / (m[2] - r * m[0])
        D = (P[0] - P[2]) / (1 / (1 + k * m[0]) - 1 / (1 + k * m[2]))
        keep = np.delete(np.arange(ae.nX), ae.system.index("plunge"))
        ix = np.ix_(range(5), keep, keep)
        self.P, self.D = (P[0] - D / (1 + k * m[0]))[ix], D[ix]
        s = lambda A: np.sort_complex((lambda l: l[abs(l) < 60])(np.linalg.eigvals(A)))
        for u, e in ((800.0, 0.3), (2600.0, 2.0)):
            assert abs(s(self(u, e)) - s(J(u, 1 / e)[np.ix_(keep, keep)])).max() < 1e-5

    def __call__(self, U, eps):
        return np.tensordot((U / 1000) ** self.POW.astype(float), self.P + self.D * (eps / (eps + self.k)), 1)

    def roots(self, U, eps):
        return np.linalg.eigvals(self(U, eps))

    def follow(self, s, speeds, eps):
        """The root closest to ``s`` at the first airspeed, followed in small steps (upper half plane)."""
        out = [s]
        for i, u in enumerate(speeds):
            l = self.roots(u, eps)
            l = l[l.imag >= -1e-9]
            guess = out[-1] if i < 2 else 2 * out[-1] - out[-2]
            out.append(l[np.argmin(abs(l - guess))])
        return np.array(out[1:])


def save(fig, name):
    (HERE / "results").mkdir(exist_ok=True)
    fig.savefig(HERE / "results" / f"{name}.png", dpi=170)
    plt.close(fig)


def results(name):
    from scipy.io import loadmat

    return loadmat(HERE / "results" / f"{name}.mat", simplify_cells=True)


def pair(l):
    """The slow pair among the roots."""
    p = l[(l.imag > 1e-6) & (l.imag < 9) & (l.real > -7)]
    return p[np.argmax(p.real)] if p.size else None


def birth(f):
    """Fuselage ten times as heavy as published: two real roots merge, oscillate, separate."""
    eps, held = 0.1, 1e-9
    U = np.arange(700.0, 2500.0, 2.0)
    P = [pair(f.roots(u, eps)) for u in U]
    on = np.array([p is not None for p in P])
    U1, U2 = U[on][0], U[on][-1]
    p = np.array([q for q in P if q is not None])
    UH = np.interp(0, p.real, U[on])
    wH = np.interp(UH, U[on], p.imag)
    real = lambda u, e: np.sort((lambda l: l[abs(l.imag) < 1e-9].real)(f.roots(u, e)))[::-1]
    before, after = U[U < U1], U[U > U2]
    heave = np.array([real(u, eps)[0] for u in before])
    # the divergence root comes out of the cluster of lag roots: followed backwards from the birth
    x, lag = p[0].real, []
    for u, h in zip(before[::-1], heave[::-1]):
        r = real(u, eps)
        r = r[r < h - 1e-6]
        x = r[np.argmin(abs(r - x))]
        lag.append(x)
    lag = np.array(lag[::-1])
    split = np.array([real(u, eps)[:2] for u in after])
    Uh = U[U > 1300]
    rh = np.array([(lambda r: r[abs(r) > 1e-6][0])(real(u, held)) for u in Uh])

    fig = plt.figure(figsize=(12.6, 5.6), layout="constrained")
    ax = fig.subplot_mosaic([["g", "p"], ["w", "p"]], width_ratios=(1.35, 1), height_ratios=(1.9, 1))
    g, w, q = ax["g"], ax["w"], ax["p"]
    n = before > 1000
    g.plot(before, heave, color=BLUE, lw=2.4)
    g.plot(before[n], lag[n], color=ORANGE, lw=2.4)
    g.plot(U[on], p.real, color=GREEN, lw=2.4)
    g.plot(after, split[:, 1], color=BLUE, lw=2.4)
    g.plot(after, split[:, 0], color=ORANGE, lw=2.4)
    g.plot(Uh, rh, "--", color=GREY, lw=1.4)
    g.axhline(0, color=INK, lw=0.8)
    g.set(ylim=(-7, 9), xlim=(700, 2500), ylabel="growth rate [1/s]")
    g.text(760, 0.35, "rise or fall of the fuselage dies out", color=BLUE)
    g.text(1000, -4.6, "divergence root", color="#b8481a", va="center")
    g.text(1560, 4.2, "divergence root,\nfuselage held", color=GREY, ha="right")
    g.annotate("", (1782, rh[np.argmin(abs(Uh - 1782))]), (1565, 4.4), arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    g.annotate(f"birth {U1:.0f}", (U1, p[0].real), (1450, -5.6), arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    g.annotate(f"dynamic divergence {UH:.0f}", (UH, 0), (1790, -3.0), arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    g.annotate(f"end of the oscillation {U2:.0f}", (U2, p[-1].real), (1790, 7.6), arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    w.plot(U[on], p.imag, color=GREEN, lw=2.4)
    for a, b in ((700, U1), (U2, 2500)):
        w.plot([a, b], [0, 0], color=INK, lw=1.6)
    w.set(xlim=(700, 2500), ylim=(-0.15, 4.2), xlabel="airspeed [ft/s]", ylabel="frequency\n[rad/s]")
    for a in (g, w):
        for u, y in ((U1, p[0].real if a is g else 0), (UH, 0 if a is g else wH), (U2, p[-1].real if a is g else 0)):
            a.plot(u, y, "o", ms=7, mfc="w", mec=INK, zorder=5)
    # ---- root plane
    r0 = np.sqrt(KAPPA * eps)
    a = np.linspace(0, np.pi, 100)
    q.plot(r0 * np.cos(a), r0 * np.sin(a), "--", color=GREY, lw=1.4)
    q.plot(p.real, p.imag, color=GREEN, lw=2.4)
    q.plot(heave, 0 * heave, color=BLUE, lw=4, solid_capstyle="butt")
    q.plot(lag[n], 0 * lag[n], color=ORANGE, lw=4, solid_capstyle="butt")
    q.plot(split[:, 1], 0 * after, color=BLUE, lw=4, solid_capstyle="butt")
    q.plot(split[:, 0], 0 * after, color=ORANGE, lw=4, solid_capstyle="butt")
    for x0, x1, c in ((-0.7, -2.4, BLUE), (-6.4, -4.7, ORANGE), (3.2, 1.9, BLUE), (4.0, 6.0, ORANGE)):
        q.annotate("", (x1, 0.32), (x0, 0.32), arrowprops=dict(arrowstyle="->", color=c, lw=1.6))
    for x, y, s, t in ((p[0].real, 0, f"{U1:.0f} ft/s", (-5.6, 0.9)), (0, wH, f"{UH:.0f} ft/s, {wH:.2f} rad/s", (0.25, wH + 0.35)), (p[-1].real, 0, f"{U2:.0f} ft/s", (4.1, 0.9))):
        q.plot(x, y, "o", ms=7, mfc="w", mec=INK, zorder=5)
        q.annotate(s, (x, y), t)
    q.annotate("two-state theory:\ncircle", (r0 * np.cos(2.45), r0 * np.sin(2.45)), (-6.7, 3.4), color=GREY, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    q.axvline(0, color=INK, lw=0.8)
    q.set(xlim=(-7, 7), ylim=(-0.2, 6), xlabel="growth rate [1/s]", ylabel="frequency [rad/s]", title="the same roots in the complex plane")
    g.set_title("BAH wing, fuselage ten times as heavy as published")
    save(fig, "bah_birth")
    print(f"birth {U1:.0f}, dynamic divergence {UH:.1f} ({wH:.3f} rad/s), end {U2:.0f} ft/s")


UD, MU, KAPPA = 1715.0, 0.017454, 134.0  # static divergence [ft/s], slope of the divergence root [1/s per ft/s] and omega^2 m_b/m_published for a heavy fuselage, see theory()


def theory(f):
    """Constants of ``s^2 - MU (U - UD) s + KAPPA eps = 0`` from the wing with a very heavy fuselage."""
    root = lambda u: max(l.real for l in f.roots(u, 0.0) if abs(l.imag) < 1e-9 and abs(l) > 1e-6)
    a, b = 1690.0, 1740.0
    while b - a > 1e-6:
        m = (a + b) / 2
        a, b = (a, m) if root(m) > 0 else (m, b)
    w = max((l for l in f.roots(b, 1e-4) if 0 < l.imag < 1), key=lambda l: l.real).imag
    out = b, (root(b + 5) - root(b - 5)) / 10, w**2 / 1e-4
    assert np.allclose(out, (UD, MU, KAPPA), rtol=2e-3), out
    print("static divergence %.2f ft/s, slope %.5f, kappa %.1f" % out)


def map_(f):
    """Plane of airspeed and fuselage mass, all curves from COCO."""
    h, m, s = results("hopf"), results("merge"), results("swap")["out"]
    fig, ax = plt.subplots(figsize=(10.2, 6.0), layout="constrained")
    r = np.linspace(0.02, 1.7, 300)
    order = lambda c: np.argsort(c["r"])
    lo, hi = (np.interp(r, c["r"][order(c)], c["U"][order(c)]) for c in (m["birth"], m["end"]))
    ax.fill_betweenx(r, lo, hi, color=BLUE, alpha=0.09, lw=0)  # not green: green means stable in the maps of maps.py
    ax.plot(m["birth"]["U"], m["birth"]["r"], color=BLUE, lw=2.2)
    ax.plot(m["end"]["U"], m["end"]["r"], color=BLUE, lw=2.2)
    ax.plot(h["dynamic"]["U"], h["dynamic"]["r"], color=ORANGE, lw=2.6)
    ax.plot(h["flutter"]["U"], h["flutter"]["r"], color=INK, lw=1.8)
    x = np.linspace(0, 0.42, 2)
    for sign in (-1, 1):
        ax.plot(UD + sign * 2 * np.sqrt(KAPPA) / MU * x, x, "--", color=GREY, lw=1.3)
    ax.plot(UD, 0, "*", ms=17, color=ORANGE, mec=INK, zorder=6, clip_on=False)
    ax.annotate("origin: both roots are zero\n(static divergence, infinitely heavy fuselage)", (UD, 0.0), (2095, 0.045), arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    for p, t, xy in zip(s, ("A: slow pair and wing bending\nexchange their identity", "B: slow pair and flutter mode\nexchange their identity"), ((1010, 1.52), (2330, 1.52))):
        ax.plot(p["U"], p["r"], "D", ms=8, mfc="w", mec=INK, zorder=6)
        ax.annotate(t, (p["U"], p["r"]), xy, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.plot([u for _, u, _ in NASTRAN], [np.sqrt(e) for e, _, _ in NASTRAN], "s", ms=7, mfc="w", mec=ORANGE, mew=1.6, label="Nastran, doublet lattice: divergence", clip_on=False, zorder=5)
    ax.text(845, 0.93, "birth: two real roots merge", color=BLUE, rotation=-33, ha="left", va="center")
    ax.text(2790, 1.08, "end: pair splits\ninto two real roots", color=BLUE, ha="right", va="center")
    ax.text(1960, 0.80, "dynamic\ndivergence", color="#b8481a", ha="left", va="center")
    ax.text(1078, 1.20, "flutter\nstarts", color=INK, ha="left", va="center")
    ax.text(2170, 0.52, "flutter\nends", color="#b8481a", ha="left", va="center")
    ax.text(1590, 0.60, "slow pair\noscillates,\ndamped", color=BLUE, ha="center", va="center")
    ax.text(2330, 0.80, "slow pair\noscillates,\ngrows", color=BLUE, ha="left", va="center")
    ticks = ((0, "∞"), (np.sqrt(0.1), "10"), (np.sqrt(1 / 3), "3"), (1, "1  (published)"), (np.sqrt(2), "0.5"), (np.sqrt(1 / 0.35), "0.35"))
    ax.set_yticks([t for t, _ in ticks], [t for _, t in ticks])
    ax.set(xlim=(800, 2900), ylim=(0, 1.72), xlabel="airspeed [ft/s]", ylabel="fuselage mass / published mass   (axis linear in 1/√mass)")
    ax.plot([], [], "--", color=GREY, lw=1.3, label="two-state theory")
    ax.legend(loc="lower left")
    save(fig, "bah_map")


def swap(f):
    """Slow pair and bending mode just beside the point where they coincide."""
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.9), layout="constrained", sharey=True, sharex=True)
    for ax, mass, title in zip(axs, (1.4, 0.85), ("fuselage 40 % heavier than published", "fuselage 15 % lighter than published")):
        eps, U = 1 / mass, np.arange(1150.0, 2400.0, 0.5)
        l = f.roots(U[0], eps)
        slow = f.follow(l[np.argmin(abs(l - (-5.3 + 1.8j)))], U, eps)
        bend = f.follow(l[np.argmin(abs(l - (-5.0 + 15.3j)))], U, eps)
        for s, c in ((slow, BLUE), (bend, ORANGE)):
            keep = s.real > -14
            ax.plot(s.real[keep], s.imag[keep], color=c, lw=2.4)
            for u in (1200, 1400, 1500, 1600, 1800, 2000):
                i = int(np.argmin(abs(U - u)))
                if s.real[i] > -12.5:
                    ax.plot(s.real[i], s.imag[i], "o", ms=5, color=c, mec="w", mew=0.8)
                    ax.annotate(f"{u}", (s.real[i], s.imag[i]), (4, 5), textcoords="offset points", fontsize=8.5, color=INK)
        ax.axvline(0, color=INK, lw=0.8)
        win = "slow pair" if slow.real.max() > bend.real.max() else "bending mode"
        i = np.argmax((slow if win == "slow pair" else bend).real > 0)
        s = (slow if win == "slow pair" else bend)[i]
        ax.plot(s.real, s.imag, "o", ms=8, mfc="w", mec=INK, zorder=6)
        ax.annotate(f"{win}\nunstable from\n{U[i]:.0f} ft/s", (s.real, s.imag), (1.0, s.imag + 1.9), arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
        ax.set(title=title, xlabel="growth rate [1/s]", xlim=(-13, 4.5), ylim=(0, 17))
        ax.text(slow[0].real - 1.6, slow[0].imag, "slow pair", color=BLUE, ha="right", va="center")
        ax.text(bend[0].real - 1.6, bend[0].imag, "wing bending", color="#b8481a", ha="right", va="center")
        print(f"mass {mass}: {win} becomes unstable at {U[i]:.0f} ft/s, {s.imag:.2f} rad/s")
    axs[0].set_ylabel("frequency [rad/s]")
    save(fig, "bah_swap")


def mode(ae, U0, U1, mass):
    """Dynamic divergence between two airspeeds [ft/s]: ``(U, omega, eigenvector)`` at growth zero."""
    def at(U):
        lam, V = np.linalg.eig(ae.jacobian(np.zeros(ae.nX), U_inf=U * FT, m_b=mass * d.FUSELAGE))
        k = np.flatnonzero((lam.imag > 0.05) & (lam.imag < 12))
        k = k[np.argmax(lam[k].real)]
        return lam[k], V[:, k]

    while U1 - U0 > 1e-4:
        m = (U0 + U1) / 2
        U0, U1 = (U0, m) if at(m)[0].real > 0 else (m, U1)
    return U1, *at(U1)


def twist_and_height(ae, X):
    m0, m = ae.mesh(np.zeros(ae.nX)), ae.mesh(X)
    chord = np.linalg.norm(m0["LE"][:, -1] - m0["TE"][:, -1])
    return np.degrees(((m["LE"] - m["TE"])[2, -1]) / chord), m["EA"][2, 0]


def motion(f):
    """One period of dynamic divergence, and what follows beyond the two divergence speeds (COCO)."""
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.6), layout="constrained")
    ae, ax = f.ae, axs[0]
    U, s, v = mode(ae, 1700, 1800, 10)
    e = 1e-5
    lin = [np.array(twist_and_height(ae, e * a)) / e for a in (v.real, v.imag)]
    a, h = lin[0] + 1j * lin[1]  # twist [deg], height [m]
    c = np.exp(-1j * np.angle(a)) / abs(a)
    a, h = a * c, h * c
    t = np.linspace(0, 2, 300)
    osc = lambda z: (z * np.exp(2j * np.pi * t)).real
    vel = s * h
    ax.plot(t, osc(a), color=ORANGE, lw=2.4)
    ax.plot(t, osc(vel) / abs(vel), color=BLUE, lw=2.4)
    lag = -np.angle(vel / a) / (2 * np.pi) % 1
    ax.axhline(0, color=INK, lw=0.8)
    ax.set(xlabel="time / period", yticks=(-1, 0, 1), ylim=(-1.2, 1.5), xlim=(0, 2), title=f"one oscillation at {U:.0f} ft/s, fuselage ten times as heavy")
    ax.text(0.02, 1.10, "twist of the wing tip\n(gives lift)", color="#b8481a", va="bottom", fontsize=9.5)
    ax.text(1 + lag, 1.10, "upward speed of the fuselage\n(takes incidence away)", color=BLUE, va="bottom", ha="center", fontsize=9.5)
    print(f"{U:.1f} ft/s, {s.imag:.3f} rad/s: fuselage speed follows the twist by {lag:.3f} periods; {abs(vel):.3f} m/s and {abs(h):.3f} m per degree of twist")
    ax = axs[1]
    r = results("cycles")
    for k, col, name in (("static", INK, "held: static shape"), ("ten", GREEN, "free, 10 x mass: cycle"), ("one", ORANGE, "free, published mass: cycle")):
        o = np.argsort(np.abs(r[k]["twist"]))
        x, y = r[k]["U"][o], np.abs(r[k]["twist"])[o]
        ax.plot(x - x[0], y, ":", color=col, lw=2.4, label=f"{name}, from {x[0]:.0f} ft/s")
        print(k, "amplitude", y[-1].round(2), "deg at", x[-1].round(1), "slope", ((x[-1] - x[0]) / y[-1] ** 2).round(3), "ft/s per deg^2")
    ax.plot(0, 0, "o", ms=8, mfc="w", mec=INK, zorder=5, clip_on=False)
    ax.set(xlabel="airspeed minus onset [ft/s]", ylabel="amplitude of the tip twist [deg]", title="shapes and cycles that start at the onset (all unstable)", ylim=(0, 2), xlim=(-3, 1))
    ax.axvline(0, color=INK, lw=0.8)
    ax.legend(loc="upper right")
    save(fig, "bah_motion")


def film(f):
    """Dynamic divergence of the wing with the published fuselage, as linear mode."""
    from moyra.multibody.visual import animate

    ae = f.ae
    U, s, v = mode(ae, 1900, 2100, 1)
    e = 1e-5
    a = sum(np.array(twist_and_height(ae, e * x))[0] / e * c for x, c in ((v.real, 1), (v.imag, 1j)))
    v = v * np.exp(-1j * np.angle(a)) * 1.5 / abs(a)  # 1.5 degrees of twist
    t = np.linspace(0, 2 * 2 * np.pi / s.imag, 61)
    X = (v[:, None] * np.exp(1j * s.imag * t)).real
    animate(ae, t, X, HERE / "results" / "bah_film.gif", fps=20, title=f"dynamic divergence, {U:.0f} ft/s, {s.imag:.1f} rad/s", U_inf=U * FT)


if __name__ == "__main__":
    ae = bah_wing()
    f = Straight(ae)
    f.ae = ae
    theory(f)
    for step in sys.argv[1:] or ["birth", "map", "swap", "motion", "film"]:
        {"birth": birth, "map": map_, "swap": swap, "motion": motion, "film": film}[step](f)
