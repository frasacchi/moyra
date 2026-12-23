"""Drawings of the quick start guide that replace the potato-shaped bodies of the textbooks by things one can hold.

    python guide_figures.py          # writes guide_*.pdf next to this file

One colour for one term of the equations, in all drawings:
black: fixed in space;  blue: frame of the body and what it sees;  grey: undeformed;  orange: deformation, gap or external force;  green: result.
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
BLACK, BLUE, GREY, ORANGE, GREEN = "#111111", "#1f5fbf", "#8a8a8a", "#d9541e", "#12805c"
plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "axes.formatter.use_mathtext": True, "font.size": 11})
rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def arrow(ax, p, q, color, label="", at=0.5, off=(0, 0), lw=2.0, size=13, **kw):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=12, **kw), zorder=6)
    if label:
        m = np.asarray(p) + at * (np.asarray(q) - np.asarray(p)) + off
        ax.text(*m, label, color=color, fontsize=size, ha="center", va="center", zorder=8)


def frame(ax, o, a, color, size=0.16, names=("", ""), lw=1.6):
    for k, n in enumerate(names):
        e = rot(a)[:, k] * size
        arrow(ax, o, o + e, color, lw=lw)
        if n:
            ax.text(*(o + 1.35 * e), n, color=color, fontsize=11, ha="center", va="center")


def panel(ax, title, xlim, ylim):
    ax.set(xlim=xlim, ylim=ylim, aspect="equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11.5, pad=6)


def words(fig, y, pieces, size=14, gap=0.004):
    """One line of text in several colours, centred at the height ``y`` of the figure."""
    r = fig.canvas.get_renderer()
    items = [fig.text(0, y, t, color=c, fontsize=size, va="center") for t, c in pieces]
    w = [i.get_window_extent(r).width / fig.bbox.width + gap for i in items]
    x = 0.5 - sum(w) / 2
    for i, wi in zip(items, w):
        i.set_x(x)
        x += wi


def save(fig, name):
    fig.savefig(HERE / f"guide_{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ---------------------------------------------------------------------- lesson 1
def momentum():
    P = np.array([[0.0, 0.0], [1.15, 0.25], [0.55, 0.95]])
    m = np.array([1.0, 1.6, 1.2])
    F = np.array([[-0.22, -0.32], [0.42, -0.10], [0.10, 0.40]])
    S = m @ P / m.sum()
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.7))
    ax = axs[0]
    panel(ax, "every force on every skater", (-0.4, 1.95), (-0.45, 1.62))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        d = (P[j] - P[i]) / np.linalg.norm(P[j] - P[i])
        ax.plot(*np.array([P[i], P[j]]).T, ":", color="0.8", lw=1)
        for a, s in ((i, 1), (j, -1)):
            arrow(ax, P[a] + 0.09 * s * d, P[a] + 0.36 * s * d, GREY, lw=1.8)
    for k in range(3):
        ax.add_patch(Circle(P[k], 0.05 + 0.02 * m[k], fc="white", ec=BLUE, lw=2, zorder=7))
        ax.text(*P[k], str(k + 1), ha="center", va="center", fontsize=10, color=BLUE, zorder=8)
        arrow(ax, P[k] + 0.09 * F[k] / np.linalg.norm(F[k]), P[k] + F[k] * 1.15, ORANGE, f"$f_{k + 1}$", at=1.0, off=0.10 * F[k] / np.linalg.norm(F[k]))
    ax.text(1.45, 1.05, "grey: pushes between them,\nin equal and opposite pairs", color="0.35", fontsize=9.5, ha="center")
    ax = axs[1]
    panel(ax, "after adding: the grey pairs are gone", (-0.2, 2.15), (-0.45, 1.62))
    for k in range(3):
        ax.add_patch(Circle(P[k], 0.05 + 0.02 * m[k], fc="white", ec="0.8", lw=1.5))
    q = S.copy()
    for k in range(3):
        arrow(ax, q, q + F[k] * 1.15, ORANGE, f"$f_{k + 1}$", off=((-0.10, 0.02), (0.0, -0.10), (0.11, 0.0))[k], lw=1.6)
        q = q + F[k] * 1.15
    ax.add_patch(Circle(S, 0.045, fc=GREEN, ec=GREEN, zorder=7))
    ax.text(S[0] - 0.02, S[1] + 0.12, "$S$", color=GREEN, fontsize=13)
    arrow(ax, S, q, GREEN, "$m\\,a_S$", at=1.0, off=(0.17, 0.06), lw=2.8)
    ax.text(1.55, 1.05, "the centre of mass $S$ moves\nlike one skater with all the mass", color=GREEN, fontsize=9.5, ha="center")
    words(fig, -0.01, [("$m\\,a_S$", GREEN), ("$\\ =\\ $", BLACK), ("$f_1+f_2+f_3$", ORANGE), ("$\\ +\\ $", BLACK), ("$(f_{12}+f_{21})+(f_{23}+f_{32})+(f_{31}+f_{13})$", GREY), ("$\\ \\ $each bracket is zero", GREY)], 12.5)
    save(fig, "momentum")


# ---------------------------------------------------------------------- lesson 3
def phone(ax, o, a, alpha=1.0, grey=False):
    T = Affine2D().rotate(a).translate(*o) + ax.transData
    ec = "0.75" if grey else BLACK
    ax.add_patch(FancyBboxPatch((-0.21, -0.42), 0.42, 0.84, boxstyle="round,pad=0,rounding_size=0.06", fc="0.97", ec=ec, lw=1.8, transform=T, alpha=alpha))
    ax.add_patch(Rectangle((-0.175, -0.34), 0.35, 0.60, fc="white", ec="0.85", lw=0.8, transform=T))
    ax.add_patch(Circle((0.12, 0.34), 0.035, fc=GREEN, ec=GREEN, transform=T, zorder=7))


def rigid():
    xi = np.array([0.12, 0.34])
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw=dict(width_ratios=(2.3, 1)))
    ax = axs[0]
    panel(ax, "seen from the room: the phone at two instants", (-0.1, 2.85), (-0.12, 1.5))
    O = np.zeros(2)
    frame(ax, O, 0, BLACK, 0.3, ("$x$", "$y$"))
    for o, a, k in ((np.array([0.85, 0.95]), 0.25, 1), (np.array([2.25, 0.75]), -1.15, 2)):
        phone(ax, o, a)
        p = o + rot(a) @ xi
        frame(ax, o, a, BLUE, 0.17)
        arrow(ax, O, o, BLACK, f"$r_0(t_{k})$", at=0.52, off=((0.17, -0.04), (0.08, -0.12))[k - 1])
        arrow(ax, o, p, BLUE, "$R\\,\\xi$", at=0.5, off=((0.19, -0.02), (0.03, 0.15))[k - 1])
        arrow(ax, O, p, GREEN, f"$x(t_{k})$", at=0.62, off=((-0.16, 0.10), (-0.10, 0.13))[k - 1], lw=1.5, linestyle="--")
    ax = axs[1]
    panel(ax, "seen from the phone: always the same", (-0.5, 0.62), (-0.62, 0.5))
    phone(ax, O, 0)
    frame(ax, O, 0, BLUE, 0.13)
    ax.text(0.085, -0.07, "$e_1$", color=BLUE, fontsize=11), ax.text(-0.13, 0.10, "$e_2$", color=BLUE, fontsize=11)
    arrow(ax, O, xi, BLUE, "$\\xi$", at=0.55, off=(0.075, -0.02))
    ax.text(0.30, 0.36, "lens", color=GREEN, fontsize=11, va="center")
    ax.text(0.0, -0.53, "$\\xi=(12,\\,34)$ mm, for ever", color=BLUE, fontsize=11, ha="center")
    words(fig, 0.02, [("$x$", GREEN), ("$\\ =\\ r_0$", BLACK), ("$\\ +\\ R\\,\\xi$", BLUE), ("      moves", GREEN), ("   =   where the phone is", BLACK), ("   +   how it is turned, times fixed numbers", BLUE)], 12.5)
    save(fig, "rigid")


# ---------------------------------------------------------------------- lesson 6
def rod(ax, p, q, color=BLUE, lw=9):
    ax.plot(*np.array([p, q]).T, "-", color="#cfe0f5", lw=lw, solid_capstyle="round", zorder=2)
    ax.plot(*np.array([p, q]).T, "-", color=color, lw=1.0, zorder=3)


def joint():
    O, ri, rj = np.array([0.0, 0.0]), np.array([0.45, 0.95]), np.array([1.95, 0.80])
    ai, aj = 0.35, 2.55
    ci, cj = rot(ai) @ [0.52, 0], rot(aj) @ [0.52, 0]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6))
    ax = axs[0]
    panel(ax, "pulled apart, to see the vectors", (-0.12, 2.6), (-0.08, 1.4))
    frame(ax, O, 0, BLACK, 0.22)
    for r, a, c, k, o1, o2 in ((ri, ai, ci, "i", (-0.12, 0.05), (-0.03, 0.12)), (rj, aj, cj, "j", (0.10, -0.10), (0.06, 0.12))):
        rod(ax, r - c, r + c)
        frame(ax, r, a, BLUE, 0.17)
        arrow(ax, O, r, BLACK, f"$r_{k}$", off=o1)
        arrow(ax, r, r + c, BLUE, f"$c_{k}$", off=o2)
        ax.add_patch(Circle(r + c, 0.035, fc="white", ec=BLACK, lw=1.5, zorder=7))
    arrow(ax, ri + ci, rj + cj, ORANGE, "gap $g$", off=(0.0, 0.10), lw=2.4)
    ax.text(-0.05, 1.02, "leg $i$", color=BLUE), ax.text(2.25, 0.72, "leg $j$", color=BLUE)
    ax = axs[1]
    panel(ax, "assembled: the gap is closed and stays closed", (-0.12, 2.6), (-0.08, 1.4))
    c0 = np.array([1.15, 0.95])
    rod(ax, c0 - 2 * ci, c0), rod(ax, c0 - 2 * cj, c0)
    ax.add_patch(Circle(c0, 0.045, fc="white", ec=BLACK, lw=1.8, zorder=9))
    for c, k, s in ((ci, "i", -1), (cj, "j", 1)):
        ax.add_patch(Arc(c0, 0.95, 0.95, theta1=np.degrees(np.arctan2(*(-c)[::-1])) - 16, theta2=np.degrees(np.arctan2(*(-c)[::-1])) + 16, color="0.45", lw=1.4))
    arrow(ax, c0 + [0.03, 0.05], c0 + [0.36, 0.33], ORANGE, "$\\lambda$ on leg $j$", at=1.0, off=(0.34, 0.02))
    arrow(ax, c0 - [0.03, 0.05], c0 - [0.36, 0.33], ORANGE, "$-\\lambda$ on leg $i$", at=1.0, off=(-0.05, -0.10))
    ax.text(1.20, 0.05, "both legs may turn freely (arcs):\nthe joint holds the point, not the direction", color="0.35", fontsize=9.5, ha="center")
    words(fig, 0.0, [("$g$", ORANGE), ("$\\ =\\ (r_j$", BLACK), ("$+c_j$", BLUE), ("$)-(r_i$", BLACK), ("$+c_i$", BLUE), ("$)$", BLACK), ("$\\ =0,\\quad \\dot g=0,\\quad \\ddot g=0$", ORANGE)], 14)
    save(fig, "joint")


def loop():
    O, A = np.array([0.0, 1.55]), np.array([0.62, 1.15])
    leg = lambda p, a, l: p + rot(a) @ [l, 0]
    B = leg(A, -0.12, 0.95)
    C = leg(B, -1.75, 0.68)
    # D from the lengths C-D and A-D
    d = A - C
    L, a, b = np.linalg.norm(d), 0.95, 0.68
    x = (L**2 + a**2 - b**2) / (2 * L)
    D = C + x * d / L + np.sqrt(a**2 - x**2) * rot(np.pi / 2) @ d / L
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.7))
    for ax, title in zip(axs, ("the flag is a closed ring of legs", "cut at D: an open chain, plus one condition")):
        panel(ax, title, (-0.3, 2.0), (-0.08, 1.75))
        ax.plot([-0.18, 0.18], [1.62, 1.62], color="0.4", lw=3)
        ax.plot(*np.array([O, A]).T, color="0.35", lw=5, solid_capstyle="round")
    def corner(ax, p, name, off, color=BLACK):
        ax.add_patch(Circle(p, 0.035, fc="white", ec=color, lw=1.7, zorder=8))
        ax.text(*(p + off), name, fontsize=12, color=color, ha="center", va="center")
    ax = axs[0]
    for p, q in ((A, B), (B, C), (C, D), (D, A)):
        rod(ax, p, q)
    for p, n, o in ((O, "O", (-0.13, -0.05)), (A, "A", (0.02, 0.13)), (B, "B", (0.12, 0.05)), (C, "C", (0.12, -0.04)), (D, "D", (-0.13, 0.0))):
        corner(ax, p, n, np.array(o))
    ax = axs[1]
    D2 = leg(A, np.arctan2(*(D - A)[::-1]) - 0.62, 0.68)
    D1 = leg(C, np.arctan2(*(D - C)[::-1]) - 0.22, 0.95)
    for p, q in ((A, B), (B, C), (C, D1), (A, D2)):
        rod(ax, p, q)
    for p, n, o in ((O, "O", (-0.13, -0.05)), (A, "A", (0.02, 0.13)), (B, "B", (0.12, 0.05)), (C, "C", (0.12, -0.04))):
        corner(ax, p, n, np.array(o))
    corner(ax, D1, "$D_1$", np.array([0.09, 0.15]), ORANGE), corner(ax, D2, "$D_2$", np.array([-0.17, 0.02]), ORANGE)
    ax.plot(*np.array([D1, D2]).T, ":", color=ORANGE, lw=1.6)
    u = (D2 - D1) / np.linalg.norm(D2 - D1)
    arrow(ax, D1 + 0.05 * u, D1 + 0.22 * u, ORANGE, "$\\lambda$", at=0.6, off=(0.04, -0.13), lw=2.4)
    arrow(ax, D2 - 0.05 * u, D2 - 0.22 * u, ORANGE, "$-\\lambda$", at=0.5, off=(-0.09, -0.13), lw=2.4)
    ax.text(1.30, 0.08, "the pair $\\lambda,-\\lambda$ is whatever\nforce keeps $D_1$ on $D_2$", color=ORANGE, fontsize=9.5, ha="center")
    save(fig, "loop")


# ---------------------------------------------------------------------- lesson 7
def flexible():
    s = np.linspace(0, 1, 80)
    psi = 1.25 * s - 0.35 * s**2
    shape = np.stack([np.r_[0, np.cumsum(np.cos((psi[1:] + psi[:-1]) / 2) * np.diff(s))], np.r_[0, np.cumsum(np.sin((psi[1:] + psi[:-1]) / 2) * np.diff(s))]])  # length 1
    k = int(np.argmin(np.abs(s - 0.8)))
    rho0, rho = np.array([s[k], 0.0]), shape[:, k]
    O = np.zeros(2)
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.9), gridspec_kw=dict(width_ratios=(1, 1, 1.45)))

    def body(ax, o, a, bent, ghost):
        T = lambda p: (np.asarray(o)[:, None] + rot(a) @ np.asarray(p).reshape(2, -1))
        ax.fill(*T([[-0.20, 0.20, 0.12, -0.13], [-0.03, -0.03, -0.15, -0.15]]), fc="#e6d3b3", ec="#a8895a", lw=1.2, zorder=3)
        line = T(np.stack([s, 0 * s]))
        if ghost:
            ax.plot(*line, "--", color=GREY, lw=1.6)
        ax.plot(*(T(shape) if bent else line), color=BLACK if bent else GREY, lw=4.5, solid_capstyle="round", zorder=4)
        frame(ax, np.asarray(o, dtype=float), a, BLUE, 0.17)
        return lambda p: T(p)[:, 0]

    ax = axs[0]
    panel(ax, "1  at rest, seen from the boat", (-0.22, 1.08), (-0.3, 0.85))
    T = body(ax, O, 0, False, False)
    arrow(ax, O - [0, 0.22], rho0 - [0, 0.22], GREY, "$\\rho_0$", off=(0.1, 0.075))
    ax.add_patch(Circle(rho0, 0.028, fc="white", ec=GREEN, lw=2, zorder=8)), ax.text(rho0[0], 0.09, "P", color=GREEN, fontsize=12, ha="center")
    ax.text(0.5, 0.62, "where P sits on the straight rod:\nnever changes", color="0.35", fontsize=10, ha="center")
    ax = axs[1]
    panel(ax, "2  bent, still seen from the boat", (-0.22, 1.08), (-0.3, 0.85))
    T = body(ax, O, 0, True, True)
    ax.add_patch(Circle(rho0, 0.022, fc="white", ec=GREY, lw=1.5, zorder=7)), ax.add_patch(Circle(rho, 0.028, fc="white", ec=GREEN, lw=2, zorder=8))
    ax.text(*(rho + [-0.08, 0.05]), "P", color=GREEN, fontsize=12)
    arrow(ax, O - [0, 0.22], rho0 - [0, 0.22], GREY, "$\\rho_0$", off=(0.1, 0.075)), arrow(ax, rho0, rho, ORANGE, "$u$", off=(0.09, 0.02), lw=2.6)
    arrow(ax, O, rho, BLUE, "$\\rho$", at=0.55, off=(-0.05, 0.08), lw=1.5)
    ax.text(0.22, 0.66, "the bending:\na few numbers $q_f$", color=ORANGE, fontsize=10, ha="center")
    ax = axs[2]
    panel(ax, "3  the same rod, seen from the shore", (-0.1, 1.95), (-0.14, 1.32))
    o, a = np.array([0.72, 0.34]), 0.42
    frame(ax, O, 0, BLACK, 0.24, ("$x$", "$y$"))
    T = body(ax, o, a, True, True)
    arrow(ax, O, o, BLACK, "$r_0$", at=0.72, off=(0.07, -0.10)), arrow(ax, o, T(rho0), GREY, "", lw=1.6), arrow(ax, T(rho0), T(rho), ORANGE, "$u$", off=(0.10, 0.02), lw=2.6)
    ax.text(*(T(rho0 * 0.80) + [0.03, -0.13]), "$\\rho_0$", color=GREY, fontsize=13)
    arrow(ax, O, T(rho), GREEN, "$x$", at=0.62, off=(-0.09, 0.08), lw=1.8, linestyle="--")
    ax.add_patch(Circle(T(rho0), 0.022, fc="white", ec=GREY, lw=1.5, zorder=7)), ax.add_patch(Circle(T(rho), 0.03, fc="white", ec=GREEN, lw=2, zorder=8))
    ax.text(*(T(rho) + [-0.13, 0.03]), "P", color=GREEN, fontsize=12)
    ax.add_patch(Arc(o, 0.62, 0.62, theta1=0, theta2=np.degrees(a), color=BLUE, lw=1.3)), ax.plot([o[0], o[0] + 0.42], [o[1], o[1]], color=BLUE, lw=0.8, ls=":")
    ax.text(o[0] + 0.36, o[1] + 0.035, "$R$", color=BLUE, fontsize=13)
    words(fig, 0.02, [("$x$", GREEN), ("$\\ =\\ r_0$", BLACK), ("$\\ +\\ R$", BLUE), ("$\\,(\\,\\rho_0$", GREY), ("$\\ +\\ u$", ORANGE), ("$\\,)$", GREY), ("        boat", BLACK), (" and its heading:", BLUE), (" 6 numbers", BLACK), (",   rod at rest: fixed", GREY), (",   bending: $q_f$", ORANGE)], 12.5)
    save(fig, "flexible")


if __name__ == "__main__":
    momentum(), rigid(), joint(), loop(), flexible()
    print(*sorted(p.name for p in HERE.glob("guide_*.pdf")))
