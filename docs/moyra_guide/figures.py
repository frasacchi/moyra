"""Drawings of the guide: gen/fig_*.pdf.  Helpers and colours of ``docs/eom_report/guide_figures.py``.

black: fixed in space;  blue: body frame;  grey: undeformed;  orange: deformation, free motion or force;  green: result.
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "docs" / "eom_report")]
from guide_figures import BLACK, BLUE, GREEN, GREY, ORANGE, arrow, frame, panel, plt, rot  # noqa: E402
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

from moyra.beam.shapes import shape_set  # noqa: E402
from moyra.multibody.aero import graded_strips  # noqa: E402
from moyra.multibody.symbolic import gauss_points, integration_row  # noqa: E402

GEN = HERE / "gen"


def save(fig, name):
    fig.savefig(GEN / f"fig_{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def class_map():
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.set(xlim=(0, 11), ylim=(0, 5.6))
    ax.axis("off")

    def box(x, y, w, h, title, lines, color, fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fill, ec=color, lw=1.4))
        ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="center", fontsize=10.5, color=color, fontweight="bold", family="DejaVu Sans")
        for k, l in enumerate(lines):
            ax.text(x + w / 2, y + h - 0.47 - 0.235 * k, l, ha="center", va="center", fontsize=8.6, family="DejaVu Sans Mono", color=BLACK)

    def link(p, q, text="", off=(0, 0)):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color="0.35", lw=1.2, shrinkA=2, shrinkB=2))
        if text:
            ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, fontsize=8, color="0.3", ha="center", va="center", family="DejaVu Sans")

    g, b, r = "#12805c", "#1f5fbf", "#8a5a00"
    ax.text(0.05, 5.47, "Route 1: energies, Lagrange", fontsize=10, family="DejaVu Sans", color=r)
    ax.text(3.9, 5.47, "Route 2: exact beams, bodies and joints (this guide)", fontsize=10, family="DejaVu Sans", color=b)
    box(0.05, 4.1, 3.3, 1.15, "Parameters", ["ModelSymbol, ModelVector", "ModelMatrix", "DynamicModelParameters"], "0.25", "#f3f3f3")
    box(0.05, 2.6, 3.3, 1.15, "Frames and elements", ["HomogenousFrame", "RigidElement, Spring, Damper", "ModalElement"], r, "#fbf3e2")
    box(0.05, 1.1, 3.3, 1.15, "SymbolicModel", ["FromElementsAndForces", "M, f, linearise", "NumericModel"], r, "#fbf3e2")
    box(3.9, 4.1, 3.3, 1.15, "Bodies", ["SymbolicBeam", "SymbolicRigidBody", "SymbolicJoint"], b, "#e9f0fb")
    box(3.9, 2.35, 3.3, 1.4, "SymbolicMultibodySystem", ["M, f, Q, A, b, S, s0", "Tape, compile, closed_form", "ffwt_system(...)", "analysis.equilibrium"], b, "#e9f0fb")
    box(3.9, 0.6, 3.3, 1.4, "AeroelasticSystem", ["Segment, LiftingLine", "rhs, jacobian, trim", "stability, hopf, energy", "ffwt_aeroelastic(...)"], b, "#e9f0fb")
    box(7.75, 4.1, 3.2, 1.15, "Numeric twins (checks)", ["EulerChebyshevBeam", "BeamBody, RigidBody, Joint", "MultibodySystem"], "0.25", "#f3f3f3")
    box(7.75, 2.35, 3.2, 1.4, "MATLAB class", ["export_matlab", "get_dUdt, get_dXdt", "get_dFdX, get_dFdP", "ode15s, COCO"], g, "#e6f3ec")
    box(7.75, 0.6, 3.2, 1.4, "Compiled (needs JAX)", ["CompiledWing", "CompiledSystem", "compiled.matlab.export", "C code, MEX file"], g, "#e6f3ec")
    link((1.7, 4.1), (1.7, 3.77)); link((1.7, 2.6), (1.7, 2.27)); link((3.37, 4.67), (3.88, 4.67))
    link((5.55, 4.1), (5.55, 3.77)); link((5.55, 2.35), (5.55, 2.02))
    link((7.22, 4.67), (7.73, 4.67), "same", (0, 0.13)); link((7.22, 3.05), (7.73, 3.05)); link((7.22, 1.55), (7.73, 2.45)); link((7.22, 1.2), (7.73, 1.2))
    ax.add_patch(FancyArrowPatch((3.37, 1.3), (3.75, 0.3), connectionstyle="arc3,rad=0.25", arrowstyle="-", color="0.35", lw=1.2))
    ax.add_patch(FancyArrowPatch((3.75, 0.3), (11.0, 0.3), arrowstyle="-", color="0.35", lw=1.2))
    ax.add_patch(FancyArrowPatch((11.0, 0.3), (10.97, 2.4), arrowstyle="-|>", mutation_scale=11, color="0.35", lw=1.2))
    ax.text(7.3, 0.14, "to_matlab_class", fontsize=8, color="0.3", family="DejaVu Sans Mono", ha="center")
    save(fig, "map")


def beam():
    """Side view of a bent beam: heading, station, the integral of the position."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.5), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axs[0]
    panel(ax, "", (-0.25, 2.2), (-0.32, 1.12))
    s = np.linspace(0, 2, 201)
    th = 0.95 * (s / 2) ** 1.3
    y, z = np.concatenate([[0], np.cumsum(np.cos(th[:-1])) * 0.01]), np.concatenate([[0], np.cumsum(np.sin(th[:-1])) * 0.01])
    ax.plot([0, 2], [0, 0], color=GREY, lw=7, alpha=0.35, solid_capstyle="butt")
    ax.plot(y, z, color=BLUE, lw=7, alpha=0.35, solid_capstyle="butt")
    ax.plot(y, z, color=BLUE, lw=1.6)
    ax.plot([0, 0], [-0.17, 0.17], color=BLACK, lw=3)
    for k in range(6):
        ax.plot([-0.07, 0], [-0.17 + 0.057 * k, -0.12 + 0.057 * k], color=BLACK, lw=1)
    frame(ax, np.zeros(2), 0, BLACK, 0.3, ("$y$", "$z$"))
    i = 140
    p, a = np.array([y[i], z[i]]), th[i]
    frame(ax, p, a, BLUE, 0.3, (r"", r"$\bar{\mathbf{e}}_z$"))
    ax.text(p[0] + 0.33 * np.cos(a) + 0.07, p[1] + 0.33 * np.sin(a) - 0.07, r"$\bar{\mathbf{e}}_y$", color=BLUE, fontsize=12)
    ax.plot([p[0], p[0] + 0.5], [p[1], p[1]], color=GREY, lw=1, ls="--")
    ax.add_patch(Arc(p, 0.72, 0.72, theta1=0, theta2=np.degrees(a), color=ORANGE, lw=1.8))
    ax.text(p[0] + 0.44, p[1] + 0.1, r"$\theta(s)$", color=ORANGE, fontsize=14)
    arrow(ax, (0, 0), p, GREEN, r"$\bar{\mathbf{p}}(s)=\int_0^s\bar{\mathbf{e}}_y\,\mathrm{d}\tilde s$", 0.62, (-0.36, 0.2), lw=1.8, size=13)
    for x in (0.09, 0.3, 0.6, 0.95):
        j = int(100 * x)
        ax.plot(y[j], z[j], "o", color=ORANGE, ms=5, zorder=7)
        arrow(ax, (y[j], z[j]), (y[j] + 0.13 * np.cos(th[j]), z[j] + 0.13 * np.sin(th[j])), ORANGE, lw=1.3)
    ax.text(0.62, -0.2, "Gauss points: here the angles are evaluated", color=ORANGE, fontsize=10)
    ax.text(1.55, -0.075, "undeformed", color=GREY, fontsize=10)
    ax.set_title("Position from headings: every section angle turns all that follows", fontsize=11.5)
    ax = axs[1]
    xi = np.linspace(0, 1, 201)
    B, _ = shape_set(4, xi, 1.0)
    for k, (c, ls) in enumerate(zip((BLUE, ORANGE, GREEN, "0.45"), ("-", "-", "-", "--"))):
        ax.plot(xi, B[k], color=c, lw=2, ls=ls)
        ax.text(1.02, B[k, -1] + (0.09 if k in (0, 1) else -0.09), f"$B_{k + 1}$", color=c, fontsize=12, va="center")
    g, _ = gauss_points(8)
    ax.plot(g, 0 * g, "o", color="k", ms=4)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set(xlabel=r"$\xi=s/L$", xlim=(0, 1.1), ylim=(-1.25, 1.25))
    ax.set_title("Shape functions; dots: 8 Gauss points", fontsize=11.5)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout()
    save(fig, "beam")


def angles():
    """The three rotations psi, theta, phi, each seen along its axis."""
    fig, axs = plt.subplots(1, 3, figsize=(11, 2.9))
    data = [("1.  Bend in the plane: turn by $\\psi$", -0.5, ("$y$", "$z$ out"), r"$\psi$", "seen from above", "x", "y"),
            ("2.  Bend up: turn by $\\theta$", 0.55, ("$y$", "$z$"), r"$\theta$", "seen along the chord", "y", "z"),
            ("3.  Twist: turn by $\\phi$", 0.0, ("$x$", "$z$"), r"$\phi$", "seen along the beam", "x", "z")]
    for ax, (title, a, _, sym, view, h, v) in zip(axs, data):
        panel(ax, title, (-0.62, 1.15), (-0.62, 0.72))
        ax.text(0.27, -0.58, view, fontsize=9.5, color="0.35", ha="center")
        if sym != r"$\phi$":
            q = rot(a) @ [1, 0]
            ax.plot([0, 1], [0, 0], color=GREY, lw=9, alpha=0.35)
            ax.plot([0, q[0]], [0, q[1]], color=BLUE, lw=9, alpha=0.4)
            ax.add_patch(Arc((0, 0), 1.3, 1.3, theta1=min(0, np.degrees(a)), theta2=max(0, np.degrees(a)), color=ORANGE, lw=2))
            ax.text(0.76, 0.33 * np.sign(a) * 0.62, sym, color=ORANGE, fontsize=17, va="center")
            arrow(ax, (0, 0), (0, 0.45), BLACK, lw=1.4) if h == "y" else arrow(ax, (0, 0), (0, -0.45), BLACK, lw=1.4)
            ax.text(-0.08, 0.45 if h == "y" else -0.45, "$z$" if h == "y" else "$x$", fontsize=12, ha="right", va="center")
            ax.text(1.08, 0, "$y$", fontsize=12, va="center", color=GREY)
        else:
            t = np.linspace(0, 2 * np.pi, 100)
            foil = np.stack([0.55 * np.cos(t), 0.075 * np.sin(t) * (1 + 0.55 * np.cos(np.pi - t))])
            for ang, c in ((0, GREY), (-0.45, BLUE)):
                w = rot(ang) @ foil
                ax.fill(w[0] + 0.25, w[1], color=c, alpha=0.4)
            ax.add_patch(Arc((0.25, 0), 1.25, 1.25, theta1=-np.degrees(0.45), theta2=0, color=ORANGE, lw=2))
            ax.text(0.98, -0.17, sym, color=ORANGE, fontsize=17, va="center")
            arrow(ax, (0.25, 0), (0.25, 0.45), BLACK, lw=1.4)
            ax.text(0.17, 0.45, "$z$", fontsize=12, ha="right", va="center")
            ax.text(-0.42, 0.13, "leading edge up:\npositive twist", fontsize=9, color=BLUE, ha="center")
            ax.text(0.9, 0.05, "$x$", fontsize=12, color=GREY)
    fig.tight_layout()
    save(fig, "angles")


def hinge():
    """Planform with the flared hinge line, and the view along the hinge."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1.45, 1]))
    ax = axs[0]
    panel(ax, "From above: hinge triad carried by the wing", (-0.3, 3.3), (-0.95, 0.95))
    lam, c, L, Lf = np.radians(-20), 0.55, 2.0, 0.95  # drawn with y to the right, x (flow) downwards
    P = lambda x, y: (y, -x)
    le, te = -0.4 * c, 0.6 * c
    yh = lambda x: L + x * np.tan(lam)
    ax.add_patch(Polygon([P(le, 0), P(le, yh(le)), P(te, yh(te)), P(te, 0)], fc=BLUE, alpha=0.18, ec=BLUE, lw=1.3))
    ax.add_patch(Polygon([P(le, yh(le)), P(le, L + Lf), P(te, L + Lf), P(te, yh(te))], fc=ORANGE, alpha=0.2, ec=ORANGE, lw=1.3))
    ax.plot(*zip(P(0, 0), P(0, L)), color=BLUE, lw=2.5)
    ax.plot(*zip(P(0, L), P(0, L + Lf)), color=ORANGE, lw=2.5)
    h, n1 = np.array([np.cos(lam), np.sin(lam)]), np.array([-np.sin(lam), np.cos(lam)])
    o = np.array(P(0, L))
    arrow(ax, o - 0.42 * np.array(P(*h)), o + 0.78 * np.array(P(*h)), GREEN, r"$\mathbf{h}$", 1.0, (-0.1, -0.06), size=15)
    arrow(ax, o, o + 0.6 * np.array(P(*n1)), GREEN, r"$\mathbf{n}_1$", 1.0, (0.12, 0.02), size=15)
    ax.plot([o[0], o[0]], [o[1], o[1] - 0.8], color=GREY, ls="--", lw=1.2)
    ax.add_patch(Arc(o, 1.05, 1.05, theta1=-90 + np.degrees(lam), theta2=-90, color=ORANGE, lw=1.8))
    ax.text(o[0] - 0.13, o[1] - 0.64, r"$\Lambda$", color=ORANGE, fontsize=15, ha="center")
    ax.annotate("$\\Lambda<0$: outboard end of the hinge line ahead", P(le, yh(le)), (0.62, 0.72), fontsize=9.5, color="0.3", arrowprops=dict(arrowstyle="-", color="0.5", lw=0.8))
    arrow(ax, (-0.17, 0.62), (-0.17, 0.05), BLACK, "", lw=2)
    ax.text(-0.17, 0.72, "flow, $x$", fontsize=10, ha="center")
    ax.text(0.8, 0.07, "beam axis", color=BLUE, fontsize=10)
    ax.text(0.08, -0.85, "wing $A$", color=BLUE, fontsize=11)
    ax.text(2.45, -0.5, "wingtip $B$", color=ORANGE, fontsize=11)
    ax = axs[1]
    panel(ax, "Along the hinge line: the only free motion", (-0.95, 1.25), (-0.55, 1.05))
    ax.plot([-0.9, 0], [0, 0], color=BLUE, lw=8, alpha=0.4, solid_capstyle="butt")
    ax.plot([0, 1.0], [0, 0], color=GREY, lw=8, alpha=0.3, solid_capstyle="butt")
    t = np.radians(38)
    ax.plot([0, np.cos(t)], [0, np.sin(t)], color=ORANGE, lw=8, alpha=0.5, solid_capstyle="butt")
    arrow(ax, (0, 0), (0.62, 0), GREEN, r"$\mathbf{n}_1$", 1.0, (0.08, -0.12), size=14)
    arrow(ax, (0, 0), (0, 0.62), GREEN, r"$\mathbf{n}_2$", 1.0, (-0.13, 0.02), size=14)
    ax.add_patch(Arc((0, 0), 1.7, 1.7, theta1=0, theta2=38, color=ORANGE, lw=2))
    ax.text(0.95, 0.27, r"$\theta$", color=ORANGE, fontsize=16)
    ax.plot(0, 0, "o", color=GREEN, ms=9, zorder=9)
    ax.plot(0, 0, "o", color="w", ms=3, zorder=10)
    ax.text(0.0, -0.22, r"$\mathbf{h}$ towards you", color=GREEN, fontsize=11, ha="center")
    fig.tight_layout()
    save(fig, "hinge")


def support():
    """The four free directions."""
    fig, axs = plt.subplots(1, 3, figsize=(11, 2.9))
    t = np.linspace(0, 2 * np.pi, 120)
    foil = np.stack([0.5 * np.cos(t) + 0.1, 0.06 * np.sin(t) * (1 - 0.55 * np.cos(t))])
    ax = axs[0]
    panel(ax, "From the side: plunge $z$ and pitch $\\theta$", (-1.0, 1.25), (-0.72, 0.8))
    for a, dz, c in ((0, 0, GREY), (-0.3, 0.28, BLUE)):
        w = rot(a) @ foil
        ax.fill(w[0], w[1] + dz, color=c, alpha=0.4)
        body = rot(a) @ np.array([[-0.75, 0.55, 0.55, -0.6], [-0.18, -0.18, -0.08, -0.08]])
        ax.fill(body[0], body[1] + dz, color=c, alpha=0.25)
    arrow(ax, (0, 0), (0, 0.28), ORANGE, "$z$", 0.5, (-0.09, 0), lw=2.4, size=15)
    ax.add_patch(Arc((0, 0.28), 1.7, 1.7, theta1=np.degrees(-0.3), theta2=0, color=ORANGE, lw=2))
    ax.plot([0, 1.0], [0.28, 0.28], color=GREY, lw=0.8, ls="--")
    ax.text(0.93, 0.14, r"$\theta$", color=ORANGE, fontsize=16)
    ax.text(-0.93, 0.62, "nose up is positive", fontsize=9.5, color="0.35")
    arrow(ax, (-0.95, -0.5), (-0.45, -0.5), BLACK, "", lw=1.6)
    ax.text(-0.4, -0.5, "flow, $x$", fontsize=10, va="center")
    ax = axs[1]
    panel(ax, "From behind: roll", (-1.25, 1.25), (-0.72, 0.8))
    for a, c in ((0, GREY), (0.28, BLUE)):
        d = rot(a)
        for s in (-1, 1):
            q = d @ np.array([[0, s * 0.85, s * 1.12], [0, 0.03, 0.14]])
            ax.plot(q[0], q[1], color=c, lw=6, alpha=0.4, solid_capstyle="butt")
        ax.add_patch(plt.Circle(d @ [0, -0.08], 0.13, color=c, alpha=0.35))
    ax.add_patch(Arc((0, 0), 1.6, 1.6, theta1=0, theta2=np.degrees(0.28), color=ORANGE, lw=2))
    ax.text(0.95, 0.12, "roll", color=ORANGE, fontsize=12)
    ax.text(0, -0.55, "right wing to the right", fontsize=9.5, color="0.35", ha="center")
    ax = axs[2]
    panel(ax, "From above: yaw", (-1.25, 1.25), (-0.72, 0.8))
    for a, c in ((0, GREY), (0.25, BLUE)):
        d = rot(a)
        for pts in ([(-1.1, -0.1), (1.1, -0.1), (1.1, 0.1), (-1.1, 0.1)], [(-0.07, -0.38), (0.07, -0.38), (0.07, 0.42), (-0.07, 0.42)]):
            q = d @ np.array(pts).T
            ax.fill(q[0], q[1], color=c, alpha=0.3)
    ax.add_patch(Arc((0, 0), 1.75, 1.75, theta1=0, theta2=np.degrees(0.25), color=ORANGE, lw=2))
    ax.text(0.95, 0.36, "yaw", color=ORANGE, fontsize=12)
    fig.tight_layout()
    save(fig, "support")


def layout():
    """Bodies, joints and strips of the notebook."""
    fig, ax = plt.subplots(figsize=(11, 3.7))
    ax.set(xlim=(-1.62, 1.62), ylim=(-0.5, 0.56), aspect="equal")
    ax.axis("off")
    nw, nt = graded_strips(8, 4, ratio=0.3)
    lam, c = np.radians(-20), 0.2
    le, te, qc, tq = -0.08, 0.12, -0.03, 0.07
    for s in (1, -1):
        edge = lambda e, x: s * (1.0 + x * np.tan(lam)) if e else 0.0
        for nodes, y0, y1, col in ((nw, lambda x: 0.0, lambda x: 1 + x * np.tan(lam), BLUE), (nt, lambda x: 1 + x * np.tan(lam), lambda x: 1.3, ORANGE)):
            ax.add_patch(Polygon([(s * y0(le), -le), (s * y1(le), -le), (s * y1(te), -te), (s * y0(te), -te)], fc=col, alpha=0.17, ec=col, lw=1.4))
            for a in nodes[1:-1]:
                f = lambda x: s * (y0(x) + a * (y1(x) - y0(x)))
                ax.plot([f(le), f(te)], [-le, -te], color=col, lw=0.7)
            for a, b in zip(nodes[:-1], nodes[1:]):
                m = (a + b) / 2
                f = lambda x: s * (y0(x) + m * (y1(x) - y0(x)))
                ax.plot(f(qc), -qc, "o", color=GREEN, ms=3)
                ax.plot(f(tq), -tq, "x", color="k", ms=3.5)
        ax.plot([0, s * 1.0], [0, 0], color=BLUE, lw=2.4)
        ax.plot([s * 1.0, s * 1.3], [0, 0], color=ORANGE, lw=2.4)
        ax.plot([s * (1 + le * np.tan(lam)), s * (1 + te * np.tan(lam))], [-le, -te], color=GREEN, lw=3)
    ax.add_patch(Polygon([(-0.05, 0.27), (0, 0.36), (0.05, 0.27), (0.04, -0.2), (-0.04, -0.2)], fc="0.6", alpha=0.45, ec="0.35"))
    ax.plot(0, 0, "s", color=BLACK, ms=9)
    note = lambda t, p, q, col="0.2": ax.annotate(t, p, q, fontsize=9.3, color=col, ha="center", va="center", family="DejaVu Sans", arrowprops=dict(arrowstyle="-", color="0.5", lw=0.8))
    note("fuselage  (m_b, X_b, I_b)", (0, 0.3), (0.42, 0.45))
    note("support to the ground:\nplunge, pitch, (roll, yaw)", (0, 0), (-0.45, 0.46), BLACK)
    note("root_R, root_L: clamps", (0.02, 0), (0.42, -0.33))
    note("wing_R: exact beam  (..._w)", (0.6, 0), (0.72, 0.27), BLUE)
    note("R: flared hinge\n(free or locked)", (1.0, 0), (1.02, -0.36), GREEN)
    note("fwt_R: rigid wingtip\n(..._f)", (1.18, 0), (1.42, 0.3), ORANGE)
    note("wing_L, L, fwt_L: mirror images", (-0.6, 0), (-0.9, -0.33))
    ax.annotate("", (-1.5, 0.2), (-1.5, 0.45), arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=2))
    ax.text(-1.5, 0.5, "flow, $x$", fontsize=10, ha="center")
    arrow(ax, (-1.5, 0.2), (-1.28, 0.2), BLACK, lw=1.4)
    ax.text(-1.25, 0.2, "$y$", fontsize=11, va="center")
    ax.text(-1.55, -0.47, "dot: quarter chord, downwash     cross: three-quarter chord, angle of attack", fontsize=9, color="0.3", family="DejaVu Sans")
    save(fig, "layout")


def quadrature():
    """The integration matrix: one set of stations for all position integrals."""
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.0), gridspec_kw=dict(width_ratios=[1.5, 1]))
    N = 5
    xi, _ = gauss_points(N)
    x = np.linspace(0, 1, 400)
    f = lambda s: np.cos(1.1 * s**1.5) + 0.25 * np.sin(5 * s)
    lag = np.array([np.prod([(x - xi[m]) / (xi[j] - xi[m]) for m in range(N) if m != j], axis=0) for j in range(N)])
    ax, i = axs[0], 3
    fit = f(xi) @ lag
    ax.fill_between(x[x <= xi[i]], 0, fit[x <= xi[i]], color=ORANGE, alpha=0.2, lw=0)
    ax.plot(x, f(x), color=BLUE, lw=4, alpha=0.35)
    ax.plot(x, fit, color=ORANGE, lw=1.6)
    ax.plot(xi, f(xi), "o", color="k", ms=6)
    ax.axvline(xi[i], color=GREEN, lw=1.2, ls="--")
    ax.text(xi[i] + 0.01, 0.12, r"$\xi_i$", color=GREEN, fontsize=14)
    ax.text(0.2, 0.35, r"$\sum_jW_{ij}f(\xi_j)$", color=ORANGE, fontsize=14)
    ax.set(ylim=(0, 1.45), xlim=(0, 1), xlabel=r"$\xi$")
    ax.set_title(r"Integral up to $\xi_i$ from values at all Gauss points", fontsize=11)
    W = np.array([integration_row(s, N) for s in xi])
    ax = axs[1]
    m = ax.imshow(W, cmap="RdBu_r", vmin=-0.3, vmax=0.3)
    for a in range(N):
        for b in range(N):
            ax.text(b, a, f"{W[a, b]:.3f}", ha="center", va="center", fontsize=8.5)
    ax.set(xticks=range(N), yticks=range(N), xticklabels=range(1, N + 1), yticklabels=range(1, N + 1), xlabel="$j$", ylabel="$i$")
    ax.set_title("$W_{ij}$ for $N=5$", fontsize=11)
    del m
    fig.tight_layout()
    save(fig, "quadrature")


if __name__ == "__main__":
    GEN.mkdir(exist_ok=True)
    for f in (class_map, beam, angles, hinge, support, layout, quadrature):
        f()
        print("fig_" + f.__name__)
