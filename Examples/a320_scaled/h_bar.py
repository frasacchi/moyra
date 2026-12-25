"""Flat bar with pockets on top and below (an H lying on its side) for the 1.2 m iso-Froude wing: bending and torsional stiffness of the scaled aircraft with a wide bar.

    python h_bar.py                 # dimensions that match both stiffnesses, and the straight-tapered bar
    python h_bar.py --check         # flutter and divergence with it
    python h_bar.py --draw          # results/a320_h_bar_A4.png

Outside 50 x 18 mm at the root and 25 x 7 mm at the hinge.  Torsion constant from the warping-free Saint-Venant problem on a grid, not from the formula for thin walls.
"""
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from a320 import AOA, HERE, Aircraft, Wing, events, factors
from spar import E, G, RHO

WIDTH, HEIGHT = (50.0, 25.0), (18.0, 7.0)  # at root and hinge [mm], straight in between
RAIL, WEB = (5.4, 1.8), (6.5, 2.0)  # width of both rails and height of the web at root and hinge [mm], straight in between
END = 40.0, 3.7  # the last millimetres before the hinge are a plate of this height, for the fork
line = lambda v, x: v[0] + x * (v[1] - v[0])
section = lambda x: (line(WIDTH, x), line(HEIGHT, x), line(RAIL, x), line(WEB, x))


def torsion(w, h, rail, web, n=60):
    """Torsion constant [mm^4]: Laplace(phi) = -2 in the section, phi = 0 on its edge, J = 2 int phi.  A quarter of the section; the grid lines lie on all edges."""
    def grid(a, b, m):  # cell faces from 0 over a to b
        return np.r_[np.linspace(0, a, m + 1), np.linspace(a, b, m + 1)[1:]]

    fx, fz = grid(w / 2 - rail, w / 2, n), grid(web / 2, h / 2, n)
    dx, dz = np.diff(fx), np.diff(fz)
    x, z = (fx[1:] + fx[:-1]) / 2, (fz[1:] + fz[:-1]) / 2
    X, Z = np.meshgrid(x, z, indexing="ij")
    inside = (X > w / 2 - rail) | (Z < web / 2)
    index = -np.ones(inside.shape, int)
    index[inside] = np.arange(inside.sum())
    A, B = np.meshgrid(dx, dz, indexing="ij")
    rows, cols, vals, main = [], [], [], np.zeros(inside.sum())
    for axis in (0, 1):
        d, face, faces = (dx, B, len(dx)) if axis == 0 else (dz, A, len(dz))
        for step in (-1, 1):
            for i in range(faces):
                j = i + step
                here = index[i] if axis == 0 else index[:, i]
                area = face[i] if axis == 0 else face[:, i]
                if j < 0:
                    continue  # plane of symmetry
                there = np.full_like(here, -1) if j >= faces else (index[j] if axis == 0 else index[:, j])
                own, both = here >= 0, (here >= 0) & (there >= 0)
                gap = d[i] / 2 + (d[j] / 2 if j < faces else 0.0)
                k = area / gap
                main[here[both]] += k[both]
                rows += list(here[both]); cols += list(there[both]); vals += list(-k[both])
                edge = own & (there < 0)
                main[here[edge]] += area[edge] / (d[i] / 2)
    M = coo_matrix((vals, (rows, cols)), shape=(main.size,) * 2).tocsc() + diags(main).tocsc()
    cell = (A * B)[inside]
    return 4 * 2 * cell @ splu(M).solve(2 * cell)


def bending(w, h, rail, web):
    """Second moment of area about the chord axis and about the vertical one [mm^4]."""
    m = w - 2 * rail
    return 2 * rail * h**3 / 12 + m * web**3 / 12, (h * w**3 - (h - web) * m**3) / 12


def demanded(x, a=None):
    a = a or Aircraft()
    S = factors("froude", aircraft=a)["stiffness"]
    return S * a.beam["EIx"](x), S * a.beam["GJ"](x), S * a.beam["EIz"](x)


def stiffness(x):
    """EI, GJ, EIz [N m^2] of the straight-tapered bar."""
    s = section(x)
    I, Iz = bending(*s)
    return E * I * 1e-12, G * torsion(*s) * 1e-12, E * Iz * 1e-12


def with_end(x, L):
    """The same, with the full plate for the fork over the last millimetres."""
    if x < 1 - END[0] / L:
        return stiffness(x)
    from spar import torsion as plate

    w, t = line(WIDTH, x) * 1e-3, END[1] * 1e-3
    return E * w * t**3 / 12, G * plate(w, t), E * t * w**3 / 12


def clearance():
    """Smallest distance [mm] from the upper edge of the rails to the surface of the wing, along the bar: (distance from the hinge [mm], clearance)."""
    from hinge import INWARD, clearance as gap

    a = Aircraft()
    L = 1e3 * factors("froude", aircraft=a)["length"] * a.L
    side, out = np.array([-INWARD[1], INWARD[0]]), []
    for s in np.linspace(END[0], L, 25):
        x = 1 - s / L
        out.append((s, min(gap([s * INWARD + c * line(WIDTH, x) / 2 * side], line(HEIGHT, x) / 2) for c in (-1, 1))))
    return min(out, key=lambda v: v[1])


def area(x):
    w, h, r, t = section(x)
    return 2 * r * h + (w - 2 * r) * t


def wing(locked, end=False):
    w = Wing(locked)
    S = factors("froude", aircraft=w.aircraft)["stiffness"]
    L = 1e3 * factors("froude", aircraft=w.aircraft)["length"] * w.aircraft.L
    e = 1 - END[0] / L
    x = np.r_[np.linspace(0, e - 1e-6, 9), e, 1.0]
    v = np.log(np.array([with_end(t, L) if end else stiffness(t) for t in x]) / S)
    w.ae.system.set_distribution("wing_R", **{n: (lambda t, i=i: float(np.exp(np.interp(t, x, v[:, i])))) for i, n in enumerate(("EIx", "GJ", "EIz"))})
    w.values.update({n: np.array(getattr(w.ae.p, n).value, float) for n in ("EIx_w", "GJ_w", "EIz_w")})
    return w


def _case(job):
    kind, rake, end = job
    w = wing(kind == "locked", end)
    if kind == "locked":
        U = np.arange(25.0, 95.0, 0.1)
        return next((u for u, f, s in events(U, w.set("froude", rake=rake).roots(U)) if f < 1e-3 and s > 0), np.nan)
    w.set("froude", gravity="tunnel", mount="hanging", Aoa=AOA, rake=rake)
    X, bad, f = np.zeros(w.ae.nX), [], w.factor["frequency"]
    for U in np.arange(24.0, 48.0, 0.2):
        X = w.ae.equilibrium(X, U_inf=U, max_step=0.15)
        r = np.linalg.eigvals(w.ae.jacobian(X, U_inf=U))
        if r[(r.imag > 0.3 * f) & (r.imag < 11.3 * f)].real.max() > 1e-6:
            bad.append(U)
    return (min(bad), max(bad)) if bad else None


# ---------------------------------------------------------------------- drawing
def outline(x, solid=None):
    """Section at the fraction x of the bar, (sideways, up) in mm; ``solid``: height of a full plate instead."""
    w, h, r, t = section(x)
    if solid:
        return np.array([(-w / 2, -solid / 2), (w / 2, -solid / 2), (w / 2, solid / 2), (-w / 2, solid / 2)])
    i = w / 2 - r
    return np.array([(-w / 2, -h / 2), (-i, -h / 2), (-i, -t / 2), (i, -t / 2), (i, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (i, h / 2), (i, t / 2), (-i, t / 2), (-i, h / 2), (-w / 2, h / 2)])


def sheet():
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon

    from assembly import DPI, INK, MM, PAGE, View, circle
    from built_wing import FLAT
    from hinge import SCREWS

    ORANGE, PALE, GREY = "#eb6834", "#f7c3a9", "#666666"
    a = Aircraft()
    L = 1e3 * factors("froude", aircraft=a)["length"] * a.L
    fig = plt.figure(figsize=(PAGE[0] / DPI, PAGE[1] / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    W, H = PAGE[0] * MM, PAGE[1] * MM
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")
    text = lambda x, y, s, size=8, **k: ax.text(x, y, s, fontsize=size, color=k.pop("color", INK), **{**dict(va="center"), **k})
    head = lambda x, y, s, note="": (text(x, y, s, 10, fontweight="bold"), text(x, y - 4.6, note, 7.5, color=GREY))
    note = lambda s, xy, at, **k: ax.annotate(s, xy, at, fontsize=7.5, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.6), zorder=12, **k)
    text(9, H - 9, "Flat bar with pockets on top and below, 1.2 m iso-Froude wing", 13, fontweight="bold")
    ax.plot([W - 61, W - 11], [H - 9, H - 9], color=INK, lw=1.2)
    for e in (W - 61, W - 11):
        ax.plot([e, e], [H - 10.5, H - 7.5], color=INK, lw=1.2)
    text(W - 63, H - 9, "print at 100 %: this line is 50 mm", 7.5, ha="right")

    # ---- two pieces, isometric 1:1
    def piece(x0, x1, box, end=False, holes=()):
        v = View(box)
        s0, s1 = 0.0, (x1 - x0) * L
        if end:
            cut = s1 - END[0]
            xc = x0 + cut / L
            v.prism(outline(x0), (s0, cut), ORANGE, outline1=outline(xc))
            v.prism(outline(xc, END[1]), (cut, s1), ORANGE, outline1=outline(x1, END[1]))
            for s, c in zip(SCREWS, (5.0, -5.0, 5.0)):
                P = circle((s1 - s + 11.0, c), 1.6, END[1] / 2 + 0.05)
                v.face(P, "#7c3215")
                v.lines.append((np.vstack([P, P[:1]]), 0.8))
        else:
            v.prism(outline(x0), (s0, s1), ORANGE, outline1=outline(x1))
        for s, c in holes:
            t = line(WEB, x0 + s / L) / 2
            P = circle((s, c), 1.6, t + 0.05)
            v.face(P, "#7c3215")
            v.lines.append((np.vstack([P, P[:1]]), 0.8))
        return v

    def put(v, x, y):
        shot = v.image()
        ax.imshow(np.asarray(shot), extent=(x, x + shot.width * MM, y, y + shot.height * MM), interpolation="none", zorder=2)
        return lambda s, c, z: tuple(v.flat([(s, c, z)])[0][0] - np.array(v.box[:2]) + (x, y))

    head(9, H - 18, "Root end, 1 : 1", "isometric; first 95 mm of the bar")
    v = piece(0.0, 95.0 / L, (-26.0, -28.0, 108.0, 74.0), holes=((52.0, 8.0), (52.0, -8.0)))
    at = put(v, 9.0, 84.0)
    note("rail, 5.4 mm wide", at(42, -22, 9), (28, 170))
    note("pocket, 5.8 mm deep,\nthe same below", at(20, 0, 3.2), (9, 151))
    note("web, 6.5 mm thick", at(0, 5, 0), (12, 98))
    note("holes for the M3 screws\nof the panel, in the web", at(52, 8, 3.2), (96, 104))
    head(146, H - 18, "Hinge end, 1 : 1", "isometric; last 105 mm of the bar")
    v = piece(1 - 105.0 / L, 1.0, (-14.0, -14.0, 106.0, 62.0), end=True, holes=((34.0, 5.0), (34.0, -5.0)))
    at = put(v, 146.0, 92.0)
    note("rail, 1.8 mm wide", at(48, -10.5, 3.7), (160, 157))
    note("web, 2 mm thick", at(45, 3, 1.1), (196, 101))
    note("last 40 mm: full plate 25 x 3.7 mm\nfor the fork of the hinge", at(84, 11, 1.8), (232, 118))

    # ---- sections 1:1
    ax.plot([9, W - 9], [86, 86], color="#cccccc", lw=0.8)
    head(9, 81, "Sections along the bar, 1 : 1", "orange: bar with pockets; dashed: solid flat bar with nearly the same bending stiffness, 3 to 4.5 times too stiff in torsion")
    x0 = 12.0
    for q in (0, 0.25, 0.5, 0.75, 1.0):
        w, h, r, t = section(q)
        o = np.array([x0 + w / 2, 60.0])
        ax.add_patch(Polygon(outline(q) + o, fc=ORANGE, ec=INK, lw=0.8, zorder=3))
        f = 1e3 * line(FLAT[2:], q)
        ax.add_patch(Polygon(outline(q, f) + o, fc="none", ec=INK, lw=0.7, ls=(0, (4, 3)), zorder=4))
        name = "root" if q == 0 else ("hinge" if q == 1 else f"{100 * q:.0f} %")
        text(o[0], 45.5, f"{name}: {w:.0f} x {h:.1f} mm\nrails {r:.1f}, web {t:.1f}", 7.5, ha="center")
        x0 += w + 11.5
    # ---- whole bar 1:5
    k = 0.2
    head(9, 36, "Whole bar from above, 1 : 5", f"{L:.0f} mm long; straight tapers in all directions; {RHO * 1e-9 * L * np.mean([area(q) for q in np.linspace(0, 1, 101)]):.2f} kg")
    p = lambda s, c: (12 + k * s, 20 + k * c)
    s = np.array([0, L])
    ax.add_patch(Polygon([p(0, WIDTH[0] / 2), p(L, WIDTH[1] / 2), p(L, -WIDTH[1] / 2), p(0, -WIDTH[0] / 2)], fc=ORANGE, ec=INK, lw=0.8, zorder=2))
    e = 1 - END[0] / L
    i0, i1 = WIDTH[0] / 2 - RAIL[0], line(WIDTH, e) / 2 - line(RAIL, e)
    ax.add_patch(Polygon([p(0, i0), p(e * L, i1), p(e * L, -i1), p(0, -i0)], fc=PALE, ec=INK, lw=0.5, zorder=3))
    for j in range(8):
        q = (j + 0.5) / 8 if j < 7 else 0.915
        for c in (-1, 1):
            ax.add_patch(Circle(p(q * L, c * min(8.0, 0.5 * (line(WIDTH, q) / 2 - line(RAIL, q)))), 0.45, fc=INK, lw=0, zorder=5))
    text(12, 9.5, "light: pocket;  dots: two M3 screws for each of the eight panels", 7.5, color=GREY)
    # ---- what it gives
    text(214, 36, "Stiffness against the scaled A320", 10, fontweight="bold")
    d = [demanded(q, a) for q in (0, 0.5, 1)]
    u = [stiffness(q) for q in (0, 0.5, 1)]
    from spar import torsion as plate

    g = [(E * 1e-12 * 1e12 * line(FLAT[:2], q) * line(FLAT[2:], q) ** 3 / 12, G * plate(line(FLAT[:2], q), line(FLAT[2:], q))) for q in (0, 0.5, 1)]
    for c, name in zip((245, 261, 277), ("root", "middle", "hinge")):
        text(c, 30, name, 7.5, ha="center", color=GREY)
    for y, name, v in ((24.5, "bending, pockets", [b[0] / z[0] for b, z in zip(u, d)]), (19.5, "torsion, pockets", [b[1] / z[1] for b, z in zip(u, d)]), (13.5, "bending, solid", [b[0] / z[0] for b, z in zip(g, d)]), (8.5, "torsion, solid", [b[1] / z[1] for b, z in zip(g, d)])):
        text(214, y, name, 8)
        for c, z in zip((245, 261, 277), v):
            text(c, y, f"{z:.2f}", 8, ha="center", fontweight="bold" if z > 2 else "normal", color="#b40000" if z > 2 else INK)
    fig.savefig(HERE / "results" / "a320_h_bar_A4.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        from concurrent.futures import ProcessPoolExecutor

        rakes = (-40.0, -25.0, 10.0, 45.0)
        jobs = [(k, r, e) for e in (False, True) for k in ("locked", "free") for r in rakes]
        with ProcessPoolExecutor(8) as pool:
            r = dict(zip(jobs, pool.map(_case, jobs)))
        for e in (False, True):
            print("with solid end" if e else "pockets only  ", "divergence", [round(float(r["locked", q, e]), 1) for q in rakes], "flutter, hanging", ["none" if r["free", q, e] is None else "%.1f-%.1f" % r["free", q, e] for q in rakes])
    elif sys.argv[1:] == ["--draw"]:
        sheet()
    else:
        a = Aircraft()
        print("torsion constant of a square of 10 mm: %.1f (exact 1405.8), of 40 x 2 mm: %.2f (exact %.2f)" % (torsion(10, 10, 2.5, 9.99999), torsion(40, 2, 10.0, 1.99999), 40 * 8 / 3 * (1 - 0.63 / 20)))
        for x in (0, 0.25, 0.5, 0.75, 1.0):
            EI, GJ, EIz = demanded(x, a)
            w, h, r0, t0 = section(x)
            fit = least_squares(lambda v: [np.log(E * bending(w, h, *v)[0] * 1e-12 / EI), np.log(G * torsion(w, h, *v, n=30) * 1e-12 / GJ)], (r0, t0)).x
            s = stiffness(x)
            print(f"{100 * x:3.0f} %: {w:.1f} x {h:.1f} mm, exact rails {fit[0]:.2f}, web {fit[1]:.2f}; straight taper {r0:.2f}, {t0:.2f}: EI {s[0] / EI:.3f}, GJ {s[1] / GJ:.3f}, EIz {s[2] / EIz:.2f} of the demanded")
        print("rails: smallest distance to the surface %.2f mm, %.0f mm from the hinge" % clearance()[::-1])
        print("mass %.2f kg" % (RHO * 1e-6 * np.mean([area(x) for x in np.linspace(0, 1, 101)]) * factors("froude", aircraft=a)["length"] * a.L))
