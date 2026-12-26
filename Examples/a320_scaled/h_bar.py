"""Flat bar with pockets on top and below (an H lying on its side) for the 1.2 m iso-Froude wing: bending, torsional and chordwise stiffness of the scaled aircraft with one bar.

    python h_bar.py                 # dimensions; also in results/h_bar.csv, for the CAD
    python h_bar.py --check         # flutter and divergence with it, also with milling errors
    python h_bar.py --draw          # results/a320_h_bar_A4.png

The bar that is built is straight-tapered and has other dimensions, because it reaches straight from the wall to the hinge: ``BAR`` in b2_model.py.

Height straight from 18 mm at the root to 7 mm at the hinge; width, rails and web fitted at 17 stations.  Torsion constant from the Saint-Venant problem on a grid, not from the formula for thin walls.
"""
import sys
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from a320 import AOA, HERE, Aircraft, Wing, events, factors
from spar import E, G, RHO

HEIGHT = (18.0, 7.0)  # at root and hinge [mm], straight in between
WIDTH, RAIL, WEB = (50.0, 25.0), (5.4, 1.8), (6.5, 2.0)  # first design, straight tapers: bending and torsion within 7 %, chordwise bending 1.7 to 2.4 times too stiff
STATIONS = np.linspace(0, 1, 17)  # fitted design: width, rails and web here, straight in between
END = 40.0, 25.0, 3.7  # length, width and height of the full plate before the hinge, for the fork [mm]
FORK = 30.0  # this length is held between the steel plates of the fork: taken as 20 times stiffer than the aircraft
SOFTER = 240.0, (0.907, 0.670, 0.907)  # over this length before the plate [mm] EI, GJ, EIz are lower by these factors, to make up for the stiff end
# The factors come from least squares on divergence at the rakes -40, -25, 10, 45 deg and onset of flutter at -40, -25, 45 deg.  Changing the bar farther inboard as well would bring
# divergence closer (1.3 %), but with 30 % too little torsional stiffness in the middle of the wing; not done.
line = lambda v, x: v[0] + x * (v[1] - v[0])
straight = lambda x: (line(WIDTH, x), line(HEIGHT, x), line(RAIL, x), line(WEB, x))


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


def of(dimensions, n=60):
    """EI, GJ, EIz [N m^2] of a section: width, height, rail, web [mm]."""
    I, Iz = bending(*dimensions)
    return np.array([E * I, G * torsion(*dimensions, n=n), E * Iz]) * 1e-12


def length(a):
    return 1e3 * factors("froude", aircraft=a)["length"] * a.L


def end(x, a):
    """Stiffness of the plate before the hinge, with the fork on it."""
    from spar import torsion as plate

    if (1 - x) * length(a) < FORK:
        return 20 * np.array(demanded(x, a))
    w, t = END[1] * 1e-3, END[2] * 1e-3
    return np.array([E * w * t**3 / 12, G * plate(w, t), E * t * w**3 / 12])


@lru_cache
def fit(compensate=True):
    """Width, rails and web [mm] at the stations that give all three stiffnesses, to 0.01 mm."""
    a = Aircraft()
    L, c, out = length(a), np.array(SOFTER[1]) if compensate else np.ones(3), []
    for x in STATIONS:
        s = (1 - x) * L  # from the hinge; the softening fades in and out over 60 mm
        fade = np.interp(s, (END[0] + SOFTER[0] - 30, END[0] + SOFTER[0] + 30), (1.0, 0.0))
        wanted = np.array(demanded(x, a)) * c**fade
        f = lambda v: np.log(of((v[0], line(HEIGHT, x), v[1], v[2]), 40) / wanted)
        out.append(least_squares(f, (0.82 * line(WIDTH, x), 1.1 * line(RAIL, x), line(WEB, x)), x_scale=(10, 1, 1), diff_step=1e-3).x)
    return np.round(out, 2)


def section(x, profile, error=0.0):
    """Width, height, rail, web of the fitted bar; ``error``: every wall thicker by this much [mm]."""
    w, r, t = (np.interp(x, STATIONS, v) for v in np.asarray(profile).T)
    return w + error, line(HEIGHT, x) + error, r + error, t + error


def clearance(profile):
    """Smallest distance [mm] from the upper edge of the rails to the surface of the wing: (clearance, distance from the hinge)."""
    from hinge import INWARD, clearance as gap

    L, side, out = length(Aircraft()), np.array([-INWARD[1], INWARD[0]]), []
    for s in np.linspace(END[0], L, 25):
        w, h, _, _ = section(1 - s / L, profile)
        out.append((min(gap([s * INWARD + c * w / 2 * side], h / 2) for c in (-1, 1)), s))
    return min(out)


def mass(profile):
    """Mass [kg] with the plate at the end."""
    L = length(Aircraft())
    q = (np.arange(200) + 0.5) / 200 * (1 - END[0] / L)
    A = np.mean([2 * r * h + (w - 2 * r) * t for w, h, r, t in (section(x, profile) for x in q)])
    return RHO * 1e-9 * (A * (L - END[0]) + END[0] * END[1] * END[2])


def errors(shape):
    """Largest error [%] of EI, GJ, EIz along the bar against the scaled aircraft."""
    a = Aircraft()
    return 100 * np.max([np.abs(of(shape(x), 30) / demanded(x, a) - 1) for x in np.linspace(0, 1, 41)], axis=0)


def wing(locked, profile=None, plate=True, error=0.0):
    """The 1.2 m model with the stiffness of the aircraft or with a bar of this profile; ``plate``: with the plate and the fork at its end; ``error``: every wall thicker by this much [mm]."""
    w = Wing(locked)
    if profile is None:
        return w
    a = w.aircraft
    S, L = factors("froude", aircraft=a)["stiffness"], length(a)
    e, f = 1 - END[0] / L, 1 - FORK / L
    x = np.r_[np.linspace(0, e - 1e-6, 33), e, f - 1e-6, f + 1e-6, 1.0]
    v = np.log(np.array([end(q, a) if q >= e and plate else of(section(q, profile, error), 30) for q in x]) / S)
    w.ae.system.set_distribution("wing_R", **{n: (lambda t, i=i: float(np.exp(np.interp(t, x, v[:, i])))) for i, n in enumerate(("EIx", "GJ", "EIz"))})
    w.values.update({n: np.array(getattr(w.ae.p, n).value, float) for n in ("EIx_w", "GJ_w", "EIz_w")})
    return w


def _case(job):
    """Locked, without weight: divergence.  Free, hanging: start and end of the folding flutter, interpolated between the airspeeds."""
    bar, kind, rake = job
    w = wing(kind == "locked", *bar)
    if kind == "locked":
        w.set("froude", rake=rake)
        U = np.arange(45.0, 95.0, 0.5)
        for _ in range(2):
            u = next((u for u, f, s in events(U, w.roots(U)) if f < 1e-3 and s > 0), np.nan)
            U = np.arange(u - 1.0, u + 1.0, 0.02)
        return u
    w.set("froude", gravity="tunnel", mount="hanging", Aoa=AOA, rake=rake)
    X, g, f, U = np.zeros(w.ae.nX), [], w.factor["frequency"], np.arange(27.0, 45.0, 0.5)
    for u in U:
        X = w.ae.equilibrium(X, U_inf=u, max_step=0.15)
        r = np.linalg.eigvals(w.ae.jacobian(X, U_inf=u))
        g.append(r[(r.imag > 0.3 * f) & (r.imag < 11.3 * f)].real.max())
    g = np.array(g)
    i = np.nonzero((g[:-1] > 0) != (g[1:] > 0))[0]
    return tuple(U[i] - g[i] * (U[i + 1] - U[i]) / (g[i + 1] - g[i]))


# ---------------------------------------------------------------------- drawing
def outline(x, plate=False):
    """Section at the fraction x of the bar, (sideways, up) in mm; or that of the plate before the hinge."""
    w, h, r, t = section(x, fit())
    if plate:
        w, solid = END[1:]
        return np.array([(-w / 2, -solid / 2), (w / 2, -solid / 2), (w / 2, solid / 2), (-w / 2, solid / 2)])
    i = w / 2 - r
    return np.array([(-w / 2, -h / 2), (-i, -h / 2), (-i, -t / 2), (i, -t / 2), (i, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (i, h / 2), (i, t / 2), (-i, t / 2), (-i, h / 2), (-w / 2, h / 2)])


def sheet():
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon

    from assembly import DPI, INK, MM, PAGE, View, circle
    from hinge import SCREWS

    ORANGE, PALE, GREY = "#eb6834", "#f7c3a9", "#666666"
    a = Aircraft()
    L, P0 = length(a), fit()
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
            v.prism(outline(xc, True), (cut, s1), ORANGE, outline1=outline(x1, True))
            for s, c in zip(SCREWS, (5.0, -5.0, 5.0)):
                P = circle((s1 - s + 11.0, c), 1.6, END[2] / 2 + 0.05)
                v.face(P, "#7c3215")
                v.lines.append((np.vstack([P, P[:1]]), 0.8))
        else:
            v.prism(outline(x0), (s0, s1), ORANGE, outline1=outline(x1))
        for s, c in holes:
            t = section(x0 + s / L, P0)[3] / 2
            P = circle((s, c), 1.6, t + 0.05)
            v.face(P, "#7c3215")
            v.lines.append((np.vstack([P, P[:1]]), 0.8))
        return v

    def put(v, x, y):
        shot = v.image()
        ax.imshow(np.asarray(shot), extent=(x, x + shot.width * MM, y, y + shot.height * MM), interpolation="none", zorder=2)
        return lambda s, c, z: tuple(v.flat([(s, c, z)])[0][0] - np.array(v.box[:2]) + (x, y))

    head(9, H - 18, "Root end, 1 : 1", "isometric; first 95 mm of the bar")
    w, h, r, t = section(0.0, P0)
    v = piece(0.0, 95.0 / L, (-26.0, -28.0, 108.0, 74.0), holes=((52.0, 8.0), (52.0, -8.0)))
    at = put(v, 9.0, 84.0)
    note(f"rail, {r:.2f} mm wide", at(42, -17.3, 8.75), (28, 170))
    note(f"pocket, {(h - t) / 2:.2f} mm deep,\nthe same below", at(20, 0, 3.4), (9, 151))
    note(f"web, {t:.2f} mm thick", at(0, 5, 0), (12, 98))
    note("holes for the M3 screws\nof the panel, in the web", at(52, 8, 3.2), (96, 104))
    head(146, H - 18, "Hinge end, 1 : 1", "isometric; last 105 mm of the bar")
    v = piece(1 - 105.0 / L, 1.0, (-14.0, -14.0, 106.0, 62.0), end=True, holes=((34.0, 4.0), (34.0, -4.0)))
    _, _, r, t = section(1 - 57.0 / L, P0)
    at = put(v, 146.0, 92.0)
    note(f"rail, {r:.2f} mm wide", at(48, -8.4, 3.85), (160, 157))
    note(f"web, {t:.2f} mm thick", at(45, 3, 1.1), (196, 101))
    note("last 40 mm: full plate 25 x 3.7 mm\nfor the fork of the hinge", at(84, 11, 1.8), (232, 118))

    # ---- sections 1:1
    ax.plot([9, W - 9], [86, 86], color="#cccccc", lw=0.8)
    head(9, 81, "Sections along the bar, 1 : 1", "every wall has its own calculated size; all 17 stations are in results/h_bar.csv")
    x0 = 12.0
    for q in (0, 0.25, 0.5, 0.75, 1 - END[0] / L, None):
        w, h, r, t = section(q, P0) if q is not None else (END[1], END[2], 0, 0)
        o = np.array([x0 + w / 2, 60.0])
        ax.add_patch(Polygon((outline(q) if q is not None else outline(1.0, True)) + o, fc=ORANGE, ec=INK, lw=0.8, zorder=3))
        name = "plate for the hinge" if q is None else ("root" if q == 0 else (f"{q * L:.0f} mm"))
        text(o[0], 45.5, f"{name}\n{w:.1f} x {h:.1f} mm" + (f"\nrails {r:.2f}, web {t:.2f}" if q is not None else "\nsolid"), 7.5, ha="center")
        x0 += w + 18.0
    # ---- whole bar 1:5
    k = 0.2
    head(9, 36, "Whole bar from above, 1 : 5", f"{L:.0f} mm long, {mass(P0):.2f} kg")
    p = lambda s, c: (12 + k * s, 20 + k * c)
    e = 1 - END[0] / L
    q = np.r_[STATIONS[STATIONS < e], e]
    D = np.array([section(x, P0) for x in q])
    both = lambda half: [p(x * L, y) for x, y in zip(q, half)] + [p(x * L, -y) for x, y in list(zip(q, half))[::-1]]
    ax.add_patch(Polygon(both(D[:, 0] / 2), fc=ORANGE, ec=INK, lw=0.8, zorder=2))
    ax.add_patch(Polygon(both(D[:, 0] / 2 - D[:, 2]), fc=PALE, ec=INK, lw=0.5, zorder=3))
    ax.add_patch(Polygon([p(e * L, END[1] / 2), p(L, END[1] / 2), p(L, -END[1] / 2), p(e * L, -END[1] / 2)], fc=ORANGE, ec=INK, lw=0.8, zorder=2))
    for j in range(8):
        x = (j + 0.5) / 8 if j < 7 else 0.915
        w, _, r, _ = section(x, P0)
        for c in (-1, 1):
            ax.add_patch(Circle(p(x * L, c * min(8.0, 0.53 * (w / 2 - r))), 0.45, fc=INK, lw=0, zorder=5))
    s0 = L - END[0] - SOFTER[0]
    ax.plot([p(s0, 0)[0], p(e * L, 0)[0]], [14, 14], color=INK, lw=0.8)
    text(p(e * L, 0)[0], 11, "made softer here, to make up for the stiff end", 7.5, ha="right", color=GREY)
    text(12, 11, "light: pocket;  dots: M3 screws of the panels", 7.5, color=GREY)
    # ---- what it gives
    text(214, 36, "Largest stiffness error", 10, fontweight="bold")
    for c, name in zip((258, 280), ("straight\ntapers", "this bar")):
        text(c, 29.5, name, 7.5, ha="center", color=GREY)
    old, new = errors(straight), errors(lambda x: section(x, fit(False)))
    for y, name, u, v in zip((23.0, 17.5, 12.0), ("up and down", "torsion", "fore and aft"), old, new):
        text(214, y, name, 8)
        text(258, y, f"{u:.0f} %", 8, ha="center")
        text(280, y, f"{v:.1f} %", 8, ha="center", fontweight="bold")
    text(214, 6.5, "without the softer part before the hinge", 7.5, color=GREY)
    fig.savefig(HERE / "results" / "a320_h_bar_A4.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        from concurrent.futures import ProcessPoolExecutor

        rakes, final = (-40.0, -25.0, 10.0, 45.0), fit()
        bars = {"stiffness of the aircraft": (), "bar": (final,), "walls 0.05 mm thinner": (final, True, -0.05), "walls 0.05 mm thicker": (final, True, 0.05)}
        jobs = [(b, k, r) for k in ("free", "locked") for b in bars for r in rakes]
        with ProcessPoolExecutor(12) as pool:
            r = dict(zip(jobs, pool.map(_case, [(bars[b], k, q) for b, k, q in jobs])))
        for b in bars:
            print(f"{b:26s} divergence", " ".join("%5.1f" % r[b, "locked", q] for q in rakes), "  flutter, hanging", ["-".join("%.2f" % v for v in r[b, "free", q]) or "none" for q in rakes])
    elif sys.argv[1:] == ["--draw"]:
        sheet()
    else:
        a = Aircraft()
        for name, c in (("fitted to the aircraft", False), ("final, softer before the plate", True)):
            p = fit(c)
            print(name, "" if not c else "by the factors %.3f, %.3f, %.3f" % SOFTER[1])
            for x, v in list(zip(STATIONS, p))[:: 1 if c else 4]:
                print("  %5.0f mm from the root: %.2f wide, %.2f high, rails %.2f, web %.2f" % (x * length(a), v[0], line(HEIGHT, x), v[1], v[2]))
            if c:
                np.savetxt(HERE / "results" / "h_bar.csv", [(x * length(a), v[0], line(HEIGHT, x), v[1], v[2]) for x, v in zip(STATIONS, p)], fmt="%.2f", delimiter=",", header="distance from the root [mm], width, height, rail, web", comments="")
            print("  %.2f kg; between rails and surface of the wing at least %.2f mm, %.0f mm from the hinge" % (mass(p), *clearance(p)))
        print("largest error of EI, GJ, EIz between the stations, before the softening: %.1f, %.1f, %.1f %%" % tuple(errors(lambda x: section(x, fit(False)))))
