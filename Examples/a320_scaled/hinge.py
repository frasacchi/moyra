"""Folding hinge of the 1.2 m iso-Froude wing and how it sits on a flat bar: A4 sheet, landscape, 300 dpi.

    python hinge.py                 # results/a320_hinge_A4.png

Axes of the hinge: p along the hinge line (aft), q square to it (outboard), z up; origin where the hinge line crosses the axis of the bar.  Lengths in mm.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

from a320 import HERE, SPAN, Aircraft
from assembly import DPI, GREY, INK, MM, PAGE, View
from spar import THICKNESS, aerofoil

A = Aircraft()
K = 1e3 * SPAN / A.semispan
CHORD, FLARE = K * A.chord[1], np.radians(10.0)
BAR, TIP_BAR = (25.0, 3.7), (3.0, 6.0)  # flat bar of the wing at the hinge (width, height), bar of the wingtip on edge
SHAFT, KNUCKLE, BEARING = 1.5, 4.0, (3.0, 2.5)  # radii of shaft and knuckles; bearing MR63: outer radius, width
FORK, MIDDLE = ((-10.0, -5.0), (11.5, 16.5)), (-4.5, 11.0)  # knuckles along the hinge line: two of the wing side, one of the wingtip side
PLATE, WIDE, BODY = 2.0, 19.0, (5.0, 11.0)  # height and width of the plates above and below the bar; bodies between these distances from the hinge line
LAP = 38.0  # end of the plates, along the bar from the hinge line
SCREWS = (20.0, 28.0, 34.0)  # M3 through plates and bar, along the bar; sideways 5, -5, 5
COLOUR = dict(bar="#eb6834", fork="#8fa6bd", tip="#a9c8ee", shaft="#f4f4f4", bearing="#d9b13b", screw="#9a9a9a", tipbar="#f0a27f")
to_hinge = lambda x, y: np.array([np.cos(FLARE) * x - np.sin(FLARE) * y, np.sin(FLARE) * x + np.cos(FLARE) * y])  # world (aft, outboard) to (p, q)
sweep = np.arctan(-A.slope)
INWARD = to_hinge(np.sin(sweep), -np.cos(sweep))  # along the bar towards the root
ACROSS = np.array([-INWARD[1], INWARD[0]])


def tip_direction(rake):
    a = np.radians(rake)
    d = np.array([K * A.stick * np.sin(a) - K * A.shift, K * A.stick * np.cos(a)])
    return to_hinge(*(d / np.hypot(*d)))


def half_thickness(p):
    """Of the wing on the hinge line."""
    X, Y = aerofoil(THICKNESS[1])
    return CHORD * np.interp(0.3 + p * np.cos(FLARE) / CHORD, X[:80], Y[:80])


on_bar = lambda s, t: s * INWARD + t * ACROSS  # s inwards from the hinge line, t sideways (aft positive)


def cut(q, t):
    """Point of the line at the distance t from the axis of the bar where it reaches q."""
    s = (q - t * ACROSS[1]) / INWARD[1]
    return on_bar(s, t)


def plate():
    w = WIDE / 2
    return np.array([(FORK[0][0], -BODY[0]), (FORK[1][1], -BODY[0]), (FORK[1][1], -8.0), cut(-BODY[1], w), on_bar(LAP, w), on_bar(LAP, -w), cut(-BODY[1], -w), (FORK[0][0], -8.0)])


def bar_outline(length=62.0):
    w = BAR[0] / 2
    return np.array([cut(-BODY[1], w), on_bar(length, w), on_bar(length, -w), cut(-BODY[1], -w)])


def tip_parts(rake, length=60.0):
    d = tip_direction(rake)
    n = np.array([-d[1], d[0]])
    strip = lambda a, b, w: np.array([a * d + w * n, b * d + w * n, b * d - w * n, a * d - w * n])
    body = np.array([(MIDDLE[0], BODY[0]), (MIDDLE[1], BODY[0]), (MIDDLE[1], 9.0), (MIDDLE[0], 9.0)])
    return body, strip(7.0, 26.0, 4.5), strip(10.0, length, TIP_BAR[0] / 2)


def clearance(P, z):
    """Smallest distance [mm] between the metal of height ``z`` above half height over the points ``P`` (p, q) of the wing side and the surface of the wing."""
    X, Y = aerofoil(1.0)
    x, y = (np.asarray(P, float) @ np.array([[np.cos(FLARE), -np.sin(FLARE)], [np.sin(FLARE), np.cos(FLARE)]])).T
    f = y / (K * (A.y1 - A.y0))  # of the inner wing, from the hinge; inboard negative
    chord, thick = CHORD + (A.chord[1] - A.chord[0]) * K * f, THICKNESS[1] + (THICKNESS[1] - THICKNESS[0]) * f
    return float(np.min(thick * chord * np.interp(0.3 + (x - A.slope * y) / chord, X[:80], Y[:80]) - z))


class Solid(View):
    """Slabs with a vertical wall and round rods along the hinge line, magnified by m."""

    def __init__(self, box, m):
        super().__init__(box)
        self.m = m

    def slab(self, outline, z, colour, at=(0, 0, 0), holes=()):
        P = np.asarray(outline)[:, ::-1]  # (q, p)
        lift = lambda Q, h: self.m * (np.c_[Q, np.full(len(Q), h)] + np.array(at, float))
        for h in z:
            self.face(lift(P, h), colour, [lift(np.asarray(o)[:, ::-1], h) for o in holes])
            for o in (P, *(np.asarray(o)[:, ::-1] for o in holes)):
                L = lift(o, h)
                self.lines.append((np.vstack([L, L[:1]]), 1.0))
        a, b = lift(P, z[0]), lift(P, z[1])
        for i in range(len(P)):
            j = (i + 1) % len(P)
            self.face([a[i], a[j], b[j], b[i]], colour)
            self.lines.append((np.array([a[i], b[i]]), 0.8))

    def rod(self, p, r, colour, at=(0, 0, 0), bore=0.0):
        t = np.linspace(0, 2 * np.pi, 49)[:-1]
        ring = lambda c, q: self.m * (np.c_[q * np.cos(t), np.full(48, c), q * np.sin(t)] + np.array(at, float))
        a, b = ring(p[0], r), ring(p[1], r)
        for i in range(48):
            self.face([a[i], a[(i + 1) % 48], b[(i + 1) % 48], b[i]], colour)
        for c in p:
            self.face(ring(c, r), colour, [ring(c, bore)] if bore else [])
            for q in (r, bore) if bore else (r,):
                L = ring(c, q)
                self.lines.append((np.vstack([L, L[:1]]), 0.8))

    def screw(self, x, z, length):
        t = np.linspace(0, 2 * np.pi, 33)[:-1]
        loops = [self.m * np.c_[x[1] + r * np.cos(t), x[0] + r * np.sin(t), np.full(32, z + h)] for r, h in ((1.5, -length), (1.5, -1.7), (2.8, 0.0))]
        for a, b in zip(loops[:-1], loops[1:]):
            for i in range(32):
                self.face([a[i], a[(i + 1) % 32], b[(i + 1) % 32], b[i]], COLOUR["screw"])
        self.face(loops[-1], COLOUR["screw"])
        self.lines += [(np.vstack([L, L[:1]]), 0.7) for L in loops]


circle = lambda x, r: np.array([(x[0] + r * np.cos(t), x[1] + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 33)[:-1]])
spots = [on_bar(s, t) for s, t in zip(SCREWS, (5.0, -5.0, 5.0))]
TOP = BAR[1] / 2 + PLATE


def view(m, box):
    v = Solid(box, m)
    v.slab(bar_outline(66.0), (-BAR[1] / 2, BAR[1] / 2), COLOUR["bar"], at=(18.0 * INWARD[1], 18.0 * INWARD[0], 0))
    for z in ((BAR[1] / 2, TOP), (-TOP, -BAR[1] / 2)):
        v.slab(plate(), z, COLOUR["fork"], holes=[circle(x, 1.6) for x in spots])
    solid = np.array([(FORK[0][0], -BODY[0]), (FORK[1][1], -BODY[0]), (FORK[1][1], -8.0), cut(-BODY[1], WIDE / 2), cut(-BODY[1], -WIDE / 2), (FORK[0][0], -8.0)])
    v.slab(solid, (-BAR[1] / 2, BAR[1] / 2), COLOUR["fork"])
    for a, b in FORK:
        v.rod((a, b), KNUCKLE, COLOUR["fork"], bore=BEARING[0])
        v.slab(np.array([(a, 0.0), (b, 0.0), (b, -BODY[0]), (a, -BODY[0])]), (-3.0, 3.0), COLOUR["fork"])
    v.rod((FORK[1][1] + 7.0, FORK[1][1] + 7.0 + BEARING[1]), BEARING[0], COLOUR["bearing"], bore=SHAFT)
    v.rod((FORK[1][1] + 16.0, FORK[1][1] + 45.5), SHAFT, COLOUR["shaft"])
    out = 21.0
    body, socket, tip = tip_parts(-25.0, 46.0)
    v.rod(MIDDLE, KNUCKLE, COLOUR["tip"], at=(out, 0, 0), bore=SHAFT)
    v.slab(np.array([(MIDDLE[0], 0.0), (MIDDLE[1], 0.0), (MIDDLE[1], BODY[0]), (MIDDLE[0], BODY[0])]), (-3.0, 3.0), COLOUR["tip"], at=(out, 0, 0))
    v.slab(body, (-TOP, TOP), COLOUR["tip"], at=(out, 0, 0))
    v.slab(socket, (-4.2, 4.2), COLOUR["tip"], at=(out, 0, 0))
    v.slab(tip, (-TIP_BAR[1] / 2, TIP_BAR[1] / 2), COLOUR["tipbar"], at=(out, 0, 0))
    for x in spots:
        v.screw(x, TOP + 13.0, 8.0)
    return v, out


def weights():
    """Mass [g] of the steel fork and of the aluminium bracket of the wingtip at the rake -25 deg."""
    area = lambda P: abs(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - P[:, 1] * np.roll(P[:, 0], -1))) / 2
    solid = np.array([(FORK[0][0], -BODY[0]), (FORK[1][1], -BODY[0]), (FORK[1][1], -8.0), cut(-BODY[1], WIDE / 2), cut(-BODY[1], -WIDE / 2), (FORK[0][0], -8.0)])
    ring = np.pi * (KNUCKLE**2 - BEARING[0] ** 2) + 6 * 1.6
    fork = 2 * PLATE * area(plate()) + BAR[1] * area(solid) + 10 * ring
    body, socket, _ = tip_parts(-25.0)
    tip = 15.5 * (np.pi * (KNUCKLE**2 - SHAFT**2) + 6 * 1.6) + 2 * TOP * area(body) + area(socket) * 8.4 - 16 * 18
    return 7.85e-3 * fork, 2.7e-3 * tip


def sheet():
    fig = plt.figure(figsize=(PAGE[0] / DPI, PAGE[1] / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    W, H = PAGE[0] * MM, PAGE[1] * MM
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")
    text = lambda x, y, s, size=8, **k: ax.text(x, y, s, fontsize=size, color=k.pop("color", INK), **{**dict(va="center"), **k})
    line = dict(arrowstyle="-", color=INK, lw=0.6)
    note = lambda s, xy, at, **k: ax.annotate(s, xy, at, fontsize=7.5, color=INK, va="center", arrowprops=line, zorder=12, **k)
    text(9, H - 9, "Folding hinge on a flat bar, 1.2 m iso-Froude wing", 13, fontweight="bold")
    ax.plot([W - 61, W - 11], [H - 9, H - 9], color=INK, lw=1.2)
    for e in (W - 61, W - 11):
        ax.plot([e, e], [H - 10.5, H - 7.5], color=INK, lw=1.2)
    text(W - 63, H - 9, "print at 100 %: this line is 50 mm", 7.5, ha="right")
    # ---- isometric view
    m = 1.2

    def ball(x, y, n, to=None):
        if to is not None:
            ax.plot([x, to[0]], [y, to[1]], color=INK, lw=0.7, zorder=11)
        ax.add_patch(Circle((x, y), 2.7, fc="w", ec=INK, lw=0.9, zorder=12))
        text(x, y - 0.1, str(n), 8, ha="center", fontweight="bold", zorder=13)

    text(9, H - 18, "How the parts come together", 10, fontweight="bold")
    text(9, H - 22.6, "isometric, 1.2 : 1", 7.5, color="#666666")
    box = (-68.0, -62.0, 92.0, 62.0)
    v, out = view(m, box)
    shot = v.image()
    X0, Y0 = 4.0, 72.0
    ax.imshow(np.asarray(shot), extent=(X0, X0 + shot.width * MM, Y0, Y0 + shot.height * MM), interpolation="none", zorder=2)
    at = lambda p, q, z=0.0: tuple((v.flat([(m * q, m * p, m * z)])[0][0] - np.array(box[:2])) + (X0, Y0))
    b = 58.0 * INWARD
    ball(28, 98, 1, at(*b, 2))
    ball(36, 140, 2, at(*(on_bar(24, -9)), TOP))
    ball(62, 158, 3, at(*spots[1], TOP + 13))
    ball(101, 100, 4, at(FORK[1][1] + 8.5, 0, -3))
    ball(136, 118, 5, at(FORK[1][1] + 34, 0, 1.4))
    ball(136, 150, 6, at(9, out + 6.5, 3))
    ball(134, 178, 7, at(*(40 * tip_direction(-25.0) + (0, out)), 0))
    # ---- section along the hinge line 2:1
    def frame(x, y, s):
        return lambda P: np.asarray(P, float) * s + (x, y)

    text(188, 191, "Cut along the hinge line, 2 : 1", 10, fontweight="bold")
    f = frame(232, 175, 2.0)
    p = np.linspace(-19.5, 25.5, 80)
    skin = np.array([half_thickness(c) for c in p])
    ax.add_patch(Polygon(f(np.vstack([np.c_[p, skin], np.c_[p, -skin][::-1]])), fc="#f1efe9", ec=INK, lw=1.0, zorder=1))
    box2 = lambda a, b, r, c, z=3: ax.add_patch(Rectangle(f((a, -r)), 2 * (b - a), 4 * r, fc=c, ec=INK, lw=0.7, zorder=z))
    for i, (a, b) in enumerate(FORK):
        box2(a, b, KNUCKLE, COLOUR["fork"])
        c = a if i == 0 else b - BEARING[1]
        box2(c, c + BEARING[1], BEARING[0], COLOUR["bearing"], 4)
    box2(*MIDDLE, KNUCKLE, COLOUR["tip"])
    box2(-11.0, 17.5, SHAFT, COLOUR["shaft"], 5)
    for c in (-1.0, 6.5):
        ax.add_patch(Rectangle(f((c - 1.5, SHAFT)), 6, 2 * 2.5, fc=COLOUR["screw"], ec=INK, lw=0.6, zorder=6))
    note("wing surface", f((22, half_thickness(22))), (283, 188), ha="center")
    text(188, 161.5, "outer knuckles with ball bearings: wing side;  middle knuckle: wingtip side", 7, color="#666666")
    # ---- section square to it, folded
    text(188, 153, "Cut square to the hinge line, 1.6 : 1", 10, fontweight="bold")
    o = np.array([242.0, 114.0])
    f = frame(*o, 1.6)
    ax.add_patch(Polygon(f([(-30, -TOP), (-5, -TOP), (-5, TOP), (-30, TOP)]), fc=COLOUR["fork"], ec=INK, lw=0.7, zorder=2))
    ax.add_patch(Rectangle(f((-30, -BAR[1] / 2)), 1.6 * 19, 1.6 * BAR[1], fc=COLOUR["bar"], ec=INK, lw=0.7, zorder=3))
    ax.add_patch(Polygon(f([(-5, -3), (0, -3), (0, 3), (-5, 3)]), fc=COLOUR["fork"], ec="none", zorder=2))
    for a, alpha in ((0, 1.0), (60, 0.5), (-30, 0.5)):
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        R = np.array([[c, -s], [s, c]])
        for P, col in (([(0, -3), (5, -3), (5, -TOP), (15, -TOP), (15, TOP), (5, TOP), (5, 3), (0, 3)], "tip"), ([(10, -3), (20, -3), (20, 3), (10, 3)], "tipbar")):
            ax.add_patch(Polygon(f(np.array(P) @ R.T), fc=COLOUR[col], ec=INK, lw=0.7, alpha=alpha, zorder=4 if a == 0 else 3))
        text(*f(np.array([23.0, 0]) @ R.T), f"{a}°" if a else "0°", 8, ha="center", zorder=9)
    ax.add_patch(Circle(o, 1.6 * KNUCKLE, fc=COLOUR["tip"], ec=INK, lw=0.8, zorder=6))
    ax.add_patch(Circle(o, 1.6 * SHAFT, fc=COLOUR["shaft"], ec=INK, lw=0.8, zorder=7))
    text(188, 88, "the metal parts are free from -90° to +90°; the skins must leave a gap", 7, color="#666666")
    # ---- plan 1:1
    text(9, 67, "In the wing, from above, 1 : 1", 10, fontweight="bold")
    o = np.array([66.0, 41.0])
    turn = np.array([[np.cos(FLARE), np.sin(FLARE)], [-np.sin(FLARE), np.cos(FLARE)]])  # (p, q) to world (aft, outboard)
    f = lambda P: (np.asarray(P, float) @ turn.T)[:, ::-1] * (1, -1) + o  # outboard to the right, forward up
    clip = Rectangle((9, 7), 118, 57, transform=ax.transData)
    c0, slope = K * np.array(A.chord), A.slope
    y = np.array([-57.0, 0.0])
    ch = CHORD + (c0[1] - c0[0]) / (K * (A.y1 - A.y0)) * y
    wing = lambda k: np.c_[y + o[0], o[1] - (slope * y + (k - 0.3) * ch)]
    d = np.array([K * A.stick * np.sin(np.radians(-25.0)) - K * A.shift, K * A.stick * np.cos(np.radians(25.0))])
    yt = np.array([0.0, 61.0])
    ct = c0[1] + (c0[2] - c0[1]) * yt / d[1]
    tipw = lambda k: np.c_[yt + o[0], o[1] - (d[0] / d[1] * yt + (k - 0.3) * ct)]
    for w, fc in ((wing, "#f1efe9"), (tipw, "#e3efe7")):
        g = ax.add_patch(Polygon(np.vstack([w(0.0), w(1.0)[::-1]]), fc=fc, ec=INK, lw=0.8, zorder=1))
        g.set_clip_path(clip)
    h = f([(-60, 0), (75, 0)])
    ax.plot(*h.T, color="#b40000", lw=1.0, ls=(0, (6, 3)), zorder=2)[0].set_clip_path(clip)
    body, socket, tip = tip_parts(-25.0, 110.0)
    for P, col, z in ((bar_outline(90.0), "bar", 3), (plate(), "fork", 4), (body, "tip", 4), (socket, "tip", 4), (tip, "tipbar", 5)):
        ax.add_patch(Polygon(f(P), fc=COLOUR[col], ec=INK, lw=0.6, zorder=z)).set_clip_path(clip)
    for a, b in FORK:
        ax.add_patch(Polygon(f([(a, -KNUCKLE - 1), (b, -KNUCKLE - 1), (b, KNUCKLE), (a, KNUCKLE)]), fc=COLOUR["fork"], ec=INK, lw=0.6, zorder=6))
    ax.add_patch(Polygon(f([(MIDDLE[0], -KNUCKLE), (MIDDLE[1], -KNUCKLE), (MIDDLE[1], KNUCKLE + 1), (MIDDLE[0], KNUCKLE + 1)]), fc=COLOUR["tip"], ec=INK, lw=0.6, zorder=6))
    ax.add_patch(Polygon(f([(-11, -SHAFT), (17.5, -SHAFT), (17.5, SHAFT), (-11, SHAFT)]), fc=COLOUR["shaft"], ec=INK, lw=0.6, zorder=7))
    for x in spots:
        ax.add_patch(Circle(f([x])[0], 1.5, fc=COLOUR["screw"], ec=INK, lw=0.5, zorder=7))
    ax.annotate("", (13, 53), (13, 62), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0), zorder=9)
    text(15, 58, "flow", 7.5, zorder=9)
    text(92, 12, "hinge line, flare 10°", 7.5, color="#b40000", zorder=9)
    # ---- parts
    w = weights()
    text(134, 80, "Parts", 10, fontweight="bold")
    parts = ("flat bar of the wing, 25 x 3.7 mm at its end", f"steel fork: two 2 mm plates clamp the bar; {w[0]:.0f} g", "three M3 x 8 countersunk screws, threaded into the lower plate, and epoxy", "two ball bearings 3 x 6 x 2.5 mm, one in each outer knuckle",
             "hardened shaft, 3 mm; pull it out to change the wingtip", f"aluminium bracket of the wingtip, {w[1]:.0f} g; two grub screws hold the shaft", "bar of the wingtip, 3 x 6 mm, glued into its socket")
    for i, line_ in enumerate(parts):
        ball(137, 73.5 - 6.2 * i, i + 1)
        text(142, 73.5 - 6.2 * i, line_, 8)
    for i, line_ in enumerate(("All of it lies inside the aerofoil, 10.5 mm thick at the bar. Every rake has its own wingtip with bracket.", "Locked wingtip: 1 mm steel plates on top and below, four M2.5 screws each (4 N m at 45 m/s).", f"Allowed on the wing side of the hinge: 78 g, so {78 - w[0]:.0f} g of ballast.")):
        text(134, 27 - 5.0 * i, line_, 7.5, color="#666666")
    fig.savefig(HERE / "results" / "a320_hinge_A4.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    sheet()
