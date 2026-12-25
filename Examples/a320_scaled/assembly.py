"""How the parts of the iso-Froude tunnel wing come together: one A4 sheet (landscape, 300 dpi), true to size when it is printed at 100 %.

    python assembly.py              # results/a320_assembly_A4.png

Exploded view of panel 8 as an isometric drawing (lengths along the three axes are true), assembled section and all pads 1:1, the wing 1:10.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle
from PIL import Image, ImageDraw

from a320 import SPAN, Aircraft
from spar import SCREW, aerofoil, panels, straight

DPI, PAGE = 300, (3508, 2480)  # A4 landscape
MM = 25.4 / DPI
INK, GREY = "#333333", "#8a8a8a"
COLOUR = dict(bar="#eb6834", upper="#a9c8ee", lower="#6f9fd8", nut="#d9b13b", pin="#f4f4f4", body="#ece8dd", screw="#9a9a9a", lid="#cfe6d8")
SCREWS = (20, 20, 20, 16, 16, 12, 12, 10)  # length of the M3 countersunk screws of panels 1 to 8, heads flush with the surface
UPPER, LOWER, GAP = 4.0, 2.5, 0.15  # height of the wings of both halves of a pad above and below half height of the bar; half of the gap that lets the screws clamp
NUT = 2.4, 5.5  # M3: height, width across flats
SKIN = 0.8


# ---------------------------------------------------------------------- sections, square to the spar: c aft from its axis, z up [mm]
def clamp(j):
    """The two printed halves of pad ``j`` (outlines), corners of the bar, width of the pad, distance of the screws, length of the 2 mm pin."""
    b, h = (1e3 * v for v in straight((j + 0.5) / 8))
    wide, x, wall = (34.0, 12.0, 1.0) if j < 2 else (28.0, 1e3 * SCREW, 0.8 if j == 7 else 1.0)

    def half(sign, wing):
        q = [(b / 2, GAP), (b / 2, h / 2), (-b / 2, h / 2), (-b / 2, GAP), (-wide / 2, GAP), (-wide / 2, wing), (-b / 2 - wall, wing), (-b / 2 - wall, h / 2 + wall), (b / 2 + wall, h / 2 + wall), (b / 2 + wall, wing), (wide / 2, wing), (wide / 2, GAP)]
        return np.array(q) * (1, sign)

    return dict(upper=half(1, UPPER), lower=half(-1, LOWER), bar=np.array([(b / 2, h / 2), (b / 2, -h / 2), (-b / 2, -h / 2), (-b / 2, h / 2)]), wide=wide, x=x, pin=18.0 if j < 2 else 14.0)


class Shell:
    """Body with closed nose and tail and a lid over the bay of the spar."""

    def __init__(self, p, sweep, bay=(-15.5, 17.5)):
        self.chord, self.bay = 1e3 * p["chord"] * np.cos(sweep), bay
        X, Y = aerofoil(p["ratio"])
        self.x, self.y = self.chord * (X[:80] - 0.3), 1e3 * p["chord"] * Y[:80]
        self.half = lambda c: np.interp(c, self.x, self.y)
        a, b = bay
        front, rear = self.x[self.x < a], self.x[self.x > b]
        f, inner = self.half, lambda c: self.half(c) - SKIN
        low = self.x
        floor = np.linspace(b, a, 20)
        self.body = np.array([*zip(low, -f(low)), *zip(rear[::-1], f(rear[::-1])), (b, f(b)), *zip(floor, -inner(floor)), (a, f(a)), *zip(front[::-1], f(front[::-1]))])
        n, t = np.linspace(self.x[0] + 1.4, a - SKIN, 25), np.linspace(b + SKIN, self.x[-1] - 13.0, 30)
        self.cells = [np.array([*zip(c, inner(c)), *zip(c[::-1], -inner(c[::-1]))]) for c in (n, t)]
        c = np.linspace(a, b, 24)
        self.lid = np.array([*zip(c, f(c)), *zip(c[::-1], inner(c[::-1]))])


# ---------------------------------------------------------------------- isometric view
class View:
    """Planar faces with a depth buffer.  Axes: s along the spar to the hinge, c aft, z up; the reader stands behind the wing, towards the root, and looks down on it."""

    def __init__(self, box, over=2):
        self.box, self.k = box, over / MM
        self.w, self.h = (int(round((box[i + 2] - box[i]) * self.k)) for i in (0, 1))
        self.depth, self.rgb = np.full((self.h, self.w), -1e9), np.ones((self.h, self.w, 4))
        self.rgb[..., 3] = 0
        self.lines = []

    def flat(self, P):
        s, c, z = np.asarray(P, float).T
        return np.c_[np.cos(np.pi / 6) * (s + c), 0.5 * (s - c) + z], -s + c + z

    def pixel(self, uv):
        return np.c_[(uv[:, 0] - self.box[0]) * self.k, (self.box[3] - uv[:, 1]) * self.k]

    def face(self, P, colour, holes=()):
        P = np.asarray(P, float)
        n = sum(np.cross(P[i] - P[0], P[i + 1] - P[0]) for i in range(1, len(P) - 1))
        if np.linalg.norm(n) < 1e-9:
            return
        n = n / np.linalg.norm(n)
        towards = n @ np.array([-1, 1, 1]) / np.sqrt(3)
        if abs(towards) < 1e-6:
            return
        n = n * np.sign(towards)
        uv, d = self.flat(P)
        xy = self.pixel(uv)
        x0, y0 = np.maximum(np.floor(xy.min(0)).astype(int) - 1, 0)
        x1, y1 = np.minimum(np.ceil(xy.max(0)).astype(int) + 2, (self.w, self.h))
        if x1 <= x0 or y1 <= y0:
            return
        mask = Image.new("1", (x1 - x0, y1 - y0))
        draw = ImageDraw.Draw(mask)
        draw.polygon([tuple(q) for q in xy - (x0, y0)], fill=1)
        for hole in holes:
            draw.polygon([tuple(q) for q in self.pixel(self.flat(hole)[0]) - (x0, y0)], fill=0)
        plane = np.linalg.lstsq(np.c_[xy, np.ones(len(xy))], d, rcond=None)[0]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        z = plane[0] * xx + plane[1] * yy + plane[2]
        new = np.array(mask) & (z > self.depth[y0:y1, x0:x1])
        self.depth[y0:y1, x0:x1][new] = z[new]
        light = 0.62 + 0.38 * max(n @ np.array([-0.35, 0.25, 0.9]), 0)
        self.rgb[y0:y1, x0:x1][new] = (*np.clip(np.array(matplotlib.colors.to_rgb(colour)) * light, 0, 1), 1)

    def prism(self, outline, s, colour, holes=(), at=(0, 0, 0), sharp=25.0, outline1=None):
        """Section ``outline`` (c, z) between two stations ``s``; ``outline1``: section at the second one."""
        at, ends = np.array(at, float), []
        for o, station in ((outline, s[0]), (outline if outline1 is None else outline1, s[1])):
            ends.append(np.c_[np.full(len(o), station), o] + at)
            H = [np.c_[np.full(len(q), station), q] + at for q in holes]
            self.face(ends[-1], colour, H)
            for loop in (ends[-1], *H):
                self.lines.append((np.vstack([loop, loop[:1]]), 1.0))
        for loop0, loop1 in [ends] + [[np.c_[np.full(len(q), v), q] + at for v in s] for q in holes]:
            m = len(loop0)
            edge = np.roll(loop0, -1, 0) - loop0
            angle = np.arctan2(edge[:, 2], edge[:, 1])
            for i in range(m):
                k = (i + 1) % m
                self.face([loop0[i], loop0[k], loop1[k], loop1[i]], colour)
                turn = np.degrees(abs((angle[i] - angle[i - 1] + np.pi) % (2 * np.pi) - np.pi))
                if turn > sharp:
                    self.lines.append((np.array([loop0[i], loop1[i]]), 0.8))

    def turned(self, rings, colour, at, n=48):
        """Body of revolution about the vertical: ``rings`` of (radius, z); ``n = 6``: a nut."""
        a = np.linspace(0, 2 * np.pi, n + 1)[:-1]
        loops = [np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)] + np.array(at, float) for r, z in rings]
        for p, q in zip(loops[:-1], loops[1:]):
            for i in range(n):
                self.face([p[i], p[(i + 1) % n], q[(i + 1) % n], q[i]], colour)
                if n < 20:
                    self.lines.append((np.array([p[i], q[i]]), 0.8))
        for loop in (loops[0], loops[-1]):
            self.face(loop, colour)
        for loop in loops:
            self.lines.append((np.vstack([loop, loop[:1]]), 0.8))

    def image(self):
        """Edges that are not hidden, then half the resolution."""
        shot = Image.fromarray((255 * self.rgb).astype(np.uint8), "RGBA")
        draw = ImageDraw.Draw(shot)
        for P, width in self.lines:
            for a, b in zip(P[:-1], P[1:]):
                n = max(int(np.linalg.norm(b - a) * self.k / 2), 2)
                q = a + (b - a) * np.linspace(0, 1, n)[:, None]
                uv, d = self.flat(q)
                xy = self.pixel(uv)
                i, j = np.clip(xy[:, 1].astype(int), 1, self.h - 2), np.clip(xy[:, 0].astype(int), 1, self.w - 2)
                near = np.max([self.depth[i + u, j + v] for u in (-1, 0, 1) for v in (-1, 0, 1)], axis=0)
                seen = d > np.where(near < -1e8, -1e9, near) - 0.35
                r = 1.1 * width
                for x, y in xy[seen]:
                    draw.ellipse([x - r, y - r, x + r, y + r], fill=(45, 45, 45, 255))
        return shot.resize((self.w // 2, self.h // 2), Image.LANCZOS)


def circle(at, r, z, n=48):
    a = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    return np.c_[at[0] + r * np.cos(a), at[1] + r * np.sin(a), np.full(n, z)]


def exploded(shell, box):
    v, j, L = View(box), 7, 14.0
    c = clamp(j)
    x, corner = c["x"], NUT[1] / np.sqrt(3)
    (b, h), slope = (1e3 * np.array(straight(7.5 / 8))), np.array([-7.9, -11.4]) / 962
    section = lambda s: np.array([(p, q) for p, q in ((1, 1), (1, -1), (-1, -1), (-1, 1))]) * (np.array([b, h]) + slope * s) / 2
    up, down, low, high = 16.5, -15.5, -46.0, 41.0
    v.prism(section(-44), (-44, 44), COLOUR["bar"], outline1=section(44))
    a = np.linspace(0, 2 * np.pi, 33)[:-1]  # the pin, across the bar
    ring = lambda u: np.c_[np.cos(a), np.full(32, u), np.sin(a)]
    for u0, u1 in ((b / 2, c["pin"] / 2), (-c["pin"] / 2, -b / 2)):
        p, q = ring(u0), ring(u1)
        for i in range(32):
            v.face([p[i], p[(i + 1) % 32], q[(i + 1) % 32], q[i]], COLOUR["pin"])
        v.face(q, COLOUR["pin"])
        v.lines += [(np.vstack([r, r[:1]]), 0.8) for r in (p, q)]
    v.prism(c["upper"], (-6, 6), COLOUR["upper"], at=(0, 0, up))
    v.prism(c["lower"], (-6, 6), COLOUR["lower"], at=(0, 0, down))
    for u in (-x, x):
        pocket = circle((0, u), corner + 0.1, up + UPPER + 0.02, 6)
        v.face(pocket, "#5f7893")
        v.lines.append((np.vstack([pocket, pocket[:1]]), 0.8))
        v.face(circle((0, u), 1.7, up + UPPER + 0.03), "#39506b")
        v.turned([(corner, 0), (corner, NUT[0])], COLOUR["nut"], (0, u, up + 11.5), n=6)
        v.face(circle((0, u), 1.5, up + 11.5 + NUT[0] + 0.02), "#6e5714")
        v.face(circle((0, u), 1.7, down - GAP + 0.02), "#2f4d73")
        v.lines.append((np.vstack([circle((0, u), 1.7, down - GAP + 0.03), circle((0, u), 1.7, down - GAP + 0.03)[:1]]), 0.6))
        g = np.sign(u) * np.array([b / 2, c["pin"] / 2])  # half-round groove for the pin
        v.face([(-1, g[0], down - GAP + 0.02), (1, g[0], down - GAP + 0.02), (1, g[1], down - GAP + 0.02), (-1, g[1], down - GAP + 0.02)], "#40669a")
    v.prism(shell.body, (-L, L), COLOUR["body"], holes=shell.cells, at=(0, 0, low))
    for u in (-x, x):
        v.turned([(4.0, -shell.half(u) + SKIN), (4.0, -LOWER)], COLOUR["body"], (0, u, low))
        v.face(circle((0, u), 1.7, low - LOWER + 0.01), "#6d6a62")
        v.turned([(2.8, 0), (1.5, 1.7), (1.5, SCREWS[j])], COLOUR["screw"], (0, u, low - 32.0))
    v.prism(shell.lid, (-L, L), COLOUR["lid"], at=(0, 0, high))
    return v, dict(up=up, down=down, low=low, high=high, x=x, pin=c["pin"])


# ---------------------------------------------------------------------- the sheet
def sheet():
    a = Aircraft()
    rows = panels(a)
    shell = Shell(rows[7], a.sweep)
    fig = plt.figure(figsize=(PAGE[0] / DPI, PAGE[1] / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    W, H = PAGE[0] * MM, PAGE[1] * MM
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")
    text = lambda x, y, s, size=8, **k: ax.text(x, y, s, fontsize=size, color=k.pop("color", INK), **{**dict(va="center"), **k})
    head = lambda x, y, s, note: (text(x, y, s, 10, fontweight="bold"), text(x, y - 4.6, note, 7.5, color="#666666"))

    def ball(x, y, n, to=None):
        if to is not None:
            ax.plot([x, to[0]], [y, to[1]], color=INK, lw=0.7, zorder=8)
        ax.add_patch(Circle((x, y), 2.7, fc="w", ec=INK, lw=0.9, zorder=9))
        text(x, y - 0.1, str(n), 8, ha="center", fontweight="bold", zorder=10)

    text(9, H - 9, "Tunnel wing (iso-Froude): how the parts come together", 13, fontweight="bold")
    # ---- exploded view
    text(9, H - 18, "Panel 8, exploded, 1:1", 10, fontweight="bold")
    text(9, H - 25.5, "isometric: lengths along the bar,\nalong the chord and upwards are\ntrue; middle 28 mm of the panel", 7.5, color="#666666")
    box = (-50.0, -90.0, 78.0, 62.0)
    v, m = exploded(shell, box)
    shot = v.image()
    X0, Y0 = 21.0, 38.5
    ax.imshow(np.asarray(shot), extent=(X0, X0 + shot.width * MM, Y0, Y0 + shot.height * MM), interpolation="none", zorder=2)
    at = lambda s, c, z: (v.flat([(s, c, z)])[0][0] - np.array(box[:2])) + (X0, Y0)
    dash = lambda p, q: ax.plot(*zip(at(*p), at(*q)), color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
    for u in (-m["x"], m["x"]):
        dash((0, u, m["low"] - 32 + SCREWS[7]), (0, u, m["up"] + 11.5))
    dash((0, 0, m["up"] + 5), (0, 0, m["high"]))
    for n, xy, target in ((1, (22, 113), (-41, -1, 4)), (2, (113, 108), (3, 13, m["down"] - 1.2)), (3, (113, 137), (3, 13, m["up"] + 2)), (4, (118, 164), (0, m["x"] + 1, m["up"] + 13)), (5, (146, 74), (0, 48, m["low"] + 2.5)), (6, (45, 47), (0, -m["x"] - 1, m["low"] - 27)), (7, (112, 178), (8, 6, m["high"] + 5.8))):
        ball(*xy, n, at(*target))
    ax.annotate("steel pin 2 x 14 mm", at(0, m["pin"] / 2, 0), (107, 124), fontsize=7.5, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.6), zorder=9)
    # ---- the wing 1:10
    x0, y0, k = 166.0, 139.5, 100.0  # millimetres of paper per metre of model
    head(163, H - 18, "Whole wing from above, 1:10", "")
    s = SPAN / a.semispan
    axis = lambda y: np.where(y < s * a.y0, 0.0, a.slope * (y - s * a.y0))
    P = lambda y, x: np.c_[x0 + k * np.asarray(y), y0 - k * np.asarray(x)]
    c = np.array(a.chord) * s
    yr, yh = s * a.y0, s * a.y1
    ax.add_patch(Polygon(np.vstack([P([0, yr], [-0.3 * c[0]] * 2), P([yr, 0], [0.7 * c[0]] * 2)]), fc="#f7f5f0", ec=GREY, lw=0.8))
    chord = lambda y: c[0] + (y - yr) / (yh - yr) * (c[1] - c[0])
    for i in range(8):
        e = np.array([yr + (yh - yr) * i / 8, yr + (yh - yr) * (i + 1) / 8])
        ax.add_patch(Polygon(np.vstack([P(e, axis(e) - 0.3 * chord(e)), P(e[::-1], axis(e[::-1]) + 0.7 * chord(e[::-1]))]), fc=COLOUR["body"], ec=INK, lw=1.4 if i == 7 else 0.8))
    chi = np.radians(-25.0)
    end = np.array([yh + s * a.stick * np.cos(chi), axis(yh) + s * (a.stick * np.sin(chi) - a.shift)])
    ax.add_patch(Polygon(np.vstack([P([yh, end[0]], [axis(yh) - 0.3 * c[1], end[1] - 0.3 * c[2]]), P([end[0], yh], [end[1] + 0.7 * c[2], axis(yh) + 0.7 * c[1]])]), fc=COLOUR["lid"], ec=INK, lw=0.8))
    y = np.array([0, yr, yh])
    wide = np.array([straight(0)[0], *(straight(q)[0] for q in (0, 1))]) / 2
    ax.add_patch(Polygon(np.vstack([P(y, axis(y) - wide), P(y[::-1], axis(y[::-1]) + wide[::-1])]), fc=COLOUR["bar"], ec=COLOUR["bar"], lw=0.6, zorder=4))
    ax.plot(*P([yh, end[0]], [axis(yh), end[1]]).T, color=COLOUR["bar"], lw=0.9, zorder=4)
    turn = a.sweep
    along, across = np.array([np.cos(turn), np.sin(turn)]), np.array([-np.sin(turn), np.cos(turn)])  # (y, x aft)
    for i in range(8):
        ym = yr + (yh - yr) * (i + 0.5) / 8
        o, w = np.array([ym, float(axis(ym))]), (17e-3 if i < 2 else 14e-3)
        q = np.array([o + su * 6e-3 * along + sv * w * across for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        ax.add_patch(Polygon(P(*q.T), fc=COLOUR["upper"], ec=INK, lw=0.6, zorder=5))
        text(*P([ym], [axis(ym) + 0.5 * chord(ym)])[0], str(i + 1), 7.5, ha="center", zorder=6)
    hinge = np.array([-0.3, 0.7]) * c[1]
    ax.plot(*P(yh - np.tan(np.radians(10)) * hinge, axis(yh) + hinge).T, color="#b40000", lw=1.4, zorder=6)
    ax.annotate("folding hinge", P([yh], [axis(yh) + 0.6 * c[1]])[0], (x0 + 103, y0 + 24), fontsize=7.5, color="#b40000", ha="left", va="center", arrowprops=dict(arrowstyle="-", color="#b40000", lw=0.6))
    ax.annotate("wingtip: stock bar\n3 x 6 mm, shell glued\non, no screws", P([0.5 * (yh + end[0])], [0.5 * (axis(yh) + end[1]) + 0.3 * c[2]])[0], (x0 + 61, y0 + 51), fontsize=7.5, color=INK, ha="left", va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.6), zorder=9)
    ax.annotate("", (x0 + 12, y0 + 22), (x0 + 12, y0 + 33), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
    text(x0 + 14, y0 + 28, "flow", 7.5)
    ax.plot([x0, x0], [y0 - 18.5, y0 + 9], color=INK, lw=2.2)
    text(x0 + 66, y0 - 3, "wing bar, 962 mm long:\n11.6 x 18.6 mm at the root,\n3.7 x 7.2 mm at the hinge", 7.5)
    # ---- assembled section 1:1
    head(163, 113.5, "Panel 8 assembled, 1:1", "section square to the bar")
    o = np.array([163 - shell.x[0], 98.5])
    x = clamp(7)["x"]
    ring = lambda q: np.asarray(q) + o
    ax.add_patch(Polygon(ring(shell.body), fc=COLOUR["body"], ec=INK, lw=0.7))
    for cell in shell.cells:
        ax.add_patch(Polygon(ring(cell), fc="w", ec=INK, lw=0.4))
    ax.add_patch(Polygon(ring(shell.lid), fc=COLOUR["lid"], ec=INK, lw=0.5))
    for u in (-x, x):
        ax.add_patch(Rectangle(ring((u - 4, -shell.half(u) + SKIN)), 8, shell.half(u) - SKIN - LOWER, fc=COLOUR["body"], ec=INK, lw=0.4))
    section(ax, 7, o, -shell.half(x), 0.5)
    # ---- order of work
    text(163, 88, "Order of work", 10, fontweight="bold")
    steps = ("Bar: drill a 2 mm hole at half height for every pad, press in the steel pins.", "Lower half of the pad from below; its groove catches the pin.", "Upper half from above, like a bridge over the bar.",
             "Two M3 nuts into the pockets of the upper half.", "Panel body from below.", "Two M3 countersunk screws from below: they clamp body, pad and bar.", "Lid on top; close its edges with tape.")
    for i, line in enumerate(steps):
        ball(166, 82 - 6.1 * i, i + 1)
        text(171, 82 - 6.1 * i, line, 8)
    # ---- all pads 1:1
    ax.plot([9, W - 9], [40, 40], color="#cccccc", lw=0.8)
    text(9, 36.3, "The eight pads clamped on the bar, 1:1", 10, fontweight="bold")
    text(90, 36.2, "12 mm long along the bar; gap of 0.3 mm between the halves so that they clamp; below: bar at the pad, screws, pin", 7.5, color="#666666")
    x = 9.0
    for j in range(8):
        wide, pin = clamp(j)["wide"], clamp(j)["pin"]
        section(ax, j, np.array([x + wide / 2, 22.0]), None, 0.5)
        b, h = (1e3 * w for w in straight((j + 0.5) / 8))
        text(x + wide / 2, 8.6, f"pad {j + 1}: {b:.1f} x {h:.1f}\nM3 x {SCREWS[j]}, pin 2 x {pin:.0f}", 7, ha="center")
        x += wide + 5.3
    ax.plot([W - 61, W - 11], [H - 9, H - 9], color=INK, lw=1.2)
    for e in (W - 61, W - 11):
        ax.plot([e, e], [H - 10.5, H - 7.5], color=INK, lw=1.2)
    text(W - 63, H - 9, "print at 100 %: this line is 50 mm", 7.5, ha="right")
    (__import__("pathlib").Path(__file__).parent / "results").mkdir(exist_ok=True)
    fig.savefig(__import__("pathlib").Path(__file__).parent / "results" / "a320_assembly_A4.png", dpi=DPI)


def section(ax, j, o, below, lw):
    """Both halves of pad ``j`` with bar, pin and nuts, square to the bar; ``below``: height of the surface for the screw heads."""
    c = clamp(j)
    for part in ("lower", "upper"):
        ax.add_patch(Polygon(c[part] + o, fc=COLOUR[part], ec=INK, lw=lw, zorder=5))
    ax.add_patch(Polygon(c["bar"] + o, fc=COLOUR["bar"], ec=INK, lw=lw, zorder=6))
    ax.add_patch(Rectangle(o - (c["pin"] / 2, 1), c["pin"], 2, fc=COLOUR["pin"], ec=INK, lw=lw, zorder=7))
    for u in (-c["x"], c["x"]):
        if below is None:
            ax.add_patch(Rectangle(o + (u - 1.6, -LOWER), 3.2, LOWER + UPPER, fc="w", ec=INK, lw=lw, zorder=6))
        ax.add_patch(Rectangle(o + (u - NUT[1] / 2, UPPER - NUT[0]), NUT[1], NUT[0], fc=COLOUR["nut"], ec=INK, lw=lw, zorder=7))
        if below is not None:
            ax.add_patch(Rectangle(o + (u - 1.5, below), 3, SCREWS[j], fc=COLOUR["screw"], ec=INK, lw=lw, zorder=8))
            ax.add_patch(Polygon(o + np.array([(u - 2.8, below), (u + 2.8, below), (u + 1.5, below + 1.7), (u - 1.5, below + 1.7)]), fc=COLOUR["screw"], ec=INK, lw=lw, zorder=9))


if __name__ == "__main__":
    sheet()
    a = Aircraft()
    area = lambda q: abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1))) / 2
    print("panel as drawn, skin 0.8 mm, PLA 1.24 g/cm^3, without bosses and end ribs [g]; allowed bare panel [g]")
    for p in panels(a)[5:8]:
        q = Shell(p, a.sweep)
        print(p["name"], round((area(q.body) - sum(map(area, q.cells)) + area(q.lid)) * 1e3 * (p["y"][1] - p["y"][0]) / np.cos(a.sweep) * 1.24e-3, 1), round(1e3 * p["bare"], 1))
