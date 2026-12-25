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
COLOUR = dict(bar="#eb6834", pad="#a9c8ee", insert="#d9b13b", body="#ece8dd", screw="#9a9a9a", lid="#cfe6d8")
SCREWS = (16, 16, 12, 12, 12, 10, 8, 8)  # length of the M3 screws of panels 1 to 8
SKIN = 0.8


# ---------------------------------------------------------------------- sections, square to the spar: c aft from its axis, z up [mm]
def pad_outline(j):
    b, h = (1e3 * v for v in straight((j + 0.5) / 8))
    wide, wall = 34.0 if j < 2 else 28.0, 0.8 if j == 7 else 1.0
    q = [(b / 2 + wall, h / 2 + wall), (b / 2 + wall, 2.5), (wide / 2, 2.5)]
    outline = q + [(u, -v) for u, v in q[::-1]] + [(-u, -v) for u, v in q] + [(-u, v) for u, v in q[::-1]]
    return np.array(outline), np.array([(b / 2, h / 2), (b / 2, -h / 2), (-b / 2, -h / 2), (-b / 2, h / 2)]), wide, (12.0 if j < 2 else 1e3 * SCREW)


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

    def turned(self, rings, colour, at):
        """Body of revolution about the vertical: ``rings`` of (radius, z)."""
        a = np.linspace(0, 2 * np.pi, 49)[:-1]
        loops = [np.c_[r * np.cos(a), r * np.sin(a), np.full(48, z)] + np.array(at, float) for r, z in rings]
        for p, q in zip(loops[:-1], loops[1:]):
            for i in range(48):
                self.face([p[i], p[(i + 1) % 48], q[(i + 1) % 48], q[i]], colour)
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


def circle(at, r, z):
    a = np.linspace(0, 2 * np.pi, 49)[:-1]
    return np.c_[at[0] + r * np.cos(a), at[1] + r * np.sin(a), np.full(48, z)]


def exploded(shell, box):
    v, j, L = View(box), 7, 20.0
    outline, pocket, wide, x = pad_outline(j)
    (b, h), slope = (1e3 * np.array(straight(7.5 / 8))), np.array([-7.9, -11.4]) / 962
    section = lambda s: np.array([(p, q) for p, q in ((1, 1), (1, -1), (-1, -1), (-1, 1))]) * (np.array([b, h]) + slope * s) / 2
    v.prism(section(-48), (-48, 42), COLOUR["bar"], outline1=section(42))
    for s in (-6, 6):  # marks where the pad belongs
        loop = np.c_[np.full(4, s), section(s) * 1.004]
        v.lines.append((np.vstack([loop, loop[:1]]), 1.6))
    off = 64.0
    v.prism(outline, (-6, 6), COLOUR["pad"], holes=[pocket * 1.03], at=(off, 0, 0))
    for u in (-x, x):
        v.face(circle((off, u), 2.5, 2.51), "#5f7893")
        v.lines.append((np.vstack([circle((off, u), 2.5, 2.52)] * 1 + [circle((off, u), 2.5, 2.52)[:1]]), 0.8))
        v.turned([(2.5, 0), (2.5, 4)], COLOUR["insert"], (off, u, 16))
        v.face(circle((off, u), 1.5, 20.01), "#6e5714")
    low, high = -36.0, 31.0
    v.prism(shell.body, (-L, L), COLOUR["body"], holes=shell.cells, at=(0, 0, low))
    for u in (-x, x):
        v.turned([(4.0, -shell.half(u) + SKIN), (4.0, -2.5)], COLOUR["body"], (0, u, low))
        v.face(circle((0, u), 1.6, low - 2.49), "#6d6a62")
        z = low - 33.0
        v.turned([(2.8, 0), (1.5, 1.7), (1.5, SCREWS[j])], COLOUR["screw"], (0, u, z))
    v.prism(shell.lid, (-L, L), COLOUR["lid"], at=(0, 0, high))
    return v, dict(off=off, low=low, high=high, x=x)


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
    head(9, H - 18, "Exploded view of panel 8, isometric 1:1", "middle 40 mm of the panel; lengths along the bar, along the chord and upwards are true")
    box = (-52.0, -86.0, 92.0, 62.0)
    v, m = exploded(shell, box)
    shot = v.image()
    X0, Y0 = 8.0, 41.0
    ax.imshow(np.asarray(shot), extent=(X0, X0 + shot.width * MM, Y0, Y0 + shot.height * MM), interpolation="none", zorder=2)
    at = lambda s, c, z: (v.flat([(s, c, z)])[0][0] - np.array(box[:2])) + (X0, Y0)
    dash = lambda p, q: ax.plot(*zip(at(*p), at(*q)), color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
    for u in (-m["x"], m["x"]):
        dash((m["off"], u, 2.5), (m["off"], u, 16))
        dash((0, u, m["low"] - 33 + 8), (0, u, -7.5))
    dash((0, 0, 5), (0, 0, m["high"]))
    p, q = at(56, 0, 0), at(43, 0, 0)
    ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4), zorder=7)
    for n, xy, target in ((1, (13, 113), (-45, -1, 4)), (3, (137, 146), (m["off"], 14, 0)), (2, (100, 171), (m["off"], -m["x"] - 2, 18.5)), (4, (134, 72), (0, 45, m["low"] + 2)), (5, (42, 47), (0, -m["x"] - 1, m["low"] - 29)), (6, (26, 152), (-14, -8, m["high"] + 5.5))):
        ball(*xy, n, at(*target))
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
        ax.add_patch(Polygon(P(*q.T), fc=COLOUR["pad"], ec=INK, lw=0.6, zorder=5))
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
    outline, pocket, _, x = pad_outline(7)
    ring = lambda q: np.asarray(q) + o
    ax.add_patch(Polygon(ring(shell.body), fc=COLOUR["body"], ec=INK, lw=0.7))
    for cell in shell.cells:
        ax.add_patch(Polygon(ring(cell), fc="w", ec=INK, lw=0.4))
    ax.add_patch(Polygon(ring(shell.lid), fc=COLOUR["lid"], ec=INK, lw=0.5))
    for u in (-x, x):
        ax.add_patch(Rectangle(ring((u - 4, -shell.half(u) + SKIN)), 8, shell.half(u) - SKIN - 2.5, fc=COLOUR["body"], ec=INK, lw=0.4))
    section(ax, 7, o, -shell.half(x), 0.5)
    # ---- order of work
    text(163, 84, "Order of work", 10, fontweight="bold")
    steps = ((1, "Aluminium bar: mark where the eight pads belong."), (2, "Press two M3 brass inserts into every pad, from above."), (3, "Slide the pads on from the thin end, pad 1 first; glue them at the marks."),
             (4, "Panel body from below, over bar and pad."), (5, "Two M3 countersunk screws from below, into the inserts."), (6, "Lid on top; close its edges with tape."))
    for i, (n, line) in enumerate(steps):
        ball(166, 78 - 6.1 * i, n)
        text(171, 78 - 6.1 * i, line, 8)
    text(171, 42.6, "Fit the hinge after step 3: the pads do not pass over it.", 7.5, color="#666666")
    # ---- all pads 1:1
    ax.plot([9, W - 9], [40, 40], color="#cccccc", lw=0.8)
    text(9, 36.3, "The eight printed pads on the bar, 1:1", 10, fontweight="bold")
    text(90, 36.2, "12 mm long along the bar; holes 0.15 mm larger on each side for the glue; below: bar at the pad; screw, depth of its head below the surface", 7.5, color="#666666")
    x = 9.0
    for j in range(8):
        wide = pad_outline(j)[2]
        section(ax, j, np.array([x + wide / 2, 22.0]), None, 0.5)
        b, h = (1e3 * w for w in straight((j + 0.5) / 8))
        X, Y = aerofoil(rows[j]["ratio"])
        surface = 1e3 * rows[j]["chord"] * np.interp(0.3 + pad_outline(j)[3] * np.cos(a.sweep) / 1e3 / rows[j]["chord"], X[:80], Y[:80])
        sunk = max(round(2 * (surface + 2.2 - SCREWS[j])) / 2, 0)  # so that the screw reaches the top of the insert
        text(x + wide / 2, 8.6, f"pad {j + 1}: {b:.1f} x {h:.1f}\nM3 x {SCREWS[j]}, " + (f"sunk {sunk:.1f}" if sunk else "flush"), 7, ha="center")
        x += wide + 5.3
    ax.plot([W - 61, W - 11], [H - 9, H - 9], color=INK, lw=1.2)
    for e in (W - 61, W - 11):
        ax.plot([e, e], [H - 10.5, H - 7.5], color=INK, lw=1.2)
    text(W - 63, H - 9, "print at 100 %: this line is 50 mm", 7.5, ha="right")
    (__import__("pathlib").Path(__file__).parent / "results").mkdir(exist_ok=True)
    fig.savefig(__import__("pathlib").Path(__file__).parent / "results" / "a320_assembly_A4.png", dpi=DPI)


def section(ax, j, o, below, lw):
    """Pad ``j`` with bar and inserts, square to the bar; ``below``: height of the surface for the screw heads."""
    outline, pocket, _, x = pad_outline(j)
    ax.add_patch(Polygon(outline + o, fc=COLOUR["pad"], ec=INK, lw=lw, zorder=5))
    ax.add_patch(Polygon(pocket + o, fc=COLOUR["bar"], ec=INK, lw=lw, zorder=6))
    for u in (-x, x):
        ax.add_patch(Rectangle(o + (u - 2.5, -1.5), 5, 4, fc=COLOUR["insert"], ec=INK, lw=lw, zorder=6))
        if below is None:
            ax.add_patch(Rectangle(o + (u - 1.5, -2.5), 3, 5, fc="w", ec=INK, lw=lw, zorder=7))
        else:
            ax.add_patch(Rectangle(o + (u - 1.5, below), 3, SCREWS[j], fc=COLOUR["screw"], ec=INK, lw=lw, zorder=7))
            ax.add_patch(Polygon(o + np.array([(u - 2.8, below), (u + 2.8, below), (u + 1.5, below + 1.7), (u - 1.5, below + 1.7)]), fc=COLOUR["screw"], ec=INK, lw=lw, zorder=8))


if __name__ == "__main__":
    sheet()
    a = Aircraft()
    area = lambda q: abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1))) / 2
    print("panel as drawn, skin 0.8 mm, PLA 1.24 g/cm^3, without bosses and end ribs [g]; allowed bare panel [g]")
    for p in panels(a)[5:8]:
        q = Shell(p, a.sweep)
        print(p["name"], round((area(q.body) - sum(map(area, q.cells)) + area(q.lid)) * 1e3 * (p["y"][1] - p["y"][0]) / np.cos(a.sweep) * 1.24e-3, 1), round(1e3 * p["bare"], 1))
