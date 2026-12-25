"""Figures of the forward-swept tunnel wing.

    python plots.py                        # all of: planform roots split film (Python only), map (needs the results of coco_fsw.m)
    python control.py map time             # limits with feedback, answer to a gust
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Polygon
from matplotlib.ticker import FixedLocator

import control
from fsw_wing import SWEEP

HERE = pathlib.Path(__file__).resolve().parent
BLUE, ORANGE, INK, GREY, RUST, LEAF = "#2a78d6", "#eb6834", "#333333", "#9a9a9a", "#b8481a", "#0d7a53"
STABLE, FLUTTER, DYNAMIC, REAL = "#e6f5ee", "#dcdcdc", "#fbd9c8", "#e2d8f5"  # same meaning as in the maps of the BAH wing
GAINED, LOST = "#a5dcc3", "#f1efed"
HALO = [pe.withStroke(linewidth=3, foreground="w")]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False,
                     "hatch.color": "#8a8a8a", "hatch.linewidth": 0.5})
KINDS = ("locked", "free")
TITLE = dict(locked="wingtip locked", free="wingtip free to fold")
LEVELS = (-0.4, 4.0)  # decades of carriage mass / wing mass
SPEEDS = (8.0, 70.0)


def save(fig, name):
    (HERE / "results").mkdir(exist_ok=True)
    fig.savefig(HERE / "results" / f"{name}.png", dpi=170)
    plt.close(fig)


def coco(name, kind):
    from scipy.io import loadmat

    return loadmat(HERE / "results" / f"{name}_{kind}.mat", simplify_cells=True)


def curves(kind):
    """COCO curves of the map; level in decades of the mass ratio, frequencies in Hz."""
    r = coco("map", kind)
    as_list = lambda v: [v] if isinstance(v, dict) else list(v)
    hopf = [dict(U=c["U"], L=c["L"] / 10, f=c["omega"] / (2 * np.pi)) for c in as_list(r["hopf"])]
    return hopf, [dict(U=c["U"][c["root"] > -6], L=c["L"][c["root"] > -6] / 10) for c in as_list(r["merge"])]  # below -6 1/s: lag roots of the air


_WINGS = {}


def linear(kind):
    if kind not in _WINGS:
        _WINGS[kind] = control.Wing(kind)
    return _WINGS[kind]


def word(ax, text, xy, colour=INK, ha="center", **kw):
    ax.text(*xy, text, color=colour, ha=ha, va="center", path_effects=HALO, zorder=8, **kw)


def note(ax, text, at, xy, colour=INK, ha="center"):
    ax.annotate(text, at, xy, color=colour, ha=ha, va="center", path_effects=HALO, arrowprops=dict(arrowstyle="-", color=colour, lw=0.9), zorder=8)


def mass_axis(ax):
    ax.set(xlim=SPEEDS, ylim=LEVELS[::-1], xlabel="airspeed [m/s]", ylabel="carriage mass / wing mass")
    t = np.arange(0, LEVELS[1] + 0.5)
    ax.yaxis.set_major_locator(FixedLocator(t))
    ax.set_yticklabels([f"{10.0**x:g}" for x in t])
    ax.yaxis.set_minor_locator(FixedLocator([a + np.log10(b) for a in np.arange(-1, LEVELS[1]) for b in range(2, 10)]))
    ax.grid(False)


# ---------------------------------------------------------------------- the wing
def planform_():
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.4), layout="constrained", sharey=True)
    L_in, L_tip, c0, ch, ct, d = 0.926, 0.2316, 0.177, 0.1202, 0.106, 0.25 * 0.177
    for ax, s, title in ((axs[0], 1, "as built: swept 8 deg aft"), (axs[1], -1, "here: swept 8 deg forward")):
        t = s * np.tan(SWEEP)
        axis = lambda y: t * y  # chordwise position of the spar axis, downstream positive
        ch_of = lambda y: np.where(y <= L_in, c0 + (ch - c0) * y / L_in, ch + (ct - ch) * (y - L_in) / L_tip)
        le, te = lambda y: axis(y) - d, lambda y: axis(y) - d + ch_of(y)
        flare = np.tan(np.radians(15))
        # hinge line: 15 deg to the flow, through the spar axis at the hinge station; inboard end upstream or downstream does not depend on the sweep
        def cut(edge):
            y = L_in
            for _ in range(50):
                y = L_in - flare * (edge(y) - axis(L_in))
            return y
        a, b = cut(le), cut(te)
        P = lambda pts: np.array([(y, -x) for y, x in pts])
        ax.add_patch(Polygon(P([(0, le(0)), (a, le(a)), (b, te(b)), (0, te(0))]), fc="#eceae4", ec=INK, lw=1.2))
        ax.add_patch(Polygon(P([(a, le(a)), (L_in + L_tip, le(L_in + L_tip)), (L_in + L_tip, te(L_in + L_tip)), (b, te(b))]), fc="#eceae4", ec=INK, lw=1.2))
        ax.plot(*P([(0, 0), (L_in, axis(L_in))]).T, color="#b9b6c4", lw=9, solid_capstyle="butt", zorder=2)
        for name, colour, text in (("aileron", BLUE, "aileron"), ("tab", ORANGE, "tab")):
            part, p, q, E = control.SURFACES[name]
            y0, y1 = ((p * L_in, q * L_in) if part == 0 else (L_in + p * L_tip, L_in + q * L_tip))
            ax.add_patch(Polygon(P([(y0, te(y0) - E * ch_of(y0)), (y1, te(y1) - E * ch_of(y1)), (y1, te(y1)), (y0, te(y0))]), fc=colour, ec=INK, lw=0.8, zorder=3))
            y = (y0 + y1) / 2
            ax.annotate(text, (y, -te(y)), (0, -14), textcoords="offset points", ha="center", color=colour if name == "aileron" else RUST, fontweight="bold")
        ax.plot(*P([(a, le(a)), (b, te(b))]).T, color="#b40000", lw=2.2, zorder=4)
        ax.annotate("hinge, 15 deg", P([(a, le(a))])[0], (0, 9), textcoords="offset points", ha="center", color="#b40000")
        ax.plot(0.02, -axis(0.02), "s", color=LEAF, ms=8, zorder=5)
        ax.plot(control.SENSOR * L_in, -axis(control.SENSOR * L_in), "o", color=LEAF, ms=8, zorder=5)
        ax.plot(L_in, -axis(L_in), "D", color=LEAF, ms=7, zorder=5)
        ax.add_patch(Polygon([(-0.075, -0.17), (-0.02, -0.17), (-0.02, 0.1), (-0.075, 0.1)], fc="#8b8a96", ec=INK))
        ax.text(-0.048, -0.035, "carriage", rotation=90, ha="center", va="center", color="w")
        ax.annotate("flow", (-0.14, -0.13), (-0.14, 0.06), ha="center", color=INK, arrowprops=dict(arrowstyle="-|>", color=INK))
        ax.set(xlim=(-0.2, 1.2), ylim=(-0.36, 0.26), aspect="equal", title=title, xlabel="span [m]")
        ax.grid(False)
    axs[1].plot([], [], "s", color=LEAF, label="strain gauge")
    axs[1].plot([], [], "o", color=LEAF, label="accelerometer")
    axs[1].plot([], [], "D", color=LEAF, label="hinge encoder")
    axs[1].legend(loc="lower left", ncols=3, bbox_to_anchor=(0.12, 0.0))
    axs[0].set_ylabel("chord [m]")
    save(fig, "fsw_planform")


# ---------------------------------------------------------------------- without control
def regions(kind, U, lev):
    """0 stable, 1 flutter, 2 dynamic divergence, 3 growth without oscillation; brute-force eigenvalues, independent of the COCO curves."""
    w = linear(kind)
    return np.array([sort_roots(np.linalg.eigvals(w.matrices(U, 10.0**l)[0])) for l in lev])


def sort_roots(r):
    up, f = r.real > 1e-6, np.abs(r.imag) / (2 * np.pi)
    return np.where((up & (f < 1e-6)).any(1), 3, np.where((up & (f >= 1e-6) & (f < SPLIT)).any(1), 2, np.where((up & (f >= SPLIT)).any(1), 1, 0)))


SPLIT = 2.02  # [Hz] between the frequencies of dynamic divergence and of flutter


def map_open():
    fig, axs = plt.subplots(1, 2, figsize=(14.6, 7.6), layout="constrained", sharey=True)
    U, lev = np.linspace(*SPEEDS, 249), np.r_[np.linspace(LEVELS[0], 1, 57)[:-1], np.linspace(1, LEVELS[1], 34)]
    for ax, kind in zip(axs, KINDS):
        z = regions(kind, U, lev)
        ax.pcolormesh(U, lev, z, cmap=ListedColormap([STABLE, FLUTTER, DYNAMIC, REAL]), vmin=-0.5, vmax=3.5, shading="nearest", rasterized=True, zorder=0)
        ax.contourf(U, lev, (z == 1).astype(float), levels=[0.5, 1.5], colors="none", hatches=["//"], zorder=0.5)
        hopf, merge = curves(kind)
        for c in hopf:
            slow = np.median(c["f"]) < SPLIT
            ax.plot(c["U"], c["L"], color=ORANGE if slow else INK, lw=2.8)
        for c in merge:
            ax.plot(c["U"], c["L"], color=BLUE, lw=1.4)
        UD = linear(kind).limit(np.inf, control=False)
        ax.plot([UD, UD], [3.7, 4.0], color="#6a3fb5", lw=5, solid_capstyle="butt", clip_on=False)
        note(ax, f"root fixed: static\ndivergence {UD:.1f}", (UD, 3.85), (UD - 13, 3.62), "#6a3fb5")
        mass_axis(ax)
        ax.set_title(TITLE[kind])
        for c in hopf:
            if np.median(c["f"]) < SPLIT:
                for m in (0, np.log10(5), 2):
                    i = np.argmin(abs(c["L"] - m))
                    ax.plot(c["U"][i], c["L"][i], "o", ms=6, mfc="w", mec=RUST, mew=1.6, zorder=6)
                    ax.annotate(f"{c['U'][i]:.1f} m/s, {c['f'][i]:.2f} Hz", (c["U"][i], c["L"][i]), (9, 0), textcoords="offset points", va="center", color=RUST, fontweight="bold", fontsize=8.5, path_effects=HALO, zorder=9)
    word(axs[0], "stable", (20, 0.8), LEAF, fontsize=13)
    word(axs[0], "dynamic divergence:\nslow growing oscillation", (51.5, 0.38), RUST, fontsize=11)
    note(axs[0], "two real roots merge:\noscillation is born", (32.2, 1.75), (19, 2.3), BLUE)
    note(axs[0], "oscillation splits into\ntwo real roots", (46.1, 1.2), (60, 1.75), BLUE)
    word(axs[0], "static divergence:\ngrows without oscillating", (57, 2.8), "#6a3fb5", fontsize=11)
    word(axs[1], "stable", (12, 1.2), LEAF, fontsize=13)
    word(axs[1], "stable", (38, 1.5), LEAF, fontsize=13)
    word(axs[1], "flutter, 2-3 Hz\n(folding + bending)", (27, 0.0), INK, fontsize=11)
    word(axs[1], "static divergence", (61, 2.8), "#6a3fb5", fontsize=11)
    word(axs[1], "dynamic\ndivergence", (63.5, 0.45), RUST, fontsize=11)
    axs[1].set_ylabel("")
    save(fig, "fsw_map")


def _split_row(kind, U, mass, friction):
    """Regions over the airspeed; airspeed and frequency [Hz] of the first slow instability; ``friction``: matrix or 0."""
    r = np.linalg.eigvals(linear(kind).matrices(U, mass)[0] + friction)
    slow = np.where(np.abs(r.imag) < SPLIT * 2 * np.pi, r.real, -np.inf)
    g = slow.max(1)
    i = int(np.argmax(g > 1e-6))
    if not g[i] > 1e-6 or i == 0:
        return sort_roots(r), np.nan, np.nan
    return sort_roots(r), U[i - 1] - g[i - 1] / (g[i] - g[i - 1]) * (U[i] - U[i - 1]), abs(r[i, slow[i].argmax()].imag) / (2 * np.pi)


def _split_part(job):
    """Some lines of one map; levels in decades of the mass ratio, or of the friction with a carriage as heavy as the wing.  Between two lines of different kind: the split itself, ``(level, airspeed)``."""
    kind, over_mass, U, lev = job
    D = None if over_mass else linear(kind).friction(1.0)
    row = lambda l, u: _split_row(kind, u, 10.0**l, 0.0) if over_mass else _split_row(kind, u, 1.0, 10.0**l * D)
    rows, split = [row(l, U) for l in lev], None
    for a, b, p, q in zip(lev[:-1], lev[1:], rows[:-1], rows[1:]):
        if np.isfinite([p[1], q[1]]).all() and (p[2] < 1e-6) != (q[2] < 1e-6):
            fine = np.arange(min(p[1], q[1]) - 1.5, max(p[1], q[1]) + 1.5, 0.05)
            for _ in range(8):
                m = 0.5 * (a + b)
                r = row(m, fine)
                a, b = (m, b) if (r[2] < 1e-6) == (p[2] < 1e-6) else (a, m)
            split = 0.5 * (a + b), r[1]
    return rows[:-1], split


def split_():
    """Where static divergence ends and dynamic divergence begins: over the mass of the carriage, and over its friction (two minutes, most of it for the equations of motion)."""
    from multiprocessing import Pool

    U = np.linspace(20.0, 80.0, 241)
    mass, friction = np.linspace(-1, 3, 121), np.linspace(0, 3, 121)  # decades
    jobs = [(k, lev is mass, U, np.append(lev[a : b + 1], [] if b < 120 else lev[-1])) for lev in (mass, friction) for k in KINDS for a, b in zip(range(0, 120, 30), range(30, 121, 30))]
    with Pool(len(jobs)) as p:
        parts = p.map(_split_part, jobs, chunksize=1)
    rows, splits = [r for part, _ in parts for r in part], [next((s for _, s in parts[4 * i : 4 * i + 4] if s), None) for i in range(4)]
    n = mass.size
    fig, axs = plt.subplots(2, 2, figsize=(14.6, 11.0), layout="constrained")
    for j, ax in enumerate(axs.T.ravel()):
        lev, part, kind = (mass, friction)[j // 2], rows[j * n : (j + 1) * n], KINDS[j % 2]
        z, V, f = np.array([r[0] for r in part]), np.array([r[1] for r in part]), np.array([r[2] for r in part])
        ax.pcolormesh(U, lev, z, cmap=ListedColormap([STABLE, FLUTTER, DYNAMIC, REAL]), vmin=-0.5, vmax=3.5, shading="nearest", rasterized=True, zorder=0)
        static = f < 1e-6
        for on, colour in ((static, "#6a3fb5"), (~static, ORANGE)):
            x, y = V[on], lev[on]
            if splits[j]:  # both curves end in the split
                k = np.argsort(np.append(y, splits[j][0]))
                x, y = np.append(x, splits[j][1])[k], np.append(y, splits[j][0])[k]
            ax.plot(x, y, color=colour, lw=3.2, zorder=4)
        if splits[j]:
            ax.plot(*splits[j][::-1], "*", ms=19, mfc="w", mec=INK, mew=1.5, zorder=9)
            print(f"wingtip {kind}: split at {'mass ratio' if j < 2 else 'friction [N s/m]'} {10 ** splits[j][0]:.3g}, {splits[j][1]:.1f} m/s")
        low = linear(kind).limit(np.inf, control=False)
        ax.set(xlim=(20, 80), ylim=(lev[-1], lev[0]), xlabel="airspeed [m/s]", ylabel="carriage mass / wing mass" if j < 2 else "friction of the carriage [N s/m]",
               title=f"{TITLE[kind]}, " + ("no friction" if j < 2 else "carriage as heavy as the wing"))
        t = np.arange(lev[0], lev[-1] + 0.5)
        ax.yaxis.set_major_locator(FixedLocator(t))
        ax.set_yticklabels([f"{10.0**x:g}" for x in t])
        ax.grid(False)
        ax.axvline(low, color="#6a3fb5", lw=1.1, ls="--", zorder=3)
        ax.text(low - 0.6, lev[-1] - 0.05 * np.ptp(lev), f"root fixed {low:.1f}", color="#6a3fb5", ha="right", path_effects=HALO)
    word(axs[0, 0], "stable", (28, 0.6), LEAF, fontsize=13)
    word(axs[0, 0], "starts as an oscillation:\ndynamic divergence", (55, 0.42), RUST, fontsize=11)
    word(axs[0, 0], "grows without oscillating", (62, 1.9), "#6a3fb5", fontsize=11)
    word(axs[1, 0], "stable", (40, 1.2), LEAF, fontsize=13)
    word(axs[1, 0], "flutter", (26, -0.2), INK, fontsize=11)
    word(axs[1, 0], "dynamic\ndivergence", (62, 0.35), RUST, fontsize=11)
    word(axs[1, 0], "grows without\noscillating", (67, 1.9), "#6a3fb5", fontsize=11)
    word(axs[0, 1], "stable", (30, 0.9), LEAF, fontsize=13)
    word(axs[0, 1], "dynamic\ndivergence", (60, 0.3), RUST, fontsize=11)
    word(axs[0, 1], "static divergence", (62, 2.0), "#6a3fb5", fontsize=11)
    word(axs[1, 1], "stable", (42, 0.9), LEAF, fontsize=13)
    word(axs[1, 1], "dynamic\ndivergence", (68, 0.3), RUST, fontsize=11)
    word(axs[1, 1], "static divergence", (66, 2.0), "#6a3fb5", fontsize=11)
    save(fig, "fsw_split")


def follow(kind, mass, s0, U0, U, control_on=False):
    """The root next to ``s0`` at the airspeed ``U0`` over the ascending airspeeds ``U``; NaN after it has split into real roots."""
    w = linear(kind)
    r = w.roots(U, mass, control_on)
    out = np.full(U.size, np.nan + 0j)
    k0 = int(np.argmin(abs(U - U0)))
    for rng in (range(k0, U.size), range(k0, -1, -1)):
        last, prev = s0, None
        for i in rng:
            l = r[i][r[i].imag > 1e-6]
            guess = last if prev is None else 2 * last - prev
            q = l[np.argmin(abs(l - guess))]
            if abs(q - guess) > 1.5:
                break
            out[i], prev, last = q, last, q
    return out


# where the airspeeds are written next to the root loci, in points
NAMES = {("locked", ORANGE, 10): (0, 11), ("locked", ORANGE, 20): (-13, 6), ("locked", ORANGE, 30): (-15, 0), ("locked", ORANGE, 40): (-12, -9), ("locked", ORANGE, 60): (13, 6), ("locked", ORANGE, 70): (15, 3),
         ("free", INK, 10): (-13, 7), ("free", INK, 20): (12, -8), ("free", INK, 30): (14, 6), ("free", INK, 40): (-14, -6), ("free", ORANGE, 10): (-13, -6), ("free", ORANGE, 20): (0, 11), ("free", ORANGE, 30): (0, 11),
         ("free", ORANGE, 40): (-4, -12), ("free", ORANGE, 60): (6, 10), ("free", ORANGE, 70): (4, 11)}


def roots_():
    """Carriage as heavy as the wing: growth rate, frequency and root plane; dashed: root fixed."""
    fig, axs = plt.subplots(2, 3, figsize=(16.0, 9.2), layout="constrained", width_ratios=(1.15, 1.15, 1))
    U = np.arange(4.0, 72.0, 0.05)
    first = {"locked": ((5.0, -0.6 + 11.9j, ORANGE, "dynamic divergence: bending + heave"),), "free": ((5.0, -0.5 + 15.9j, INK, "flutter: folding + bending"), (5.0, -0.6 + 8.3j, ORANGE, "dynamic divergence: bending + heave"))}
    for row, kind in zip(axs, KINDS):
        w = linear(kind)
        a, b, c = row
        for U0, s0, colour, name in first[kind]:
            s = follow(kind, 1.0, s0, U0, U)
            a.plot(U, s.real, color=colour, lw=2.4, label=name)
            b.plot(U, s.imag / (2 * np.pi), color=colour, lw=2.4)
            c.plot(s.real, s.imag / (2 * np.pi), color=colour, lw=2.4)
            for u in np.arange(10, 71, 5):
                q = s[int(np.argmin(abs(U - u)))]
                if np.isfinite(q) and -9.5 < q.real < 4.6 and q.imag < 3.7 * 2 * np.pi:
                    c.plot(q.real, q.imag / (2 * np.pi), "o", ms=4.5, color=colour)
                    where = NAMES.get((kind, colour, int(u)))
                    if where:
                        c.annotate(f"{u:g}", (q.real, q.imag / (2 * np.pi)), where, textcoords="offset points", ha="center", va="center", fontsize=8.5, path_effects=HALO)
            g = np.nan_to_num(s.real, nan=9.0)
            for i in np.flatnonzero((g[:-1] < 0) != (g[1:] < 0)):
                if abs(g[i + 1]) > 1:
                    continue
                u, f = U[i] - g[i] * 0.05 / (g[i + 1] - g[i]), s.imag[i] / (2 * np.pi)
                tint = RUST if colour is ORANGE else INK
                for ax, y, d in ((a, 0, (0, 13)), (b, f, (0, 13)), (c, None, {46: (22, 8), 55: (-4, -15), 17: (0, -14), 36: (24, 6)}[int(u)])):
                    ax.plot(u if y is not None else 0, f if y is None else y, "o", ms=7, mfc="w", mec=tint, mew=1.8, zorder=8)
                    ax.annotate(f"{u:.1f}", (u if y is not None else 0, f if y is None else y), d, textcoords="offset points", ha="center", va="center", color=tint, fontweight="bold", fontsize=9, path_effects=HALO, zorder=9)
        r = w.roots(U, np.inf, False)
        real = np.where((np.abs(r.imag) < 1e-9) & (r.real < 20), r.real, -99).max(1)
        real[U < 30] = np.nan
        a.plot(U, real, "--", color=GREY, lw=1.6, label="root fixed: static divergence")
        a.axhline(0, color=INK, lw=0.9)
        a.set(xlim=(4, 72), ylim=(-9, 6), ylabel="growth rate [1/s]", title=TITLE[kind] + ", carriage as heavy as the wing")
        b.set(xlim=(4, 72), ylim=(0, 5), ylabel="frequency [Hz]")
        c.axvline(0, color=INK, lw=0.9)
        c.set(xlim=(-9.5, 5), ylim=(0, 3.7), ylabel="frequency [Hz]", title="same roots; numbers: airspeed [m/s]")
        a.legend(loc="lower left" if kind == "locked" else "upper left")
    for ax in axs[1, :2]:
        ax.set_xlabel("airspeed [m/s]")
    axs[1, 2].set_xlabel("growth rate [1/s]")
    save(fig, "fsw_roots")


# ---------------------------------------------------------------------- with control
def map_():
    """Left: where the wing is stable with and without control.  Right: growth rates of all slow roots, carriage as heavy as the wing."""
    fig, axs = plt.subplots(2, 2, figsize=(15.4, 11.0), layout="constrained", width_ratios=(1.05, 1))
    U, lev = np.linspace(*SPEEDS, 249), np.r_[np.linspace(LEVELS[0], 1, 57)[:-1], np.linspace(1, LEVELS[1], 34)]
    for (ax, bx), kind in zip(axs, KINDS):
        w = linear(kind)
        open_, limit = regions(kind, U, lev) > 0, np.array([w.limit(10.0**l) for l in lev])
        z = np.where(~open_, 0, 1)
        z = np.where(U[None] >= limit[:, None], 2, z)
        ax.pcolormesh(U, lev, z, cmap=ListedColormap([STABLE, GAINED, LOST]), vmin=-0.5, vmax=2.5, shading="nearest", rasterized=True, zorder=0)
        for c in curves(kind)[0]:
            ax.plot(c["U"], c["L"], color=ORANGE if np.median(c["f"]) < SPLIT else INK, lw=2.4)
        ax.plot(limit, lev, color=LEAF, lw=4.5)
        mass_axis(ax)
        ax.set_title(f"{TITLE[kind]}: feedback to the {control.LAW[kind][0]}")
        low, high = w.limit(np.inf, control=False), w.limit(np.inf)
        note(ax, f"root fixed: {low:.1f} m/s", (low, 3.9), (low - 14, 3.55), RUST)
        note(ax, f"{high:.1f} m/s", (high, 3.9), (high + 5.5, 3.55), LEAF)
        u = np.arange(8.0, 70.1, 0.25)
        for on, colour, size in ((False, ORANGE, 2.2), (True, LEAF, 2.2)):
            r = w.roots(u, 1.0, on)
            show = (np.abs(r.imag) < 32) & (r.real > -11) & (r.imag >= 0)
            bx.plot(np.repeat(u, r.shape[1])[show.ravel()], r.real[show], "o", ms=size, mew=0, color=colour, zorder=3 if on else 2)
            bx.plot([], [], color=colour, lw=2.6, label="with control" if on else "without control")
        bx.axhline(0, color=INK, lw=0.9)
        a, b = w.limit(1.0, control=False), w.limit(1.0)
        for v, colour in ((a, RUST), (b, LEAF)):
            bx.axvline(v, color=colour, lw=1.2, ls="--")
            bx.annotate(f"{v:.1f}", (v, 5.3), (-4, 0), textcoords="offset points", ha="right", color=colour, fontweight="bold", path_effects=HALO)
        bx.set(xlim=SPEEDS, ylim=(-10, 6), xlabel="airspeed [m/s]", ylabel="growth rate [1/s]", title="slow roots, carriage as heavy as the wing")
        bx.legend(loc="upper left", bbox_to_anchor=(0.14, 0.97))
        print(f"wingtip {kind}: root fixed {low:.1f} -> {high:.1f} m/s, carriage as heavy as the wing {a:.1f} -> {b:.1f} m/s")
    word(axs[0, 0], "stable without\ncontrol", (21, 1.8), LEAF, fontsize=12)
    word(axs[0, 0], "stable with\ncontrol", (49, 1.8), LEAF, fontsize=12)
    word(axs[1, 0], "stable without\ncontrol", (35, 2.0), LEAF, fontsize=12)
    word(axs[1, 0], "stable with\ncontrol", (27, 0.0), LEAF, fontsize=12)
    save(fig, "fsw_control")


# airspeed [m/s], gust [m/s], control, duration [s]; carriage as heavy as the wing
RUNS = dict(locked=((52.0, 0.5, 0, 4.0), (52.0, 0.5, 1, 4.0), (52.0, 4.0, 1, 2.0)), free=((26.0, 0.5, 0, 4.0), (26.0, 0.5, 1, 4.0), (60.0, 0.5, 0, 4.0), (60.0, 0.5, 1, 4.0), (60.0, 3.0, 1, 2.0), (60.0, 4.0, 1, 2.0)))


def gusts():
    """``{job: (time, states, signals, flap angle)}`` of all runs, computed at the same time."""
    from multiprocessing import Pool

    jobs = [(kind, U, 1.0, gust, on, end) for kind in KINDS for U, gust, on, end in RUNS[kind]]
    with Pool(len(jobs)) as p:
        return dict(zip(jobs, p.map(control.simulate, jobs, chunksize=1)))


def time_(out=None):
    """Answer to a gust: exact beam, flap angle limited to 10 deg."""
    out = out or gusts()
    for j, (t, X, y, flap) in out.items():
        last = t > t[-1] - 0.5
        print(f"wingtip {j[0]}, {j[1]:g} m/s, gust {j[3]:g} m/s, control {'on ' if j[4] else 'off'}: root bending up to {abs(y[0]).max():.2f} rad, in the last half second {abs(y[0][last]).max():.3f}; "
              f"fold angle {np.rad2deg(abs(y[3]).max()):.0f} deg, last {np.rad2deg(abs(y[3][last]).max()):.1f}; flap {abs(flap).max():.1f} deg")
    get = lambda kind, U, gust, on: next(v for j, v in out.items() if j[0] == kind and j[1] == U and j[3] == gust and j[4] == on)
    columns = (("locked", 52.0, "wingtip locked, 52 m/s:\ndynamic divergence, tab"), ("free", 26.0, "wingtip free, 26 m/s:\nflutter, aileron"), ("free", 60.0, "wingtip free, 60 m/s:\ndynamic divergence, aileron"))
    fig, axs = plt.subplots(3, 3, figsize=(15.4, 9.0), layout="constrained", sharex="col")
    for i, (col, (kind, U, title)) in enumerate(zip(axs.T, columns)):
        runs = [(0.5, 0, ORANGE, "gust 0.5 m/s, no control"), (0.5, 1, LEAF, "gust 0.5 m/s, control")]
        runs += {52.0: [(4.0, 1, BLUE, "gust 4 m/s, control")], 60.0: [(3.0, 1, BLUE, "gust 3 m/s, control"), (4.0, 1, "#8a5bd6", "gust 4 m/s, control: lost")]}.get(U, [])
        for gust, on, colour, label in runs:
            t, X, y, flap = get(kind, U, gust, on)
            rows = (y[0], np.rad2deg(y[3]) if kind == "free" else y[1], flap)
            for ax, v in zip(col, rows):
                ax.plot(t, v, color=colour, lw=1.9, label=label)
        col[0].set_title(title)
        for ax, name in zip(col, ("bending of the root [rad]", "fold angle [deg]" if kind == "free" else "speed of the carriage [m/s]", "flap angle [deg]")):
            ax.set_ylabel(name)
            ax.axhline(0, color=GREY, lw=0.8, zorder=0)
        col[2].set(xlabel="time [s]", xlim=(0, 4), ylim=(-11, 11))
    axs[0, 2].set_ylim(-1.3, 1.3)
    axs[1, 2].set_ylim(-60, 60)
    axs[0, 0].legend(loc="lower left", fontsize=9)
    axs[0, 2].legend(*[v[2:] for v in axs[0, 2].get_legend_handles_labels()], loc="lower right", fontsize=9)
    save(fig, "fsw_gust")


def film_(out=None):
    """The same gust without and with control, side by side."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    out = out or gusts()
    cases = (("locked", 52.0, "wingtip locked, 52 m/s"), ("free", 26.0, "wingtip free, 26 m/s"))
    fig, axs = plt.subplots(2, 2, figsize=(9.4, 6.2), layout="constrained", sharex=True, sharey=True)
    draw = []
    times = np.arange(0, 4.0, 0.05)
    for row, (kind, U, title) in zip(axs, cases):
        ae = linear(kind).ae
        for ax, on in zip(row, (0, 1)):
            t, X, y, flap = next(v for j, v in out.items() if j[0] == kind and j[1] == U and j[3] == 0.5 and j[4] == on)
            i = np.minimum(np.searchsorted(t, times), t.size - 1)
            EA = ae.mesh(X[:, i], U_inf=U)["EA"]
            draw.append((ax.plot([], [], color=ORANGE if not on else LEAF, lw=4, solid_capstyle="round")[0], ax.plot([], [], "s", ms=13, color="#8b8a96")[0], EA))
            ax.axhline(0, color=GREY, lw=0.8, zorder=0)
            ax.set(xlim=(-0.08, 1.22), ylim=(-0.62, 0.62), aspect="equal", title=f"{title}, {'with' if on else 'no'} control")
            ax.grid(False)
    clock = fig.text(0.5, 0.505, "", ha="center", color=INK)
    for ax in axs[1]:
        ax.set_xlabel("span [m]")

    def frame(k):
        for line, box, EA in draw:
            line.set_data(EA[k, 1], EA[k, 2])
            box.set_data([EA[k, 1, 0] - 0.03], [EA[k, 2, 0]])
        clock.set_text(f"{times[k]:.2f} s")
        return [d for v in draw for d in v[:2]] + [clock]

    FuncAnimation(fig, frame, frames=times.size).save(HERE / "results" / "fsw_film.gif", writer=PillowWriter(fps=20), dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    for step in sys.argv[1:] or ["planform", "roots", "split", "map", "film"]:
        dict(planform=planform_, roots=roots_, split=split_, map=map_open, film=film_)[step]()
