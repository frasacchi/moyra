"""How firmly is the fuselage held?  Maps of stability over the airspeed and the mass, spring or damper of the fuselage, all curves from coco_bah.m.

    python maps.py             # all
    python maps.py mass limit plunge pitch vgf origin
"""
import sys

import matplotlib.patheffects as pe
import numpy as np
from matplotlib.ticker import FixedLocator

import airfoil as af
from bah_wing import FT, K_WING, bah_wing
from plots import BLUE, GREEN, GREY, HERE, INK, ORANGE, Straight, plt, results, save

RUST, LEAF, VIOLET = "#b8481a", "#0d7a53", "#8a5bd6"
HALO = [pe.withStroke(linewidth=3, foreground="w")]
# MSC Nastran, doublet lattice 24 x 12 boxes, all boxes splined: property/reference and airspeeds [ft/s] at which a mode becomes unstable or stable again
NASTRAN = dict(
    mass=((1, 987.8), (3, 1068.9), (10, 1115.6), (100, 1137.1), (1e4, 1139.6), (1e6, 1139.6), (1, 1836.8), (3, 1703.8), (10, 1650.0), (100, 1628.0), (1e6, 1624.9), (1, 2040.6), (3, 2146.6), (10, 2209.6), (100, 2242.1), (1e4, 2246.2), (1e6, 2246.2)),
    plunge_spring=((1 / 4, 980.6), (1, 952.9), (4, 807.1), (1 / 4, 1625.6), (1, 1625.8), (4, 1626.0), (1 / 4, 1920.7), (1 / 4, 1988.7), (10, 1238.4), (10, 1626.0), (40, 1157.6), (40, 1626.0), (40, 2264.3)),
    plunge_damper=((1 / 4, 992.5), (2 / 3, 1003.4), (1.5, 1031.2), (4, 1089.7), (1 / 4, 1921.9), (2 / 3, 2051.0), (1.5, 2025.5), (1 / 4, 2089.0), (2 / 3, 2186.0), (1.5, 2330.8), (4, 2394.6)),
    pitch_spring=((1 / 3, 222.9), (1, 394.1), (3, 697.7), (9, 1434.7), (1 / 9, 1010.8), (1 / 3, 1011.0), (1, 1011.5), (3, 1013.3), (9, 1020.9), (30, 897.9), (30, 1156.7), (30, 1791.9), (300, 986.4), (300, 1833.3)),
    pitch_spring_held=((1 / 9, 547.7), (1 / 3, 849.7), (1, 1199.8), (3, 1442.5), (9, 1557.7)),
    pitch_damper=((3 / 7, 1020.0), (1.5, 1039.9), (4, 1057.2), (3 / 7, 1998.3), (1.5, 1936.2), (4, 1855.3), (3 / 7, 2191.1), (1.5, 2163.3), (4, 2097.5)),
)


def once(c):
    """COCO lists the start and special points twice."""
    keep = np.r_[True, (np.abs(np.diff(c["L"])) + np.abs(np.diff(c["U"]))) > 1e-9]
    return {k: v[keep] for k, v in c.items()}


def curves(name):
    """Results of coco_bah.m with every group as list; L in decades."""
    r = results(name)
    out = {}
    for k in ("hopf", "static", "merge"):
        v = r.get(k, [])
        v = [v] if isinstance(v, dict) else list(v)
        out[k] = [once({a: np.atleast_1d(b) / (100 if a == "L" else 1) for a, b in c.items()}) for c in v]
    return out


def nastran(ax, name, **kw):
    n = np.array(NASTRAN[name])
    ax.plot(n[:, 1], np.log10(n[:, 0]), "s", ms=6.5, mfc="w", mec=GREEN, mew=1.6, zorder=7, clip_on=False, **{"label": "Nastran", **kw})


def log_axis(ax, lo, hi, label, held_down=True):
    """Decades with the held fuselage at the bottom."""
    ax.set_ylim((hi, lo) if held_down else (lo, hi))
    t = np.arange(np.ceil(lo), hi + 0.5)
    ax.yaxis.set_major_locator(FixedLocator(t))
    ax.set_yticklabels([f"{10.0**x:g}" if abs(x) < 4 else f"$10^{{{x:.0f}}}$" for x in t])
    ax.yaxis.set_minor_locator(FixedLocator([a + np.log10(b) for a in np.arange(np.floor(lo), hi) for b in range(2, 10)]))
    ax.set_ylabel(label)


TOP = 6  # decades of the fuselage mass
MASSES = (1, 3, 10, 10**TOP)
DARK = ("#b5b5b5", "#8c8c8c", "#5f5f5f", "#1f1f1f")  # flutter mode, light to dark: fuselage light to heavy
WARM = ("#f9c3a9", "#f39a73", "#eb6834", "#8f3210")  # slow oscillation


def straight():
    f = Straight(bah_wing())
    f.UD = 1715.0
    return f


def both_ways(root, U0, lo, hi, step):
    """Root through the imaginary axis at ``U0``, followed down to ``lo`` and up to ``hi``: ``root(speeds, s0)``."""
    up, down = np.arange(U0, hi, step), np.arange(U0, lo, -step)
    a, b = root(up), root(down)
    return np.r_[down[::-1], up[1:]], np.r_[b[::-1], a[1:]]


def at_mass(c, m, key="omega"):
    """Points of a COCO curve with the given mass: airspeed and frequency or root."""
    x = min(np.log10(m), TOP - 0.001)
    k = np.flatnonzero((c["L"][:-1] - x) * (c["L"][1:] - x) <= 0)
    out = []
    for i in k:
        t = (x - c["L"][i]) / (c["L"][i + 1] - c["L"][i])
        out.append((c["U"][i] + t * (c["U"][i + 1] - c["U"][i]), c[key][i] + t * (c[key][i + 1] - c[key][i])))
    return sorted(out)


LABELS = (
    (("flutter", (1535, 60), INK, "right"), ("dynamic\ndivergence", (2262, 1.2), RUST, "left"), ("ends: no more\noscillation", (2180, 40), BLUE, "left"), ("flutter ends", (2085, 1500), INK, "left")),
    (("starts", (213, 30), RUST, "right"), ("dynamic\ndivergence", (289, 1.55), RUST, "left"), ("ends: no more\noscillation", (266, 40), BLUE, "left"), ("flutter", (261, 1500), INK, "left")),
    (("flutter", (172, 300), INK, "left"), ("starts", (214, 30), RUST, "right"), ("dynamic\ndivergence", (238, 1.7), RUST, "left"), ("ends: no more\noscillation", (262, 40), BLUE, "left")),
)


def mass():
    """Flutter and dynamic divergence while the fuselage mass grows to a million times the published one: BAH wing and the airfoil of Edwards and Wieseman."""
    fig, axs = plt.subplots(2, 3, figsize=(15.0, 9.6), layout="constrained", height_ratios=(1.15, 1))
    f, b, a = straight(), curves("mass"), results("airfoil")
    loop = max((c for c in b["hopf"] if c["U"].min() > 1600), key=lambda c: c["U"].size)
    first = min(b["hopf"], key=lambda c: c["U"].min())
    lim, all_ends = (-0.46, TOP), []
    for col, (ax, bx) in enumerate(axs.T):
        if col == 0:
            flutter, slow, static, ends = first, loop, f.UD, b["merge"][1]
            name, xlim = "BAH wing (moyra)", (900, 3050)
        else:
            cg = (37, 45)[col - 1]
            r = {k: once({q: v / (100 if q == "L" else 1) for q, v in c.items()}) for k, c in a[f"cg{cg}"].items()}
            flutter, slow, static, ends = r["flutter"], r["dynamic"], af.STATIC, r["end_"]
            name, xlim = f"airfoil of the NASA paper, c.g. at {cg} % chord", ((150, 430), (120, 330))[col - 1]
        all_ends.append(ends)
        ax.axvline(static, color=GREY, lw=1.3, ls="--")
        # dynamic divergence: from the onset to the point where the pair splits into two real roots
        pair = slow["omega"] < 13  # the rest of the loop: flutter ends
        lev = np.linspace(slow["L"][pair].min(), TOP, 500)
        start, end = (np.interp(lev, q["L"][k], q["U"][k]) for q, k in ((slow, np.flatnonzero(pair)[np.argsort(slow["L"][pair])]), (ends, np.argsort(ends["L"]))))
        ax.fill_betweenx(lev, start, end, color=ORANGE, alpha=0.14, lw=0)
        ax.plot(ends["U"], ends["L"], color=BLUE, lw=2.6)
        ax.plot(np.where(pair, np.nan, slow["U"]), slow["L"], color=INK, lw=2.4)
        ax.plot(np.where(pair, slow["U"], np.nan), slow["L"], color=ORANGE, lw=2.6)
        ax.plot(flutter["U"], flutter["L"], color=INK, lw=2.4)
        ax.set_xlim(xlim)
        log_axis(ax, *lim, ("fuselage mass / published mass" if col == 0 else "fuselage mass / airfoil mass") if col < 2 else "")
        ax.set(title=name, xlabel="airspeed [ft/s]")
        ax.plot(static, TOP, "*", ms=15, color=ORANGE, mec=INK, zorder=6, clip_on=False)
        if col == 0:
            nastran(ax, "mass")
        else:
            (u0, _, d0, _), (u1, _, d1, _) = af.TABLE[(cg, "held")], af.TABLE[(cg, "free")]
            ax.plot((u0, d0, u1, d1), (TOP, TOP, 0, 0), "s", ms=6.5, mfc="w", mec=GREEN, mew=1.6, zorder=7, label="paper, Table I", clip_on=False)
        ax.legend(loc="lower right")
        for text, xy, colour, ha in LABELS[col]:
            word(ax, text, xy, colour, ha)
        if col == 0:
            note(ax, "starts", (static, 6e4), (1500, 6e4), RUST, "right")
        # ---- the same modes in the complex plane
        for m, dark, warm in zip(MASSES, DARK, WARM):
            for c, colour, lo in ((flutter, dark, 0.35), (slow, warm, 0.80)):
                hits = at_mass(c, m)
                if not hits:
                    continue
                U0, w0 = hits[0]
                bx.plot(0, w0, "o", ms=5, mfc="w", mec=colour, mew=1.5, zorder=5)
                UE, root = at_mass(ends, m, "root")[0]
                if c is slow:
                    bx.plot(root, 0, "o", ms=7, mfc="w", mec=BLUE, mew=1.8, zorder=6, clip_on=False)
                    print(f"{name}, {m:g} times the mass: dynamic divergence {U0:.1f} ... {UE:.1f} ft/s, both roots {root:.3g} 1/s at the end")
                if w0 < 0.05:  # loop too small to be seen
                    continue
                if col == 0:
                    go = lambda u, s=1j * w0, e=1 / m: f.follow(s, u, e)
                    step = 2.0
                else:
                    go = lambda u, s=1j * w0, e=m**-0.5: af.follow(s, u, e, af.CG[cg])
                    step = 0.25
                U, s = both_ways(go, U0, lo * U0 if c is slow else xlim[0] * 0.5, UE if c is slow else min(1.35 * U0, xlim[1]), step)
                if c is slow:
                    print(f"    last step at {U[-1]:.2f} ft/s: {s[-1]:.3f}")
                    U, s = np.r_[U, UE], np.r_[s, root + 0.021j]
                ok = s.imag > 2e-2
                bx.plot(np.where(ok, s.real, np.nan), np.where(ok, s.imag, np.nan), color=colour, lw=2.2, label=(f"{m:g} x" if m < 1e4 else f"$10^{TOP}$ x") if c is flutter else None)
        bx.axvline(0, color=INK, lw=0.8)
        bx.set(xlabel="growth rate [1/s]", ylabel="frequency [rad/s]" if col == 0 else "", xlim=((-7, 10), (-6, 9), (-6, 9))[col], ylim=(0, 27))
    axs[1, 0].legend(title="fuselage mass", loc="upper right")
    for bx, e, y in zip(axs[1], all_ends, ((24.2, 10.0), (24.2, 8.3), (25.4, 8.3))):
        bx.text(bx.get_xlim()[0] + 0.3, y[0], "flutter mode (torsion)", color=INK)
        bx.text(bx.get_xlim()[0] + 0.3, y[1], "dynamic divergence", color=RUST)
        bx.text(np.mean([at_mass(e, m, "root")[0][1] for m in MASSES[:2]]), 0.6, "ends", color=BLUE, ha="center")
    return fig, axs


def crossing(true, a, b):
    """Airspeed between ``a`` (false) and ``b`` (true)."""
    while abs(b - a) > 1e-7:
        m = (a + b) / 2
        a, b = (a, m) if true(m) else (m, b)
    return b


def limit():
    """How the held wing is approached: distance of the onsets from the held wing, range of airspeeds with a slow oscillation, and its frequency."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.0, 5.8), layout="constrained")
    f, c = straight(), curves("mass")
    loop, first = max((q for q in c["hopf"] if q["U"].min() > 1600), key=lambda q: q["U"].size), min(c["hopf"], key=lambda q: q["U"].min())
    slow = {k: v[loop["omega"] < 13] for k, v in loop.items()}
    # infinitely heavy fuselage, plain eigenvalues
    UF = crossing(lambda u: any((l := f.roots(u, 0.0)).real[l.imag > 14] > 0), 1400, 1700)
    UD = crossing(lambda u: sum(sorted(f.roots(u, 0.0), key=abs)[:2]).real > 0, 1650, 1800)  # a second root is zero (steady climb); the sum is not sensitive to round-off
    lev = np.linspace(0, TOP - 0.02, 400)
    at = lambda q: np.interp(lev, *(lambda i: (q["L"][i], q["U"][i]))(np.argsort(q["L"])))
    birth, split = (at(q) for q in c["merge"])
    a.loglog(10**lev, split - birth, color=BLUE, lw=2.2)
    a.loglog(10**lev, at(slow) - UD, color=ORANGE, lw=2.6)
    a.loglog(10**lev, UF - at(first), color=INK, lw=2.4)
    print(f"held: flutter {UF:.3f}, static divergence {UD:.3f} ft/s")
    for x in range(TOP + 1):
        i = np.argmin(abs(lev - x))
        print(f"mass 1e{x}: flutter {UF - at(first)[i]:.4f} below, dynamic divergence {at(slow)[i] - UD:.4f} above, slow oscillation {birth[i]:.1f} ... {split[i]:.1f} = {(split - birth)[i]:.2f} ft/s")
    a.set(xlim=(1, 10**TOP), ylim=(1e-4, 1e4), xlabel="fuselage mass / published mass", ylabel="airspeed difference [ft/s]", title="distance from the held wing")
    for text, xy, colour in (("range of airspeeds with a slow\noscillation: falls with 1/$\\sqrt{\\mathrm{mass}}$", (2.5e3, 330), BLUE), ("dynamic divergence above\nstatic divergence: 1/mass", (1.2, 0.9), RUST), ("flutter below flutter\nof the held wing: 1/mass", (1.5e3, 4.5), INK)):
        a.text(*xy, text, color=colour, va="center", path_effects=HALO)
    b.loglog(10 ** slow["L"], slow["omega"], color=ORANGE, lw=2.6, label="COCO")
    b.loglog(10**lev, np.sqrt(134.0 / 10**lev), ":", color=INK, lw=1.6, label="$\\sqrt{134/\\mathrm{mass}}$")
    for x in (0, 2, 4, 6):
        w = np.interp(min(x, TOP - 0.02), slow["L"][::-1] if slow["L"][0] > slow["L"][-1] else slow["L"], slow["omega"][::-1] if slow["L"][0] > slow["L"][-1] else slow["omega"])
        T = 2 * np.pi / w
        b.plot(10.0**x, w, "o", ms=7, mfc="w", mec=ORANGE, mew=1.8, zorder=6, clip_on=False)
        b.annotate(f"one cycle: {T:.1f} s" if T < 100 else f"one cycle: {T / 60:.0f} min", (10.0**x, w), (10, 8) if x < TOP else (-12, -14), textcoords="offset points", ha="left" if x < TOP else "right", path_effects=HALO)
    b.set(xlim=(1, 10**TOP), ylim=(5e-3, 20), xlabel="fuselage mass / published mass", ylabel="frequency [rad/s]", title="frequency at the onset of dynamic divergence")
    b.legend(loc="lower left")
    return fig, (a, b)


def fixity(ax):
    """Second scale of the same axis: x/(1 + x)."""
    b = ax.secondary_yaxis("right")
    t = [-2, -1, 0, 1, 2, 3]
    b.set_yticks(t, ["1 %", "9 %", "50 %", "91 %", "99 %", "99.9 %"])
    b.spines["right"].set_visible(False)
    b.tick_params(length=0, colors=GREY)
    b.set_ylabel("how firmly held: $x/(1+x)$", color=GREY)


def first_instability(groups, lev):
    """Lowest airspeed of all curves at every level."""
    out = np.full(lev.size, np.inf)
    for c in groups:
        for i in range(c["L"].size - 1):
            a, b = c["L"][i], c["L"][i + 1]
            k = (lev - a) * (lev - b) <= 0
            if a != b:
                out[k] = np.minimum(out[k], (c["U"][i] + (lev[k] - a) / (b - a) * (c["U"][i + 1] - c["U"][i])))
        i = int(np.argmin(c["U"]))
        if c["U"][i] < 151:  # the curve runs to the airspeed zero: unstable from the start with a softer support
            out[lev < c["L"][i]] = 0
    return out


def panel(ax, name, lim, xlim, label, title):
    c = curves(name)
    lev = np.linspace(*lim, 500)
    ax.fill_betweenx(lev, xlim[0], np.minimum(first_instability(c["hopf"] + c["static"], lev), xlim[1]), color=GREEN, alpha=0.10, lw=0)
    for h in c["hopf"]:
        slow = np.where(h["omega"] < 13, h["U"], np.nan)
        ax.plot(h["U"], h["L"], color=INK, lw=2.2)
        ax.plot(slow, h["L"], color=ORANGE, lw=2.8)
    for h in c["static"]:
        ax.plot(h["U"], h["L"], color=VIOLET, lw=2.4)
    ax.set_xlim(xlim)
    log_axis(ax, *lim, label)
    fixity(ax)
    ax.set(xlabel="airspeed [ft/s]", title=title)
    nastran(ax, name)
    return c


def note(ax, text, at, xy, colour=INK, ha="left"):
    """Text at ``xy`` with a line to ``at``; second coordinate: value of the scale."""
    p = lambda z: (z[0], np.log10(z[1]))
    ax.annotate(text, p(at), p(xy), color=colour, ha=ha, va="center", path_effects=HALO, arrowprops=dict(arrowstyle="-", color=colour, lw=0.8), zorder=8)


def word(ax, text, xy, colour=INK, ha="left", **kw):
    ax.text(xy[0], np.log10(xy[1]), text, color=colour, ha=ha, va="center", path_effects=HALO, zorder=8, **kw)


def plunge():
    fig, axs = plt.subplots(1, 2, figsize=(14.6, 6.8), layout="constrained")
    panel(axs[0], "plunge_spring", (-2, 3), (600, 2700), "plunge stiffness / $k_{ref}$", "plunge spring")
    c = panel(axs[1], "plunge_damper", (-2, 3), (600, 2700), "plunge damping / $d_{ref}$", "plunge damper")
    a, b = axs
    word(a, "stable", (850, 0.05), LEAF)
    word(a, "stable", (850, 60), LEAF)
    word(a, "flutter", (1160, 0.05))
    word(a, "static divergence:\nthe speed does not\ndepend on the spring", (1690, 2.0), VIOLET, "right")
    note(a, "dynamic\ndivergence", (2165, 0.5), (2230, 2.2), RUST)
    word(a, "flutter ends", (2235, 0.05))
    note(a, "fuselage on its spring swings\nin step with wing torsion:\nflutter from 650 ft/s", (655, 4.6), (640, 21))
    word(a, "flutter,\nheld wing", (1780, 250))
    a.legend(loc="lower right")
    # ---- damper
    m = c["merge"][1]
    k = np.flatnonzero((m["root"][:-1] < 0) != (m["root"][1:] < 0))[0]
    t = -m["root"][k] / (m["root"][k + 1] - m["root"][k])
    U0, L0 = (m[q][k] + t * (m[q][k + 1] - m[q][k]) for q in ("U", "L"))
    keep = np.arange(m["U"].size) >= int(np.argmin(np.where(m["root"] > -9, m["U"], np.inf)))
    b.plot(m["U"][keep], m["L"][keep], color=BLUE, lw=1.6)
    b.plot(U0, L0, "*", ms=17, color=ORANGE, mec=INK, zorder=9)
    print(f"plunge damper: both roots zero at {U0:.0f} ft/s, {10**L0:.3f} d_ref")
    word(b, "stable", (850, 0.05), LEAF)
    word(b, "flutter", (1160, 0.05))
    word(b, "dynamic\ndivergence", (1985, 0.05), RUST, "right")
    word(b, "flutter ends", (2235, 0.022))
    note(b, "static divergence:\nsteady climb or sink\nthat runs away", (1718, 150), (2130, 150), VIOLET)
    note(b, "both roots zero:\noscillation becomes\nrunaway", (U0, 10**L0), (1960, 0.95), RUST, "right")
    word(b, "no slow\noscillation", (2460, 7), BLUE)
    return fig, axs


def pitch():
    fig, axs = plt.subplots(1, 2, figsize=(14.6, 6.8), layout="constrained")
    panel(axs[0], "pitch_spring", (-2, 3), (150, 2700), "pitch stiffness / $k_{ref}$", "pitch spring")
    panel(axs[1], "pitch_damper", (-2, 3), (150, 2700), "pitch damping / $d_{ref}$", "pitch damper")
    h = curves("pitch_spring_held")
    axs[0].plot(h["static"][0]["U"], h["static"][0]["L"], color=VIOLET, lw=2.0, ls=(0, (4, 2)))
    nastran(axs[0], "pitch_spring_held", label=None)
    a, b = axs
    word(a, "stable", (330, 24), LEAF)
    note(a, "dynamic divergence", (740, 2.6), (200, 9), RUST)
    word(a, "static divergence\nif the height is held", (560, 0.055), VIOLET)
    word(a, "flutter", (1175, 0.02))
    note(a, "fuselage pitches in step\nwith wing torsion", (965, 26), (200, 120))
    note(a, "softer: free fuselage\ndiverges earlier than held;\nstiffer: later", (1640, 8.9), (1680, 3.0), RUST)
    word(b, "stable", (330, 60), LEAF)
    word(b, "flutter", (1175, 0.02))
    word(b, "pitch runs away\nwithout oscillation", (330, 0.035), VIOLET)
    word(b, "dynamic\ndivergence", (1980, 60), RUST, "right")
    word(b, "flutter ends", (2230, 60))
    b.legend(loc="lower right")
    return fig, axs


def origin():
    """Which mode becomes dynamic divergence?  Exact loads or state space against the p-k method."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.0, 5.6), layout="constrained")
    x, r = af.CG[37], 1.0
    U = np.arange(5.0, 330.0, 0.25)
    bend, pk = af.follow(-0.2 + 14j, U, r, x), af.follow_pk(-0.2 + 14j, U, r, x)
    U0, w0 = af.onset((230, 7.3), r, x)
    Us, slow = both_ways(lambda u: af.follow(1j * w0, u, r, x), U0, 100, 330, 0.25)
    draw = lambda ax, s, *args, **kw: ax.plot(np.where(s.imag > 2e-2, s.real, np.nan), s.imag, *args, **kw)
    draw(a, bend, color=INK, lw=2.4)
    draw(a, slow, color=ORANGE, lw=2.6)
    draw(a, pk, "--", color=GREEN, lw=2.2)
    k = np.flatnonzero((pk.real[:-1] < 0) & (pk.real[1:] >= 0))[0]
    print(f"airfoil: exact {U0:.1f} ft/s, {w0:.2f} rad/s; p-k {U[k]:.1f} ft/s, {pk[k].imag:.2f} rad/s; bending with exact loads {bend[np.argmin(abs(U - 230))]:.1f}")
    a.set(title="airfoil of the paper, c.g. at 37 % chord, fuselage as heavy as the airfoil", ylabel="frequency [rad/s]")
    a.text(-11.6, 11.9, "wing bending, exact loads", color=INK, path_effects=HALO)
    a.text(-3.9, 2.6, "slow pair, exact loads", ha="right", color=RUST, path_effects=HALO)
    a.text(-3.3, 9.6, "p-k method", color=LEAF, path_effects=HALO)
    # ---- BAH wing, ten times the published mass
    f, U = straight(), np.arange(100.0, 2000.0, 2.0)
    l = f.roots(U[0], 0.1)
    bend = f.follow(l[np.argmin(abs(l - 13.2j))], U, 0.1)
    U0, w0 = at_mass(max((c for c in curves("mass")["hopf"] if c["U"].min() > 1600), key=lambda c: c["U"].size), 10)[0]
    _, slow = both_ways(lambda u: f.follow(1j * w0, u, 0.1), U0, 1380, 2400, 2.0)
    d = np.loadtxt(HERE / "nastran_vgf.txt")
    d = d[(d[:, 0] == 10) & (d[:, 1] == 2)]
    draw(b, bend, color=INK, lw=2.4)
    draw(b, slow, color=ORANGE, lw=2.6)
    draw(b, d[:, 5] + 1j * d[:, 4], "--", color=GREEN, lw=2.2)
    b.set(title="BAH wing, fuselage ten times as heavy as published")
    b.text(-11.7, 8.2, "wing bending, moyra", color=INK, path_effects=HALO)
    b.text(-2.6, 0.7, "slow pair, moyra", color=RUST, path_effects=HALO)
    b.text(-7.2, 5.6, "Nastran (p-k)", color=LEAF, path_effects=HALO, ha="right")
    for ax in (a, b):
        ax.axvline(0, color=INK, lw=0.8)
        ax.set(xlim=(-12, 6), ylim=(0, 16), xlabel="growth rate [1/s]")
    return fig, (a, b)


def vgf():
    """Damping and frequency from MSC Nastran: published fuselage, ten times as heavy, held."""
    d = np.loadtxt(HERE / "nastran_vgf.txt")
    fig, axs = plt.subplots(2, 3, figsize=(15.0, 8.6), layout="constrained", sharex=True, sharey="row")
    # which root is which: flutter (torsion), the one that diverges (starts as bending), root zero (the real root that appears after the pair has split)
    roots = {1: (3, 2, None), 10: (3, 2, 1), 0: (2, 1, None)}
    for (g, w), case, title in zip(axs.T, (1, 10, 0), ("fuselage as published", "fuselage ten times as heavy", "fuselage held")):
        a = d[d[:, 0] == case]
        flutter, slow, extra = roots[case]
        for n in np.unique(a[:, 1]):
            m = a[a[:, 1] == n]
            V, G, W, S = m[:, 2:].T
            pair = W > 1e-3
            colour, lw = {flutter: (INK, 2.4), slow: (ORANGE, 2.6)}.get(n, (GREY, 1.2))
            if n == extra:
                pair, colour, lw = np.zeros(V.size, bool), ORANGE, 2.6
                V, G, W, S = (q[S > 0.1] for q in (V, G, W, S))
                pair = pair[: V.size]
            g.plot(np.where(pair, V, np.nan), G, color=colour, lw=lw)
            w.plot(np.where(pair, V, np.nan), W, color=colour, lw=lw)
            if not pair.all() and colour == ORANGE:
                g.plot(np.where(pair, np.nan, V), G, ":", color=colour, lw=lw)
                w.plot(np.where(pair, np.nan, V), W, ":", color=colour, lw=lw)
            if n in (flutter, slow):
                k = np.flatnonzero((G[:-1] < 0) & (G[1:] >= 0))[0]
                t = -G[k] / (G[k + 1] - G[k])
                U, om = V[k] + t * (V[k + 1] - V[k]), W[k] + t * (W[k + 1] - W[k])
                word = "flutter" if n == flutter else ("dynamic divergence" if om > 0.1 else "static divergence")
                text = f"{word}\n{U:.0f} ft/s" + (f", {om:.1f} rad/s" if om > 0.1 else "")
                for ax in (g, w):
                    ax.axvline(U, color=colour, lw=1.0, ls="--")
                g.plot(U, 0, "o", ms=8, mfc="w", mec=colour, mew=2, zorder=6)
                w.plot(U, om, "o", ms=8, mfc="w", mec=colour, mew=2, zorder=6)
                right = n == slow and case != 1
                g.text(U + (25 if right else -25), -1.45 if n == slow else 0.93, text, color=RUST if n == slow else INK, ha="left" if right else "right", va="top", path_effects=HALO)
                i = lambda q, x: np.interp(x, V, q)
                print(f"{title}: {word} {U:.1f} ft/s, {om:.2f} rad/s; per 100 ft/s: damping {i(G, U + 50) - i(G, U - 50):+.3f}, frequency {i(W, U + 50) - i(W, U - 50):+.2f} rad/s, growth {i(S, U + 50) - i(S, U - 50):+.2f} 1/s")
        g.axhline(0, color=INK, lw=0.9)
        g.set(title=title, ylim=(-1.75, 1.0), xlim=(100, 2500))
        w.set(xlabel="airspeed [ft/s]", ylim=(-0.4, 27))
    axs[0, 0].set_ylabel("damping $g$  (above zero: unstable)")
    axs[1, 0].set_ylabel("frequency [rad/s]")
    axs[1, 0].text(140, 23.2, "wing torsion", color=INK)
    axs[1, 0].text(140, 16.1, "wing bending", color=RUST)
    return fig, axs


if __name__ == "__main__":
    for step in sys.argv[1:] or ["mass", "limit", "plunge", "pitch", "vgf", "origin"]:
        fig, axs = {"mass": mass, "limit": limit, "plunge": plunge, "pitch": pitch, "vgf": vgf, "origin": origin}[step]()
        save(fig, f"bah_{step}")
