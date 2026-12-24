"""How firmly is the fuselage held?  Maps of stability over the airspeed and the mass, spring or damper of the fuselage, all curves from coco_bah.m.

    python maps.py             # all
    python maps.py mass axes airfoils limit plunge pitch vgf moyra origin
"""
import sys

import matplotlib.patheffects as pe
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator

import airfoil as af
from bah_wing import FT, K_WING, bah_wing
from plots import BLUE, GREEN, GREY, HERE, INK, ORANGE, Straight, plt, results, save

RUST, LEAF, VIOLET = "#b8481a", "#0d7a53", "#8a5bd6"
HALO = [pe.withStroke(linewidth=3, foreground="w")]
plt.rcParams.update({"hatch.color": "#8a8a8a", "hatch.linewidth": 0.5})
# MSC Nastran, doublet lattice 24 x 12 boxes, all boxes splined: property/reference and airspeeds [ft/s] at which a mode becomes unstable or stable again
NASTRAN = dict(
    mass=((0.35, 908.5), (1, 987.8), (3, 1068.9), (10, 1115.6), (100, 1137.1), (1e4, 1139.6), (1e6, 1139.6), (1, 1836.8), (3, 1703.8), (10, 1650.0), (100, 1628.0), (1e6, 1624.9), (1, 2040.6), (3, 2146.6), (10, 2209.6), (100, 2242.1), (1e4, 2246.2), (1e6, 2246.2)),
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


LABELS = {
    "wing": (
        ("stable", (1000, 6e4), LEAF, "center"),
        ("only flutter", (1530, 1.05), INK, "center"),
        ("flutter +\ndynamic\ndivergence", (1935, 5.0), RUST, "center"),
        ("only dynamic\ndivergence", (2440, 1.25), RUST, "center"),
        ("flutter +\nstatic\ndivergence", (1895, 3e3), VIOLET, "center"),
        ("only static divergence:\ngrows without oscillating", (2440, 3e3), VIOLET, "center"),
        ("flutter ends:\ntorsion is damped again", (2090, 60), INK, "left"),
        ("oscillation ends", (2420, 5.0), BLUE, "left"),
        ("second\nflutter", (2960, 300), INK, "center"),
    ),
    37: (("stable", (180, 100), LEAF, "center"), ("only dynamic divergence", (290, 0.45), RUST, "center"), ("only static\ndivergence", (239, 3e3), VIOLET, "center"), ("both", (300, 2.2), RUST, "center"), ("flutter + static divergence", (345, 300), VIOLET, "center")),
    45: (("stable", (140, 100), LEAF, "center"), ("only flutter", (192, 3), INK, "center"), ("flutter + dynamic\ndivergence", (252, 2), RUST, "center"), ("flutter + static divergence", (278, 300), VIOLET, "center")),
}


def wing_curves():
    """COCO curves of the BAH wing: flutter of the torsion mode, loop (dynamic divergence starts, flutter ends), second flutter, birth and end of the slow oscillation."""
    c = curves("mass")
    h = sorted(c["hopf"], key=lambda q: q["U"].min())
    return h[0], h[1], h[2] if len(h) > 2 else None, c["merge"][0], c["merge"][1]


def halves(c):
    """A curve that turns back at its lightest fuselage: both halves, the slower one first; an open curve has one half."""
    i = int(np.argmin(c["L"]))
    out = [{k: v[s] for k, v in c.items()} for s in (slice(None, i + 1), slice(i, None)) if c["L"][s].size > 3]
    return sorted(out, key=lambda q: q["U"][np.argmax(q["L"])])


def level(c, lev):
    """Airspeed of a curve over the levels; not a number where the curve does not exist."""
    if c is None:
        return np.full(lev.size, np.nan)
    k = np.argsort(c["L"])
    return np.interp(lev, c["L"][k], c["U"][k], left=np.nan)


class Limits:
    """Airspeeds between which a mode is unstable, over the fuselage mass: ``torsion`` and ``second`` flutter, ``slow`` oscillation, then ``real`` roots."""

    def __init__(self, flutter, slow, end, second=None, wing=None, n=700):
        self.lev = lev = np.linspace(-0.46, TOP, n)
        fast, loop = halves(flutter), halves(slow)
        self.f0, self.d0, self.d1, self.second = level(fast[0], lev), level(loop[0], lev), level(end, lev), level(second, lev)
        self.f1 = level(loop[1] if len(loop) > 1 else fast[1] if len(fast) > 1 else None, lev)
        self.change = None
        if len(loop) > 1:  # lighter than the turning point of the loop: one mode, first torsion, then the slow oscillation; divided where it has the frequency of the turning point
            i = int(np.argmin(slow["L"]))
            tip, w = slow["L"][i], slow["omega"][i]
            x, u = [tip], [slow["U"][i]]
            for l in np.linspace(-0.46, tip - 0.01, 5):
                U0, w0 = at_mass(flutter, 10**l)[0]
                U = np.arange(U0, 2900.0, 4.0)
                s = wing.follow(1j * w0, U, 10**-l)
                x.append(l), u.append(U[np.flatnonzero(s.imag < w)[0]])
            k = np.argsort(x)
            self.change = {"L": np.array(x)[k], "U": np.array(u)[k]}
            light = lev < tip
            self.f1[light] = self.d0[light] = np.interp(lev[light], self.change["L"], self.change["U"])

    def unstable(self, U, i):
        """torsion, slow oscillation, real roots, second flutter at the airspeeds ``U`` and the levels ``i``"""
        inf = lambda a: np.where(np.isnan(a[i]), np.inf, a[i])
        return (U > inf(self.f0)) & (U < inf(self.f1)), (U > inf(self.d0)) & (U < inf(self.d1)), U > inf(self.d1), U > inf(self.second)


STABLE, FLUTTER, DYNAMIC, REAL = "#e6f5ee", "#dcdcdc", "#fbd9c9", "#e2d8f6"


def colour_map(ax, z, xlim):
    """Colour: what the slow motion does; hatching: flutter."""
    U = np.linspace(*xlim, 900)
    t, d, r, s = z.unstable(U[None, :], np.arange(z.lev.size)[:, None])
    kind = np.where(r, 3, np.where(d, 2, np.where(t | s, 1, 0)))
    ax.pcolormesh(U, z.lev, kind, cmap=ListedColormap([STABLE, FLUTTER, DYNAMIC, REAL]), vmin=-0.5, vmax=3.5, shading="nearest", rasterized=True, zorder=0)
    for m, h in ((t, "//"), (s, "\\\\")):
        if m.any():
            ax.contourf(U, z.lev, m.astype(float), levels=[0.5, 1.5], colors="none", hatches=[h], zorder=0.5)


def legend(ax, second=False, **kw):
    h = [Patch(fc=STABLE, label="stable"), Patch(fc=FLUTTER, hatch="//", ec="#8a8a8a", lw=0, label="flutter (torsion)")]
    h += [Patch(fc=DYNAMIC, label="dynamic divergence"), Patch(fc=REAL, label="static divergence")]
    h += [Patch(fc=REAL, hatch="\\\\", ec="#8a8a8a", lw=0, label="second flutter")] if second else []
    return ax.legend(handles=h + ax.get_legend_handles_labels()[0], **kw)


def along(ax, U, s, every, name, colour, side=1, skip=(), gap=60.0):
    """Airspeeds along a root locus: dots every ``every`` ft/s, numbers every ``name`` ft/s on one side of the curve, none within ``gap`` ft/s of ``skip``."""
    ok = s.imag > 2e-2
    at = lambda u: complex(np.interp(u, U, s.real), np.interp(u, U, s.imag))
    lo, hi = U[ok][0], U[ok][-1]
    p = ax.transData.transform
    box = lambda q: ax.get_xlim()[0] < q.real < ax.get_xlim()[1] and ax.get_ylim()[0] < q.imag < ax.get_ylim()[1]
    for u in np.arange(np.ceil(lo / every) * every, hi, every):
        q = at(u)
        if not box(q):
            continue
        named = name and abs(u / name - round(u / name)) < 1e-9 and all(abs(u - v) > gap for v in skip)
        ax.plot(q.real, q.imag, "o", ms=4.5 if named else 2.6, color=colour, zorder=4)
        if named:
            du = (U[-1] - U[0]) * 0.004
            a, b = (p((at(np.clip(u + e, lo, hi)).real, at(np.clip(u + e, lo, hi)).imag)) for e in (-du, du))
            n = np.array([-(b - a)[1], (b - a)[0]]) * side / max(np.hypot(*(b - a)), 1e-9)
            ax.annotate(f"{u:.0f}", (q.real, q.imag), n * 10, textcoords="offset points", ha="center", va="center", color=INK, fontsize=8, path_effects=HALO, zorder=7)


def mark(ax, at, text, xy, colour, **kw):
    """Circle with an airspeed; ``xy``: offset in points."""
    ax.plot(*at, "o", ms=7, mfc="w", mec=colour, mew=1.8, zorder=8, clip_on=False)
    ax.annotate(text, at, xy, textcoords="offset points", color=colour, fontweight="bold", fontsize=8.5, path_effects=HALO, zorder=9, **{"ha": "center", "va": "center", **kw})


def name_mass(m):
    return f"{m:g} x" if m < 1e4 else f"$10^{TOP}$ x"


def boundaries(ax, z, slow, flutter, ends, static, xlim, lim):
    """Curves of COCO on the coloured map."""
    loop = halves(slow)
    ax.plot(flutter["U"], flutter["L"], color=INK, lw=2.4)
    if len(loop) > 1:
        ax.plot(loop[1]["U"], loop[1]["L"], color=INK, lw=2.4)
        ax.plot(z.change["U"], z.change["L"], ":", color=INK, lw=1.6)
    ax.plot(loop[0]["U"], loop[0]["L"], color=ORANGE, lw=2.8)
    ax.plot(ends["U"], ends["L"], color=BLUE, lw=2.6)
    ax.axvline(static, color=GREY, lw=1.3, ls="--", zorder=1)
    ax.plot(static, TOP, "*", ms=15, color=ORANGE, mec=INK, zorder=6, clip_on=False)
    ax.set_xlim(xlim)
    ax.grid(False)


def mass():
    """BAH wing: which mode is unstable, over the airspeed and the fuselage mass up to a million times the published one; root loci with airspeeds."""
    fig = plt.figure(figsize=(16.0, 10.0), layout="constrained")
    g = fig.add_gridspec(2, 2, width_ratios=(1.12, 1), height_ratios=(1, 1.12))
    ax, fx, sx = fig.add_subplot(g[:, 0]), fig.add_subplot(g[0, 1]), fig.add_subplot(g[1, 1])
    f = straight()
    flutter, slow, second, birth, ends = wing_curves()
    lim, xlim = (-0.46, TOP), (800, 3050)
    z = Limits(flutter, slow, ends, second, f)
    colour_map(ax, z, xlim)
    boundaries(ax, z, slow, flutter, ends, f.UD, xlim, lim)
    if second is not None:
        ax.plot(second["U"], second["L"], color=INK, lw=2.0, ls=(0, (5, 2)))
    log_axis(ax, *lim, "fuselage mass / published mass")
    ax.set(xlabel="airspeed [ft/s]", title="BAH wing: which mode is unstable?")
    nastran(ax, "mass")
    legend(ax, second is not None, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncols=3, handlelength=2.6, handleheight=1.3)
    for text, xy, colour, ha in LABELS["wing"]:
        word(ax, text, xy, colour, ha)
    # ---- root loci with airspeeds
    fx.set(xlim=(-1.0, 1.05), ylim=(15.3, 22.6), xlabel="growth rate [1/s]", ylabel="frequency [rad/s]", title="flutter mode (wing torsion); numbers: airspeed in ft/s")
    sx.set(xlim=(-7.5, 10.5), ylim=(0, 11.6), xlabel="growth rate [1/s]", ylabel="frequency [rad/s]", title="slow mode: dynamic divergence between the vertical line and the blue circle")
    for bx in (fx, sx):
        bx.axvspan(0, bx.get_xlim()[1], color="#f4f4f4", zorder=0)
        bx.axvline(0, color=INK, lw=0.9)
    fig.canvas.draw()
    for i, (m, dark, warm) in enumerate(zip(MASSES, DARK, WARM)):
        (U0, w0), (UE, root) = at_mass(flutter, m)[0], at_mass(ends, m, "root")[0]
        a, b = halves(slow)
        (UD, wd), (UF, wf) = at_mass(a, m)[0], at_mass(b, m)[0]
        U, s = both_ways(lambda u: f.follow(1j * w0, u, 1 / m), U0, 400, 2500, 2.0)
        fx.plot(s.real, s.imag, color=dark, lw=2.4, label=name_mass(m))
        k = int(np.argmin(abs(U - UF)))
        print(f"{m:g} times the mass: flutter {U0:.1f} ... {UF:.1f} ft/s (there {s[k]:.3f}), largest growth {s.real[(U > U0) & (U < UF)].max():.2f} 1/s; dynamic divergence {UD:.1f} ... {UE:.1f} ft/s, both roots {root:.3g} 1/s at the end")
        along(fx, U, s, 100, (200, 0, 0, 200)[i], dark, (1, 1, 1, -1)[i], skip=(U0, UF, 1800, 2000) if i == 3 else (U0, UF, 2400))
        mark(fx, (0, w0), f"{U0:.0f}", ((22, 9), (22, 9), (22, 9), (-24, -4))[i], INK)
        mark(fx, (0, wf), f"{UF:.0f}", ((-24, 2), (-24, -5), (24, -7), (-24, 7))[i], INK)
        if wd < 0.05:  # loop too small to be seen
            sx.plot(0, 0, "o", ms=8, mfc=warm, mec=INK, zorder=8, clip_on=False)
            sx.annotate(f"{name_mass(m)}: {UD:.0f}", (0, 0), (-14, 20), textcoords="offset points", ha="right", color=INK, fontsize=8.5, path_effects=HALO, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8), zorder=9)
            continue
        born = at_mass(birth, m, "root")[0] if m > 1.106 else None  # lighter: the slow mode comes from wing bending
        U, s = both_ways(lambda u: f.follow(1j * wd, u, 1 / m), UD, born[0] + 0.5 if born else 1100, UE, 1.0)
        print(f"    slow mode: first {U[0]:.1f} ft/s {s[0]:.3f}" + (f", birth {born[0]:.1f} {born[1]:.3f}" if born else "") + f"; last {U[-1]:.1f} {s[-1]:.3f}")
        U, s = np.r_[U, UE], np.r_[s, root + 0.021j]
        if born:
            U, s = np.r_[born[0], U], np.r_[born[1] + 0.021j, s]
            mark(sx, (born[1], 0), f"born {born[0]:.0f}", (-8, 13) if m == 10 else (-34, 10), "#6f6f6f")
        ok = s.imag > 2e-2
        sx.plot(np.where(ok, s.real, np.nan), np.where(ok, s.imag, np.nan), color=warm, lw=2.6)
        along(sx, U, s, (100, 100, 50)[i], (200, 200, 100)[i], warm, 1, skip=(UD, born[0] if born else 0), gap=30.0)
        mark(sx, (0, wd), f"{UD:.0f}", (18, -11), RUST)
        mark(sx, (root, 0), f"{UE:.0f}", (0, 13) if m < 10 else (0, 13), BLUE)
        q = s[int(np.argmin(abs(U - (2350, 2130, 1960)[i])))]
        sx.annotate(name_mass(m), (q.real, q.imag), (-16, -14), textcoords="offset points", color=RUST, ha="center", va="center", path_effects=HALO)
    fx.legend(title="fuselage mass", loc="upper right")
    fx.text(-0.97, 18.6, "damped", color=LEAF)
    fx.text(1.02, 15.45, "grows: unstable", color=INK, ha="right")
    sx.text(-7.3, 10.9, "damped", color=LEAF)
    sx.text(10.3, 10.9, "grows: unstable", color=INK, ha="right")
    return fig, (ax, fx, sx)


def axes():
    """The same map of the BAH wing on two axes: linear in 1/sqrt(mass), as bah_map in plots.py, and logarithmic."""
    fig, axs = plt.subplots(1, 2, figsize=(15.0, 7.6), layout="constrained")
    f = straight()
    flutter, slow, second, birth, ends = wing_curves()
    lim, xlim = (-0.46, TOP), (800, 3050)
    z = Limits(flutter, slow, ends, second, f)
    for ax, title in zip(axs, ("axis of bah_map: linear in $1/\\sqrt{\\mathrm{mass}}$", "axis of bah_mass: logarithmic")):
        if ax is axs[0]:
            ax.set_yscale("function", functions=(lambda L: -(10.0 ** (-np.asarray(L) / 2)), lambda y: -2 * np.log10(np.maximum(-np.asarray(y), 1e-9))))
        colour_map(ax, z, xlim)
        boundaries(ax, z, slow, flutter, ends, f.UD, xlim, lim)
        ax.plot(second["U"], second["L"], color=INK, lw=2.0, ls=(0, (5, 2)))
        ax.plot(birth["U"], birth["L"], color=BLUE, lw=1.6, ls=(0, (4, 2)))
        log_axis(ax, *lim, "fuselage mass / published mass")
        ax.set(title=title, xlabel="airspeed [ft/s]")
    t = (0.35, 0.5, 1, 3, 10, 100, 10**TOP)
    axs[0].yaxis.set_major_locator(FixedLocator(np.log10(t)))
    axs[0].yaxis.set_minor_locator(FixedLocator([]))
    axs[0].set_yticklabels([f"{m:g}" for m in t[:-1]] + [f"$10^{TOP}$"])
    axs[1].set_ylabel("")
    for ax, k in zip(axs, (0, 1)):
        for text, x, y, colour in (
            ("stable", 1130, (30, 3e4), LEAF),
            ("only flutter", 1560, (1.0, 1.0), INK),
            ("flutter +\ndynamic\ndivergence", 2045 if k == 0 else 1955, (1.75, 5.0), RUST),
            ("only dynamic\ndivergence", 2440, (0.9, 1.2), RUST),
            ("only static divergence", 2470, (9.5, 3e3), VIOLET),
            ("slow pair is born\n(damped)", 1020 if k == 0 else 1230, (3.3, 90), BLUE),
        ):
            word(ax, text, (x, y[k]), colour, "center")
        note(ax, "flutter + static divergence", ((1880, 60), (1850, 2e4))[k], ((2470, 32), (2470, 2e4))[k], VIOLET, "center")
    fig.legend(handles=legend(axs[0], True).legend_handles, loc="outside lower center", ncols=5, handlelength=2.6, handleheight=1.3)
    axs[0].get_legend().remove()
    return fig, axs


def airfoils():
    """The same for the airfoil of Edwards and Wieseman with both centres of mass."""
    fig, axs = plt.subplots(2, 2, figsize=(15.0, 11.0), layout="constrained", height_ratios=(1.1, 1))
    lim, a = (-0.46, TOP), results("airfoil")
    for (ax, bx), cg, xlim in zip(axs.T, (37, 45), ((150, 430), (120, 330))):
        r = {k: once({q: v / (100 if q == "L" else 1) for q, v in c.items()}) for k, c in a[f"cg{cg}"].items()}
        flutter, slow, ends = r["flutter"], r["dynamic"], r["end_"]
        z = Limits(flutter, slow, ends)
        colour_map(ax, z, xlim)
        boundaries(ax, z, slow, flutter, ends, af.STATIC, xlim, lim)
        log_axis(ax, *lim, "fuselage mass / airfoil mass" if cg == 37 else "")
        ax.set(title=f"airfoil of the NASA paper, c.g. at {cg} % chord", xlabel="airspeed [ft/s]")
        (u0, _, d0, _), (u1, _, d1, _) = af.TABLE[(cg, "held")], af.TABLE[(cg, "free")]
        ax.plot((u0, d0, u1, d1), (TOP, TOP, 0, 0), "s", ms=6.5, mfc="w", mec=GREEN, mew=1.6, zorder=7, label="paper, Table I", clip_on=False)
        for text, xy, colour, ha in LABELS[cg]:
            word(ax, text, xy, colour, ha)
        bx.set(xlabel="growth rate [1/s]", ylabel="frequency [rad/s]" if cg == 37 else "", xlim=(-6, 9.5), ylim=(0, 26), title="root loci; numbers: airspeed in ft/s")
        bx.axvspan(0, 9.5, color="#f4f4f4", zorder=0)
        bx.axvline(0, color=INK, lw=0.9)
        fig.canvas.draw()
        for i, (m, dark, warm) in enumerate(zip(MASSES, DARK, WARM)):
            (U0, w0), (UD, wd), (UE, root) = at_mass(flutter, m)[0], at_mass(slow, m)[0], at_mass(ends, m, "root")[0]
            print(f"c.g. {cg} %, {m:g} times the mass: flutter from {U0:.1f}; dynamic divergence {UD:.1f} ... {UE:.1f} ft/s")
            go = lambda u, w: af.follow(1j * w, u, m**-0.5, af.CG[cg])
            U, s = both_ways(lambda u: go(u, w0), U0, 60, min(1.35 * U0, xlim[1]), 0.25)
            bx.plot(s.real, s.imag, color=dark, lw=2.2, label=name_mass(m))
            along(bx, U, s, 20, (0, 0, 0, 40)[i], dark, -1, skip=(U0,), gap=20.0)
            if m in (1, MASSES[-1]):
                mark(bx, (0, w0), f"{U0:.0f}", (16, 10) if m == 1 else (-16, -10), INK)
            if wd < 0.05:
                bx.plot(0, 0, "o", ms=8, mfc=warm, mec=INK, zorder=8, clip_on=False)
                bx.annotate(f"{name_mass(m)}: {UD:.0f}", (0, 0), (-12, 11), textcoords="offset points", ha="right", color=INK, fontsize=8.5, path_effects=HALO, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8), zorder=9)
                continue
            U, s = both_ways(lambda u: go(u, wd), UD, 0.8 * UD, UE, 0.25)
            U, s = np.r_[U, UE], np.r_[s, root + 0.021j]
            ok = s.imag > 2e-2
            bx.plot(np.where(ok, s.real, np.nan), np.where(ok, s.imag, np.nan), color=warm, lw=2.4)
            along(bx, U, s, 10, 40, warm, 1, skip=(UD, UE), gap=8.0)
            mark(bx, (0, wd), f"{UD:.0f}", (15, -10), RUST)
            mark(bx, (root, 0), f"{UE:.0f}", (0, 13), BLUE)
        bx.text(-5.8, 25.0 if cg == 45 else 24.6, "flutter mode (torsion)", color=INK)
        bx.text(-5.8, 9.0, "dynamic divergence", color=RUST)
    axs[1, 0].legend(title="fuselage mass / airfoil mass", loc="upper right")
    legend(axs[0, 0], loc="lower right", framealpha=0.9, frameon=True, edgecolor="none")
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
    first, loop, *_ = wing_curves()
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
    U0, w0 = at_mass(wing_curves()[1], 10)[0]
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


def moyra():
    """Frequency, damping and growth rate of moyra over the airspeed: fuselage 0.35 times as heavy as published, and as published."""
    f = straight()
    flutter, loop, second, birth, ends = wing_curves()
    z = Limits(flutter, loop, ends, second, f, n=1293)
    fig, axs = plt.subplots(3, 2, figsize=(15.0, 11.5), layout="constrained", sharex=True, sharey="row", height_ratios=(1.25, 1, 1))
    PINK = "#b0307f"
    marks = {0.35: ((908.5, "torsion"), (2553.6, "third")), 1: ((988.9, "torsion"), (1837.1, "bending"), (2036.5, "torsion"), (2558.8, "third"))}
    for (w, g, s), m in zip(axs.T, (0.35, 1)):
        x = np.log10(max(m, 0.351))
        i = int(np.argmin(abs(z.lev - x)))
        go = lambda s0, u: f.follow(s0, u, 1 / m)
        near = lambda u, s0: (lambda l: l[np.argmin(abs(l - s0))])(f.roots(u, 1 / m))
        U = np.arange(100.0, 3051.0, 1.0)
        UE, root = at_mass(ends, 10**x, "root")[0]
        modes = {"torsion": (INK, 2.8, U, go(near(100.0, 23.3j), U)), "bending": (ORANGE, 2.8, U, go(near(100.0, (18.1 if m < 1 else 16.45) * 1j), U))}
        lo = 100.0 if m < 1 else at_mass(birth, m, "root")[0][0] + 0.5
        start = near(925.0, -4.58 + 1.3j if m < 1 else -4.04 + 0.39j)
        modes["slow"] = (BLUE, 2.0, *both_ways(lambda u: go(start, u), 925.0, lo, 3051, 1.0))
        start = near(2700.0, -3.95 + 48.65j if m < 1 else -2.84 + 43.94j)
        modes["third"] = (PINK, 2.0, *both_ways(lambda u: go(start, u), 2700.0, 1500, 3051, 1.0))
        diverges = "torsion" if m < 1 else "bending"
        a = (z.f0[i], z.f1[i], z.d0[i], UE, z.second[i])
        for ax in (w, g, s):  # the colours of the map
            ax.axvspan(100, a[0], color=STABLE, lw=0, zorder=0)
            ax.axvspan(a[0], a[2], color=FLUTTER, lw=0, zorder=0)
            ax.axvspan(a[2], a[3], color=DYNAMIC, lw=0, zorder=0)
            if m < 1:  # one and the same mode, nothing crosses zero here: gradual change
                blend = LinearSegmentedColormap.from_list("", [FLUTTER, DYNAMIC])
                ax.pcolormesh(np.linspace(a[2] - 250, a[2] + 250, 101), [0, 1], np.linspace(0, 1, 100)[None], cmap=blend, transform=ax.get_xaxis_transform(), zorder=0.1, rasterized=True)
            ax.axvspan(a[3], 3050, color=REAL, lw=0, zorder=0)
            ax.grid(False)
        for name, (colour, lw, u, r) in modes.items():
            pair = (r.imag > 1e-3) & ~((name == diverges) & (u > UE))
            nan = lambda q: np.where(pair, q, np.nan)
            w.plot(u, nan(r.imag), color=colour, lw=lw)
            g.plot(u, nan(2 * r.real / np.maximum(r.imag, 1e-9)), color=colour, lw=lw)
            s.plot(u, nan(r.real), color=colour, lw=lw)
            for j in np.flatnonzero(((r.real[:-1] < 0) != (r.real[1:] < 0)) & pair[1:] & pair[:-1]):
                U0 = u[j] - r.real[j] / (r.real[j + 1] - r.real[j]) * (u[j + 1] - u[j])
                for ax, y in ((w, r.imag[j]), (g, 0), (s, 0)):
                    ax.plot(U0, y, "o", ms=7.5, mfc="w", mec=colour, mew=2, zorder=6)
                g.annotate(f"{U0:.0f}", (U0, 0), (0, -14 if r.real[j] < 0 else 14), textcoords="offset points", ha="center", va="center", color=colour, fontweight="bold", fontsize=9, path_effects=HALO, zorder=7)
                print(f"{m} x: {name} {'becomes unstable' if r.real[j] < 0 else 'is damped again'} at {U0:.1f} ft/s, {r.imag[j]:.2f} rad/s")
            if name == "bending" and m < 1:
                v = (u > 1700) & (u < 2600)
                j = np.argmax(np.where(v, r.real, -99))
                print(f"{m} x: bending is closest to instability at {u[j]:.0f} ft/s: {r[j]:.2f}")
        # after the pair has split: two growing real roots
        u = np.arange(UE + 0.5, 3050.0, 0.5)
        split = np.array([np.sort((lambda l: l[(abs(l.imag) < 1e-6) & (l.real > 1e-6)].real)(f.roots(v, 1 / m)))[-2:] for v in u])
        colour = modes[diverges][0]
        s.plot(np.r_[UE, u], np.r_[root, split[:, 0]], ":", color=colour, lw=2.6)
        s.plot(np.r_[UE, u], np.r_[root, split[:, 1]], ":", color=colour, lw=2.6)
        w.plot([UE, 3050], [0, 0], ":", color=colour, lw=2.6, clip_on=False)
        for ax, y in ((w, 0), (s, root)):
            ax.plot(UE, y, "o", ms=7.5, mfc="w", mec=BLUE, mew=2, zorder=6, clip_on=False)
        w.annotate(f"{UE:.0f}: oscillation ends", (UE, 0), (-10, 9), textcoords="offset points", ha="right", color=BLUE, fontweight="bold", fontsize=9, path_effects=HALO)
        print(f"{m} x: oscillation ends at {UE:.1f} ft/s")
        g.plot([v for v, _ in marks[m]], [0] * len(marks[m]), "s", ms=6.5, mfc="w", mec=GREEN, mew=1.7, zorder=5, label="Nastran: damping crosses zero")
        for ax in (g, s):
            ax.axhline(0, color=INK, lw=0.9)
        w.set_title(f"fuselage {m} times as heavy as published" if m < 1 else "fuselage as published")
        s.set_xlabel("airspeed [ft/s]")
    axs[0, 0].set(ylabel="frequency [rad/s]", ylim=(0, 50), xlim=(100, 3050))
    axs[1, 0].set(ylabel="damping $g = 2\\,$growth/frequency\n(above zero: unstable)", ylim=(-1.5, 1.5))
    axs[2, 0].set(ylabel="growth rate [1/s]", ylim=(-12, 16))
    axs[1, 0].legend(loc="lower left")
    for col, t in ((0, (("wing torsion", (250, 25.0), INK), ("wing bending", (250, 14.5), RUST), ("up and down of the fuselage", (250, 3.0), BLUE), ("third mode", (2050, 44.5), PINK))), (1, (("wing torsion", (250, 25.0), INK), ("wing bending", (250, 13.0), RUST), ("up and down of the fuselage", (420, 3.0), BLUE), ("third mode", (2010, 45.0), PINK)))):
        for text, xy, colour in t:
            axs[0, col].text(*xy, text, color=colour, path_effects=HALO, zorder=8)
    axs[2, 0].text(1230, 3.2, "torsion turns into\ndynamic divergence", color=INK, path_effects=HALO)
    axs[2, 1].text(1230, 3.2, "torsion", color=INK, path_effects=HALO)
    axs[2, 1].text(2010, 5.6, "bending turns into\ndynamic divergence", color=RUST, path_effects=HALO, ha="right")
    h = [Patch(fc=c, label=l) for c, l in ((STABLE, "stable"), (FLUTTER, "flutter"), (DYNAMIC, "dynamic divergence"), (REAL, "static divergence"))]
    fig.legend(handles=h, loc="outside lower center", ncols=4, handlelength=2.6, handleheight=1.3)
    return fig, axs


if __name__ == "__main__":
    for step in sys.argv[1:] or ["mass", "axes", "airfoils", "limit", "plunge", "pitch", "vgf", "moyra", "origin"]:
        fig, axs = {"mass": mass, "axes": axes, "airfoils": airfoils, "limit": limit, "plunge": plunge, "pitch": pitch, "vgf": vgf, "moyra": moyra, "origin": origin}[step]()
        save(fig, f"bah_{step}")
