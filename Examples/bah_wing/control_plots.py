"""Figures of control.py."""
from multiprocessing import Pool

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import control
import maps
from plots import BLUE, GREY, INK, ORANGE, plt, save

LEAF, RUST, GAINED, LOST = "#0d7a53", "#b8481a", "#a5dcc3", "#f1efed"


def map_(w):
    """Left: where the wing is stable with and without control.  Right: growth rates over the airspeed for two masses."""
    fig = plt.figure(figsize=(16.0, 9.4), layout="constrained")
    g = fig.add_gridspec(2, 2, width_ratios=(1.05, 1))
    ax = fig.add_subplot(g[:, 0])
    flutter, loop, second, _, ends = maps.wing_curves()
    lim, xlim = (-0.46, maps.TOP), (900, 2500)
    lev = np.r_[np.linspace(-0.455, 2, 41), np.linspace(2.3, maps.TOP, 9)]
    edge = np.array([control.limit(w, 10.0**x) for x in lev])
    fine = np.linspace(*lim, 600)
    start = maps.level(maps.halves(flutter)[0], fine)
    with_, x = np.interp(fine, lev, edge), np.linspace(*xlim, 900)
    kind = np.where(x[None] < start[:, None], 0, np.where(x[None] < with_[:, None], 1, 2))
    ax.pcolormesh(x, fine, kind, cmap=ListedColormap([maps.STABLE, GAINED, LOST]), vmin=-0.5, vmax=2.5, shading="nearest", rasterized=True, zorder=0)
    a, b = maps.halves(loop)
    ax.plot(flutter["U"], flutter["L"], color=INK, lw=2.4)
    ax.plot(b["U"], b["L"], color=INK, lw=1.2)
    ax.plot(a["U"], a["L"], color=ORANGE, lw=2.6)
    ax.plot(ends["U"], ends["L"], color=BLUE, lw=1.2)
    ax.plot(with_, fine, color=LEAF, lw=4)
    ax.set_xlim(xlim)
    maps.log_axis(ax, *lim, "fuselage mass / published mass")
    ax.grid(False)
    ax.set(xlabel="airspeed [ft/s]", title="one control law with constant gains for all fuselage masses")
    for text, xy, colour, ha in (("stable without\ncontrol", (1190, 1e3), LEAF, "center"), ("stable with\ncontrol", (1520, 1.0), LEAF, "center"), ("unstable\nin spite of control", (2280, 1e3), "#6f6a66", "center")):
        maps.word(ax, text, xy, colour, ha, fontsize=12)
    maps.note(ax, "flutter starts", (1573, 2e5), (1330, 2e5), INK, "right")
    maps.note(ax, "divergence starts\n(without control)", (1715, 3e4), (1500, 3e4), RUST, "right")
    maps.note(ax, "limit with control", (1828, 1e5), (1960, 1e5), LEAF)
    # ---- growth rates
    for row, (m, name) in enumerate(((1.0, "fuselage as published"), (10.0, "fuselage ten times as heavy"))):
        bx = fig.add_subplot(g[row, 1])
        f = w.straight
        for c, colour, text in ((flutter, INK, "torsion, no control"), (loop, ORANGE, "divergence mode, no control")):
            U0, w0 = maps.at_mass(c, m)[0]
            u, s = maps.both_ways(lambda v: f.follow(1j * w0, v, 1 / m), U0, 1405 if c is loop and m > 1 else 900, min(2400, maps.at_mass(ends, m, "root")[0][0]), 2.0)
            bx.plot(u, s.real, color=colour, lw=2.2, label=text)
        u = np.arange(900.0, 2401.0, 6.0)
        r = w.roots(u, m)
        r = np.where((np.abs(r.imag) < 45) & (r.real > -9) & (np.abs(r) > 1e-6), r.real, np.nan)
        bx.plot(np.repeat(u, r.shape[1]), r.ravel(), "o", ms=1.6, mew=0, color=LEAF, zorder=3)
        bx.plot([], [], color=LEAF, lw=2.4, label="all slow roots, with control")
        limit = control.limit(w, m)
        bx.axhline(0, color=INK, lw=0.9)
        bx.axvline(limit, color=LEAF, lw=1.2, ls="--")
        bx.annotate(f"limit {limit:.0f}", (limit, -5.4), (6, 0), textcoords="offset points", color=LEAF, fontweight="bold", va="center")
        for c, colour in ((flutter, INK), (loop, RUST)):
            v = maps.at_mass(c, m)[0][0]
            bx.annotate(f"{v:.0f}", (v, 0), (0, 13), textcoords="offset points", ha="center", color=colour, fontweight="bold", fontsize=9, path_effects=maps.HALO)
        bx.set(xlim=(900, 2400), ylim=(-6, 5), ylabel="growth rate [1/s]", title=name)
        if row:
            bx.set_xlabel("airspeed [ft/s]")
        else:
            bx.legend(loc="upper left")
        print(f"mass {m:g}: with control stable up to {limit:.0f} ft/s")
    save(fig, "bah_control")


def time_(_):
    """Answer to a gust, 1800 ft/s, fuselage ten times as heavy as published: flutter and dynamic divergence are both unstable without control."""
    with Pool(len(control.GUSTS)) as p:
        runs = p.map(control.simulate, control.GUSTS)
    fig, axs = plt.subplots(3, 2, figsize=(14.0, 8.6), layout="constrained", sharex="col")
    show = ((0, 0, INK, "without control"), (0, 1, LEAF, "with control"), (1, 2, LEAF, "gust 60 ft/s"), (1, 3, BLUE, "gust 80 ft/s"), (1, 4, ORANGE, "gust 100 ft/s: twist beyond 20 deg"))
    for col, i, colour, label in show:
        t, twist, heave, flap = runs[i]
        print(f"gust {control.GUSTS[i][2]:g} ft/s, {'with' if control.GUSTS[i][3].any() else 'no'} control: twist up to {abs(twist).max():.1f} deg, in the last half second {abs(twist[t > t[-1] - 0.5]).max():.3f}; flap up to {abs(flap).max():.1f} deg, fuselage {abs(heave).max():.0f} ft/s")
        for ax, y in zip(axs[:, col], (twist, heave, flap)):
            ax.plot(t, y, color=colour, lw=2.0, label=label)
    for ax in axs.flat:
        ax.axhline(0, color=GREY, lw=0.8, zorder=0)
    for ax, name in zip(axs[:, 0], ("twist at 79 % span [deg]", "vertical speed of\nthe fuselage [ft/s]", "flap angle [deg]")):
        ax.set_ylabel(name)
    axs[0, 0].set_title("small gust, 10 ft/s")
    axs[0, 1].set_title("large gusts, with control")
    axs[0, 1].set_ylim(-13, 16)
    axs[0, 0].set_ylim(-9, 9)
    axs[0, 0].legend(loc="lower left")
    axs[0, 1].legend(loc="upper right")
    for ax in axs[-1]:
        ax.set_xlabel("time [s]")
    save(fig, "bah_gust")
