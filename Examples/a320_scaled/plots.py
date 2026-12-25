"""Figures of the scaled A320neo-class wing.

    python plots.py                 # all of: planform reduction map tunnel hanging built speed soft convert compare rake check (need the results of coco_a320.m; check also data/nastran.json, see nastran_a320.m)
"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from a320 import CONDITIONS, SPAN, Aircraft, factors

HERE = pathlib.Path(__file__).resolve().parent
BLUE, ORANGE, INK, GREY, RUST, LEAF, VIOLET = "#2a78d6", "#eb6834", "#333333", "#9a9a9a", "#b8481a", "#0d7a53", "#6a3fb5"
STABLE, FLUTTER, REAL = "#e6f5ee", "#fbd9c8", "#e2d8f5"
HALO = [pe.withStroke(linewidth=3, foreground="w")]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False})
LAWS = dict(froude="iso-Froude", frequency="iso-frequency")
CRAFT = Aircraft()
K = {law: factors(law, aircraft=CRAFT) for law in LAWS}
RAKE = "wingtip rake $\\chi$ [deg]"


def save(fig, name):
    (HERE / "results").mkdir(exist_ok=True)
    fig.savefig(HERE / "results" / f"{name}.png", dpi=170)
    plt.close(fig)


def coco(name, kind, condition):
    from scipy.io import loadmat

    r = loadmat(HERE / "results" / f"{name}_{kind}_{condition}.mat", simplify_cells=True)
    return r


as_list = lambda v: [v] if isinstance(v, dict) else list(np.atleast_1d(v))


def flutter_curves(kind, condition):
    """Curves of Hopf points ``(rake, airspeed of the aircraft)``, one frequency [Hz] of the model per curve point where it was computed."""
    return [(np.atleast_1d(c["chi"]).astype(float), np.atleast_1d(c["V"]).astype(float), np.atleast_1d(c["omega"]).astype(float) / 2 / np.pi) for c in as_list(coco("map", kind, condition)["hopf"])]


def word(ax, text, xy, colour=INK, **kw):
    ax.text(*xy, text, color=colour, path_effects=HALO, zorder=9, **{**dict(ha="center", va="center"), **kw})


def twin(ax, law, limits):
    """Left axis: airspeed of the model; right axis: airspeed of the aircraft it stands for."""
    k = K[law]["speed"]
    ax.set(xlim=(-60, 60), ylim=[k * v for v in limits], xlabel=RAKE)
    r = ax.secondary_yaxis("right", functions=(lambda u: u / k, lambda v: k * v))
    r.spines["right"].set_visible(True)
    return r


# ---------------------------------------------------------------------- the model
def planform_():
    fig, axs = plt.subplots(1, 3, figsize=(15.0, 4.9), layout="constrained", width_ratios=(1.5, 1, 1))
    a, k, ax = CRAFT, K["froude"]["length"], axs[0]
    y0, y1 = a.y0 * k, a.y1 * k
    c0, ch, ct = (c * k for c in a.chord)
    axis = lambda y: np.where(y < y0, 0.0, a.slope * (y - y0))  # aft positive
    outline = lambda y, x, c: np.r_[np.c_[y, -(x - 0.3 * c)], np.c_[y, -(x + 0.7 * c)][::-1]]
    y = np.array([0, y0, y1])
    ax.add_patch(Polygon(outline(y, axis(y), np.array([c0, c0, ch])), fc="#eceae4", ec=INK, lw=1.2))
    ax.plot([0, y0, y1], -axis(np.array([0, y0, y1])), color="#8b86a0", lw=4)
    for chi, colour in ((-60, GREY), (-25, INK), (0, BLUE), (30, ORANGE), (60, GREY)):
        s, c = np.sin(np.radians(chi)), np.cos(np.radians(chi))
        dx, dy = k * (a.stick * s - a.shift), k * a.stick * c
        yt, xt = np.array([y1, y1 + dy]), axis(y1) + np.array([0, dx])
        ax.add_patch(Polygon(outline(yt, xt, np.array([ch, ct])), fc="none" if colour is GREY else colour, ec=colour, lw=1.1, alpha=1 if colour is GREY else 0.35, zorder=3))
        ax.plot(yt, -xt, color=colour, lw=1.4, zorder=4)
        ax.annotate(f"{chi:d}°", (yt[1], -xt[1]), (6, 0), textcoords="offset points", color=colour, fontweight="bold", va="center", path_effects=HALO)
    h = np.array([-0.35, 0.75]) * ch
    ax.plot(y1 - np.tan(np.radians(10)) * h, -(axis(y1) + h), color="#b40000", lw=2.2, zorder=5)
    ax.annotate("hinge, flare 10°", (y1, -(axis(y1) + 0.9 * ch)), (-62, -34), textcoords="offset points", color="#b40000", ha="center", arrowprops=dict(arrowstyle="-", color="#b40000", lw=0.8))
    for name, (m, X, _) in a.lumps.items():
        if name != "hinge":
            ye = (y0 + a.at[name] * (y1 - y0))
            ax.plot(ye, -(axis(ye) + X[0] * k), "o", color=LEAF, ms=7 + 5 * (name == "engine"), zorder=6)
            ax.annotate(f"{name}, {1e3 * m * K['froude']['mass']:.0f} g", (ye, -(axis(ye) + X[0] * k)), (9, 7), textcoords="offset points", color=LEAF, path_effects=HALO)
    ax.annotate("flow", (0.1, 0.47), (0.1, 0.62), ha="center", arrowprops=dict(arrowstyle="-|>", color=INK))
    ax.axvline(0, color=INK, lw=3)
    ax.set(aspect="equal", xlim=(-0.03, 1.33), ylim=(-0.22, 0.72), xlabel="span [m]", ylabel="[m]", title="tunnel model: 1.2 m semi-span at $\\chi=-25°$")
    x = np.linspace(0, 1, 200)
    for ax, name, title in ((axs[1], "EIx", "bending stiffness $EI$ [N m²]"), (axs[2], "GJ", "torsional stiffness $GJ$ [N m²]")):
        for law, colour in (("froude", ORANGE), ("frequency", BLUE)):
            v = np.array([a.beam[name](s) for s in x]) * K[law]["stiffness"]
            ax.semilogy(y0 + x * (y1 - y0), v, color=colour, lw=2.4)
            ax.annotate(LAWS[law], (y0 + 0.55 * (y1 - y0), v[110]), (4, 9), textcoords="offset points", color=RUST if colour is ORANGE else BLUE, fontweight="bold")
        ax.set(xlabel="span [m]", title=title)
    save(fig, "a320_model")


def reduction_():
    """Stiffness out of the Nastran deck: what the unit loads give, bay by bay, against the section data of the wing box, and the wingtip over the rake."""
    a, fig = CRAFT, plt.figure(figsize=(15.0, 5.2), layout="constrained")
    axs = fig.subplots(1, 3, width_ratios=(1.25, 1.0, 1.0))
    r, box = a.reduction[-25], Aircraft(stiffness="sections")
    d, X = r["raw"], r["X"]
    span, wing = -(X[1, 1:] + X[1, :-1]) / 2, slice(*r["ends"]["wing"])
    x = np.linspace(0, 1, 300)
    for name, key, colour, label in (("EIz", "EIchord", VIOLET, "chordwise bending"), ("EIx", "EIflap", ORANGE, "bending"), ("GJ", "GJ", BLUE, "torsion")):
        v = np.array(d[key]) / 1e6
        axs[0].semilogy(a.y0 + x * (a.y1 - a.y0), [box.beam[name](t) / 1e6 for t in x], color=colour, lw=1.6, zorder=3)
        axs[0].semilogy(span, v, "o", ms=5, mfc="w", mec=colour, mew=1.3, zorder=4)
        axs[1].plot(span[wing], 100 * (v[wing] / [box.beam[name](t) / 1e6 for t in (span[wing] - a.y0) / (a.y1 - a.y0)] - 1), "o-", color=colour, ms=4, lw=1.4, label=label)
    for text, y in (("chordwise bending $EI_z$", 3300.0), ("bending $EI_x$", 215.0), ("torsion $GJ$", 17.0)):
        word(axs[0], text, (10.2 if y > 100 else 7.6, y), INK, fontsize=9.5)
    axs[0].plot([], [], "o", mfc="w", mec=INK, mew=1.3, label="Nastran deck, six unit loads")
    axs[0].plot([], [], color=INK, lw=1.6, label="section data of the wing box")
    axs[0].axvline(a.y1, color=GREY, lw=1.0, ls="--")
    word(axs[0], "hinge", (a.y1, 5.5e3), GREY, fontsize=9)
    axs[0].legend(loc="lower left")
    axs[0].set(xlabel="span of the aircraft [m]", ylabel="stiffness of the aircraft [MN m²]", title="beam reduction, rake $-25°$")
    axs[1].set(xlabel="span of the aircraft [m]", ylabel="[%]", title="inner wing: deck against section data", ylim=(-1, 1))
    axs[1].legend(loc="upper center", ncols=3, fontsize=9)
    for chi, colour, at in ((-60, GREY, (5, -10)), (0, GREY, (4, 6)), (60, GREY, (-30, -14)), (-25, INK, (7, -4))):
        t = a.reduction[chi]
        i, j = t["ends"]["tip"]
        s = np.r_[0, np.cumsum(t["raw"]["L"][i:j])]
        s, v = (s[1:] + s[:-1]) / 2, np.array(t["raw"]["EIflap"][i:j]) / 1e6
        axs[2].semilogy(s, v, "o-", ms=4, lw=1.4, color=colour)
        axs[2].annotate(f"$\\chi={chi}°$", (s[-1], v[-1]), at, textcoords="offset points", color=INK, path_effects=HALO)
    axs[2].set(xlim=(0, 5.7), xlabel="along the axis of the wingtip [m]", title="wingtip: bending stiffness $EI_x$ [MN m²]")
    save(fig, "a320_reduction")


# ---------------------------------------------------------------------- rake and airspeed
LIMITS = dict(free=(80, 400), locked=(80, 400))


def fill(ax, kind, condition, k):
    """Regions of instability from the curves of COCO: inside of the flutter curves, above static divergence."""
    for chi, V, _ in flutter_curves(kind, condition):
        if abs(abs(chi[0]) - 60) < 1 and V[-1] > 400:  # leaves the map at the top: close it over the corner
            chi, V = np.r_[chi, chi[0]], np.r_[V, V[-1]]
        ax.fill(chi, k * V, color=FLUTTER, lw=0, zorder=1)
    d = coco("map", kind, condition)["divergence"]
    if isinstance(d, dict):
        o = np.argsort(d["chi"])
        ax.fill_between(np.asarray(d["chi"])[o], k * np.asarray(d["V"])[o], 1e3, color=REAL, lw=0, zorder=2)


def map_():
    """Both tunnel models without weight and lift: the flutter analysis of the paper, by COCO."""
    fig, axs = plt.subplots(2, 2, figsize=(14.6, 11.2), layout="constrained")
    for row, kind in zip(axs, ("free", "locked")):
        for ax, law in zip(row, LAWS):
            k, cond = K[law]["speed"], f"{law}_linear"
            fill(ax, kind, cond, k)
            for chi, V, f in flutter_curves(kind, cond):
                below = V < np.interp(chi, *zip(*sorted(zip(*(coco("map", kind, cond)["divergence"][q] for q in ("chi", "V"))))))
                ax.plot(chi, np.where(below, k * V, np.nan), color=ORANGE, lw=2.6, zorder=4)
            d = coco("map", kind, cond)["divergence"]
            ax.plot(d["chi"], k * np.asarray(d["V"]), color=VIOLET, lw=2.6, zorder=4)
            r = twin(ax, law, LIMITS[kind])
            ax.axvline(-25, color=GREY, lw=1.1, ls="--", zorder=2)
            ax.set_facecolor(STABLE)
            ax.grid(False)
            ax.set_title(f"{LAWS[law]} model, wingtip {'free to fold' if kind == 'free' else 'locked'}")
            ax.set_ylabel("tunnel airspeed [m/s]")
            r.set_ylabel("aircraft [m/s]")
            V = K[law]["speed"]
            word(ax, "static divergence", (0, 372 * V), VIOLET, fontsize=11)
            word(ax, "stable", (5, 230 * V) if kind == "free" else (0, 150 * V), LEAF, fontsize=13)
            word(ax, "rake = sweep", (-25, 88 * V), GREY, fontsize=8.5)
            if kind == "free":
                fs = K[law]["frequency"]
                word(ax, f"flutter, {1.1 * fs:.1f} Hz\n(folding + bending)", (-40, 178 * V), RUST, fontsize=10)
                word(ax, f"flutter, {2.4 * fs:.1f} Hz", (-37, 325 * V), RUST, fontsize=10)
    save(fig, "a320_map")


def tunnel_():
    """Free wingtip with weight and lift: which model shows the flutter of the aircraft in a real tunnel?"""
    fig, axs = plt.subplots(1, 3, figsize=(16.4, 6.0), layout="constrained", sharey=True)
    cases = (("flight", "weight as in flight:\niso-Froude, horizontal, 9.81 m/s²;\niso-frequency only with 0.52 m/s²"), ("hanging", "hanging in the tunnel, 9.81 m/s²:\niso-Froude"), ("hanging", "hanging in the tunnel, 9.81 m/s²:\niso-frequency"))
    for i, (ax, (mount, title)) in enumerate(zip(axs, cases)):
        for chi, V, f in flutter_curves("free", "froude_linear"):
            ax.plot(chi, V, color=GREY, lw=1.4, ls="--", zorder=2)
        for law, colour, w in ((("froude", ORANGE, 4.6), ("frequency", BLUE, 1.7)) if i == 0 else ((("froude", ORANGE, 2.8),) if i == 1 else (("frequency", BLUE, 2.8),))):
            for chi, V, f in flutter_curves("free", f"{law}_{mount}"):
                ax.plot(chi, V, color=colour, lw=w, zorder=4 if colour is ORANGE else 5)
        ax.set(xlim=(-60, 60), ylim=(80, 400), xlabel=RAKE, title=title)
        ax.axvline(-25, color=GREY, lw=0.8, ls=":")
    axs[0].set_ylabel("airspeed of the aircraft [m/s]")
    axs[0].plot([], [], color=ORANGE, lw=4.6, label="iso-Froude model")
    axs[0].plot([], [], color=BLUE, lw=1.7, label="iso-frequency model")
    axs[0].plot([], [], color=GREY, lw=1.4, ls="--", label="without weight and lift")
    axs[0].legend(loc="upper right")
    for ax in axs:
        ax.axhspan(335 if ax is axs[2] else 300, 400, color="#f4f4f4", lw=0, zorder=0)
        word(ax, "not computed with load", (28, 390), GREY, fontsize=9)
    word(axs[1], "flutter as in flight,\nother rake angles", (-38, 160), RUST, fontsize=10)
    word(axs[2], "no flutter below 257 m/s:\nthe hanging wingtip is held\nby its weight", (0, 180), BLUE, fontsize=11)
    save(fig, "a320_tunnel")


def hanging_():
    """Wings that hang from the tunnel roof, real gravity, tunnel speed: wingtip free and locked."""
    fig, axs = plt.subplots(1, 3, figsize=(16.4, 6.2), layout="constrained")
    cases = (("froude", "froude_hanging", SPAN, "iso-Froude, semi-span 1.2 m", 85), ("frequency", "frequency_hanging", SPAN, "iso-frequency, semi-span 1.2 m", 23), ("frequency", "frequency_hanging_13", 1.3, "iso-frequency, semi-span 1.3 m", 23))
    for ax, (law, cond, span, title, top) in zip(axs, cases):
        k = factors(law, span=span, aircraft=CRAFT)["speed"]
        for chi, V, _ in flutter_curves("free", "froude_linear"):
            ax.plot(chi, k * V, color=GREY, lw=1.4, ls="--", zorder=2)
        d = coco("map", "locked", "froude_linear")["divergence"]
        ax.plot(d["chi"], k * np.asarray(d["V"]), color=VIOLET, lw=1.4, ls="--", zorder=2)
        for chi, V, _ in flutter_curves("free", cond):
            ax.plot(chi, k * V, color=ORANGE, lw=2.8, zorder=4)
        for chi, V, _ in flutter_curves("locked", cond) if law == "frequency" else ():  # iso-Froude: above 70 m/s, where the wing is bent by half its length
            ax.plot(chi, k * V, color=VIOLET, lw=2.8, zorder=3)
        ax.set(xlim=(-60, 60), ylim=(0, top), xlabel=RAKE, title=title)
        ax.axvline(-25, color=GREY, lw=0.8, ls=":")
    axs[0].set_ylabel("tunnel airspeed [m/s]")
    word(axs[0], "folding flutter,\n5 Hz", (-45, 37.5), RUST, fontsize=10.5)
    word(axs[0], "no folding flutter", (10, 33), LEAF, fontsize=11)
    word(axs[0], "wingtip locked: bends quickly\nfrom about 45 m/s at $-25°$", (17, 47), VIOLET, fontsize=9.5)
    for ax, y in zip(axs[1:], (13.7, 14.6)):
        word(ax, "no folding flutter\nat any rake", (0, 7), LEAF, fontsize=11)
        word(ax, f"flutter only from {y} m/s", (32, y - 0.6), RUST, fontsize=10)
    axs[0].plot([], [], color=ORANGE, lw=2.8, label="wingtip free, hanging: flutter")
    axs[0].plot([], [], color=VIOLET, lw=2.8, label="wingtip locked, hanging: first instability")
    axs[0].plot([], [], color=GREY, lw=1.4, ls="--", label="free, without weight: flutter")
    axs[0].plot([], [], color=VIOLET, lw=1.4, ls="--", label="locked, without weight: divergence")
    axs[0].legend(loc="lower left", fontsize=9)
    save(fig, "a320_hanging")


def built_(wing="froude13", name="built_map", low=20, note="folding flutter,\n5 Hz", span=1.3, spots=((-46, 38.5), (-40, 40))):
    """The wing to be built (built_wing.py): flutter and divergence over rake and tunnel speed."""
    k = factors("froude", span=span, aircraft=CRAFT)["speed"]
    fig, axs = plt.subplots(1, 3, figsize=(16.4, 6.0), layout="constrained", sharey=True)
    d = coco("map", "locked", f"{wing}_linear")["divergence"]
    for ax, cond, title in zip(axs[:2], (f"{wing}_hanging", f"{wing}_horizontal"), ("wingtip free, wing hanging", "wingtip free, wing horizontal")):
        ax.set_facecolor(STABLE)
        ax.grid(False)
        across = []
        for chi, V, _ in flutter_curves("free", cond):
            if k * V.min() > low + 45.5:  # above: very large deflections
                continue
            left, right = (abs(chi[e] + 60) < 1 for e in (0, -1)), (abs(chi[e] - 60) < 1 for e in (0, -1))
            left, right = list(left), list(right)
            if any(left) and any(right):  # from side to side: the wing is unstable between two of these
                o = np.argsort(chi)
                across.append(np.interp(np.linspace(-60, 60, 200), chi[o], k * V[o]))
            else:
                x, y = chi, k * V
                if sum(left) + sum(right) == 1:  # leaves the map at the top
                    e = -60 if any(left) else 60
                    x, y = np.r_[x, x[-1], e] if (left[0] or right[0]) else np.r_[e, x[0], x], np.r_[y, 99, 99] if (left[0] or right[0]) else np.r_[99, 99, y]
                ax.fill(x, y, color=FLUTTER, lw=0, zorder=1)
            ax.plot(chi, k * V, color=ORANGE, lw=2.8, zorder=4)
        across.sort(key=lambda y: y.mean())
        for a, b in zip(across[::2], across[1::2]):
            ax.fill_between(np.linspace(-60, 60, 200), a, b, color=FLUTTER, lw=0, zorder=1)
        ax.set_title(title)
        for r in (-40, -25, 10, 45):
            ax.axvline(r, color=GREY, lw=0.8, ls=":", zorder=2)
    axs[2].set_facecolor(STABLE)
    axs[2].grid(False)
    o = np.argsort(d["chi"])
    axs[2].fill_between(np.asarray(d["chi"])[o], np.asarray(d["U"])[o], 100, color=REAL, lw=0)
    axs[2].plot(d["chi"], d["U"], color=VIOLET, lw=2.8)
    axs[2].set_title("wingtip locked, without weight and incidence")
    word(axs[2], "static divergence", (-24, low + 41), VIOLET, fontsize=12)
    for ax in axs:
        ax.set(xlim=(-60, 60), ylim=(low, low + 46), xlabel=RAKE)
    axs[0].set_ylabel("tunnel airspeed [m/s]")
    word(axs[0], note, spots[0], RUST, fontsize=11)
    word(axs[1], note, spots[1], RUST, fontsize=11)
    ax.axhline(50, color=INK, lw=1.0, ls="--")
    for ax in axs[:2]:
        ax.axhline(50, color=INK, lw=1.0, ls="--")
    word(ax, "top speed of the tunnel", (30, 48.8), INK, fontsize=8.5)
    save(fig, name)


def speed_(wing="froude13", name="built_speed", limits=(16, 60)):
    """The wing to be built: fold angle and deflection over the tunnel speed, with limit cycles."""
    k = factors("froude", span=1.3, aircraft=CRAFT)["speed"]
    fig, axs = plt.subplots(2, 3, figsize=(16.4, 9.4), layout="constrained", sharex=True)
    colours = {-40: ORANGE, -25: BLUE, 10: LEAF, 45: VIOLET}
    L = 1e3 * CRAFT.L * K["froude"]["length"] * 1.3 / SPAN  # bend is given in lengths of the inner wing
    for col, (kind, cond, title) in enumerate((("free", f"{wing}_hanging", "wingtip free, hanging"), ("free", f"{wing}_horizontal", "wingtip free, horizontal"), ("locked", None, "wingtip locked"))):
        for c, ls in ((cond, "-"),) if cond else ((f"{wing}_hanging", "-"), (f"{wing}_horizontal", "--")):
            for r in as_list(coco("sweep", kind, c)["out"]):
                chi = int(round(float(r["chi"])))
                if kind == "locked" and chi not in (-25, 10):
                    continue
                U, un = k * np.asarray(r["V"], float), np.asarray(r["unstable"], float)
                for ax, v in ((axs[0, col], np.asarray(r["fold"], float)), (axs[1, col], L * np.asarray(r["bend"], float))):
                    if kind == "locked" and ax is axs[0, col]:
                        continue
                    if kind == "locked":
                        ax.plot(U, v, color=colours[chi], lw=2.6, ls=ls, label=f"rake {chi}°, {'hanging' if ls == '-' else 'horizontal'}")
                        continue
                    ax.plot(U, v, color=colours[chi], lw=1.4, ls=":")
                    ends = np.r_[U.min(), np.sort(k * np.atleast_1d(r["hopf"]).astype(float)), U.max()]
                    for a, b in zip(ends[:-1], ends[1:]):
                        if b > a and np.interp((a + b) / 2, U, un) < 0.5:
                            x = np.linspace(a, b, 40)
                            ax.plot(x, np.interp(x, U, v), color=colours[chi], lw=2.6, label=f"rake {chi}°" if a == U.min() and ax is axs[0, col] else None)
                    for q in as_list(r["cycles"]) if np.size(r["cycles"]) else []:
                        if np.size(q["V"]) > 2:
                            for side in np.atleast_2d(q["fold"] if ax is axs[0, col] else L * np.atleast_2d(q["bend"])):
                                ax.plot(k * np.atleast_1d(q["V"]), side, color=colours[chi], lw=1.2)
        axs[0, col].set_title(title)
        axs[1, col].set(xlabel="tunnel airspeed [m/s]", xlim=limits)
    axs[0, 0].set_ylabel("fold angle [deg]")
    axs[1, 0].set_ylabel("height of the hinge above the wing root [mm]")
    axs[0, 2].axis("off")
    axs[0, 2].text(0.02, 0.9, "thick: stable steady state\ndotted: unstable\nthin: largest and smallest value\nduring flutter (limit cycle)\n\nroot incidence 4°, with weight", transform=axs[0, 2].transAxes, va="top", color=INK, fontsize=11)
    axs[0, 0].legend(loc="upper left")
    axs[0, 1].legend(loc="upper left")
    axs[1, 2].legend(loc="upper left")
    save(fig, name)


def convert_():
    """All bars 7 % slimmer, flare of the aircraft, 1.2 m (built_wing.CONVERT)."""
    soft_("soft12", "convert", 1.2, ((-43, 30), (-35, 33)))


def soft_(wing="soft13", name="soft", span=1.3, spots=((-45, 24.5), (0, 24.8))):
    """Bar 16 % slimmer, flare 15 deg (built_wing.SOFT): map, and hanging over the speed."""
    built_(wing, f"{name}_map", low=8, note="folding flutter", span=span, spots=spots)
    k, L = factors("froude", span=span, aircraft=CRAFT)["speed"], 1e3 * CRAFT.L * K["froude"]["length"] * span / SPAN
    fig, axs = plt.subplots(1, 2, figsize=(14.0, 5.6), layout="constrained")
    colours = {-40: ORANGE, -25: BLUE, 10: LEAF, 45: VIOLET}
    for ax, kind, key, scale in ((axs[0], "free", "fold", 1.0), (axs[1], "locked", "bend", L)):
        for r in as_list(coco("sweep", kind, f"{wing}_hanging")["out"]):
            chi, U, v, un = int(round(float(r["chi"]))), k * np.asarray(r["V"], float), scale * np.asarray(r[key], float), np.asarray(r["unstable"], float)
            ax.plot(U, v, color=colours[chi], lw=1.4, ls=":")
            hopf = np.sort(k * np.atleast_1d(r["hopf"]).astype(float)) if np.size(r["hopf"]) else np.array([])
            ends = np.r_[U[0], hopf, U[-1]]
            for a, b in zip(ends[:-1], ends[1:]):
                if b > a and np.interp((a + b) / 2, U, un) < 0.5:
                    x = np.linspace(a, b, 40)
                    ax.plot(x, np.interp(x, U, v), color=colours[chi], lw=2.6, label=f"rake {chi}°" if a == U[0] else None)
            for q in as_list(r["cycles"]) if np.size(r["cycles"]) else []:
                if np.size(q["V"]) > 2 and kind == "free":
                    for side in np.atleast_2d(q["fold"]):
                        ax.plot(k * np.atleast_1d(q["V"]), side, color=colours[chi], lw=1.2)
        ax.axvline(50, color=INK, lw=1.0, ls="--")
        ax.set(xlabel="tunnel airspeed [m/s]", xlim=(14, 51))
        ax.legend(loc="upper left")
    axs[0].set(title="wingtip free, hanging", ylabel="fold angle [deg]")
    axs[1].set(title="wingtip locked, hanging", ylabel="height of the hinge above the wing root [mm]")
    save(fig, f"{name}_speed")


def compare_():
    """Flutter regions of the 1.2 m iso-Froude model over those of the full-size aircraft, both computed with COCO: tunnel speed on the left axis, aircraft speed on the right one."""
    k = K["froude"]["speed"]
    fig, axs = plt.subplots(1, 3, figsize=(17.0, 6.8), layout="constrained")
    cases = (("free", "full_flight", "froude12_hanging", "wingtip free, model hanging"), ("free", "full_flight", "froude12_horizontal", "wingtip free, model horizontal"), ("locked", "full_linear", "froude12_linear", "wingtip locked, without weight"))
    top = 60.0
    for ax, (kind, full, model, title) in zip(axs, cases):
        ax.set(xlim=(-60, 60), ylim=(20, top), xlabel=RAKE, title=title)
        ax.set_ylabel("model: tunnel airspeed [m/s]", color=RUST)
        ax.tick_params(axis="y", colors=RUST)
        r = ax.secondary_yaxis("right", functions=(lambda u: u / k, lambda v: k * v))
        r.set_ylabel("aircraft: airspeed at 31 000 ft [m/s]", color=INK)
        r.spines["right"].set_visible(True)
        if kind == "locked":
            for cond, colour, w, ls in ((full, INK, 5.0, "-"), (model, ORANGE, 2.2, "-")):
                d = coco("map", "locked", cond)["divergence"]
                o = np.argsort(d["chi"])
                f = 1.0 if cond.startswith("froude") else k
                ax.plot(np.asarray(d["chi"])[o], f * np.asarray(d["U"])[o], color=colour, lw=w, ls=ls, zorder=4 if w > 3 else 5, alpha=0.45 if w > 3 else 1)
            word(ax, "static divergence", (-30, 56.5), INK, fontsize=11)
        else:
            for cond, colour, fc, w, z in ((full, INK, "#d9d9d9", 5.0, 2), (model, ORANGE, FLUTTER, 2.6, 4)):
                for chi, V, _ in flutter_curves("free", cond):
                    if k * V.min() > top:
                        continue
                    closed = abs(abs(chi[0]) - 60) < 1 and abs(chi[0] - chi[-1]) < 1
                    ax.plot(chi, k * V, color=colour, lw=w, zorder=z + 1, alpha=0.45 if w > 3 else 1)
                    if closed:
                        ax.fill(chi, k * V, color=fc, lw=0, zorder=z - 1, alpha=0.75)
        ax.axhline(50, color=INK, lw=1.0, ls="--", zorder=6)
        ax.text(58, 50.4, "top speed of the tunnel", ha="right", va="bottom", fontsize=8.5, color=INK, zorder=9, path_effects=HALO)
        for q in (-40, -25, 10, 45):
            ax.axvline(q, color=GREY, lw=0.7, ls=":", zorder=1)
    axs[0].plot([], [], color=INK, lw=5.0, alpha=0.45, label="A320, full size, in flight (right axis)")
    axs[0].plot([], [], color=ORANGE, lw=2.6, label="1.2 m iso-Froude model (left axis)")
    axs[0].legend(loc="lower center", ncols=1)
    word(axs[0], "folding flutter", (-46, 34.5), RUST, fontsize=10.5)
    word(axs[0], "aircraft only", (-14, 38.2), INK, fontsize=9.5)
    save(fig, "compare")


def rake_():
    """One-parameter continuation in the rake at fixed airspeeds, weight as in flight, with limit cycles."""
    fig, axs = plt.subplots(2, 2, figsize=(14.6, 9.6), layout="constrained", sharex=True, sharey="row")
    for col, law in zip(axs.T, LAWS):
        cond = f"{law}_flight"
        for r, colour in zip(as_list(coco("rake", "free", cond)["out"]), (ORANGE, BLUE, LEAF)):
            chi, fold, bend, un = (np.asarray(r[k], float) for k in ("rake", "fold", "bend", "unstable"))
            for ax, v in ((col[0], fold), (col[1], 100 * bend)):
                ax.plot(chi, v, color=colour, lw=1.6, ls=":")
                ends = np.r_[-60, np.sort(np.atleast_1d(r["chi"])), 60]
                for a, b in zip(ends[:-1], ends[1:]):  # stable between two Hopf points
                    if np.interp((a + b) / 2, chi, un) < 0.5:
                        x = np.linspace(a, b, 60)
                        ax.plot(x, np.interp(x, chi, v), color=colour, lw=2.8)
                for c in np.atleast_1d(r["chi"]):
                    ax.plot(c, np.interp(c, chi, v), "o", ms=7, mfc="w", mec=colour, mew=1.8, zorder=6)
            col[0].plot([], [], color=colour, lw=2.6, label=f"{r['speed']:.1f} m/s (aircraft {r['V']:.0f})")
        for c in as_list(coco("cycles", "free", cond)["out"]):
            if np.size(c["chi"]) > 1:
                colour = {140: ORANGE, 160: BLUE, 220: LEAF}[int(round(float(c["V"])))]
                gone = np.ptp(np.atleast_2d(c["fold"]), axis=0) < 0.2  # the cycle has shrunk into the steady state: end of the branch
                last = next((i for i in range(2, gone.size) if gone[i]), gone.size)
                for ax, v in ((col[0], np.atleast_2d(c["fold"])), (col[1], 100 * np.atleast_2d(c["bend"]))):
                    for side in v:
                        ax.plot(np.atleast_1d(c["chi"])[:last], side[:last], color=colour, lw=1.1, alpha=0.9)
        col[0].set_title(f"{LAWS[law]} model")
        col[0].legend(loc="lower right", title="tunnel airspeed")
        col[1].set(xlabel=RAKE, xlim=(-60, 60))
    axs[0, 0].set_ylabel("fold angle [deg]")
    axs[1, 0].set_ylabel("deflection of the hinge [% of the inner wing]")
    save(fig, "a320_rake")


# ---------------------------------------------------------------------- against Nastran
def check_():
    """Aircraft at Mach 0: moyra and doublet lattice with three splines; and what the spline changes in Fig. 13 of the paper."""
    ref = json.loads((HERE / "data" / "nastran.json").read_text())
    fig, axs = plt.subplots(2, 2, figsize=(14.6, 10.6), layout="constrained", sharex=True)
    tables = {(t["spline"], t["mach"]): t["rows"] for t in ref}
    for (ax, bx), kind in zip(axs, ("free", "locked")):
        for chi, V, f in flutter_curves(kind, "froude_linear"):
            ax.plot(chi, V, color=ORANGE, lw=2.6)
        d = coco("map", kind, "froude_linear")["divergence"]
        ax.plot(d["chi"], d["V"], color=VIOLET, lw=2.6)
        for key, mark, ms, face in ((("plate", 0.0), "s", 6.5, None), (("surface6", 0.0), "x", 7, None)):
            for r in tables.get(key, ()):
                if r["locked"] == (kind == "locked"):
                    for v, f, s in r["events"]:
                        if v < (430 if f == 0 else 345):
                            ax.plot(r["rake"], v, mark, ms=ms, mec=VIOLET if f == 0 else RUST, mfc="w" if mark == "s" else None, mew=1.7, zorder=6, alpha=1 if mark == "s" else 0.75)
        ax.set(ylim=(80, 480), xlim=(-62, 62), ylabel="airspeed of the aircraft [m/s]", title=f"wingtip {'free' if kind == 'free' else 'locked'}, Mach 0")
        for key, colour, label in ((("surface6", 0.78), GREY, "SPLINE6, as in the paper"), (("plate", 0.78), INK, "plate spline (SPLINE4, IPS)")):
            rows = sorted((r for r in tables.get(key, ()) if r["locked"] == (kind == "locked")), key=lambda r: r["rake"])
            x = [r["rake"] for r in rows]
            for what, ls in (("flutter", "--"), ("divergence", "-")):
                y = [next((v for v, f, s in r["events"] if s > 0 and (f == 0) == (what == "divergence") and v < 430), np.nan) for r in rows]
                if what == "flutter":
                    y = [v if v < 300 else np.nan for v in y]
                if np.isfinite(y).any() and not (kind == "locked" and what == "flutter"):
                    bx.plot(x, y, color=colour, ls=ls, lw=2.2, marker="o", ms=4, label=f"{label}: {what}")
        bx.set(ylim=(80, 480), title=f"wingtip {'free' if kind == 'free' else 'locked'}, Mach 0.78: the same deck, two splines")
        bx.legend(loc="lower right" if kind == "locked" else "upper left", ncols=2 if kind == "free" else 1, fontsize=9)
    ax = axs[0, 0]
    ax.plot([], [], color=ORANGE, lw=2.6, label="moyra (COCO): flutter")
    ax.plot([], [], color=VIOLET, lw=2.6, label="moyra (COCO): static divergence")
    ax.plot([], [], "s", mfc="w", mec=INK, mew=1.7, label="Nastran, plate spline")
    ax.plot([], [], "x", mec=INK, mew=1.7, label="Nastran, SPLINE6")
    ax.legend(loc="upper left", ncols=2, fontsize=9)
    for ax in axs[1]:
        ax.set(xlabel=RAKE, xlim=(-62, 62))
    save(fig, "a320_check")


if __name__ == "__main__":
    for step in sys.argv[1:] or ["planform", "reduction", "map", "tunnel", "hanging", "built", "speed", "soft", "convert", "compare", "rake", "check"]:
        dict(planform=planform_, reduction=reduction_, map=map_, tunnel=tunnel_, hanging=hanging_, built=built_, speed=speed_, soft=soft_, convert=convert_, compare=compare_, rake=rake_, check=check_)[step]()
