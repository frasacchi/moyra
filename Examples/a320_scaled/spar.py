"""Dimensions of the tunnel models: chord and thickness of the wing, and a solid aluminium bar as spar that has the bending and torsional stiffness both scalings demand.

    python spar.py                  # table for both models
    python spar.py panels           # mass allowance of every panel, room for the screws
    python spar.py tipmass          # rake angles without folding flutter if the wingtip is too light or too heavy
    python spar.py plot             # sections to scale
    python spar.py check            # what the bar cannot match (chordwise stiffness; one wingtip spar for all rakes): flutter and divergence with it, and the stress in the wing

The spar lies at 30 % of the chord.  A rectangle of width b (along the chord) and height h has two dimensions, so it can match two stiffnesses, EI and GJ.
"""
import sys

import numpy as np
from scipy.optimize import brentq

from a320 import AOA, SPAN, Aircraft, Wing, events, factors, gauss_points

E, G, RHO = 70e9, 26.3e9, 2700.0  # aluminium
THICKNESS = (0.1354, 0.1119, 0.1054)  # thickness ratio of the aerofoil of the aircraft at root, hinge and tip (AeroStations of its wings)


def torsion(b, h):
    """Torsion constant of a rectangle (Saint-Venant series)."""
    b, h = min(b, h), max(b, h)
    n = np.arange(1, 40, 2)
    return h * b**3 * (1 / 3 - 64 * b / np.pi**5 / h * np.sum(np.tanh(n * np.pi * h / 2 / b) / n**5))


def bar(EI, GJ):
    """Width and height [m] of the rectangle with this bending and torsional stiffness."""
    ratio = lambda q: E * q**3 / 12 / (G * torsion(1.0, q)) - EI / GJ  # q = h / b
    q = brentq(ratio, 0.05, 20)
    b = (12 * EI / E / q**3) ** 0.25
    return b, q * b


def stations(a, law, rake=-25):
    """Rows ``(place, distance from the plane of symmetry, chord, thickness, EI, GJ, EIz, mass per length)`` of the model."""
    f, tip, rows = factors(law, aircraft=a), a.reduction[rake]["tip"], []
    k, S, m = f["length"], f["stiffness"], f["mass"] / f["length"]
    c = np.array(a.chord) * k
    for x in (0, 0.25, 0.5, 0.75, 1.0):
        rows.append((f"wing {100 * x:.0f} %", k * (a.y0 + x * (a.y1 - a.y0)), c[0] + x * (c[1] - c[0]), THICKNESS[0] + x * (THICKNESS[1] - THICKNESS[0]), *(S * a.beam[n](x) for n in ("EIx", "GJ", "EIz")), m * a.rho_w(min(max(x, 0.01), 0.99))))
    for x in (0, 0.5, 1.0):
        rows.append((f"tip {100 * x:.0f} %", k * (a.y1 + x * a.stick * np.cos(np.radians(rake))), c[1] + x * (c[2] - c[1]), THICKNESS[1] + x * (THICKNESS[2] - THICKNESS[1]), *(S * tip[n](x) for n in ("EIx", "GJ", "EIz")), m * a.m_tip / a.stick))
    return rows


def table(a):
    k = SPAN / a.semispan
    print(f"scale 1:{1 / k:.2f}; wing root at {1e3 * k * a.y0:.0f} mm, hinge at {1e3 * k * a.y1:.0f} mm, tip at 1200 mm from the plane of symmetry; spar of the wing {1e3 * k * a.L:.0f} mm, of the wingtip {1e3 * k * a.stick:.0f} mm long")
    for law in ("froude", "frequency"):
        print(f"\niso-{law}\n{'':12s}{'y':>6s}{'chord':>8s}{'thick':>7s}{'EI':>9s}{'GJ':>9s}{'EIz':>9s}{'b':>7s}{'h':>7s}{'EIz bar/demanded':>18s}{'spar':>8s}{'budget [kg/m]':>14s}")
        for name, y, c, t, EI, GJ, EIz, m in stations(a, law):
            b, h = bar(EI, GJ)
            print(f"{name:12s}{1e3 * y:6.0f}{1e3 * c:8.1f}{1e3 * c * t:7.1f}{EI:9.3g}{GJ:9.3g}{EIz:9.3g}{1e3 * b:7.2f}{1e3 * h:7.2f}{E * h * b**3 / 12 / EIz:18.3f}{RHO * b * h:8.3f}{m:14.2f}")


        f, x = factors(law, aircraft=a), (np.arange(200) + 0.5) / 200
        S, k_ = f["stiffness"], f["length"]
        area = lambda beam: np.mean([np.prod(bar(S * beam["EIx"](t), S * beam["GJ"](t))) for t in x])
        inner = np.mean([a.rho_w(t) for t in x]) * a.L * f["mass"]
        print(f"spar of the wing {RHO * area(a.beam) * k_ * a.L:.3f} kg of {inner:.2f} kg spread along the wing; spar of the wingtip {1e3 * RHO * area(a.reduction[-25]['tip']) * k_ * a.stick:.0f} g of {1e3 * a.m_tip * f['mass']:.0f} g; "
              + ", ".join(f"{n} {v[0] * f['mass']:.2f} kg" for n, v in a.lumps.items()))
        b, h = bar(a.connector["k_roll"] * a.y0 * S, a.connector["k_pitch"] * a.y0 * S)
        print(f"straight piece from the plane of symmetry to the wing root: b {1e3 * b:.2f}, h {1e3 * h:.2f} mm")


STRAIGHT = (11.6e-3, 3.7e-3, 18.6e-3, 7.2e-3)  # bar that is easy to make, iso-Froude: width at root and hinge, height at root and hinge, straight in between
TIP_BAR = 3e-3, 6e-3  # stock bar on edge as spar of the wingtip: width, height
PAD = 28e-3, 10e-3, 5e-3  # block milled on the spar in the middle of every panel: along the chord, along the spar, height [m]
SCREW = 9e-3  # distance of both M3 screws from the axis of the spar [m]
PRINTED = 6.1  # mass of the printed panels of the last tunnel wing (build_ffwt_nst.m) per planform area, without ballast [kg/m^2]


def panels(a, law="froude", n_wing=8, n_tip=2):
    """Panels of equal span, each held by one pad: dictionaries with lengths in m and masses in kg.  ``allowed``: what is left for the panel with its ballast after spar, pad and two screws of 1 g;
    ``bare``: the same without ballast, if the centre of mass of the bare panel is at 40 % of the chord and a rod at 5 % moves it to the spar at 30 %."""
    f, out = factors(law, aircraft=a), []
    k, S, m, c = f["length"], f["stiffness"], f["mass"] / f["length"], np.array(a.chord) * f["length"]
    x, w = gauss_points(a.tip_prop.shape[2])
    tip = a.tip_prop[-1, 0] * a.m_tip / a.stick / (w @ a.tip_prop[-1, 0])
    parts = (("wing", n_wing, k * a.L, k * a.y0, k * a.y1, c[:2], THICKNESS[:2], lambda q: a.rho_w(np.clip(q, 0.003, 0.997)), a.beam),
             ("tip", n_tip, k * a.stick, k * a.y1, SPAN, c[1:], THICKNESS[1:], lambda q: np.interp(q, x, tip), a.reduction[-25]["tip"]))
    for name, n, L, y0, y1, c, t, rho, beam in parts:
        for j in range(n):
            q, mid = (j + (np.arange(60) + 0.5) / 60) / n, (j + 0.5) / n
            p = dict(name=f"{name} {j + 1}", y=(y0 + (y1 - y0) * j / n, y0 + (y1 - y0) * (j + 1) / n), chord=c[0] + mid * (c[1] - c[0]), ratio=t[0] + mid * (t[1] - t[0]))
            p["bar"] = bar(S * beam["EIx"](mid), S * beam["GJ"](mid))
            p["demanded"] = m * L / n * np.mean([rho(v) for v in q])
            p["spar"] = RHO * L / n * np.mean([np.prod(bar(S * beam["EIx"](v), S * beam["GJ"](v))) for v in q])
            p["allowed"] = p["demanded"] - p["spar"] - RHO * (PAD[0] - p["bar"][0]) * PAD[1] * PAD[2] - 2e-3
            p["bare"] = p["allowed"] / (1 + (0.40 - 0.30) / (0.30 - 0.05))
            p["printed"] = PRINTED * p["chord"] * (p["y"][1] - p["y"][0])
            X, Y = aerofoil(p["ratio"])
            p["room"] = min(2 * p["chord"] * np.interp(0.3 + s * SCREW * np.cos(a.sweep) / p["chord"], X[:80], Y[:80]) for s in (-1, 1))
            out.append(p)
    return out


def straight(x):
    """Width and height of the straight-tapered bar at the fraction ``x`` of the wing."""
    b0, b1, h0, h1 = STRAIGHT
    return b0 + x * (b1 - b0), h0 + x * (h1 - h0)


def with_straight(w):
    """The model that can be built from simple parts: straight-tapered bar in the wing, stock bar in the wingtip for all rakes (iso-Froude)."""
    S, rake = factors("froude", aircraft=w.aircraft)["stiffness"], w.aircraft.rake
    stiff = lambda b, h: (E * b * h**3 / 12 / S, G * torsion(b, h) / S, E * h * b**3 / 12 / S)
    w.ae.system.set_distribution("wing_R", **{n: (lambda x, i=i: stiff(*straight(x))[i]) for i, n in enumerate(("EIx", "GJ", "EIz"))})
    w.values.update({n: np.array(getattr(w.ae.p, n).value, float) for n in ("EIx_w", "GJ_w", "EIz_w")})
    w.values.update({n: np.array(v) for n, v in zip(("EIx_f", "GJ_f", "EIz_f"), stiff(*TIP_BAR))})

    def fixed(xp, chi, L_w):
        out = rake(xp, chi, L_w)
        return {**out, **{f"dist_{n}_f": [1.0] * len(out[f"dist_{n}_f"]) for n in ("EIx", "EIz", "GJ")}}

    w.ae.system.links["rake"] = fixed, ("L_w",)
    return w


def with_bar(w):
    """Chordwise stiffness of the bar instead of that of the aircraft (full scale: the ratio of the stiffnesses is the same at every scale)."""
    a, S = w.aircraft, factors("froude", aircraft=w.aircraft)["stiffness"]

    def chordwise(EI, GJ):
        b, h = bar(S * EI, S * GJ)
        return EI * (b / h) ** 2

    w.ae.system.set_distribution("wing_R", EIz=lambda x: chordwise(a.beam["EIx"](x), a.beam["GJ"](x)))
    w.values["EIz_w"] = np.array(w.ae.p.EIz_w.value, float)
    tip = a.reduction[-25]["tip"]
    w.values["EIz_f"] = w.values["EIz_f"] * chordwise(tip["EIx"](0.3), tip["GJ"](0.3)) / tip["EIz"](0.3)
    return w


def one_tip(w, stiffer=1.0):
    """Wingtip spar of the rake -25 deg for all rakes, ``stiffer`` times as stiff."""
    rake, near = w.aircraft.rake, w.aircraft.rake(np, -25.0, w.aircraft.L)

    def fixed(xp, chi, L_w):
        out = rake(xp, chi, L_w)
        return {**out, **{f"dist_{n}_f": [stiffer * float(v) for v in near[f"dist_{n}_f"]] for n in ("EIx", "EIz", "GJ")}}

    w.ae.system.links["rake"] = fixed, ("L_w",)
    return w


def _case(args):
    kind, change = args
    w = Wing(kind == "locked")
    w = dict(aircraft=lambda w: w, bar=with_bar, tip=one_tip, stiff_tip=lambda w: one_tip(w, 10.0), all=lambda w: one_tip(with_bar(w)), simple=with_straight)[change](w)
    U, rows = np.arange(18.0, 92.0, 0.2), []
    for rake in (-60, -25, 0, 30, 60):
        ev = events(U, w.set("froude", rake=float(rake)).roots(U))
        rows.append((rake, next((u for u, f, s in ev if f > 0.1 and s > 0), np.nan), next((u for u, f, s in ev if f < 1e-3 and s > 0), np.nan)))
    loaded = []
    if change in ("aircraft", "all", "simple") and kind == "free":  # flutter with weight and lift, at the rake -25 deg
        w.set("froude", gravity="tunnel", Aoa=AOA)
        loaded.append(w.ae.hopf("U_inf", 26.0, 32.0, X0=_steady(w, 26.0), tol=1e-4)[0])
        w.set("froude", gravity="tunnel", Aoa=AOA, rake=10.0)
        U = 160.0 * w.factor["speed"]
        loaded.append(w.ae.hopf("rake", 10.0, 30.0, X0=_steady(w, U), tol=1e-3, U_inf=U)[0])
    return kind, change, rows, loaded


def _tip_mass(args):
    """Rake angles without folding flutter at any airspeed from 110 to 245 m/s of the aircraft; mass of the wingtip times ``q``."""
    q, load = args
    w, free = Wing(False), []
    w.values["rho_f"] = w.values["rho_f"] * q
    for rake in np.arange(-12.0, 33.0, 2.5):
        w.set("froude", rake=float(rake), **(dict(gravity="tunnel", Aoa=AOA) if load else {}))
        s, f = w.factor["speed"], w.factor["frequency"]
        growth = lambda r: r[(r.imag > 0.5 * f) & (r.imag < 2 * np.pi * 1.7 * f)].real.max()
        if load:
            X, worst = _steady(w, 100.0 * s), []
            for V in (*range(110, 201, 10), 215, 230, 245):
                X = w.ae.equilibrium(X, U_inf=V * s, max_step=0.15)
                worst.append(growth(np.linalg.eigvals(w.ae.jacobian(X, U_inf=V * s))))
        else:
            worst = [growth(r) for r in w.roots(np.arange(100.0, 262.0, 3.0) * s)]
        if max(worst) < 1e-6 * f:
            free.append(float(rake))
    return q, load, free


def _steady(w, U):
    X = np.zeros(w.ae.nX)
    if not w.locked:
        X[w.ae.system.index("R")] = -0.5
    for u in np.linspace(0.5, 1.0, 4):
        X = w.ae.equilibrium(X, U_inf=u * U, max_step=0.15)
    return X


def stress(kind, V, law="froude"):
    """Largest bending stress [MPa] in the bar along the inner wing in steady flow, airspeed ``V`` of the aircraft, root incidence 4 deg, weight as in flight; and the root bending moment [N m]."""
    from moyra.beam.section import kappa_fn
    from moyra.beam.shapes import shape_set

    w = with_bar(Wing(kind == "locked"))
    w.set(law, gravity="tunnel" if law == "froude" else "scaled", Aoa=AOA)
    X, a, S = _steady(w, V * w.factor["speed"]), w.aircraft, w.factor["stiffness"]
    q, L, x = X[w.ae.system.coordinates["wing_R"]], a.L * w.factor["length"], np.linspace(0, 1, 41)
    n, ang, i = (6, 3, 5), [], 0
    for m in n:
        B = shape_set(m, x * L, L)
        ang.append((q[i : i + m] @ B[0], q[i : i + m] @ B[1]))
        i += m
    kap = kappa_fn(*(v[0] for v in ang), *(v[1] for v in ang))
    bh = np.array([bar(S * a.beam["EIx"](t), S * a.beam["GJ"](t)) for t in x])
    return E * (abs(kap[0]) * bh[:, 1] / 2 + abs(kap[2]) * bh[:, 0] / 2) / 1e6, S * a.beam["EIx"](0) * kap[0][0], x


def aerofoil(t):
    """Outline of a symmetric NACA four-digit section, chord 1: only the thickness is that of the aircraft."""
    x = (1 - np.cos(np.linspace(0, np.pi, 80))) / 2
    y = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    return np.r_[x, x[::-1]], np.r_[y, -y[::-1]]


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from plots import BLUE, GREY, INK, LAWS, ORANGE, save

    fig, axs = plt.subplots(4, 2, figsize=(13.0, 7.6), layout="constrained", sharex=True, sharey=True)
    a = Aircraft()
    for col, (law, colour) in zip(axs.T, (("froude", ORANGE), ("frequency", BLUE))):
        rows = stations(a, law)
        for ax, i, place in zip(col, (0, 2, 4, 7), ("wing root", "half of the wing", "hinge", "end of the wingtip")):
            _, y, c, t, EI, GJ, _, _ = rows[i]
            (b, h), (X, Y) = bar(EI, GJ), aerofoil(t)
            ax.fill(1e3 * c * (X - 0.3), 1e3 * c * Y, fc="#f1efe9", ec=INK, lw=1.2)
            ax.add_patch(Rectangle((-500 * b, -500 * h), 1e3 * b, 1e3 * h, fc=colour, ec=INK, lw=0.8, zorder=3))
            ax.set_title(f"{place} ({1e3 * y:.0f} mm): chord {1e3 * c:.0f}, thickness {1e3 * c * t:.1f}, spar {1e3 * b:.1f} x {1e3 * h:.1f} mm", loc="left", fontsize=10, color=INK)
            ax.axvline(0, color=GREY, lw=0.7, ls=":", zorder=0)
            ax.set(aspect="equal", ylim=(-19, 19), xlim=(-80, 180))
        col[0].set_title(f"{LAWS[law]} model\n" + col[0].get_title(loc="left"), loc="left", fontsize=10, color=INK)
        col[-1].set_xlabel("from the spar axis, 30 % of the chord [mm]")
    save(fig, "a320_spar")


def plot_screws():
    """Printed pads that slide over the straight-tapered bar, with M3 screws from below."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    from plots import BLUE, GREY, INK, ORANGE, save

    rows = [(j, p) for j, p in enumerate(panels(Aircraft())) if p["name"] in ("wing 1", "wing 4", "wing 8")]
    fig, axs = plt.subplots(3, 1, figsize=(11.0, 7.4), layout="constrained", sharex=True)
    for ax, (j, p) in zip(axs, rows):
        (X, Y), (b, h), c = aerofoil(p["ratio"]), straight((j + 0.5) / 8), p["chord"]
        x, wide, wall = (12.0, 34.0, 1.0) if j < 2 else (9.0, 28.0, 0.8 if j == 7 else 1.0)
        ax.fill(1e3 * c * (X - 0.3), 1e3 * c * Y, fc="#f1efe9", ec=INK, lw=1.3)
        corner = [(500 * b + wall, 500 * h + wall), (500 * b + wall, 2.5), (wide / 2, 2.5)]
        ax.add_patch(Polygon(corner + [(u, -v) for u, v in corner[::-1]] + [(-u, -v) for u, v in corner] + [(-u, v) for u, v in corner[::-1]], fc="#cfe0f5", ec=INK, lw=0.9, zorder=3))
        ax.add_patch(Rectangle((-500 * b, -500 * h), 1e3 * b, 1e3 * h, fc=ORANGE, ec=INK, lw=0.8, zorder=4))
        z = -1e3 * c * np.interp(0.3 + x * 1e-3 / c, X[:80], Y[:80])
        for u in (-x, x):
            ax.add_patch(Rectangle((u - 2.5, -1.5), 5, 4, fc="#d9b13b", ec=INK, lw=0.7, zorder=4))
            ax.add_patch(Rectangle((u - 1.5, z), 3, 2.2 - z, fc=GREY, ec=INK, lw=0.7, zorder=5))
            ax.add_patch(Polygon([(u - 2.8, z), (u + 2.8, z), (u + 1.5, z + 1.7), (u - 1.5, z + 1.7)], fc=GREY, ec=INK, lw=0.7, zorder=6))
        ax.set_title(f"{p['name']}: chord {1e3 * c:.0f}, bar {1e3 * b:.1f} x {1e3 * h:.1f}, pad {wide:.0f} mm wide, screws at {x:.0f} mm", loc="left", fontsize=10.5, color=INK)
        ax.set(aspect="equal", xlim=(-76, 172), ylim=(-19, 19))
    arrow = dict(color=INK, va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.8), zorder=9)
    axs[0].annotate("aluminium bar", (5.0, 7.0), (36, 9.0), **arrow)
    axs[0].annotate("printed pad, slid on and glued", (16.5, 1.8), (36, 3.0), **arrow)
    axs[0].annotate("brass insert, pressed in from above", (14.0, -0.8), (36, -3.0), **arrow)
    axs[0].annotate("M3 screw from below", (13.2, -9.0), (36, -9.0), **arrow)
    axs[-1].set_xlabel("square to the spar, from its axis [mm]; outline along the flow")
    save(fig, "a320_screws")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(8) as pool:
            for kind, change, rows, loaded in pool.map(_case, [(k, c) for k in ("locked", "free") for c in ("aircraft", "bar", "tip", "stiff_tip", "all", "simple")]):
                print(f"{kind:7s}{change:10s}" + "; ".join(f"{r:4d} deg: {'flutter %.1f, ' % f if f == f else ''}divergence {d:.1f}" for r, f, d in rows), "| with load: flutter from %.2f m/s at -25 deg, from the rake %.2f deg at 37 m/s" % tuple(loaded) if loaded else "")
    elif sys.argv[1:] == ["plot"]:
        plot()
        plot_screws()
    elif sys.argv[1:] == ["tipmass"]:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(12) as pool:
            for q, load, free in pool.map(_tip_mass, [(q, load) for load in (False, True) for q in (0.9, 1.0, 1.03, 1.06, 1.1, 1.25)]):
                print(f"wingtip mass x {q:.2f}, {'weight and lift' if load else 'no load'}: no folding flutter for " + (f"{free[0]} to {free[-1]} deg (scanned -12 to 30.5 in steps of 2.5)" if free else "no rake"), flush=True)
    elif sys.argv[1:] == ["panels"]:
        print("iso-Froude, masses in g, lengths in mm\n         from   to  chord  aerofoil at the screws  demanded   spar  panel with ballast  bare panel  printed like the last wing")
        for p in panels(Aircraft()):
            print(f"{p['name']:7s}{1e3 * p['y'][0]:6.0f}{1e3 * p['y'][1]:6.0f}{1e3 * p['chord']:6.0f}{1e3 * p['room']:14.1f}{1e3 * p['demanded']:20.0f}{1e3 * p['spar']:8.0f}{1e3 * p['allowed']:14.0f}{1e3 * p['bare']:15.0f}{1e3 * p['printed']:18.0f}")
    else:
        table(Aircraft())
