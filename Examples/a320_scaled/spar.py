"""Dimensions of the tunnel models: chord and thickness of the wing, and a solid aluminium bar as spar that has the bending and torsional stiffness both scalings demand.

    python spar.py                  # table for both models
    python spar.py plot             # sections to scale
    python spar.py check            # what the bar cannot match (chordwise stiffness; one wingtip spar for all rakes): flutter and divergence with it, and the stress in the wing

The spar lies at 30 % of the chord.  A rectangle of width b (along the chord) and height h has two dimensions, so it can match two stiffnesses, EI and GJ.
"""
import sys

import numpy as np
from scipy.optimize import brentq

from a320 import AOA, SPAN, Aircraft, Wing, events, factors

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
    w = dict(aircraft=lambda w: w, bar=with_bar, tip=one_tip, stiff_tip=lambda w: one_tip(w, 10.0), all=lambda w: one_tip(with_bar(w)))[change](w)
    U, rows = np.arange(18.0, 92.0, 0.2), []
    for rake in (-60, -25, 0, 30, 60):
        ev = events(U, w.set("froude", rake=float(rake)).roots(U))
        rows.append((rake, next((u for u, f, s in ev if f > 0.1 and s > 0), np.nan), next((u for u, f, s in ev if f < 1e-3 and s > 0), np.nan)))
    loaded = []
    if change in ("aircraft", "all") and kind == "free":  # flutter with weight and lift, at the rake -25 deg
        w.set("froude", gravity="tunnel", Aoa=AOA)
        loaded.append(w.ae.hopf("U_inf", 26.0, 32.0, X0=_steady(w, 26.0), tol=1e-4)[0])
        w.set("froude", gravity="tunnel", Aoa=AOA, rake=10.0)
        U = 160.0 * w.factor["speed"]
        loaded.append(w.ae.hopf("rake", 10.0, 30.0, X0=_steady(w, U), tol=1e-3, U_inf=U)[0])
    return kind, change, rows, loaded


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


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(8) as pool:
            for kind, change, rows, loaded in pool.map(_case, [(k, c) for k in ("locked", "free") for c in ("aircraft", "bar", "tip", "stiff_tip", "all")]):
                print(f"{kind:7s}{change:10s}" + "; ".join(f"{r:4d} deg: {'flutter %.1f, ' % f if f == f else ''}divergence {d:.1f}" for r, f, d in rows), "| with load: flutter from %.2f m/s at -25 deg, from the rake %.2f deg at 37 m/s" % tuple(loaded) if loaded else "")
    elif sys.argv[1:] == ["plot"]:
        plot()
    else:
        table(Aircraft())
