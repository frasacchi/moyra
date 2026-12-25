"""The wing to be built: iso-Froude, semi-span 1.3 m at the rake -25 deg, straight-tapered aluminium bar.

    python built_wing.py                    # dimensions
    python built_wing.py --sets             # start values for coco_a320.m, conditions froude13_linear, froude13_hanging, froude13_horizontal (after python a320.py --export free and locked)
    python built_wing.py --sets convert     # the same for the wing whose onset speeds convert to the aircraft and lie below 50 m/s: soft12_linear, ...
    python built_wing.py --sets soft        # the same for the wing that reaches flutter and divergence below 50 m/s: soft13_linear, ...
    python built_wing.py --sets compare     # full-size aircraft (full_flight, full_linear) and the exact 1.2 m model with its real bar (froude12_hanging, ...), for plots.py compare
    python built_wing.py --flat             # 1.2 m, solid flat bar instead of the one on edge: flutter, divergence, mass left for the panels
    python built_wing.py --lower            # what brings flutter and divergence down
    python built_wing.py --altitude         # the same wing as a model of the aircraft at a lower altitude: lighter, softer, slower, still iso-Froude

Bar: width and height straight from root to hinge.  Masses, wingtip and everything else after the scaling; the stiffness of the wingtip hardly matters (spar.py check).
"""
import sys

import numpy as np

import a320
from a320 import AOA, FLARE, G, HERE, Aircraft, Wing, events, factors, start_sets
from spar import E, THICKNESS, torsion
from spar import G as SHEAR

SEMISPAN = 1.3
BAR = (12.8e-3, 4.1e-3, 20.6e-3, 8.0e-3)  # width at root and hinge, height at root and hinge
a320.CONDITIONS.update(froude13_linear=dict(law="froude", span=SEMISPAN), froude13_hanging=dict(law="froude", span=SEMISPAN, gravity="tunnel", mount="hanging", Aoa=AOA),
                       froude13_horizontal=dict(law="froude", span=SEMISPAN, gravity="tunnel", Aoa=AOA))


SOFT = dict(bend=0.84**4, twist=0.84**4, flare=np.radians(15.0))  # bar 16 % slimmer, flare 15 deg: flutter and divergence within the 50 m/s of the 5 x 7 ft tunnel
a320.CONDITIONS.update({n.replace("froude13", "soft13"): a320.CONDITIONS[n] for n in ("froude13_linear", "froude13_hanging", "froude13_horizontal")})
SLIM = 0.93  # all bars 7 % slimmer, flare of the aircraft, semi-span 1.2 m: aircraft speed = 4.33 / 0.93^2 = 5.01 x tunnel speed
CONVERT = dict(bend=SLIM**4, twist=SLIM**4, all_bars=True)
a320.CONDITIONS.update(soft12_linear=dict(law="froude"), soft12_hanging=dict(law="froude", gravity="tunnel", mount="hanging", Aoa=AOA), soft12_horizontal=dict(law="froude", gravity="tunnel", Aoa=AOA))
a320.CONDITIONS.update(full_linear=dict(law="full"), full_flight=dict(law="full", gravity="scaled", Aoa=AOA), froude12_linear=dict(law="froude"),
                       froude12_hanging=dict(law="froude", gravity="tunnel", mount="hanging", Aoa=AOA), froude12_horizontal=dict(law="froude", gravity="tunnel", Aoa=AOA))
AIR = {31000: 0.4417, 25000: 0.5489, 20000: 0.6527, 15000: 0.7708, 10000: 0.9046, 5000: 1.0555, 0: 1.225}  # altitude [ft]: density [kg/m^3], standard atmosphere


def built(locked, bend=1.0, twist=1.0, tip_mass=1.0, x_ea=0.3, flare=FLARE, altitude=31000, all_bars=False):
    """The model with the real bar; ``bend, twist``: factors on its bending and torsional stiffness; ``altitude`` [ft] of the aircraft that the model represents: with the density
    ratio r masses and stiffnesses of the model go like r, so that the sides of the bar go like r^(1/4).  ``all_bars``: the factors also hold for the stub at the wall and the bar of the
    wingtip; then the whole model is softer by one factor and its speeds without weight convert exactly."""
    w = Wing(locked)
    S = factors("froude", span=SEMISPAN, aircraft=w.aircraft)["stiffness"]
    w.aircraft.rho = AIR[altitude]
    w.values["rho_inf"] = np.array(AIR[altitude])
    b, h = (lambda x: BAR[0] + x * (BAR[1] - BAR[0])), (lambda x: BAR[2] + x * (BAR[3] - BAR[2]))
    w.ae.system.set_distribution("wing_R", EIx=lambda x: bend * E * b(x) * h(x) ** 3 / 12 / S, GJ=lambda x: twist * SHEAR * torsion(b(x), h(x)) / S, EIz=lambda x: bend * E * h(x) * b(x) ** 3 / 12 / S)
    w.values.update({n: np.array(getattr(w.ae.p, n).value, float) for n in ("EIx_w", "GJ_w", "EIz_w")})
    w.values["rho_f"] = tip_mass * w.values["rho_f"]
    if all_bars:
        for n, factor in (("k_roll", bend), ("EIx_f", bend), ("EIz_f", bend), ("k_pitch", twist), ("GJ_f", twist)):
            w.values[n] = factor * w.values[n]
    w.ae.set_values(x_ea=x_ea, Lambda=-flare)
    return w


def dimensions():
    a = Aircraft()
    f = factors("froude", span=SEMISPAN, aircraft=a)
    k, m = 1e3 * f["length"], 1e3 * f["mass"]
    c = k * np.array(a.chord)
    print(f"chords {c[0]:.0f} (root), {c[1]:.1f} (hinge), {c[2]:.1f} (end) mm; thickness {', '.join(f'{v * t:.1f}' for v, t in zip(c, THICKNESS))} mm")
    print(f"root of the swept wing at {k * a.y0:.0f}, hinge at {k * a.y1:.0f} mm from the wall; span {k * a.y1 + k * a.stick * np.cos(np.radians(25)):.0f} mm at the rake -25 deg, {k * (a.y1 + a.stick):.0f} mm at 0 deg")
    print(f"bar {k * a.L:.0f} mm long, {1e3 * BAR[0]:.1f} x {1e3 * BAR[2]:.1f} at the root, {1e3 * BAR[1]:.1f} x {1e3 * BAR[3]:.1f} mm at the hinge")
    x = np.linspace(0, 1, 50)
    err = np.array([(E * b * h**3 / 12 / f["stiffness"] / a.beam["EIx"](t) - 1, SHEAR * torsion(b, h) / f["stiffness"] / a.beam["GJ"](t) - 1) for t, b, h in zip(x, BAR[0] + x * (BAR[1] - BAR[0]), BAR[2] + x * (BAR[3] - BAR[2]))])
    print(f"stiffness of the bar against the scaled aircraft: bending {100 * err[:, 0].min():.1f} to {100 * err[:, 0].max():.1f} %, torsion {100 * err[:, 1].min():.1f} to {100 * err[:, 1].max():.1f} %")
    print(f"mass {m * 12978.1 / 1e3:.2f} kg with engine {m * a.lumps['engine'][0]:.0f} g, landing gear {m * a.lumps['gear'][0]:.0f} g; wingtip {m * a.m_tip:.0f} g; tunnel speed = {f['speed']:.4f} x aircraft speed")


FLAT = (50e-3, 25e-3, 10.9e-3, 3.7e-3)  # semi-span 1.2 m: width and thickness at root and hinge, straight in between; 6 to 14 % softer in bending than the scaled aircraft, 3 to 4.5 times too stiff in torsion


def flat(locked):
    """The 1.2 m model with the solid flat bar."""
    w = Wing(locked)
    S = factors("froude", aircraft=w.aircraft)["stiffness"]
    b, t = (lambda x: FLAT[0] + x * (FLAT[1] - FLAT[0])), (lambda x: FLAT[2] + x * (FLAT[3] - FLAT[2]))
    w.ae.system.set_distribution("wing_R", EIx=lambda x: E * b(x) * t(x) ** 3 / 12 / S, GJ=lambda x: SHEAR * torsion(b(x), t(x)) / S, EIz=lambda x: E * t(x) * b(x) ** 3 / 12 / S)
    w.values.update({n: np.array(getattr(w.ae.p, n).value, float) for n in ("EIx_w", "GJ_w", "EIz_w")})
    return w


def _flat(job):
    """Hanging, 4 deg: range of the folding flutter; locked, without weight: divergence.  First entry: flat bar or bar with the stiffness of the aircraft."""
    solid, kind, rake = job
    w = flat(kind == "locked") if solid else Wing(kind == "locked")
    if kind == "locked":
        U = np.arange(25.0, 95.0, 0.1)
        return next((u for u, f, s in events(U, w.set("froude", rake=rake).roots(U)) if f < 1e-3 and s > 0), np.nan)
    w.set("froude", gravity="tunnel", mount="hanging", Aoa=AOA, rake=rake)
    X, bad, f = np.zeros(w.ae.nX), [], w.factor["frequency"]
    for U in np.arange(24.0, 48.0, 0.2):
        X = w.ae.equilibrium(X, U_inf=U, max_step=0.15)
        r = np.linalg.eigvals(w.ae.jacobian(X, U_inf=U))
        if r[(r.imag > 0.3 * f) & (r.imag < 11.3 * f)].real.max() > 1e-6:
            bad.append(U)
    return (min(bad), max(bad)) if bad else None


CASES = {"as built": {}, "bar 5 % slimmer": dict(bend=0.95**4, twist=0.95**4), "bar 10 % slimmer": dict(bend=0.9**4, twist=0.9**4), "bar 16 % slimmer": dict(bend=0.5, twist=0.5),
         "only bending softer (x 0.66)": dict(bend=0.9**4), "only torsion softer (x 0.66)": dict(twist=0.9**4), "spar line at 40 % of the chord": dict(x_ea=0.4), "flare 15 deg": dict(flare=np.radians(15)),
         "flare 20 deg": dict(flare=np.radians(20)), "wingtip 10 % heavier": dict(tip_mass=1.1), "root incidence 1 deg": dict(aoa=1.0), "root incidence 7 deg": dict(aoa=7.0), "semi-span 1.0 m": dict(span=1.0)}


ALTITUDES = {f"{h} ft": dict(altitude=h) for h in (31000, 20000, 10000, 0)} | {"10000 ft, flare 15 deg": dict(altitude=10000, flare=np.radians(15)), "10000 ft, bar 5 % slimmer": dict(altitude=10000, bend=0.95**4, twist=0.95**4)}


def _lower(job):
    """First divergence of the wing with locked wingtip without weight; range of the folding flutter with weight."""
    name, mount, rake = job
    kw = dict({**CASES, **ALTITUDES}[name])
    aoa, span = kw.pop("aoa", 4.0), kw.pop("span", SEMISPAN)
    w = built(mount == "locked", **kw)
    if mount == "locked":
        U = np.arange(20.0, 75.0, 0.1)
        return next((u for u, f, s in events(U, w.set("froude", span=span, rake=rake).roots(U)) if f < 1e-3 and s > 0), np.nan)
    w.set("froude", span=span, gravity="tunnel", mount=mount, Aoa=np.radians(aoa), rake=rake)
    X, bad, f = np.zeros(w.ae.nX), [], w.factor["frequency"]
    if mount == "horizontal":
        X[w.ae.system.index("R")] = -0.5
    for U in np.arange(10.0, 54.1, 0.5):
        try:
            X = w.ae.equilibrium(X, U_inf=U, max_step=0.15)
        except Exception:
            break
        r = np.linalg.eigvals(w.ae.jacobian(X, U_inf=U))
        r = r[(r.imag > 0.3 * f) & (r.imag < 2 * np.pi * 1.8 * f)]
        if r.real.max() > 1e-6:
            bad.append(U)
    return (min(bad), max(bad)) if bad else None


if __name__ == "__main__":
    if sys.argv[1:2] == ["--sets"]:
        from concurrent.futures import ProcessPoolExecutor

        from scipy.io import savemat

        for kind in ("free", "locked"):
            if sys.argv[2:] == ["compare"]:
                sets = start_sets(Wing(kind == "locked"), kind, ("full_linear", "full_flight")) | start_sets(built(kind == "locked"), kind, ("froude12_linear", "froude12_hanging", "froude12_horizontal"))
                savemat(HERE / "compiled" / f"A320_{kind.upper()}_C" / "more_compare.mat", dict(sets=sets))
                continue
            tag, change, file = {"soft": ("soft13", SOFT, "soft"), "convert": ("soft12", CONVERT, "convert"), "": ("froude13", {}, "built")}[(sys.argv[2:] + [""])[0]]
            names = [f"{tag}_{n}" for n in ("linear", "hanging", "horizontal")]
            savemat(HERE / "compiled" / f"A320_{kind.upper()}_C" / f"more_{file}.mat", dict(sets=start_sets(built(kind == "locked", **change), kind, names)))
    elif sys.argv[1:] == ["--flat"]:
        from concurrent.futures import ProcessPoolExecutor

        from spar import RHO, panels

        jobs = [(s, k, r) for s in (False, True) for k in ("locked", "free") for r in (-40.0, -25.0, 10.0, 45.0)]
        with ProcessPoolExecutor(15) as pool:
            r = dict(zip(jobs, pool.map(_flat, jobs)))
        for s in (False, True):
            print("flat bar " if s else "scaled   ", "divergence", [round(float(r[s, "locked", q]), 1) for q in (-40.0, -25.0, 10.0, 45.0)], " flutter", ["none" if r[s, "free", q] is None else "%.1f-%.1f" % r[s, "free", q] for q in (-40.0, -25.0, 10.0, 45.0)])
        a, x = Aircraft(), (np.arange(400) + 0.5) / 400
        area = (FLAT[0] + x * (FLAT[1] - FLAT[0])) * (FLAT[2] + x * (FLAT[3] - FLAT[2]))
        L = factors("froude", aircraft=a)["length"] * a.L
        for j, p in enumerate(panels(a)[:8]):
            bar = RHO * area[50 * j : 50 * (j + 1)].mean() * L / 8
            left = p["demanded"] - bar - 4e-3  # four grams of screws
            print(f"panel {j + 1}: bar {1e3 * bar:.0f} g, panel with ballast {1e3 * left:.0f} g, bare {1e3 * left / 1.4:.0f} g")
        print(f"bar {RHO * area.mean() * L:.2f} kg")
    elif sys.argv[1:] in (["--lower"], ["--altitude"]):
        if sys.argv[1] == "--altitude":
            CASES = ALTITUDES
        from concurrent.futures import ProcessPoolExecutor

        jobs = [(n, *c) for n in CASES for c in (("locked", -25.0), ("hanging", -25.0), ("hanging", -40.0), ("horizontal", -25.0))]
        with ProcessPoolExecutor(15) as pool:
            r = dict(zip(jobs, pool.map(_lower, jobs)))
        say = lambda v: "none" if v is None else f"{v[0]:.1f}-{v[1]:.1f}" + ("+" if v[1] > 53.4 else "")
        print(f"{'m/s':34s}{'locked: divergence':>20s}{'flutter hanging -25':>22s}{'hanging -40':>14s}{'horizontal -25':>16s}")
        for n in CASES:
            print(f"{n:34s}{r[n, 'locked', -25.0]:20.1f}{say(r[n, 'hanging', -25.0]):>22s}{say(r[n, 'hanging', -40.0]):>14s}{say(r[n, 'horizontal', -25.0]):>16s}", flush=True)
    else:
        dimensions()
