"""The tunnel wing of branch B2 in moyra as it comes out of Onshape: every panel with its cover, the hinge, the rake joint and the wingtip with mass, centre of mass and inertia tensor.

    python b2_model.py              # masses, ballast; flutter (hanging, 4 deg) for the settings of the rake joint
    python b2_model.py --masses     # without flutter

Parts: data/b2_cad.txt, read from the tab "Adjustable Rake Wingtip".  Spar: straight flat bar with pockets from the wall to the hinge, dimensions of "Wing Parameters".  Units of this file:
mm, g; axes x aft, y outboard, z up, origin on the spar line at the tunnel wall.  No engine, no landing gear.
"""
import sys

import numpy as np

from a320 import AOA, G as GRAVITY, HERE, SPAN, Aircraft, Wing, events, factors, gauss_points
from h_bar import of
from spar import torsion

A = Aircraft()
F = factors("froude", aircraft=A)
K, M = 1e3 * F["length"], 1e3 * F["mass"]
SWEEP = np.radians(-25.431)
OUT, AFT = np.array([np.sin(SWEEP), np.cos(SWEEP)]), np.array([np.cos(SWEEP), -np.sin(SWEEP)])
HINGE_Y = 960.07
LENGTH = HINGE_Y / np.cos(SWEEP)  # spar line from the wall to the hinge axis
BAR = np.array([(50.0, 29.0), (18.5, 7.0), (6.6, 1.8), (6.7, 1.8)])  # width, height, rail, web at the wall and at the hinge
PLATE = 66.0, 4.0  # flat plate before the hinge: length, height
JOINT = 24.4  # the bar ends here; inner hinge and hinge panel follow
CHORDS = 269.75, 93.52, 75.9
TIP_END = 1204.0  # semi-span with the wingtip in line with the wing
PIVOT = 19.0 / np.cos(SWEEP - np.radians(10.0))  # from the hinge to the pivot of the rake joint, along the spar
LEADING = -24.39  # leading-edge sweep of the wingtip in line with the wing [deg]
SETTINGS = (-10.0, -15.0, -20.0, -25.0, -30.0, -35.0)
SPARS = dict(aluminium=(70e3, 26.3e3, 2.70e-3), carbon=(100e3, 5e3, 1.55e-3), PLA=(2.34e3, 0.84e3, 1.25e-3))  # of the wingtip: E, G [MPa], g/mm^3
ENDS = [(30.0 + i * 63.92, 30.0 + i * 63.92 + 60.92) for i in range(4)] + [(285.7 + i * 124.85, 285.7 + i * 124.85 + 121.85) for i in range(5)]  # panels 1 to 9
FIXINGS = 6.4  # per panel: two screws into the spar, four in the cover, inserts
tensor = lambda I: np.array([[I[0], I[3], I[4]], [I[3], I[1], I[5]], [I[4], I[5], I[2]]], float)
vector = lambda J: np.array([J[0, 0], J[1, 1], J[2, 2], J[0, 1], J[0, 2], J[1, 2]])
point = lambda m, x, y, z=0.0: (m, np.array([x, y, z], float), np.zeros((3, 3)))
section = lambda q: BAR[:, 0] + q * (BAR[:, 1] - BAR[:, 0])


def cad():
    out = {}
    for row in (HERE / "data" / "b2_cad.txt").read_text().splitlines():
        if row and row[0] != "#":
            name, a, I = row.split("|")
            a = np.array(a.split(), float)
            out[name.strip()] = a[0], a[1:], tensor(np.array(I.split(), float))
    return out


def together(parts):
    m = sum(p[0] for p in parts)
    c = sum(p[0] * p[1] for p in parts) / m
    return m, c, sum(p[2] + p[0] * ((p[1] - c) @ (p[1] - c) * np.eye(3) - np.outer(p[1] - c, p[1] - c)) for p in parts)


def turned(part, about, angle):
    """Part turned in plan about a point; angle positive: forward."""
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    o = np.r_[about, 0.0]
    return part[0], o + R @ (part[1] - o), R @ part[2] @ R.T


def bar_mass(q):
    """Mass per length of the bar [g/mm] at the fraction q."""
    if (1 - q) * LENGTH < JOINT:
        return 0.0
    w, h, r, t = section(q)
    return 2.70e-3 * (w * PLATE[1] if (1 - q) * LENGTH < PLATE[0] else 2 * r * h + (w - 2 * r) * t)


def bar_stiffness(q):
    """EI, GJ, EIz [N m^2]; between the end of the bar and the hinge axis: the printed hinge panel with the inner hinge, taken as stiff as the plate."""
    if (1 - q) * LENGTH < PLATE[0]:
        w, t = section(q)[0], PLATE[1]
        return np.array([70e3 * w * t**3 / 12, 26.3e3 * torsion(w, t), 70e3 * t * w**3 / 12]) * 1e-6
    return of(section(q), 30)


def wanted(y0, y1):
    """Mass [g] of the scaled aircraft, without engine and landing gear, between two stations; the hinge mass counts for the last one."""
    y = y0 + (np.arange(80) + 0.5) / 80 * (y1 - y0)
    k0, k1 = K * A.y0, K * A.y1
    m = [A.connector["m_b"] * M / k0 if q < k0 else A.rho_w(np.clip((q - k0) / (k1 - k0), 0.003, 0.997)) * M / K / np.cos(A.sweep) for q in y]
    return np.mean(m) * (y1 - y0)


def inner(ballast=True):
    """Bodies on the bar: {name: (fraction of its length, body)}, and the ballast [g, mm ahead of the spar line, square to it] of every panel."""
    C, out, extra = cad(), {}, {}
    for j, (y0, y1) in enumerate(ENDS, 1):
        ym = (y0 + y1) / 2
        on_axis = np.array([np.tan(SWEEP) * ym, ym])
        parts = [C[f"Panel {j}"], C[f"Cover {j}"], point(FIXINGS, *on_axis)]
        body = together(parts)
        if ballast:
            bar = np.mean([bar_mass(q / HINGE_Y) for q in np.linspace(y0, y1 + 3, 20)]) * (y1 + 3 - y0) / np.cos(SWEEP)
            m = max(wanted(y0 if j > 1 else 0.0, y1 + 3) - bar - body[0], 0.0)
            t = (body[1][:2] - on_axis) @ AFT
            limit = 0.22 * (CHORDS[0] + ym / HINGE_Y * (CHORDS[1] - CHORDS[0])) * np.cos(SWEEP)
            ahead = min(body[0] * t / m, limit) if m > 0 else 0.0
            if m > 0:
                parts.append(point(m, *(on_axis - ahead * AFT)))
            extra[j] = m, ahead
        out[f"p{j}"] = ym / HINGE_Y, together(parts)
    out["hinge"] = 0.975, together([C["Hinge Panel"], C["Hinge Cover"], C["Inner Hinge"], point(5.0, -441.0, 930.0)])
    return out, extra


def outer(setting, spar="aluminium", ideal=False):
    """Bodies on the wingtip, its axis (hinge point, direction, length) and its spar as beam."""
    C = cad()
    H = HINGE_Y * np.array([np.tan(SWEEP), 1.0])
    P = H + PIVOT * OUT
    swing = np.radians(LEADING - setting)  # forward positive
    angle = SWEEP - swing
    E = P + (TIP_END - P[1]) / np.cos(SWEEP) * np.array([np.sin(angle), np.cos(angle)])
    L = np.hypot(*(E - H))
    d = (E - H) / L
    at = lambda c: float(np.clip((c[:2] - H) @ d / L, 0.0, 1.0))
    if ideal:  # mass of the scaled aircraft on the axis, in five lumps
        x, w = gauss_points(5)
        x8, _ = gauss_points(A.tip_prop.shape[2])
        rho = np.interp(x, x8, A.tip_prop[-1, 0])
        m = A.m_tip * M * w * rho / (w @ rho)
        return {f"t{i}": (float(q), point(v, *(H + q * L * d))) for i, (q, v) in enumerate(zip(x, m))}, (H, d, L)
    back = np.radians(LEADING + 30.0)  # the CAD masses are those of the setting -30 deg
    move = lambda name: turned(C[name], P, swing - back)
    hub = together([C["Rake Bracket"], C["Hinge Shaft"], C["Collar"], C["Magnet Collar"], point(2.0, *P)])
    root = together([C["Rake Root Piece"], C["Rake Root Cover"], point(3.0, *move("Rake Root Piece")[1][:2])])
    end = together([move("Rake Outer Panel"), move("Rake Outer Cover"), point(5.0, *move("Rake Outer Panel")[1][:2])])
    s = move("Rake Tip Spar")
    k = SPARS[spar][2] / 1.25e-3
    return {"hub": (0.05, hub), "root": (at(root[1]), root), "end": (at(end[1]), end), "spar": (at(s[1]), (k * s[0], s[1], k * s[2]))}, (H, d, L)


def tip_stiffness(x, spar):
    """EI, GJ, EIz [N m^2] of the spar of the wingtip, 4 mm thick; over the bracket (first 20 %) twice as stiff."""
    E, Gm, _ = SPARS[spar]
    w = 26.0 - 10.0 * x
    return np.array([E * w * 64 / 12, Gm * torsion(w, 4.0), E * 4 * w**3 / 12]) * 1e-6 * (2.0 if x < 0.2 else 1.0)


class Built:
    """``ideal``: wingtip with mass and stiffness of the scaled aircraft, on the axis; ``ballast``: weights in the panels that give the inner wing the mass of the scaled aircraft."""

    def __init__(self, setting, locked=False, spar="aluminium", ballast=True, ideal=False):
        on_bar, self.ballast = inner(ballast)
        on_tip, (H, d, L) = outer(setting, spar, ideal)
        w = Wing(locked, masses={n: (q, 6) for n, (q, _) in sorted(on_bar.items())}, tip_masses={n: (q, 6) for n, (q, _) in on_tip.items()})
        ae = self.ae = w.ae
        self.wing = w
        w.set("froude")
        x = np.r_[np.linspace(0, 1 - PLATE[0] / LENGTH - 1e-6, 33), 1 - PLATE[0] / LENGTH, 1.0]
        v = np.log([bar_stiffness(q) for q in x])
        polar = lambda q: float(np.exp(np.interp(q, x, v[:, 2]))) / 70e9 * 2700.0
        ae.system.set_distribution("wing_R", rho=lambda q: max(bar_mass(q), 1e-4), Irot=[lambda q: 0.02 * polar(q), polar, polar],
                                   **{n: (lambda q, i=i: float(np.exp(np.interp(q, x, v[:, i])))) for i, n in enumerate(("EIx", "GJ", "EIz"))})
        g = gauss_points(8)[0]
        if ideal:
            t = A.reduction[-25]["tip"]
            T = np.array([[F["stiffness"] * t[n](q) for n in ("EIx", "GJ", "EIz")] for q in g])
        else:
            T = np.array([tip_stiffness(q, spar) for q in g])
        fixed = dict(L_f=1e-3 * L, Sweep_f=-np.arctan2(d[0], d[1]), dist_rho_f=[1.0] * 8, dist_Irot_f=[1.0] * 8, **{f"dist_{n}_f": list(T[:, i] / T[0, i]) for i, n in enumerate(("EIx", "GJ", "EIz"))})
        ae.system.links["rake"] = (lambda xp, chi, L_w: {n: (v if isinstance(v, list) else v + 0 * chi) for n, v in fixed.items()}), ("L_w",)
        lumps = {}
        for bodies, o, along, reach in ((on_bar, np.zeros(2), OUT, LENGTH), (on_tip, H, d, L)):
            turn = np.array([[along[1], -along[0], 0.0], [along[0], along[1], 0.0], [0.0, 0.0, 1.0]])
            for n, (q, (m, c, I)) in bodies.items():
                lumps.update({f"m_{n}": 1e-3 * m, f"X_{n}": 1e-3 * turn @ (c - np.r_[o + q * reach * along, 0.0]), f"I_{n}": 1e-9 * vector(turn @ I @ turn.T)})
        ae.set_values(L_w=1e-3 * LENGTH, Sweep_w=-SWEEP, c_root=1e-3 * CHORDS[0], c_hinge=1e-3 * CHORDS[1], c_tip=1e-3 * CHORDS[2], L_c=0.01, k_roll=4e4, k_pitch=2e4, m_b=1e-2, I_b=np.r_[np.ones(3) * 1e-6, np.zeros(3)],
                      rho_f=1e-5, Irot_f=np.full(3, 1e-9), EIx_f=T[0, 0], GJ_f=T[0, 1], EIz_f=T[0, 2], **lumps)
        self.mass_tip = sum(b[1][0] for b in on_tip.values())
        self.frequency = F["frequency"]


def flutter(job):
    """Airspeeds and frequencies at which flutter starts and ends, hanging, 4 deg; ``job``: setting of the joint and keywords of :class:`Built`."""
    setting, kw = job
    w = Built(setting, **kw)
    ae = w.ae
    ae.set_values(g=GRAVITY, g_v=(0, 1, 0), Aoa=AOA)
    X, U, rows = np.zeros(ae.nX), np.arange(14.0, 47.0, 0.5), []
    for u in U:
        try:
            X = ae.equilibrium(X, U_inf=u, max_step=0.15, tol=1e-6)
        except RuntimeError:
            break
        r = np.linalg.eigvals(ae.jacobian(X, U_inf=u))
        r = r[(r.imag > 6.0) & (r.imag < 160.0)]  # 1 to 25 Hz
        rows.append(r[np.argmax(r.real)])
    g = np.array(rows)
    i = np.nonzero((g.real[:-1] > 0) != (g.real[1:] > 0))[0]
    ends = [(float(U[j] - g.real[j] * 0.5 / (g.real[j + 1] - g.real[j])), float(g.imag[j] / 2 / np.pi)) for j in i]
    return dict(unstable_at_start=bool(g.real[0] > 0), ends=ends, last=float(U[len(g) - 1]), tip=w.mass_tip)


def divergence(job):
    """Locked, without weight."""
    setting, kw = job
    ae = Built(setting, locked=True, **kw).ae
    ae.set_values(g=0.0, Aoa=0.0)
    last = None
    for u in np.arange(30.0, 80.0, 1.0):
        r = np.linalg.eigvals(ae.jacobian(np.zeros(ae.nX), U_inf=u))
        s = r[np.abs(r.imag) < 1e-6].real.max()
        if s > 0:
            return float(u - s / (s - last)) if last is not None else float(u)
        last = s
    return np.nan


def show(r):
    e = r["ends"]
    if not e:
        return "always" if r["unstable_at_start"] else "none"
    return " to ".join("%.1f" % v[0] for v in e) + " m/s, %.1f Hz" % e[0][1] + (f" (up to {r['last']:.0f})" if len(e) % 2 else "")


if __name__ == "__main__":
    bodies, extra = inner()
    for n, (q, (m, c, I)) in bodies.items():
        j = int(n[1:]) if n[0] == "p" else 0
        print(f"{n:6s} at {q:.3f}: {m:6.1f} g, centre {np.round(c, 1)}" + (f"; ballast {extra[j][0]:.0f} g, {extra[j][1]:.0f} mm ahead of the spar line" if j else ""))
    for s in SPARS:
        print(f"wingtip with spar in {s}: {sum(b[1][0] for b in outer(-30.0, s)[0].values()):.0f} g; scaled aircraft {A.m_tip * M:.0f} g")
    if "--masses" in sys.argv:
        sys.exit()
    from concurrent.futures import ProcessPoolExecutor, as_completed

    cases = {"scaled wingtip": dict(ideal=True), "spar aluminium": {}, "spar carbon": dict(spar="carbon"), "spar PLA": dict(spar="PLA"), "aluminium, no ballast": dict(ballast=False)}
    jobs = [(s, kw) for kw in cases.values() for s in SETTINGS]
    with ProcessPoolExecutor(14) as pool:
        r = list(pool.map(flutter, jobs))
        v = list(pool.map(divergence, [(s, {}) for s in (-25.0, -35.0)]))
    for i, name in enumerate(cases):
        print(f"{name:22s}", "; ".join(f"{s:+.0f}: {show(q)}" for s, q in zip(SETTINGS, r[len(SETTINGS) * i :])))
    print("divergence, locked, settings -25 and -35 deg:", np.round(v, 1))
