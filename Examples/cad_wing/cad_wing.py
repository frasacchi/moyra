"""Forward-swept tunnel wing with adjustable rake of the folding wingtip, as drawn in CAD (Onshape document VFWFWT, branch B1).

    python cad_wing.py                     # masses against the CAD; frequencies, flutter and divergence speeds against the rake
    python cad_wing.py --export free       # compiled/CAD_FREE_C for coco_cad.m (needs JAX and MATLAB with a C compiler); also: locked

Data: ``data/handover.md``, the note with planform, spar, masses, centres of mass and inertias read from the CAD (not in the repository).

World axes as in the note: x aft, y outboard, z up, origin on the spar at the wing root.  Rake ``chi`` = sweep of the wingtip in the CAD (``tipSweep``) [deg], negative forward: -35 to -10.

* Inner wing: exact beam along the spar line, 4 mm thick, 50 mm wide at the root; clamped at y = 0.
* Every panel with its cover: one rigid body, fixed to the spar half way between its two screws.  The gaps between the panels keep them from adding stiffness.
* Wingtip: one rigid body.  Tip spar and outer panel turn about the pivot of the rake joint, hinge parts, bracket and root piece stay.  The joint allows -35 to -10 deg; the model also other angles.
* Leading edge parallel to the spar line (``k_ea = 1``), lifting line with bound vortices, image of the wing at the tunnel wall y = 0.

Assumed, because neither CAD nor note have it: spar of 7075-T6 as in the last tunnel wing, printed parts solid PLA, structural damping 0.45 % as measured on the last wing, hinge without friction.
"""
import argparse
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from moyra.multibody.aero import ffwt_aeroelastic, graded_strips  # noqa: E402

E, G, RHO = 71.7e9, 71.7e9 / 2.66, 2810.0  # 7075-T6
SWEEP, FLARE, G0 = np.radians(25.0), np.radians(15.0), 9.81  # sweep forward
HINGE_POINT = np.array([-434.26, 931.28]) * 1e-3  # hinge axis meets the spar line
PIVOT = np.array([-444.74, 953.76]) * 1e-3
TIP_SPAR = 0.2254  # pivot to the end of the wingtip along its spar line
CONDITIONS = dict(linear=dict(g=0.0), hanging=dict(g=G0, g_v=(0, 1, 0), Aoa=np.radians(3.0)), horizontal=dict(g=G0, g_v=(0, 0, -1), Aoa=np.radians(3.0)))
SPEED_UNIT = 0.1  # [m/s]: unit of the airspeed in COCO, so that airspeed and rake [deg] have the same size
turn = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def number(s):
    try:
        return float(s.replace("deg", "").replace("**", ""))
    except ValueError:
        return None


class Cad:
    """Numbers of the note in SI units."""

    def __init__(self, file=HERE / "data" / "handover.md"):
        if not file.exists():
            raise FileNotFoundError(f"{file} is missing: the note about the CAD")
        text = file.read_text(encoding="utf-8")
        rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in text.splitlines() if line.startswith("|")]
        vec = lambda s: np.array([float(v) for v in s.split(",")]) * 1e-3
        tensor = lambda v: np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]]) * 1e-9
        self.parts, self.tips, self.screws, self.root_pieces = {}, {}, {}, {}
        for r in rows:
            if len(r) == 12 and number(r[1]) and number(r[3]):  # part, density, volume, mass, centre of mass, six inertias, range
                self.parts[r[0]] = number(r[3]) * 1e-3, vec(r[4]), tensor([number(v) for v in r[5:11]])
            elif len(r) == 11 and number(r[0]) and number(r[1]) and number(r[1]) > 200:  # whole wingtip at one rake
                self.tips[number(r[0])] = number(r[1]) * 1e-3, vec(r[2]), tensor([number(v) for v in r[3:9]]), number(r[9]) * 1e-9
            elif len(r) == 3 and re.fullmatch(r"\d", r[0]) and r[1].count("(") == 2:  # screws of a panel into the spar
                self.screws[int(r[0])] = np.array([[float(v) for v in q.split(",")] for q in re.findall(r"\(([^)]*)\)", r[1])]).mean(0) * 1e-3
        corner = [r for r in rows if len(r) == 4 and number(r[0]) and number(r[1]) and "," in r[2] and "," in r[3]]
        self.corners = {number(r[0]): (vec(r[2]), vec(r[3])) for r in corner}
        assert len(self.parts) == 32 and len(self.tips) == len(self.corners) == 11 and len(self.screws) == 9

    @staticmethod
    def together(*parts):
        """Mass, centre of mass and inertia about it of several parts."""
        m = sum(p[0] for p in parts)
        X = sum(p[0] * p[1] for p in parts) / m
        return m, X, sum(p[2] + p[0] * ((p[1] - X) @ (p[1] - X) * np.eye(3) - np.outer(p[1] - X, p[1] - X)) for p in parts)


width = lambda y: 0.050 - 0.020 * np.maximum(y, 0.0) / 1.158  # of the inner spar at the span y [m], square to the spar line
THICK = 4e-3
L_W = HINGE_POINT[1] / np.cos(SWEEP)


class Wing:
    def __init__(self, locked, n_theta=5, n_psi=3, n_phi=4, n_wing=12, n_tip=6, zeta=0.0045, material=(E, G, RHO), panel_mass=1.0, tip_mass=1.0):
        cad = self.cad = Cad()
        self.locked, (E_, G_, rho_) = locked, material
        T = turn(SWEEP)  # columns: chordwise and spanwise axis of the swept wing in the world
        lumps, spots = {}, {}
        for i in range(1, 10):
            lumps[f"p{i}"], spots[f"p{i}"] = cad.together(cad.parts[f"Panel {i}"], cad.parts[f"Cover {i}"]), cad.screws[i][1]
        lumps["ail"], spots["ail"] = cad.parts["Aileron"], cad.parts["Aileron"][1][1]
        lumps["hinge"], spots["hinge"] = cad.together(*(cad.parts[n] for n in ("Hinge Panel", "Hinge Cover", "Inner Hinge"))), HINGE_POINT[1]
        # the spar of the CAD ends before the hinge and has holes: take the difference to the beam of the model off the parts at the hinge
        y = (np.arange(4000) + 0.5) / 4000 * HINGE_POINT[1]
        beam = 2700.0 * THICK * width(y).mean() * L_W
        stub = 2700.0 * THICK * 0.050 * 0.089 / np.cos(SWEEP)
        self.excess = beam - (cad.parts["Inner Spar cut"][0] - stub)
        m, X, I = lumps["hinge"]
        lumps["hinge"] = m - self.excess, X, I
        self.lumps, self.spots = lumps, spots
        ae = self.ae = ffwt_aeroelastic(*graded_strips(n_wing, n_tip, 0.25 / L_W), n_theta=n_theta, n_psi=n_psi, n_phi=n_phi, locked=locked, distributed=True, bound=True,
                                        masses={n: min(y / HINGE_POINT[1], 1.0) for n, y in sorted(spots.items())})
        w = lambda x: width(x * HINGE_POINT[1])
        Ip = lambda x: rho_ * THICK * w(x) ** 3 / 12
        ae.system.set_distribution("wing_R", rho=lambda x: rho_ * THICK * w(x), EIx=lambda x: E_ * w(x) * THICK**3 / 12, EIz=lambda x: E_ * THICK * w(x) ** 3 / 12,
                                   GJ=lambda x: G_ * w(x) * THICK**3 / 3 * (1 - 0.63 * THICK / w(x)), Irot=[lambda x: 0.02 * Ip(x), Ip, Ip])
        c = lambda y: 0.177 - 0.0708 * y / 1.158
        ae.set_values(L_w=L_W, c_root=c(0.0), c_hinge=c(HINGE_POINT[1]), x_ea=0.25, k_ea=1.0, Sweep_w=SWEEP, Lambda=-FLARE, g_v=(0, 0, -1), g=0.0, a_inf=1e6)
        for n, (m, X, I) in lumps.items():
            k = panel_mass if n[0] in "pa" else 1.0
            on_axis = np.array([-spots[n] * np.tan(SWEEP), spots[n], 0.0])
            ae.set_values(**{f"m_{n}": k * m, f"X_{n}": T.T @ (X - on_axis), f"I_{n}": k * np.diag(T.T @ I @ T)})
        self.rake = self._rake(tip_mass)
        ae.system.link("rake", -30.0, self.rake, comment="sweep of the wingtip [deg], negative forward; determines L_f, Sweep_f, c_tip and mass, centre of mass and inertia of the wingtip")
        if zeta:
            ae.set_modal_damping(zeta, weightless=True)

    def _rake(self, tip_mass):
        """Wingtip as a function of the rake [deg].  Tip spar, outer panel and its cover turn about the pivot; hinge parts, bracket and the printed root piece (whose centre of mass moves by
        2 mm over the range of the joint) stay.  Valid beyond that range, as far as such a root piece could be built.  Length and sweep of the axis: hinge point to the end of the spar line;
        tip chord: the same area as in the CAD."""
        cad = self.cad
        turning = ("Rake Tip Spar", "Rake Outer Panel", "Rake Outer Cover")
        staying = ("Hinge Shaft", "Collar", "Magnet Collar", "Rake Bracket (aluminium)", "Rake Root Piece", "Rake Root Cover")
        (m1, X1, I1), (m0, X0, I0) = cad.together(*(cad.parts[n] for n in turning)), cad.together(*(cad.parts[n] for n in staying))
        m1, I1, m0, I0 = (tip_mass * v for v in (m1, I1, m0, I0))
        joint = np.array([[-513.24, 1005.757], [-584.23, 1158.0], [-478.03, 1158.0], [-397.73, 1005.757]]) * 1e-3 - PIVOT  # outer panel at -25 deg
        hinge = np.array([[-484.83, 944.83], [-345.97, 907.62]]) * 1e-3  # leading and trailing edge on the hinge axis

        def rake(xp, chi):
            a = -chi * np.pi / 180
            c, s = xp.cos(a - np.pi / 6), xp.sin(a - np.pi / 6)
            r = X1[:2] - PIVOT
            X = [PIVOT[0] + c * r[0] - s * r[1], PIVOT[1] + s * r[0] + c * r[1], X1[2]]
            A, B, C, D, F = I1[0, 0], I1[1, 1], I1[0, 1], I1[0, 2], I1[1, 2]
            J = [c * c * A - 2 * c * s * C + s * s * B, s * s * A + 2 * c * s * C + c * c * B, I1[2, 2], c * s * (A - B) + (c * c - s * s) * C, c * D - s * F, s * D + c * F]
            m, d = m0 + m1, [X[i] - X0[i] for i in range(3)]
            mu = m0 * m1 / m
            shift = [d[1] ** 2 + d[2] ** 2, d[0] ** 2 + d[2] ** 2, d[0] ** 2 + d[1] ** 2, -d[0] * d[1], -d[0] * d[2], -d[1] * d[2]]
            I = [J[k] + v + mu * shift[k] for k, v in enumerate((I0[0, 0], I0[1, 1], I0[2, 2], I0[0, 1], I0[0, 2], I0[1, 2]))]
            X = [(m0 * X0[i] + m1 * X[i]) / m for i in range(3)]
            end = [PIVOT[0] - TIP_SPAR * xp.sin(a), PIVOT[1] + TIP_SPAR * xp.cos(a)]
            dx, dy = end[0] - HINGE_POINT[0], end[1] - HINGE_POINT[1]
            L = xp.sqrt(dx * dx + dy * dy)
            c, s = dy / L, -dx / L  # sweep of the axis, forward
            x, y = X[0] - HINGE_POINT[0], X[1] - HINGE_POINT[1]
            u, v = xp.cos(a - SWEEP), xp.sin(a - SWEEP)
            q = [list(hinge[0])] + [[PIVOT[0] + u * p[0] - v * p[1], PIVOT[1] + v * p[0] + u * p[1]] for p in joint] + [list(hinge[1])]
            area = abs(sum(q[i][0] * q[(i + 1) % 6][1] - q[(i + 1) % 6][0] * q[i][1] for i in range(6))) / 2
            I = [c * c * I[0] + 2 * c * s * I[3] + s * s * I[1], s * s * I[0] - 2 * c * s * I[3] + c * c * I[1], I[2], c * s * (I[1] - I[0]) + (c * c - s * s) * I[3], c * I[4] + s * I[5], -s * I[4] + c * I[5]]
            return dict(L_f=L, Sweep_f=xp.arctan(s / c), c_tip=2 * area / (end[1] - 0.9264) - 0.12036, m_f=m, X_f=[c * x + s * y, -s * x + c * y, X[2]], I_f=I)

        return rake

    def about_hinge(self, chi):
        """Mass, distance of the centre of mass from the hinge axis and inertia of the wingtip about that axis, and the corners of its tip; to compare with the note."""
        q = self.rake(np, chi)
        T, I = turn(q["Sweep_f"]), q["I_f"]
        h = T.T @ np.array([np.cos(FLARE), -np.sin(FLARE), 0.0])
        X = np.array(q["X_f"])
        J = np.array([[I[0], I[3], I[4]], [I[3], I[1], I[5]], [I[4], I[5], I[2]]])
        arm = X - (X @ h) * h
        return q["m_f"], np.linalg.norm(arm), h @ J @ h + q["m_f"] * arm @ arm

    def set(self, rake=-30.0, g=0.0, g_v=(0, 0, -1), Aoa=0.0, **more):
        self.ae.set_values(rake=rake, g=g, g_v=g_v, Aoa=Aoa, **more)
        return self

    def steady(self, U, X=None, steps=4):
        ae = self.ae
        if X is None:
            X = np.zeros(ae.nX)
            if not self.locked and float(ae.p.g.value) > 0 and abs(ae.p.g_v.value[2]) > 0.5:
                X[ae.system.index("R")] = -0.5
        for u in np.linspace(1 / steps, 1, steps):
            X = ae.equilibrium(X, U_inf=u * U, max_step=0.15)
        return X

    def roots(self, U, X=None, **over):
        """Eigenvalues for the airspeeds ``U`` about the state ``X`` (default: undeformed).  At a fixed state at rest the Jacobian is a polynomial of the airspeed (powers -1 to 5): seven evaluations."""
        X, U, n = np.zeros(self.ae.nX) if X is None else X, np.atleast_1d(np.asarray(U, float)), np.arange(-1.0, 6.0)
        at = np.linspace(0.2, 2.2, 7)
        P = np.tensordot(np.linalg.inv(at[:, None] ** n), np.array([self.ae.jacobian(X, U_inf=20.0 * u, **over) for u in at]), 1)
        return np.linalg.eigvals(np.tensordot((U[:, None] / 20.0) ** n, P, 1))


def events(U, r):
    """Changes of stability along ``U``: ``(airspeed, frequency [Hz], +1 unstable / -1 stable again)``; frequency 0: divergence."""
    out = []
    for real in (True, False):
        sel = (np.abs(r.imag) < 1e-6) if real else (r.imag > 1e-6)
        n = ((r.real > 1e-7) & sel).sum(1)
        for i in np.flatnonzero(np.diff(n)):
            j = i + (n[i + 1] > n[i])
            q = r[j][(r[j].real > 1e-7) & sel[j]]
            q = q[np.argmin(q.real)]
            out.append((0.5 * (U[i] + U[i + 1]), abs(q.imag) / 2 / np.pi, int(np.sign(n[i + 1] - n[i]))))
    return sorted(out)


def _table(job):
    locked, rake = job
    w = Wing(locked).set(rake=rake)
    U = np.arange(5.0, 45.0, 0.1)
    return w.ae.wind_off_modes(weightless=True)[0][:5], events(U, w.roots(U))


def export_class(kind):
    """Compiled class and, in start.mat, the parameters, the scaling of the states and a steady state for every one of ``CONDITIONS``."""
    from moyra.compiled.matlab import export
    from moyra.compiled.wing import CompiledWing

    name = f"CAD_{kind.upper()}_C"
    folder = HERE / "compiled" / name
    folder.mkdir(parents=True, exist_ok=True)
    w = Wing(kind == "locked")
    ae, sets, U = w.ae, {}, 6.0
    for key, kw in CONDITIONS.items():
        w.set(**kw)
        ae.set_values(U_inf=U)
        X = np.zeros(ae.nX) if key == "linear" else w.steady(U)
        sets[key] = dict(p={k: v for k, v in CompiledWing(ae).parameters.items()}, X0=X[:, None], T=ae.scaling(weightless=True), V0=U / SPEED_UNIT, k_speed=SPEED_UNIT, k_frequency=2.0)
    w.set(**CONDITIONS["horizontal"])
    states = 1e-2 * np.random.default_rng(0).standard_normal((ae.nX, 3))
    extra = dict(sets=sets, fold=ae.system.index("R") + 1 if kind == "free" else 0, L_w=L_W)
    print("written", export(CompiledWing(ae), folder, name, sets["linear"]["X0"][:, 0], free=("U_inf", "rake"), T=sets["linear"]["T"], class_folder=ae.export_matlab(str(folder), name), states=states, extra=extra))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", choices=("locked", "free"))
    a = ap.parse_args()
    if a.export:
        export_class(a.export)
        sys.exit()
    from concurrent.futures import ProcessPoolExecutor

    w = Wing(False)
    m = sum(q[0] for q in w.lumps.values()) + 2700 * THICK * width((np.arange(4000) + 0.5) / 4000 * HINGE_POINT[1]).mean() * L_W
    print(f"inner wing outboard of the clamp {1e3 * m:.1f} g with the densities of the note, wingtip {1e3 * w.cad.tips[-30.0][0]:.1f} g; spar of the CAD lighter than the beam by {1e3 * w.excess:.1f} g")
    for chi, (m, X, I, about) in sorted(w.cad.tips.items())[::5]:
        q = w.about_hinge(chi)
        print(f"wingtip at {chi:5.1f} deg: centre of mass {1e3 * q[1]:.2f} mm from the hinge axis, inertia about it {1e3 * q[2]:.4f}e-3 kg m^2 (note: {1e3 * about:.4f}e-3)")
    jobs = [(locked, rake) for locked in (True, False) for rake in (-35.0, -22.5, -10.0, 5.0, 20.0, 35.0)]
    with ProcessPoolExecutor(12) as pool:
        for (locked, rake), (f, ev) in zip(jobs, pool.map(_table, jobs)):
            print(f"{'locked' if locked else 'free':7s} rake {rake:5.1f}: wind off {np.round(f, 2)} Hz; " + "; ".join(f"{'unstable' if s > 0 else 'stable'} from {u:.1f} m/s ({'static' if q < 1e-3 else f'{q:.2f} Hz'})" for u, q, s in ev[:4]))
