"""Wing of the A320neo-class aircraft of IFASD-2026-0160, swept 25 deg forward, with raked folding wingtips, scaled to a wind-tunnel model of 1.2 m semi-span.

    python a320.py                         # scale factors and model data; frequencies, flutter and divergence speeds against the rake
    python a320.py --export free           # compiled/A320_FREE_C for coco_a320.m (needs JAX and MATLAB with a C compiler); also: locked

Data: ``data/a320.json``, written by ``a320_data.m`` from the aircraft of ``parfor_paramStudy_a320neo.m`` (20 % fuel, flare 10 deg): planform and masses.  Stiffness: ``data/reduction/``,
written by ``a320_reduction.m``, the 1D beam reduction of the Nastran decks of this aircraft (six unit loads in SOL 101, one deck for every rake).

Two scalings after Gu et al., AIAA 2024-0618, Fig. 3, with the length factor ``k`` and the density ratio ``r``:

                    speed       frequency     mass    stiffness EI, GJ    gravity that would be needed
    iso-Froude      sqrt(k)     1/sqrt(k)     r k^3   r k^5               1
    iso-frequency   k           1             r k^3   r k^6               k

Model: two exact beams, inner wing and wingtip, joined by the flared hinge; the unswept connector inside the fuselage as a link with springs for bending and torsion, fixed at the plane of
symmetry; lifting line with bound vortices and the image of the other wing.  Rake ``chi`` as in the paper: the stick of the wingtip keeps its length and the wingtip its mass; span, sweep
of its axis, area, stiffness and mass distribution follow from ``chi`` (``link``), so that ``rake`` is a continuation parameter.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from moyra.multibody.aero import ffwt_aeroelastic, graded_strips  # noqa: E402
from moyra.multibody.symbolic import gauss_points  # noqa: E402

SPAN, RHO, G = 1.2, 1.225, 9.81  # tunnel model: semi-span [m], air density [kg/m^3]; gravity [m/s^2]
FLARE = np.radians(10.0)
AOA = np.radians(4.0)  # root incidence with which the aircraft with free wingtips carries its weight at cruise (0.78, 31000 ft, no jig twist)
CONDITIONS = dict(  # keyword arguments of Wing.set
    froude_linear=dict(law="froude"), frequency_linear=dict(law="frequency"),  # no weight, no lift: flutter analysis of the paper
    froude_flight=dict(law="froude", gravity="tunnel", Aoa=AOA), frequency_flight=dict(law="frequency", gravity="scaled", Aoa=AOA),  # weight as in flight
    froude_hanging=dict(law="froude", gravity="tunnel", mount="hanging", Aoa=AOA), frequency_hanging=dict(law="frequency", gravity="tunnel", mount="hanging", Aoa=AOA),
    frequency_hanging_13=dict(law="frequency", gravity="tunnel", mount="hanging", Aoa=AOA, span=1.3))  # the same with a semi-span of 1.3 m
INCOMPRESSIBLE = 1e6  # speed of sound; the models run at Mach numbers below 0.25
# units of the parameters: exponents of mass, length, time
UNITS = dict(L_w=(0, 1, 0), c_root=(0, 1, 0), c_hinge=(0, 1, 0), c_tip=(0, 1, 0), rho_w=(1, -1, 0), Irot_w=(1, 1, 0), EIx_w=(1, 3, -2), EIz_w=(1, 3, -2), GJ_w=(1, 3, -2), rho_f=(1, -1, 0), Irot_f=(1, 1, 0),
             EIx_f=(1, 3, -2), EIz_f=(1, 3, -2), GJ_f=(1, 3, -2), L_c=(0, 1, 0), k_roll=(1, 2, -2),
             k_pitch=(1, 2, -2), m_b=(1, 0, 0), I_b=(1, 2, 0), rho_inf=(1, -3, 0), g=(0, 1, -2), a_inf=(0, 1, -1), **{f"{a}_{b}": u for b in ("engine", "gear", "hinge") for a, u in (("m", (1, 0, 0)), ("X", (0, 1, 0)), ("I", (1, 2, 0)))})


class Aircraft:
    """Full-scale data reduced to the parameters of the model.

    ``stiffness``: ``"deck"``, bending and torsion out of the beam reduction of the Nastran decks, or ``"sections"``, from the areas and moments of inertia of the wing box."""

    def __init__(self, file=HERE / "data" / "a320.json", tip_n_s=8, stiffness="deck"):
        if not file.exists():
            raise FileNotFoundError(f"{file} is missing: run a320_data.m first")
        d = self.d = json.loads(file.read_text())
        self.reduction = {t["rake"]: self._reduction(file.parent, t["rake"]) for t in d["tips"]} if stiffness == "deck" else None
        col = lambda v: np.ravel(v).astype(float)
        inner, wing = d["beams"]
        self.semispan, self.rho = d["semispan"], d["rho"]
        p0, p1 = col(wing["p0"]), col(wing["p1"])
        y0, y1 = abs(p0[1]), abs(p1[1])  # ends of the wing beam; the connector reaches from the centre line to y0
        self.slope = (p1[0] - p0[0]) / (y1 - y0)  # of the spar axis, aft positive
        self.sweep, self.y0, self.y1 = np.arctan(self.slope), y0, y1
        self.L = (y1 - y0) / np.cos(self.sweep)
        # ---- section properties at the span fraction x of the beam
        table = lambda v: (lambda x, e=col(wing["eta"]), v=v: float(np.interp(x, e, v)))
        self.beam = {n: table(col(wing[key]) * wing[f]) for n, key, f in (("EIx", "Iflap", "E"), ("EIz", "Ichord", "E"), ("GJ", "J", "G"))}
        self.polar, area = table((col(wing["Iflap"]) + col(wing["Ichord"])) * wing["rho"]), table(col(wing["A"]) * wing["rho"])
        # ---- connector: compliances add up along its length
        e = np.linspace(0, 1, 201)
        mean = lambda key: 1 / np.trapezoid(1 / np.interp(e, col(inner["eta"]), col(inner[key])), e)
        m = np.trapezoid(np.interp(e, col(inner["eta"]), col(inner["A"])), e) * inner["rho"] * y0 + sum(q["m"] for q in d["lumps"] if q["on"].startswith("Wing_Connector") and q["name"][:4] == "ribs")
        self.connector = dict(L_c=y0, k_roll=mean("Iflap") * inner["E"] / y0, k_pitch=mean("J") * inner["G"] / y0, m_b=m, I_b=np.array([m * y0**2 / 12, 0.05 * m, m * y0**2 / 12, 0, 0, 0]))
        if self.reduction:
            r = self.reduction[-25]
            self.beam = {n: r["wing"][n] for n in self.beam}
            self.connector.update(k_roll=1 / r["connector"]["EIx"], k_pitch=1 / r["connector"]["GJ"])
        # ---- ribs, secondary masses and fuel spread over the span, everything else lumped
        smear, lumps = [], {}
        for name in ("ribs", "wing_fuel"):
            smear.append(np.array([(abs(col(q["pos"])[1]), q["m"]) for q in d["lumps"] if q["on"] == "Wing_RHS" and q["name"].startswith(name)]))
        for q in d["lumps"]:
            y, name = abs(col(q["pos"])[1]), q["name"]
            offset = np.array([col(q["pos"])[0] - p0[0] - self.slope * (y - y0), 0.0, col(q["pos"])[2] - p0[2]])  # from the spar axis: aft, up
            if name.startswith(("engine", "ldg", "SAH")):
                lumps.setdefault({"e": "engine", "l": "gear", "S": "hinge"}[name[0]], []).append((y, q["m"], offset))
        self.at = {n: (v[0][0] - y0) / (y1 - y0) for n, v in lumps.items()}
        self.lumps = {}
        for n, v in lumps.items():
            m = np.array([a[1] for a in v])
            X = m @ np.array([a[2] for a in v]) / m.sum()
            self.lumps[n] = (m.sum(), X, sum(a[1] * ((a[2] - X) @ (a[2] - X) * np.eye(3) - np.outer(a[2] - X, a[2] - X)) for a in v))
        self.rho_w = lambda x: area(x) + float(sum(self._spread(v, y0 + x * (y1 - y0), np.cos(self.sweep)) for v in smear))
        self.chord = (*wing["chord"], 1.42308)  # root, hinge, tip
        self._tip(*gauss_points(tip_n_s))

    @staticmethod
    def _reduction(folder, rake):
        """Bays of the beam reduction of one deck: stiffness of wing and wingtip as functions of the fraction of their length, compliance ``sum(L / EI)`` of the connector.

        A bay gives the mean compliance between two nodes, which belongs to its centre; between the centres the logarithm of the stiffness is linear."""
        file = folder / "reduction" / f"rake_{rake:.0f}.json"
        if not file.exists():
            raise FileNotFoundError(f"{file} is missing: run a320_reduction.m first")
        d = json.loads(file.read_text())
        L, ends = np.array(d["L"]), {"connector": (0, d["root"] - 1), "wing": (d["root"] - 1, d["hinge"] - 1), "tip": (d["hinge"] - 1, len(d["L"]))}
        EI = {"EIx": np.array(d["EIflap"]), "EIz": np.array(d["EIchord"]), "GJ": np.array(d["GJ"])}

        def curve(v, length):
            at = (np.cumsum(length) - length / 2) / length.sum()
            v = np.log(v)
            at_, v_ = np.r_[0, at, 1], np.r_[v[0] - at[0] * (v[1] - v[0]) / (at[1] - at[0]), v, v[-1] + (1 - at[-1]) * (v[-1] - v[-2]) / (at[-1] - at[-2])]
            return lambda x: np.exp(np.interp(x, at_, v_))

        out = {part: {n: curve(v[i:j], L[i:j]) for n, v in EI.items()} for part, (i, j) in ends.items() if part != "connector"}
        i, j = ends["connector"]
        return dict(out, connector={n: float(np.sum(L[i:j] / v[i:j])) for n, v in EI.items()}, X=np.array(d["X"]), ends=ends, raw=d)

    @staticmethod
    def _spread(v, at, k):
        """Lumped masses ``(y, m)`` in a regular row as mass per length at the station ``at``, times ``k``: each one covers its share of the span."""
        y, m = v[np.argsort(v[:, 0])].T
        ends = np.concatenate([[y[0]], (y[1:] + y[:-1]) / 2, [y[-1]]])
        if m.size in (10, 11):  # fuel and mass correction: masses at the centres of the cells
            ends[0], ends[-1] = 2 * y[0] - ends[1], 2 * y[-1] - ends[-2]
        return np.where((at < ends[0] - 1e-9) | (at > ends[-1] + 1e-9), 0.0, np.interp(at, y, m / np.diff(ends))) * k

    def _tip(self, x, w):
        """Beam properties of the wingtip at the Gauss points ``x`` (weights ``w``) over the rake: polynomials in sin(chi)."""
        col = lambda v: np.ravel(v).astype(float)
        rows, prop, near = [], [], None
        for t in self.d["tips"]:
            dx, dy, _ = col(t["d"])
            arc, eta, at = np.hypot(dx, dy), col(t["eta"]), lambda v: np.interp(x, col(t["eta"]), col(v))
            beam, y, m = t["rho"] * at(t["A"]) * arc, col(t["at"]), col(t["m"])
            total = w @ beam + m.sum()
            centre = (w @ (beam * x) + m @ y) / total
            mu = beam + sum(self._spread(np.c_[y[k], m[k]], x, 1.0) for k in (slice(0, 7), slice(7, None)))  # ribs; correction to the same mass for every rake
            c = np.linalg.solve([[w @ mu, w @ (mu * x)], [w @ (mu * x), w @ (mu * x * x)]], [1.0, centre])  # exact mass and centre of mass
            rows.append((np.sin(np.radians(t["rake"])), dx, abs(dy), total, centre))
            EI = [self.reduction[t["rake"]]["tip"][n](x) for n in ("EIx", "EIz", "GJ")] if self.reduction else [t["E"] * at(t["Iflap"]), t["E"] * at(t["Ichord"]), t["G"] * at(t["J"])]
            prop.append((mu * (c[0] + c[1] * x), *EI, t["rho"] * (at(t["Iflap"]) + at(t["Ichord"]))))
        r, prop = self.tip_table, self.tip_prop = np.array(rows), np.array(prop)  # (rake, property, Gauss point)
        self.stick = float(np.mean(r[:, 2] / np.sqrt(1 - r[:, 0] ** 2)))
        self.shift = float(np.mean(self.stick * r[:, 0] - r[:, 1]))
        self.m_tip = float(r[:, 3].mean())
        near = prop[-1, :, 0].copy()  # chi = -25 deg, first Gauss point: value of the scalar parameters
        self.tip = dict(rho_f=self.m_tip / self.stick, EIx_f=near[1], EIz_f=near[2], GJ_f=near[3], Irot_f=near[4] * np.array([0.02, 1.0, 1.0]))
        near[0] = 1.0
        V = np.vander(r[:, 0], 7)
        fits = self.fits = np.linalg.lstsq(V, (prop / near[None, :, None]).reshape(len(r), -1), rcond=None)[0].reshape(7, 5, -1)
        self.fit_error = abs(np.tensordot(V, fits, 1) * near[None, :, None] / prop - 1).max()
        stick, shift = self.stick / self.L, self.shift / self.L

        def rake(xp, chi, L_w):
            """Rake [deg] to the parameters of the wingtip; lengths relative to the inner wing, so that it holds at every scale."""
            s, c = xp.sin(chi * np.pi / 180), xp.cos(chi * np.pi / 180)
            dx, dy = stick * s - shift, stick * c
            length = xp.sqrt(dx * dx + dy * dy)

            def poly(a):
                v = a[0]
                for b in a[1:]:
                    v = v * s + b
                return v

            dist = [[poly(fits[:, k, i]) for i in range(fits.shape[2])] for k in range(5)]
            return dict(L_f=L_w * length, Sweep_f=-xp.arctan(dx / dy), dist_rho_f=[v * stick / length for v in dist[0]],
                        **{f"dist_{n}_f": d for n, d in zip(("EIx", "EIz", "GJ", "Irot"), dist[1:])})

        self.rake = rake


def factors(law, span=SPAN, rho=RHO, aircraft=None):
    """Scale factors model/aircraft; ``law``: ``"froude"``, ``"frequency"`` or ``"full"`` (the aircraft itself)."""
    a = aircraft or Aircraft()
    if law == "full":
        return dict.fromkeys(("length", "density", "speed", "frequency", "mass", "stiffness", "gravity"), 1.0)
    k, r = span / a.semispan, rho / a.rho
    V = {"froude": np.sqrt(k), "frequency": k}[law]
    return dict(length=k, density=r, speed=V, frequency=V / k, mass=r * k**3, stiffness=r * V**2 * k**4, gravity=V**2 / k)


class Wing:
    """The model at any scale.  ``values``: full-scale parameters; :meth:`set` turns them into those of a tunnel model.

    Torsion needs five shape functions: the torsional stiffness falls by a factor of 65 from root to hinge, so that the wing twists mostly near the hinge."""

    def __init__(self, locked, n_theta=6, n_psi=3, n_phi=5, tip=(2, 2, 1), n_wing=12, n_tip=6, n_connector=1, n_s=12, tip_n_s=8, zeta=0.012, bound=True, stiffness="deck", masses=None, tip_masses=None):
        a = self.aircraft = Aircraft(tip_n_s=tip_n_s, stiffness=stiffness)
        self.locked = locked
        strips = graded_strips(n_wing, n_tip, a.stick / a.L)
        self.ae = ae = ffwt_aeroelastic(*strips, n_theta=n_theta, n_psi=n_psi, n_phi=n_phi, n_s=n_s, locked=locked, distributed=True, masses=masses or dict(sorted(a.at.items())), tip_masses=tip_masses,
                                          tip=tip, tip_n_s=tip_n_s, bound=bound, connector=True, n_connector=n_connector)
        w = -a.sweep  # rotation about z (up): negative for aft sweep
        turn = np.array([[np.cos(w), np.sin(w), 0], [-np.sin(w), np.cos(w), 0], [0, 0, 1.0]])  # world to section axes
        ae.system.set_distribution("wing_R", rho=a.rho_w, Irot=[lambda x: 0.02 * a.polar(x), a.polar, a.polar], **a.beam)
        ae.set_values(L_w=a.L, c_root=a.chord[0], c_hinge=a.chord[1], c_tip=a.chord[2], x_ea=0.3, Sweep_w=w, Lambda=-FLARE, g_v=(0, 0, -1), g=0.0, Aoa=0.0, rho_inf=a.rho, a_inf=INCOMPRESSIBLE, **a.tip, **a.connector)
        for n, (m, X, I) in a.lumps.items():
            if not hasattr(ae.p, f"m_{n}"):
                continue  # the wing was asked for with other masses
            ae.set_values(**{f"m_{n}": m, f"X_{n}": turn @ X, f"I_{n}": np.r_[np.diag(turn @ I @ turn.T), np.zeros(len(getattr(ae.p, f"I_{n}").value) - 3)]})
        ae.system.link("rake", -25.0, a.rake, uses=("L_w",), comment="rake of the wingtip chi [deg], aft positive; determines L_f, Sweep_f and the dist_..._f")
        self.f0 = ae.set_modal_damping(zeta, weightless=True) if zeta else None
        self.C0 = ae.C_s.copy()
        self.values = {k: np.array(getattr(ae.p, k).value, dtype=float) for k in UNITS if hasattr(ae.p, k)}
        self.values["g"] = np.array(G)

    def set(self, law="full", gravity="none", mount="horizontal", Aoa=0.0, rake=-25.0, **scale):
        """Parameters of the model scaled after ``law``.  ``gravity``: ``"none"``, ``"scaled"`` (as the law demands) or ``"tunnel"`` (9.81 m/s^2); ``mount``: ``"horizontal"`` (weight against
        the lift) or ``"hanging"`` (weight along the span)."""
        f = self.factor = factors(law, aircraft=self.aircraft, **scale)
        k = lambda u: f["mass"] ** u[0] * f["length"] ** u[1] * (f["length"] / f["speed"]) ** u[2]
        v = {n: self.values[n] * k(UNITS[n]) for n in self.values}
        v["g"] = {"none": 0.0, "scaled": v["g"], "tunnel": G}[gravity]
        self.ae.set_values(**v, Aoa=Aoa, rake=rake, g_v=dict(horizontal=(0, 0, -1), hanging=(0, 1, 0))[mount])
        self.ae.C_s = self.C0 * k((1, 2, -1))
        return self

    def roots(self, U, X=None, **over):
        """Eigenvalues for the airspeeds ``U`` [m/s] of this scale about the state ``X`` (default: undeformed).  At a fixed state at rest the Jacobian is a polynomial of the
        airspeed (powers -1 to 5): seven evaluations give all of them."""
        X, U = np.zeros(self.ae.nX) if X is None else X, np.atleast_1d(np.asarray(U, float))
        J = lambda u: self.ae.jacobian(X, U_inf=u, **over)
        ref, n = 230.0 * self.factor["speed"], np.arange(-1, 6)
        at = np.linspace(0.2, 2.2, 7)
        P = np.tensordot(np.linalg.inv(at[:, None] ** n.astype(float)), np.array([J(u * ref) for u in at]), 1)
        A = lambda u: np.tensordot((u[:, None] / ref) ** n.astype(float), P, 1)
        test = np.array([1.03 * ref])
        assert abs(A(test)[0] - J(test[0])).max() < 1e-7 * abs(A(test)).max()
        return np.linalg.eigvals(A(U))


def events(U, r):
    """Changes of stability along ``U``: list of ``(airspeed, frequency [Hz], +1 unstable / -1 stable again)``; frequency 0: divergence.  Counts unstable roots, pairs and real ones apart."""
    out = []
    for real in (True, False):
        sel = (np.abs(r.imag) < 1e-6) if real else (r.imag > 1e-6)
        n = ((r.real > 1e-7) & sel).sum(1)
        for i in np.flatnonzero(np.diff(n)):
            j = i + (n[i + 1] > n[i])
            q = r[j][(r[j].real > 1e-7) & sel[j]]
            q = q[np.argmin(q.real)]  # the one that has just crossed
            if q.real < 2.0 * np.abs(q.imag) + 2.0:
                out.append((0.5 * (U[i] + U[i + 1]), abs(q.imag) / 2 / np.pi, int(np.sign(n[i + 1] - n[i]))))
    return sorted(out)


def start_sets(w, kind, conditions=CONDITIONS):
    """Parameters, scaling of the states and a steady state for the conditions, to start COCO from."""
    from moyra.compiled.wing import CompiledWing

    ae, sets = w.ae, {}
    for key in conditions:
        kw = CONDITIONS[key]
        w.set(**kw)
        U, X = 60.0 * w.factor["speed"], np.zeros(ae.nX)
        ae.set_values(U_inf=U)
        T = ae.scaling(weightless=True)
        if not key.endswith("linear"):
            if kind == "free" and key.endswith("flight"):
                X[ae.system.index("R")] = -0.5
            X = ae.equilibrium(X, max_step=0.15)
        P = {k: v for k, v in CompiledWing(ae).parameters.items()}
        sets[key] = dict(p=P, X0=X[:, None], T=T, V0=60.0, **{f"k_{k}": v for k, v in w.factor.items()})
    return sets


def export_class(kind):
    """Compiled class and, in start.mat, the result of :func:`start_sets`."""
    from moyra.compiled.matlab import export
    from moyra.compiled.wing import CompiledWing

    name = f"A320_{kind.upper()}_C"
    folder = HERE / "compiled" / name
    folder.mkdir(parents=True, exist_ok=True)
    w = Wing(kind == "locked")
    ae, sets = w.ae, start_sets(w, kind)
    w.set("froude", gravity="tunnel", Aoa=AOA)
    ae.set_values(U_inf=20.0)
    states = 1e-2 * np.random.default_rng(0).standard_normal((ae.nX, 3))
    extra = dict(sets=sets, fold=ae.system.index("R") + 1 if kind == "free" else 0, L_w=w.aircraft.L)
    print("written", export(CompiledWing(ae), folder, name, sets["froude_linear"]["X0"][:, 0], free=("U_inf", "rake"), T=sets["froude_linear"]["T"],
                            class_folder=ae.export_matlab(str(folder), name), states=states, extra=extra))


def _table(kind):
    w = Wing(kind == "locked")
    U, rows = np.arange(60.0, 420.0, 0.5), []
    for rake in (-60, -45, -25, -5, 15, 30, 45, 60):
        w.set("full", rake=rake)
        rows.append((rake, events(U, w.roots(U))))
    return w.set("full").ae.wind_off_modes(weightless=True)[0][:7], rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", choices=("locked", "free"))
    ap.add_argument("--sets", nargs="+", metavar=("KIND", "CONDITION"), help="conditions added after the export: KIND (free or locked) and their names; no compilation")
    a = ap.parse_args()
    if a.sets:
        from scipy.io import savemat

        savemat(HERE / "compiled" / f"A320_{a.sets[0].upper()}_C" / "more.mat", dict(sets=start_sets(Wing(a.sets[0] == "locked"), a.sets[0], a.sets[1:])))
        sys.exit()
    if a.export:
        export_class(a.export)
        sys.exit()
    from multiprocessing import Pool

    craft = Aircraft()
    print(f"half wing {craft.d['semispan']:.1f} m, scaled to {SPAN} m")
    for law in ("froude", "frequency"):
        f = factors(law, aircraft=craft)
        print(f"iso-{law}: " + ", ".join(f"{k} {v:.4g}" for k, v in f.items()))
        print("   " + ", ".join(f"{n} at root {craft.beam[n](0) * f['stiffness']:.3g}, at hinge {craft.beam[n](1) * f['stiffness']:.3g} N m^2" for n in ("EIx", "GJ")) + f"; wingtip {1e3 * craft.m_tip * f['mass']:.1f} g")
    with Pool(2) as p:
        for kind, (f0, rows) in zip(("locked", "free"), p.map(_table, ("locked", "free"))):
            print(f"wingtip {kind}: wind-off frequencies of the aircraft [Hz]", np.round(f0, 2))
            for rake, ev in rows:
                print(f"   rake {rake:4d}: " + "; ".join(f"{'unstable' if s > 0 else 'stable'} from {u:.0f} m/s ({'static' if f < 1e-3 else f'{f:.2f} Hz'})" for u, f, s in ev[:4]))
