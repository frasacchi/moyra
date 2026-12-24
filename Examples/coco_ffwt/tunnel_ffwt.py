"""Wind-tunnel wing with flared folding wingtip (paper, section VII, Table 2) and its export for the continuation in MATLAB/COCO.

    python tunnel_ffwt.py                  # writes the class @TUNNEL_FFWT and tunnel_ffwt_start.mat next to this file
    python tunnel_ffwt.py --compiled       # the same model compiled with JAX, in compiled/TUNNEL_FFWT_C (needs JAX and MATLAB with a C compiler)
    python tunnel_ffwt.py --frequencies    # wind-off frequencies against Table 3 of the paper

Sources of the data:

* paper, Table 2: planform, sweep, hinge station and flare, spar (taper, thickness, material), total masses, ballast masses, mass and
  spanwise centre of mass of the wingtip;
* paper, Fig. 7 (vector graphics, measured): the ballast of panels 5-9 is one mass ahead of and one behind the spar, about 30 mm from its centre line; the ballast of the
  wingtip is 163 mm outboard of the hinge at 0.20 c;
* itemised masses of the same article (``build_ffwt_nst.m``: printed bodies, covers, bolts, markers, aileron, wiring): mass, centre of mass and
  inertia of every panel and of the wingtip, without the ballast rods of that build, which differ from the paper's.  With the ballast of
  the paper they add up to 1.77 kg instead of 1.728 kg; the panels are scaled to the total of the paper.

Beam axis in the chord: the leading edge is parallel to the spar, 44 mm ahead of its centre line (Fig. 7, itemised build; confirmed).
The axis therefore moves from 0.25 c at the root (the value in Table 2) to 0.37 c at the hinge and 0.42 c at the tip,
and the quarter chord moves ahead of it.  This is ``k_ea=1``, the default; ``k_ea=0`` puts the axis at 0.25 c everywhere, for comparison.

The model hangs vertically: gravity acts along the span, towards the wingtip.

World axes: x along the flow, y along the span, z normal to the wing.  Aft sweep and load-alleviating flare are negative in these axes.
"""
import argparse
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from moyra.multibody.aero import ffwt_aeroelastic, graded_strips  # noqa: E402

# Panels 1-9 without ballast rods: outboard edge (fraction of the inner span), mass [g], centre of mass aft of the spar axis [mm], pitch
# inertia about it [kg m^2 per m span]
PANELS = np.array([(1 / 14, 77.8, 23.6, 2.779e-3), (2 / 14, 76.3, 21.4, 2.638e-3), (3 / 14, 74.2, 21.1, 2.368e-3), (4 / 14, 72.7, 19.7, 2.232e-3),
                   (6 / 14, 133.4, 17.3, 1.979e-3), (8 / 14, 125.1, 15.4, 1.660e-3), (10 / 14, 125.6, 11.9, 1.439e-3),
                   (12 / 14, 110.4, 10.0, 1.146e-3), (1.0, 125.0, 9.3, 0.743e-3)])
WIRING = (0.1367, 0.0458)  # kg/m at the root and at the hinge, at mid chord
HINGE = 0.0183  # kg, inboard half of the hinge
# Ballast pairs of panels 5-9: fraction of the inner span, distance of the two masses from the spar axis [m] (Fig. 7); 30 g each
BALLAST = {"b5": (0.398, 0.0322), "b6": (0.527, 0.0311), "b7": (0.651, 0.0302), "b8": (0.778, 0.0287), "b9": (0.891, 0.0280)}
SWEEP, FLARE = np.radians(8.0), np.radians(15.0)
EA = 0.25 * 0.177  # m, leading edge to spar axis, constant along the span
chord = lambda x: 0.177 - (0.177 - 0.1202) * x  # inner wing
TABLE3 = dict(free=(1.14, 2.23, 11.11, 17.67, 28.88, 30.94), locked=(1.62, 8.15, 17.67, 22.03, 29.25, 43.94))


def wing_masses(L, k_ea):
    """Spanwise fits of mass, first moment and pitch inertia (about the beam axis) per length of everything but spar, ballast and hinge."""
    edge = np.concatenate([[0.0], PANELS[:, 0]])
    mid, width = (edge[1:] + edge[:-1]) / 2, np.diff(edge)
    m = PANELS[:, 1] * 1e-3 / (width * L)
    wire = WIRING[0] + (WIRING[1] - WIRING[0]) * mid
    axis = 0.25 * chord(mid) + k_ea * (EA - 0.25 * chord(mid))  # from the leading edge
    d, dw = EA + PANELS[:, 2] * 1e-3 - axis, 0.5 * chord(mid) - axis
    fit = lambda y: np.polynomial.Polynomial.fit(mid, y, 2, domain=[0, 1], window=[0, 1], w=np.sqrt(width))
    return fit(m + wire), fit(m * d + wire * dw), fit(PANELS[:, 3] + m * d**2 + wire * dw**2)


def tip_masses(k_ea, sweep=SWEEP):
    """Mass, centre of mass (tip axes, from the hinge point on the spar axis) and inertia of the wingtip."""
    m_tot, m_b, s_tot, s_b = 0.233, 0.060, 0.116, 0.163  # paper; spanwise distances from the hinge
    m_s = m_tot - m_b  # printed structure and hardware
    s_s = (m_tot * s_tot - m_b * s_b) / m_s
    c_h, slope = 0.1202, (0.106 - 0.1202) / 0.2316
    axis = lambda s: 0.25 * (c_h + slope * s) + k_ea * (EA - 0.25 * (c_h + slope * s))  # beam axis from the leading edge
    d_s, d_b = 0.0525 - axis(s_s), 0.20 * (c_h + slope * s_b) - axis(s_b)  # chordwise distances from the beam axis
    R = np.array([[np.cos(sweep), -np.sin(sweep)], [np.sin(sweep), np.cos(sweep)]])  # (aft, span) to tip axes
    x = lambda d, s: R @ [d + s * np.tan(sweep), s]
    xs, xb = x(d_s, s_s), x(d_b, s_b)
    X = (m_s * xs + m_b * xb) / m_tot
    J = m_s / 0.2167 * np.array([[1.024e-3, 0.0], [0.0, 1.59e-4]])  # structure: chord axis, span axis
    for m, y in ((m_s, xs - X), (m_b, xb - X)):
        J += m * (y @ y * np.eye(2) - np.outer(y, y))
    return m_tot, (X[0], X[1], 0.0), (J[0, 0], J[1, 1], J[0, 0] + J[1, 1], J[0, 1], 0.0, 0.0)


def tunnel_model(n_theta=5, n_psi=3, n_phi=3, n_wing=10, n_tip=6, locked=False, zeta=0.0045, k_ea=1.0, sweep=SWEEP, carriage=None):
    """:class:`~moyra.multibody.aero.AeroelasticSystem` of the tunnel model; ``zeta``: modal structural damping ratio (Table 3: 0.45 %).

    ``k_ea``: 1 for the leading edge parallel to the spar, as built (beam axis from 0.25 c at the root to 0.37 c at the hinge), 0 for the axis at
    0.25 c along the whole span.  The masses keep their distance from the leading edge.
    ``n_wing, n_tip``: strips, graded towards the hinge and the tip.
    ``sweep``: of wing and wingtip [rad], positive aft; ``-SWEEP`` is the same wing swept forward, with chords, masses and the flare of the hinge relative to the flow unchanged.
    ``carriage``: mass [kg] of a carriage that carries the root and slides without friction normal to the wing (coordinate ``plunge``); ``None``: root fixed.

    The 11 Hz instability needs three chordwise functions: with ``n_psi=2`` it does not disappear again at higher airspeeds.
    """
    lumps = {name: xi for name, (xi, _) in BALLAST.items()} | {"hinge": 1.0}
    ae = ffwt_aeroelastic(*graded_strips(n_wing, n_tip, 0.2316 / 0.926), n_theta=n_theta, n_psi=n_psi, n_phi=n_phi, locked=locked, distributed=True, cg=True, masses=lumps,
                          **({} if carriage is None else dict(support=("plunge",), support_spring=True)))
    E, G, rho_al, t = 72e9, 72e9 / 2.66, 2810.0, 4e-3
    L = 0.926 / np.cos(SWEEP)
    width = lambda x: 0.050 - 0.016 * x
    spar = lambda x: rho_al * width(x) * t
    fits = wing_masses(L, k_ea)
    x, w = np.polynomial.legendre.leggauss(8)
    k = (1.728 - 0.300 - HINGE - L * rho_al * 0.042 * t) / (L * fits[0]((x + 1) / 2) @ w / 2)  # to the total mass of the paper
    m, S, J = (lambda x, f=f: k * f(x) for f in fits)
    rho = lambda x: spar(x) + m(x)
    I_pitch = lambda x: spar(x) * width(x) ** 2 / 12 + J(x) - S(x) ** 2 / rho(x)
    zero = lambda x: 0.0
    ae.system.set_distribution("wing_R", rho=rho, EIx=lambda x: E * width(x) * t**3 / 12, EIz=lambda x: E * t * width(x) ** 3 / 12,
                               GJ=lambda x: G * width(x) * t**3 / 3 * (1 - 0.63 * t / width(x)),
                               Irot=[lambda x: 0.02 * I_pitch(x), I_pitch, I_pitch], Xcg=[lambda x: np.cos(SWEEP) * S(x) / rho(x), zero, zero])
    m_f, X_f, I_f = tip_masses(k_ea, sweep)
    ae.set_values(L_w=L, L_f=0.2316 / np.cos(SWEEP), c_root=0.177, c_hinge=0.1202, c_tip=0.106, x_ea=0.25, k_ea=k_ea, Sweep_w=-sweep, Sweep_f=-sweep,
                  Lambda=-FLARE, g_v=(0, 1, 0), m_f=m_f, X_f=X_f, I_f=I_f, m_hinge=HINGE, X_hinge=(0.015, 0, 0),
                  **{f"m_{b}": 0.060 for b in BALLAST}, **{f"I_{b}": (0.0, 0.060 * d**2, 0.060 * d**2) for b, (_, d) in BALLAST.items()})
    if carriage is not None:
        ae.set_values(m_b=carriage, I_b=(1.0, 1.0, 1.0, 0, 0, 0), k_plunge=1e8, d_plunge=0.0)  # held: the damping belongs to the modes of the wing with fixed root
    if zeta:
        ae.set_modal_damping(zeta, weightless=False)
    if carriage is not None:
        ae.set_values(k_plunge=0.0)
    return ae


def frequencies():
    for kind in ("free", "locked"):
        ae = tunnel_model(5, 3, 3, 2, 1, locked=kind == "locked", zeta=0.0)
        print(f"{kind:7s} paper, Table 3        ", TABLE3[kind])
        for name, gv in (("hanging", (0, 1, 0)), ("horizontal", (0, 0, -1))):
            ae.set_values(g_v=gv)
            z0 = np.zeros(ae.nz)
            if kind == "free" and name == "horizontal":
                z0[-1] = -1.5
            print(f"{'':7s} model, {name:16s}", tuple(ae.wind_off_modes(z0)[0][:6].round(2)))


def export(folder=HERE, U=10.0, Aoa=np.radians(5.0)):
    """Export the class and an equilibrium at the airspeed ``U`` to start from."""
    from scipy.io import savemat

    ae = tunnel_model()
    ae.set_values(U_inf=U, Aoa=Aoa)
    X = ae.equilibrium()
    path = ae.export_matlab(str(folder), "TUNNEL_FFWT")
    savemat(str(pathlib.Path(folder) / "tunnel_ffwt_start.mat"), dict(X0=X[:, None], U0=U, Aoa0=Aoa, fold=ae.nz, T=ae.scaling()))
    return ae, X, path


def export_compiled(folder=HERE / "compiled" / "TUNNEL_FFWT_C", U=10.0, Aoa=np.radians(5.0), build=True):
    """The class of :func:`export` with compiled ``get_dXdt, get_dFdX, get_dFdP``; all other functions (mesh, loads, film) stay the same."""
    from moyra.compiled.matlab import export as export_folder
    from moyra.compiled.wing import CompiledWing

    ae = tunnel_model()
    ae.set_values(U_inf=U, Aoa=Aoa)
    X = ae.equilibrium()
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cls = ae.export_matlab(str(folder), folder.name)
    states = X[:, None] + 1e-2 * np.random.default_rng(0).standard_normal((ae.nX, 3)) * [0.0, 1.0, 5.0]
    return export_folder(CompiledWing(ae), folder, folder.name, X, free=("U_inf", "Aoa", "Sweep_f"), T=ae.scaling(), class_folder=cls, states=states,
                         extra=dict(U0=U, Aoa0=Aoa, fold=ae.nz), build=build)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frequencies", action="store_true", help="compare the wind-off frequencies with Table 3")
    ap.add_argument("--compiled", action="store_true", help="export the compiled class")
    a = ap.parse_args()
    if a.frequencies:
        frequencies()
    elif a.compiled:
        print("written", export_compiled())
    else:
        print("written", export()[2])
