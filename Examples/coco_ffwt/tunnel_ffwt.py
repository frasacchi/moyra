"""Wind-tunnel wing with flared folding wingtip (paper, section VII, Table 2) and its export for the continuation in MATLAB/COCO.

    python tunnel_ffwt.py            # writes the class @TUNNEL_FFWT and tunnel_ffwt_start.mat next to this file

From Table 2: planform, sweep, hinge station and flare, spar (taper, thickness, material), beam axis at the quarter chord, total masses,
ballast mass, wingtip mass and centre of mass.  ASSUMED, because the table does not give them: the mass that is neither spar nor ballast
(printed panels, fittings; 1.0 kg) is distributed like the chord with its centre of mass at 42 % chord; the ballast is five equal lumps
20 mm ahead of the beam axis; the inertia of the wingtip is that of a plate.  The model hangs vertically (gravity along the span): the paper
does not state it, but only this reproduces its Table 3 (see ``python tunnel_ffwt.py --frequencies``).

World axes: x along the flow, y along the span, z normal to the wing.  Aft sweep and load-alleviating flare are negative in these axes.
"""
import argparse
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from moyra.multibody.aero import ffwt_aeroelastic  # noqa: E402

BALLAST = {f"b{i}": xi for i, xi in enumerate((0.48, 0.59, 0.70, 0.81, 0.92), 1)}
SWEEP, FLARE = np.radians(8.0), np.radians(15.0)
TABLE3 = dict(free=(1.14, 2.23, 11.11, 17.67, 28.88, 30.94), locked=(1.62, 8.15, 17.67, 22.03, 29.25, 43.94))


def tunnel_model(n_theta=5, n_psi=3, n_phi=3, n_wing=10, n_tip=5, locked=False, zeta=0.0045):
    """:class:`~moyra.multibody.aero.AeroelasticSystem` of the tunnel model; ``zeta``: modal structural damping ratio (Table 3: 0.45 %).

    The 11 Hz instability needs three chordwise functions: with ``n_psi=2`` it does not disappear again at higher airspeeds.
    """
    ae = ffwt_aeroelastic(n_wing, n_tip, n_theta=n_theta, n_psi=n_psi, n_phi=n_phi, locked=locked, distributed=True, cg=True, masses=BALLAST)
    E, G, rho_al, t = 72e9, 72e9 / 2.66, 2810.0, 4e-3
    L = 0.926 / np.cos(SWEEP)
    width = lambda x: 0.050 - 0.016 * x
    chord = lambda x: 0.177 - (0.177 - 0.1202) * x
    spar = lambda x: rho_al * width(x) * t
    other = (1.728 - 0.300 - L * rho_al * 0.042 * t) / L
    panel = lambda x: other * chord(x) / chord(0.5)
    rho = lambda x: spar(x) + panel(x)
    arm = lambda x: (0.42 - 0.25) * chord(x)
    I_pitch = lambda x: spar(x) * width(x) ** 2 / 12 + panel(x) * (0.25 * chord(x)) ** 2 + spar(x) * panel(x) / rho(x) * arm(x) ** 2
    zero = lambda x: 0.0
    ae.system.set_distribution("wing_R", rho=rho, EIx=lambda x: E * width(x) * t**3 / 12, EIz=lambda x: E * t * width(x) ** 3 / 12,
                               GJ=lambda x: G * width(x) * t**3 / 3 * (1 - 0.63 * t / width(x)),
                               Irot=[lambda x: 0.02 * I_pitch(x), I_pitch, I_pitch], Xcg=[lambda x: panel(x) * arm(x) / rho(x), zero, zero])
    ae.set_values(L_w=L, L_f=0.2316 / np.cos(SWEEP), c_root=0.177, c_hinge=0.1202, c_tip=0.106, x_ea=0.25, Sweep_w=-SWEEP, Sweep_f=-SWEEP,
                  Lambda=-FLARE, g_v=(0, 1, 0), m_f=0.233, X_f=(0.011, 0.116, 0.0), I_f=(1.15e-3, 2.2e-4, 1.35e-3, 0, 0, 0),
                  **{f"m_{b}": 0.060 for b in BALLAST}, **{f"X_{b}": (-0.020, 0, 0) for b in BALLAST})
    if zeta:
        ae.set_modal_damping(zeta)
    return ae


def frequencies():
    for kind in ("free", "locked"):
        ae = tunnel_model(5, 2, 3, 2, 1, locked=kind == "locked", zeta=0.0)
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frequencies", action="store_true", help="compare the wind-off frequencies with Table 3")
    if ap.parse_args().frequencies:
        frequencies()
    else:
        print("written", export()[2])
