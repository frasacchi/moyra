"""Film of the tunnel wing with its aerodynamic mesh while it becomes unstable.

    python animate_ffwt.py --time 12 --disturbance 2        # 8 deg, 21 m/s: 2.4 Hz flutter of wingtip and first bending
    python animate_ffwt.py --U 35 --aoa 5 --time 6 --start 4 --speed 0.1 --disturbance 6     # 11 Hz flutter, ten times slower
    python animate_ffwt.py --U 34 --aoa 0 --sweep 20 --time 6           # static divergence of the wing swept 20 deg forward

The wing starts at its (unstable) equilibrium with a small disturbance along the least stable mode.  Any other states can be shown with
``moyra.multibody.visual.animate(ae, t, X, file)``.
"""
import argparse

import numpy as np

from tunnel_ffwt import HERE, tunnel_model  # noqa: I001  (puts moyra on the path)
from moyra.multibody.visual import animate


def unstable_motion(ae, T, disturbance=np.radians(1.0), dt=0.005):
    """Motion from the equilibrium, disturbed by the least stable mode (oscillatory or not) scaled to ``disturbance`` of fold angle."""
    X = ae.equilibrium()
    lam, vec = np.linalg.eig(ae.jacobian(X))
    i = np.argmax(np.where(lam.imag > -1e-6, lam.real, -np.inf))
    mode = vec[:, i] / vec[ae.nz - 1, i]
    print(f"equilibrium fold {np.degrees(X[ae.nz - 1]):.1f} deg; least stable mode {lam[i].imag / 2 / np.pi:.2f} Hz, growth rate {lam[i].real:+.3f} 1/s")
    t = np.arange(0.0, T + dt / 2, dt)
    return t, ae.simulate(X + disturbance * mode.real, t), lam[i]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--U", type=float, default=21.0, help="airspeed [m/s]")
    ap.add_argument("--aoa", type=float, default=8.0, help="root angle of attack [deg]")
    ap.add_argument("--sweep", type=float, default=-8.0, help="sweep of wing and wingtip [deg], forward positive")
    ap.add_argument("--time", type=float, default=16.0, help="simulated time [s]")
    ap.add_argument("--start", type=float, default=0.0, help="beginning of the film [s]")
    ap.add_argument("--speed", type=float, default=1.0, help="seconds of motion per second of film")
    ap.add_argument("--disturbance", type=float, default=1.0, help="initial disturbance of the fold angle [deg]")
    ap.add_argument("--color", default="alpha_eff", choices=("alpha_eff", "alpha", "lift"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ae = tunnel_model()
    ae.set_values(U_inf=a.U, Aoa=np.radians(a.aoa), Sweep_w=np.radians(a.sweep), Sweep_f=np.radians(a.sweep))
    t, X, lam = unstable_motion(ae, a.time, np.radians(a.disturbance))
    k = t >= a.start
    kind = "flutter" if lam.imag > 1e-6 else "divergence"
    swept = f"{abs(a.sweep):g} deg {'forward' if a.sweep > 0 else 'aft'} sweep"
    file = a.out or str(HERE / "results" / f"{kind}_{a.U:g}ms_{a.aoa:g}deg_{swept.replace(' ', '')}.gif")
    (HERE / "results").mkdir(exist_ok=True)
    print("written", animate(ae, t[k], X[:, k], file, speed=a.speed, color=a.color,
                             title=f"{kind.capitalize()}: {a.U:g} m/s, {a.aoa:g} deg angle of attack, {swept}"))
