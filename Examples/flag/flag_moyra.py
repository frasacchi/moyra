"""The flag of ``flag_from_scratch.py`` as a multibody system: four geometrically exact flexible beams and spherical joints.

    python flag_moyra.py                       # checks and comparison with flag_from_scratch.py, about 1 min
    python flag_moyra.py --n 2 --time 1 --film # results/flag_beams.gif

Every leg is a ``FloatingBeamBody``: root frame (position, quaternion) and bending angles expanded in shape functions.  Joints are rows of
``A u = 0`` on the velocities, the accelerations follow from Udwadia and Kalaba.  Corner k joins the tip of leg k to the root of leg k+1; the
root of the first leg is held by a spherical joint on the ground.
"""
import argparse
import pathlib
import sys

import numpy as np
from scipy.integrate import solve_ivp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from flag_from_scratch import CORNERS, D, G_V, OMEGA0, PROP, Flag, film  # noqa: E402
from moyra.beam.euler_beam import EulerChebyshevBeam  # noqa: E402
from moyra.multibody import FloatingBeamBody, GroundBody, Joint, MultibodySystem  # noqa: E402
from moyra.multibody.bodies import quaternion_rotation  # noqa: E402


class FlexibleFlag:
    def __init__(self, n=3, g=G_V, W=PROP["W"], H=PROP["H"], m=PROP["m"], EI=PROP["EI"], n_s=8, n_g=6):
        """``n``: shape functions per bending direction and leg.  Twist (n_phi) does not move the axis of a round rod: left out."""
        self.P, I = CORNERS(W, H), m * D**2 / 16
        self.legs = [FloatingBeamBody(EulerChebyshevBeam(L, m, (I, 2 * I, I), EI, 0.0, EI, n_theta=n, n_psi=n, n_s=n_s, n_g=n_g), g, name=f"leg {k}")
                     for k, L in enumerate((W, H, W, H))]
        joints = [Joint("spherical", self.legs[k], self.legs[(k + 1) % 4], {"at": "tip"}, {"at": "root"}) for k in range(4)]
        joints.append(Joint("spherical", GroundBody(), self.legs[0], {}, {"at": "root"}))
        self.system = MultibodySystem(self.legs, joints)

    def initial_state(self, omega=OMEGA0):
        """Straight legs, rigid rotation ``omega`` about corner A."""
        xs, us = [], []
        for k, leg in enumerate(self.legs):
            a, b = self.P[k], self.P[(k + 1) % 4]
            ey = (b - a) / np.linalg.norm(b - a)
            ez = np.array([0.0, 1.0, 0.0])  # normal of the flag
            R0 = np.column_stack([np.cross(ey, ez), ey, ez])
            xs.append(leg.initial_state(a, R0))
            us.append(np.concatenate([R0.T @ np.cross(omega, a), R0.T @ omega, np.zeros(leg.nq)]))
        return self.system.pack(xs, [], us)

    def simulate(self, t, omega=OMEGA0, rtol=1e-6, atol=1e-8):
        sol = solve_ivp(self.system.rhs, (t[0], t[-1]), self.initial_state(omega), "RK45", t, rtol=rtol, atol=atol)
        self.evaluations = sol.nfev
        return sol.y

    def points(self, Y, n=8):
        """Axis of the legs at ``n`` stations each: ``(states, 4 n, 3)``, leg after leg."""
        out = np.zeros((Y.shape[1], 4 * n, 3))
        for i in range(Y.shape[1]):
            for k, (leg, x) in enumerate(zip(self.legs, self.system.split(Y[:, i])[0])):
                p = leg.beam.position(x[7:], np.arange(n) / n * leg.beam.L)
                out[i, k * n : (k + 1) * n] = x[:3] + p @ quaternion_rotation(x[3:7]).T
        return out

    def energy(self, y):
        xs, _, us = self.system.split(y)
        return sum(leg.energy(x, u) for leg, x, u in zip(self.legs, xs, us))

    def gaps(self, y):
        """Distances between the joined points."""
        xs, _, _ = self.system.split(y)
        tip = [leg.anchor_pose(x, at="tip")[0] for leg, x in zip(self.legs, xs)]
        return np.array([np.linalg.norm(tip[k] - xs[(k + 1) % 4][:3]) for k in range(4)] + [np.linalg.norm(xs[0][:3])])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--time", type=float, default=0.5)
    ap.add_argument("--film", action="store_true")
    a = ap.parse_args()
    import time

    flag, t = FlexibleFlag(a.n), np.linspace(0, a.time, int(round(50 * a.time)) + 1)
    s = flag.system
    print(f"{s.NU} velocities, {s.constraint_matrix(s.split(flag.initial_state())[0]).shape[0]} constraints")
    t0 = time.time()
    Y = flag.simulate(t)
    P = flag.points(Y)
    E = np.array([flag.energy(y) for y in Y.T])
    print(f"{flag.evaluations} evaluations, {time.time() - t0:.0f} s; energy change {np.ptp(E):.1e} J, largest gap {max(flag.gaps(y).max() for y in Y.T):.1e} m, "
          f"velocity residual {max(np.abs(s.velocity_residual(y)).max() for y in Y.T):.1e} m/s")
    for N in (4, 8, 16):
        r = Flag(N).simulate(t)[0]
        print(f"chain with {N:2d} segments per leg: largest distance of the corners {np.linalg.norm(r[:, ::N] - P[:, ::8], axis=2).max() * 1e3:.2f} mm")
    if a.film:
        print("written", film(t, P, HERE / "results" / "flag_beams.gif", f"exact beams, n = {a.n}", [flag.P[0]]))
