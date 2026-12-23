"""The flag of ``flag_from_scratch.py`` as a multibody system: a rigid arm and four geometrically exact flexible beams.

    python flag_moyra.py                              # spherical corners: checks, comparison with flag_from_scratch.py, about 1 min
    python flag_moyra.py --corners fixed              # corners rigidly connected
    python flag_moyra.py --n 2 --time 1 --film        # results/flag_beams_spherical.gif

The arm is a ``RigidBody`` with its origin at the pivot O, every leg a ``FloatingBeamBody``: root frame (position, quaternion) and angles of the
cross-sections expanded in shape functions.  Joints are rows of ``A u = 0`` on the velocities, the accelerations follow from Udwadia and Kalaba:

    ground - arm (O)      spherical, 3 rows
    arm - leg 0 (A)       spherical, 3 rows
    leg k - leg k+1       "spherical": 3 rows, or "fixed": a clamp, 6 rows
"""
import argparse
import pathlib
import sys

import numpy as np
from scipy.integrate import solve_ivp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from flag_from_scratch import G_V, OMEGA0, PROP, D, Flag, corner_points, film  # noqa: E402
from moyra.beam.euler_beam import EulerChebyshevBeam  # noqa: E402
from moyra.multibody import FloatingBeamBody, GroundBody, Joint, MultibodySystem, RigidBody  # noqa: E402
from moyra.multibody.bodies import quaternion_rotation, skew  # noqa: E402


def rod_frame(a, b):
    """Rotation with the y axis from ``a`` to ``b`` and the z axis normal to the flag."""
    ey, ez = (b - a) / np.linalg.norm(b - a), np.array([0.0, 1.0, 0.0])
    return np.column_stack([np.cross(ey, ez), ey, ez])


class FlexibleFlag:
    def __init__(self, n=3, corners="spherical", pivot="spherical", g=G_V, W=PROP["W"], H=PROP["H"], m=PROP["m"], EI=PROP["EI"], GJ=PROP["GJ"], La=PROP["La"],
                 ma=PROP["ma"], n_s=8, n_g=6):
        """``n``: shape functions per angle and leg.  Twist (n_phi) is needed for fixed corners only: spherical joints transmit no torque.

        ``pivot``: "spherical", or "hinge" about the horizontal axis y, normal to the flag at release."""
        self.P, self.corners, self.La, self.ma, self.g = corner_points(La, W, H), corners, La, ma, np.asarray(g)
        I, fixed = m * D**2 / 16, corners == "fixed"
        beam = lambda L: EulerChebyshevBeam(L, m, (I, 2 * I, I), EI, GJ if fixed else 0.0, EI, n_theta=n, n_psi=n, n_phi=n if fixed else 0, n_s=n_s, n_g=n_g)
        self.legs = [FloatingBeamBody(beam(L), g, name=f"leg {k}") for k, L in enumerate((W, H, W, H))]
        c, J = np.array([0.0, La / 2, 0.0]), np.diag([ma * La**2 / 3, ma * D**2 / 8, ma * La**2 / 3])
        self.arm = RigidBody(np.block([[ma * np.eye(3), -ma * skew(c)], [ma * skew(c), J]]), g, name="arm")
        joints = [Joint("revolute", GroundBody(), self.arm, axis=[0, 1, 0], name="pivot") if pivot == "hinge" else Joint("spherical", GroundBody(), self.arm), Joint("spherical", self.arm, self.legs[0], {"r": [0, La, 0]}, {"at": "root"})]
        joints += [Joint("clamp" if fixed else "spherical", self.legs[k], self.legs[(k + 1) % 4], {"at": "tip"}, {"at": "root"}) for k in range(4)]
        self.system = MultibodySystem([self.arm, *self.legs], joints)

    def initial_state(self, omega=OMEGA0):
        """Straight legs, rigid rotation ``omega`` about the pivot."""
        R0 = rod_frame(self.P[0], self.P[1])
        xs, us = [self.arm.initial_state(R0)], [np.r_[np.zeros(3), R0.T @ omega]]
        for k, leg in enumerate(self.legs):
            a, b = self.P[1 + k], self.P[1 + (k + 1) % 4]
            R0 = rod_frame(a, b)
            xs.append(leg.initial_state(a, R0))
            us.append(np.concatenate([R0.T @ np.cross(omega, a), R0.T @ omega, np.zeros(leg.nq)]))
        return self.system.pack(xs, [0.0] * self.system.NT, us)

    def simulate(self, t, omega=OMEGA0, **options):
        """Explicit integration for spherical corners.  Fixed corners excite the very fast twist oscillations of the thin rods: implicit
        method, whose larger tolerance changes the corners by less than 1 um."""
        opt = dict(method="Radau", rtol=1e-3, atol=1e-5) if self.corners == "fixed" else dict(method="DOP853", rtol=1e-8, atol=1e-10)
        sol = solve_ivp(self.system.rhs, (t[0], t[-1]), self.initial_state(omega), t_eval=t, **{**opt, **options})
        self.evaluations = sol.nfev
        return sol.y

    def points(self, Y, n=8):
        """``(states, 4 n + 1, 3)``: axis of the legs at ``n`` stations each, leg after leg, then the pivot."""
        out = np.zeros((Y.shape[1], 4 * n + 1, 3))
        for i in range(Y.shape[1]):
            for k, (leg, x) in enumerate(zip(self.legs, self.system.split(Y[:, i])[0][1:])):
                out[i, k * n : (k + 1) * n] = x[:3] + leg.beam.position(x[7:], np.arange(n) / n * leg.beam.L) @ quaternion_rotation(x[3:7]).T
        return out

    def energy(self, y):
        xs, _, us = self.system.split(y)
        centre = quaternion_rotation(xs[0]) @ [0, self.La / 2, 0]
        return 0.5 * us[0] @ self.arm.M6 @ us[0] - self.ma * self.g @ centre + sum(leg.energy(x, u) for leg, x, u in zip(self.legs, xs[1:], us[1:]))

    def errors(self, y):
        """Largest gap of the joints [m] and largest change of a corner angle [rad] (fixed corners)."""
        xs = self.system.split(y)[0]
        ends = [leg.anchor_pose(x, at="tip") for leg, x in zip(self.legs, xs[1:])]
        gap = [np.linalg.norm(ends[k][0] - xs[1 + (k + 1) % 4][:3]) for k in range(4)]
        gap.append(np.linalg.norm(quaternion_rotation(xs[0]) @ [0, self.La, 0] - xs[1][:3]))
        rest = [rod_frame(self.P[1 + k], self.P[1 + (k + 1) % 4]) for k in range(4)]
        turn = [np.linalg.norm(ends[k][1].T @ quaternion_rotation(xs[1 + (k + 1) % 4][3:7]) - rest[k].T @ rest[(k + 1) % 4]) for k in range(4)]
        return max(gap), max(turn) if self.corners == "fixed" else 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corners", default="spherical", choices=("spherical", "fixed"))
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--time", type=float, default=0.2)
    ap.add_argument("--film", action="store_true")
    a = ap.parse_args()
    import time

    flag, t = FlexibleFlag(a.n, a.corners), np.linspace(0, a.time, int(round(50 * a.time)) + 1)
    s = flag.system
    A = s.constraint_matrix(s.split(flag.initial_state())[0])
    print(f"{a.corners} corners, n = {a.n}: {s.NU} velocities, {A.shape[0]} constraints of rank {np.linalg.matrix_rank(A)}")
    t0 = time.time()
    Y = flag.simulate(t)
    P, E = flag.points(Y), np.array([flag.energy(y) for y in Y.T])
    gap, turn = np.max([flag.errors(y) for y in Y.T], axis=0)
    print(f"{flag.evaluations} evaluations, {time.time() - t0:.0f} s; energy change {np.ptp(E):.1e} J, largest gap {gap:.1e} m, corner angle {turn:.1e} rad")
    for N in (4, 8, 16):
        r = Flag(N, a.corners).simulate(t)[0]
        print(f"chain with {N:2d} segments per leg: largest distance of the corners {np.linalg.norm(r[:, : 4 * N : N] - P[:, :32:8], axis=2).max() * 1e3:.2f} mm")
    if a.film:
        print("written", film(t, P, HERE / "results" / f"flag_beams_{a.corners}.gif", f"exact beams, n = {a.n}, {a.corners} corners"))
