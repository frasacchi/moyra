"""Energy balance of the tunnel wing: energy of the structure against the work of the air and of the damping.

    python energy_check.py            # all cases in parallel, about 2 min, results/energy_check.npz
    python energy_check.py --cycles   # the limit cycles of COCO (results/coco_cycles.mat), a few seconds
    python energy_check.py --plot     # results/energy_check.png from the stored results

Without air and damping the energy must stay constant.  With air it must not: flutter takes energy from the flow.  Then the balance

    E(t) - E(0) = W_air(t) + W_damping(t)

must hold.  E follows from the state alone, the work is integrated along with the motion; an error in the inertia terms, in the constraint forces or
in the projection of the air loads would show up in the difference.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.integrate import solve_ivp

from tunnel_ffwt import HERE, tunnel_model  # noqa: I001  (puts moyra on the path)

LOOSE, TIGHT = (1e-4, 1e-6), (1e-6, 1e-8)  # rtol, atol: the films, the check
FLUTTER_21 = dict(U_inf=21.0, Aoa=np.radians(8))
FLUTTER_35 = dict(U_inf=35.0, Aoa=np.radians(5))
DIVERGENCE = dict(U_inf=34.0, Aoa=0.0, Sweep_w=np.radians(20), Sweep_f=np.radians(20))
# name: parameters, disturbance of the fold angle [deg], time [s], wind and damping during the motion
CASES = {"no air, no damping": (FLUTTER_21, 2.0, 1.0, False, False), "no air, damping": (FLUTTER_21, 2.0, 1.0, False, True),
         "flutter 21 m/s": (FLUTTER_21, 4.0, 2.5, True, True), "flutter 35 m/s": (FLUTTER_35, 6.0, 0.6, True, True),
         "divergence 34 m/s": (DIVERGENCE, 1.0, 1.5, True, True)}


def balance(ae, X0, t, rtol, atol):
    """States, energy ``(2, K)`` and work of ``(air, damping)`` at the times ``t``."""
    n, h = ae.nX, 1e-30

    def jac(_, y):
        J = np.zeros((n + 2, n + 2))
        J[:, :n] = ae.rhs(y[:n, None] + 1j * h * np.eye(n), work=True).imag / h
        return J

    sol = solve_ivp(lambda _, y: ae.rhs(y[:n], work=True), (t[0], t[-1]), np.r_[X0, 0, 0], "Radau", t, rtol=rtol, atol=atol, jac=jac)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:n], ae.energy(sol.y[:n]), sol.y[n:]


def job(case):
    name, (rtol, atol) = case
    par, disturbance, T, air, damping = CASES[name]
    t0, ae = time.time(), tunnel_model()
    ae.set_values(**par)
    X = ae.equilibrium()
    lam, vec = np.linalg.eig(ae.jacobian(X))
    i = np.argmax(np.where(lam.imag > -1e-6, lam.real, -np.inf))
    X = X + np.radians(disturbance) * (vec[:, i] / vec[ae.nz - 1, i]).real
    if not air:  # the wind stops at t = 0: the wing falls back from its loaded shape
        ae.set_values(rho_inf=0.0)
    if not damping:
        ae.C_s = 0 * ae.C_s
    t = np.arange(0.0, T + 1e-9, 0.002)
    X, E, W = balance(ae, X, t, rtol, atol)
    return t, X[ae.nz - 1], E, W, time.time() - t0


def cycles():
    """Work of the air and of the damping over one period of the limit cycles computed by COCO with the exported MATLAB class.

    Returns rows ``branch, U, period, max E - min E, W_air, W_damping, largest |E - E0 - W|`` and the work of the air per strip.
    """
    from scipy.interpolate import CubicSpline
    from scipy.io import loadmat

    ae, rows, strips = tunnel_model(), [], []
    for c in np.atleast_1d(loadmat(HERE / "results" / "coco_cycles.mat", squeeze_me=True)["c"]):
        t, i = np.unique(c["t"], return_index=True)
        X = np.asarray(c["X"], dtype=float)
        X = (X if X.shape[0] == ae.nX else X.T)[:, i]
        par = dict(U_inf=float(c["U"]), Aoa=np.radians(5))
        E, (air, damping) = ae.energy(X, **par).sum(0), ae.power(X, **par)
        W = CubicSpline(t, np.vstack([air, damping]), axis=1).antiderivative()(t)
        rows.append([c["branch"], c["U"], t[-1] - t[0], np.ptp(E), W[:-1, -1].sum(), W[-1, -1], np.abs(E - E[0] - W.sum(0)).max()])
        strips.append(W[:-1, -1])
    return np.array(rows, dtype=float), np.array(strips)


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, grey = "#2a78d6", "#eb6834", "0.45"
    d, tol = np.load(HERE / "results" / "energy_check.npz"), f"{TIGHT[0]:.0e}"
    get = lambda name, k: d[f"{name}|{tol}|{k}"]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.1))
    ax, name = axs[0], "no air, no damping"
    t, E = get(name, "t"), get(name, "E")
    k = t <= 1.0
    ax.plot(t[k], E[0, k], color=blue, lw=1.6, label="kinetic")
    ax.plot(t[k], E[1, k] - E[1, 0], color=orange, lw=1.6, label="strain + weight (change)")
    ax.plot(t[k], E.sum(0)[k] - E[1, 0], color="k", lw=2, label="sum: constant")
    ax.set(title="Wind switched off, no damping", ylabel="energy [J]", xlabel="time [s]", ylim=(-0.75, 1.15))
    ax, name = axs[1], "flutter 21 m/s"
    t, E, W = get(name, "t"), get(name, "E"), get(name, "W")
    ax.plot(t, W.sum(0), color="#9ec5f4", lw=6, label="work of air and damping")
    ax.plot(t, W[1], color=orange, lw=1.6, label="work of the damping alone")
    ax.plot(t, E.sum(0) - E[:, 0].sum(), color="k", lw=1.2, label="energy of the wing, E - E(0)")
    ax.set(title="Flutter at 21 m/s: the air feeds the wing", ylabel="energy [J]", xlabel="time [s]", ylim=(-0.16, 0.26))
    ax = axs[2]
    rows, strips = cycles()
    for branch, U, col, label in ((1, 24.252, blue, "2.5 Hz cycle, 24.3 m/s"), (2, 35.028, orange, "11 Hz cycle, 35.0 m/s")):
        i = np.argmin(np.where(rows[:, 0] == branch, np.abs(rows[:, 1] - U), np.inf))
        ax.plot(np.arange(1, strips.shape[1] + 1), 1e3 * strips[i], "o-", color=col, lw=1.6, ms=4, label=f"{label}: sum {1e3 * strips[i].sum():.1f} mJ")
    ax.axhline(0, color=grey, lw=0.8)
    ax.axvline(10.5, color=grey, lw=0.8, ls=":")
    ax.text(10.6, -146, " hinge", color=grey, fontsize=9, va="bottom")
    ax.set(title="Work of the air in one period of a limit cycle", xlabel="strip, from root to tip", ylabel="work [mJ]", ylim=(-150, 210), xticks=range(1, 17, 3))
    for ax in axs:
        ax.grid(alpha=0.3), ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "results" / "energy_check.png", dpi=160)


if __name__ == "__main__":
    if "--plot" in sys.argv:
        figure()
        sys.exit()
    if "--cycles" in sys.argv:
        print("branch  U [m/s]  period [s]   max E - min E   W_air       W_damping   sum         max |E - E0 - W|   [J]")
        for r in cycles()[0]:
            print("%4d   %7.3f   %8.5f   %10.6f   %+.3e  %+.3e  %+.1e   %.1e" % (*r[:6], r[4] + r[5], r[6]))
        sys.exit()
    jobs = [(n, tol) for n in CASES for tol in (LOOSE, TIGHT)]
    out = {}
    with ProcessPoolExecutor(min(len(jobs), 10)) as pool:
        running = {pool.submit(job, j): j for j in jobs}
        for f in as_completed(running):
            (name, tol), (t, fold, E, W, s) = running[f], f.result()
            e = E.sum(0) - E[:, 0].sum()
            print(f"{name:20s} rtol {tol[0]:.0e}: kinetic up to {E[0].max():8.4f} J, E - E0 {e.min():+.5f} ... {e.max():+.5f} J, at the end: air {W[0, -1]:+.5f}, "
                  f"damping {W[1, -1]:+.5f} J;  largest |E - E0 - W| {np.abs(e - W.sum(0)).max():.1e} J  ({s:.0f} s)")
            sys.stdout.flush()
            for k, v in dict(t=t, fold=fold, E=E, W=W).items():
                out[f"{name}|{tol[0]:.0e}|{k}"] = v
    np.savez_compressed(HERE / "results" / "energy_check.npz", **out)
