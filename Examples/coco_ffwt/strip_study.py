"""Sensitivity of flutter and limit cycles of the tunnel wing to the number of strips of the lifting line (5 deg angle of attack).

    coco_ffwt({'cycles'})        % MATLAB, once, after the limit cycles have been computed ('lco')
    python strip_study.py        # results/strip_study.png and .npz, about 40 min on 32 cores;  --plot: only the figure

Growth rates: eigenvalues about the equilibrium.  Limit cycles: periodic solutions of the implicit midpoint rule, Newton's method on all time steps
at once, started from the COCO cycles (16 strips) with the strip states interpolated along the span.  Stable and unstable cycles alike.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from tunnel_ffwt import HERE, tunnel_model

AOA = np.radians(5.0)
STRIPS = {16: (10, 6), 32: (20, 12), 44: (28, 16), 64: (40, 24)}
SPEEDS = np.arange(14.0, 44.5, 1.0)
LOW = (19.115, 19.8, 20.477, 22.3, 24.252, 26.3, 28.456, 30.5, 32.637, 34.0)  # airspeeds of the cycles, 2-3 Hz branch
HIGH = (30.468, 31.57, 33.3, 35.028, 36.0)  # 11 Hz branch, side of the large amplitudes


@lru_cache(1)
def model(N):
    ae = tunnel_model(n_wing=STRIPS[N][0], n_tip=STRIPS[N][1])
    ae.set_values(Aoa=AOA)
    return ae


def growth(job):
    """Growth rate and frequency of the least damped mode in both frequency bands."""
    N, speeds = job
    X, lam = model(N).stability("U_inf", speeds)
    out = np.full((len(speeds), 2, 2), np.nan)
    for i, la in enumerate(lam):
        for j, (lo, hi) in enumerate(((1, 5), (7, 14))):
            la_j = la[(la.imag > 2 * np.pi * lo) & (la.imag < 2 * np.pi * hi)]
            if la_j.size:
                k = np.argmax(la_j.real)
                out[i, j] = la_j[k].real, la_j[k].imag / 2 / np.pi
    return out


def periodic_orbit(ae, X, T, U, tol=1e-8, maxit=25):
    """``X`` (n, M): states at M equal time steps of one period.  Returns orbit, period, Floquet multipliers."""
    n, M = X.shape
    I = np.eye(n)
    for it in range(maxit):
        h, mid = T / M, (X + np.roll(X, -1, 1)) / 2
        f, J = np.empty((n, M)), np.empty((M, n, n))
        for k in range(0, M, 4):  # exact Jacobians by complex steps, a few time steps at a time
            q = mid[:, k : k + 4]
            m = q.shape[1]
            F = ae.rhs(np.repeat(q, n, 1) + 1e-30j * np.tile(I, m), U_inf=U)
            f[:, k : k + 4] = F.real[:, ::n]
            J[k : k + 4] = F.imag.T.reshape(m, n, n).transpose(0, 2, 1) / 1e-30
        r = np.roll(X, -1, 1) - X - h * f
        # dX_(k+1) = C_k dX_k + (f_k / M) dT - r_k, all from the left with (1 - h/2 J)^-1; carried around the period
        P, steps = np.hstack([I, np.zeros((n, 2))]), []
        for k in range(M):
            steps.append(P)
            A = I - h / 2 * J[k]
            rhs = (I + h / 2 * J[k]) @ P
            rhs[:, n] += f[:, k] / M
            rhs[:, n + 1] -= r[:, k]
            P = np.linalg.solve(A, rhs)
        phase = f[:, 0] / np.linalg.norm(f[:, 0])
        K = np.block([[P[:, :n] - I, P[:, n : n + 1]], [phase[None], np.zeros((1, 1))]])
        d = np.linalg.solve(K, np.r_[-P[:, n + 1], 0.0])
        dX = np.stack([S[:, :n] @ d[:n] + S[:, n] * d[n] + S[:, n + 1] for S in steps], 1)
        step = min(1.0, 0.15 / max(np.abs(dX[: ae.nz]).max(), 1e-12))
        X, T = X + step * dX, T + step * d[n]
        if step == 1.0 and np.abs(dX[: ae.nz]).max() < tol:
            return X, T, np.linalg.eigvals(P[:, :n])
    raise RuntimeError(f"no periodic orbit, {U} m/s: last step {np.abs(dX[: ae.nz]).max():.1e}")


def first_guess(ae, N, branch, U, M):
    """COCO cycle at the airspeed ``U`` (interpolated between the two neighbouring stored ones), strip states interpolated along the span."""
    from scipy.io import loadmat

    cycles = [c for c in np.atleast_1d(loadmat(HERE / "results" / "coco_cycles.mat", squeeze_me=True)["c"]) if c["branch"] == branch]
    size = lambda c: np.ptp(c["X"][ae.nz - 1])
    turn = int(np.argmax([c["U"] for c in cycles])) if branch == 2 else len(cycles)
    low = int(np.argmin([c["U"] for c in cycles])) if branch == 2 else 0
    cycles = [c for c in cycles[low : turn + 1] if size(c) > 0.02]
    speeds = np.array([c["U"] for c in cycles])
    k = np.clip(np.searchsorted(speeds, U), 1, len(speeds) - 1)
    w = (U - speeds[k - 1]) / (speeds[k] - speeds[k - 1])

    def sample(c):  # M steps, starting where the fold angle passes its mean upwards
        t, i = np.unique(c["t"] / c["period"], return_index=True)
        x = c["X"][:, i]
        grid = np.arange(4 * M) / (4 * M)
        fold = np.interp(grid, t, x[ae.nz - 1])
        up = np.flatnonzero((fold < fold.mean()) & (np.roll(fold, -1) >= fold.mean()))
        start = grid[up[np.argmax((np.roll(fold, -1) - fold)[up])]]
        return np.stack([np.interp((start + np.arange(M) / M) % 1, t, row) for row in x])

    X = (1 - w) * sample(cycles[k - 1]) + w * sample(cycles[k])
    T = (1 - w) * cycles[k - 1]["period"] + w * cycles[k]["period"]
    if N == 16:
        return X, T
    from moyra.multibody.aero import graded_strips

    mid = lambda n: [(a[1:] + a[:-1]) / 2 for a in graded_strips(*STRIPS[n], 0.2316 / 0.926)]
    (w0, t0), (w1, t1) = mid(16), mid(N)
    carry = lambda V: np.stack([np.r_[np.interp(w1, w0, v[: w0.size]), np.interp(t1, t0, v[w0.size :])] for v in V.T], 1)
    s = 2 * ae.nz
    return np.vstack([X[:s], *(carry(X[s + 16 * j : s + 16 * (j + 1)]) for j in range(3))]), T


def cycle(job):
    N, branch, U, M = job
    ae = model(N)
    try:
        X, T, mu = periodic_orbit(ae, *first_guess(ae, N, branch, U, M), U)
    except (RuntimeError, np.linalg.LinAlgError) as err:
        return N, branch, U, M, np.nan, np.nan, np.nan, np.nan, str(err)
    fold = np.degrees(X[ae.nz - 1])
    if np.ptp(fold) < 0.1:
        return N, branch, U, M, np.nan, np.nan, np.nan, np.nan, "converged to the equilibrium"
    mu = np.delete(mu, np.argmin(np.abs(mu - 1)))
    return N, branch, U, M, fold.min(), fold.max(), T, np.abs(mu).max(), ""


def crossings(U, g):
    i = np.flatnonzero(np.diff(np.sign(g)) != 0)
    return U[i] - g[i] * (U[i + 1] - U[i]) / (g[i + 1] - g[i])


def study(workers):
    jobs = [(N, SPEEDS[k::4]) for N in STRIPS for k in range(4)]
    cyc = [(N, b, U, 120) for N in (64, 32, 16) for b, Us in ((1, LOW), (2, HIGH)) for U in Us]
    cyc += [(16, 1, 24.252, 240), (16, 2, 35.028, 240)]  # time steps
    with ProcessPoolExecutor(workers) as pool:
        c = [pool.submit(cycle, j) for j in cyc]
        g = [pool.submit(growth, j) for j in jobs]
        G = {}
        for (N, U), r in zip(jobs, g):
            G.setdefault(N, np.full((SPEEDS.size, 2, 2), np.nan))[np.searchsorted(SPEEDS, U)] = r.result()
        rows = [r.result() for r in c]
    (HERE / "results").mkdir(exist_ok=True)
    np.savez(HERE / "results" / "strip_study.npz", U=SPEEDS, **{f"growth_{N}": v for N, v in G.items()},
             cycles=np.array([r[:8] for r in rows], dtype=float), errors=np.array([r[8] for r in rows]))


def load():
    d = dict(np.load(HERE / "results" / "strip_study.npz"))
    d["cycles"][d["cycles"][:, 5] - d["cycles"][:, 4] < 0.1, 4:] = np.nan  # equilibrium, not a cycle
    return d


def report():
    d = load()
    for N in STRIPS:
        g = d[f"growth_{N}"]
        print(f"{N} strips: 2-3 Hz crossings {crossings(d['U'], g[:, 0, 0]).round(2)}, largest {np.nanmax(g[:, 0, 0]):.3f} 1/s; "
              f"11 Hz crossings {crossings(d['U'], g[:, 1, 0]).round(2)}, largest {np.nanmax(g[:, 1, 0]):.3f} 1/s")
    for r, e in zip(d["cycles"], d["errors"]):
        print("%3d strips, branch %d, %.3f m/s, %d steps: fold %7.2f %7.2f deg, period %.5f s, max|mu| %.4f %s" % (*r, e))


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d, U = load(), SPEEDS
    col = {16: "#86b6ef", 32: "#3987e5", 44: "#1c5cab", 64: "#0d366b"}
    mark = {16: "o", 32: "s", 64: "D"}
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.6))
    for ax, j, name in ((axs[0, 0], 0, "2-3 Hz mode"), (axs[0, 1], 1, "11 Hz mode")):
        for N in STRIPS:
            keep = U >= (14 if j == 0 else 25)  # below 25 m/s other modes are in the band around 11 Hz
            ax.plot(U[keep], d[f"growth_{N}"][keep, j, 0], color=col[N], lw=1.8, label=f"{N} strips")
        ax.axhline(0, color="k", lw=0.8)
        ax.set(xlabel="airspeed [m/s]", ylabel="growth rate [1/s]", title=f"{name}, 5 deg angle of attack")
        ax.grid(alpha=0.3), ax.legend(frameon=False)
    axs[0, 0].set_ylim(-1.3, 0.5)
    ax = axs[1, 0]
    for g, N in enumerate(STRIPS):
        low, high = (crossings(U, d[f"growth_{N}"][:, j, 0]) for j in (0, 1))
        high = high[high > 25]
        for v, c, m in ((low[:1], "#2a78d6", "o"), (low[1:2], "#2a78d6", "^"), (high[:1], "#eb6834", "o"), (high[1:2], "#eb6834", "^")):
            ax.plot([N] * len(v), v, m, color=c, ms=8)
        if len(low) < 2:
            ax.annotate("", (N, 44.5), (N, 42.5), arrowprops=dict(arrowstyle="->", color="#2a78d6", lw=1.8))
    for c, m, name in (("#2a78d6", "o", "2-3 Hz: onset"), ("#2a78d6", "^", "2-3 Hz: upper limit (arrow: none below 44 m/s)"), ("#eb6834", "o", "11 Hz: onset"), ("#eb6834", "^", "11 Hz: upper limit")):
        ax.plot([], [], m, color=c, ms=8, label=name)
    ax.set(xlabel="number of strips", ylabel="airspeed [m/s]", title="Flutter limits", xticks=list(STRIPS), ylim=(10, 45.5))
    ax.grid(alpha=0.3), ax.legend(frameon=False, fontsize=9, loc="lower right", ncol=2)
    ax = axs[1, 1]
    r = d["cycles"][d["cycles"][:, 3] == 120]
    for N in mark:
        for b, ls in ((1, "-"), (2, "--")):
            q = r[(r[:, 0] == N) & (r[:, 1] == b) & np.isfinite(r[:, 4])]
            for k in (4, 5):
                ax.plot(q[:, 2], q[:, k], ls, color=col[N], lw=1.3)
                for stable, face in ((True, col[N]), (False, "white")):
                    p = q[(q[:, 7] < 1 + 1e-4) == stable]
                    ax.plot(p[:, 2], p[:, k], mark[N], color=col[N], mfc=face, ms=6)
        ax.plot([], [], mark[N] + "-", color=col[N], label=f"{N} strips")
    ax.set(xlabel="airspeed [m/s]", ylabel="fold angle, min and max [deg]", title="Limit cycles (full: 2-3 Hz, dashed: 11 Hz; open: unstable)")
    ax.grid(alpha=0.3), ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "results" / "strip_study.png", dpi=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=26)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if not a.plot:
        study(a.workers)
    report()
    figure()
