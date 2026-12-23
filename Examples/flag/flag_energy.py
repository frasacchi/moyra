"""Is the total energy of the flag constant?  Kinetic + elastic + weight energy during the whole motion, for both models and both kinds of corners.

    python flag_energy.py            # chain, and exact beams for 0.5 s: about 1 min
    python flag_energy.py --long     # also the exact beams for 1.5 s: about 9 min
    python flag_energy.py --plot     # results/flag_energy.png from the stored results

There is no air and no damping, and joints do no work.  The energy may therefore change only by the error of the time integration, which must fall with
the tolerance.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from flag_from_scratch import Flag  # noqa: E402
from flag_moyra import HERE, FlexibleFlag  # noqa: E402

FILE = HERE / "results" / "flag_energy.npz"
# model, corners, segments per leg or shapes per angle, time [s], (rtol, atol); chain and tight beams: DOP853, other beams: RK45
SHORT = [("chain", c, 8, 1.5, tol) for c in ("spherical", "fixed") for tol in ((1e-6, 1e-8), (1e-8, 1e-10), (1e-10, 1e-12))]
SHORT += [("beams", "spherical", 2, 0.5, (1e-6, 1e-8)), ("beams", "spherical", 2, 0.5, (1e-8, 1e-10))]
LONG = [("beams", "spherical", 3, 1.5, (1e-6, 1e-8)), ("beams", "spherical", 3, 1.5, (1e-8, 1e-10))]
key = lambda case: "|".join(str(a) for a in case[:4]) + f"|{case[4][0]:.0e}"


def job(case):
    """Times and ``(3, times)``: kinetic, elastic and weight energy."""
    model, corners, n, T, (rtol, atol) = case
    options = dict(rtol=rtol, atol=atol)
    t, t0 = np.linspace(0, T, int(round(100 * T)) + 1), time.time()
    if model == "chain":
        flag = Flag(n, corners)
        return t, np.array(flag.energy(*flag.simulate(t, **options))), time.time() - t0
    flag, E = FlexibleFlag(n, corners), []
    options["method"] = "DOP853" if rtol < 1e-7 else "RK45"
    for y in flag.simulate(t, **options).T:
        xs = flag.system.split(y)[0]
        kinetic, elastic = flag.system.kinetic_energy(y), sum(leg.beam.elastic(x[7:])[0] for leg, x in zip(flag.legs, xs[1:]))
        E.append([kinetic, elastic, flag.energy(y) - kinetic - elastic])
    return t, np.array(E).T, time.time() - t0


def figure():
    d = np.load(FILE)
    blue, orange, green = "#2a78d6", "#eb6834", "#1baf7a"
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.1))
    for ax, c in zip(axs, ("spherical", "fixed")):
        k = key(("chain", c, 8, 1.5, (1e-8, 1e-10)))
        t, E = d[k + "|t"], 1e3 * d[k + "|E"]
        for e, col, name in zip(E, (blue, orange, green), ("kinetic", "elastic", "weight (change)")):
            ax.plot(t, e - e[0] if name[0] == "w" else e, color=col, lw=1.6, label=name)
        ax.plot(t, E.sum(0) - E[2, 0], "k", lw=2, label="sum: constant")
        ax.set(title=f"Flag, {c} corners", xlabel="time [s]", ylabel="energy [mJ]", ylim=(-85, 145))
        ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")
    ax = axs[2]
    for case, col, style, name in ((LONG[0], orange, "-", "exact beams, tolerance 1e-6"), (LONG[1], orange, "--", "exact beams, 1e-8"),
                                   (SHORT[0], blue, "-", "chain, 1e-6"), (SHORT[1], blue, "--", "chain, 1e-8")):
        t, E = d[key(case) + "|t"], d[key(case) + "|E"].sum(0)
        ax.semilogy(t[1:], np.maximum.accumulate(np.abs(E - E[0]))[1:], style, color=col, lw=1.6, label=name)
    ax.set(title="Error of the sum, spherical corners", xlabel="time [s]", ylabel="largest |E - E(0)| so far [J]")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    for ax in axs:
        ax.grid(alpha=0.3), ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "results" / "flag_energy.png", dpi=160)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        cases = SHORT + (LONG if "--long" in sys.argv else [])
        out = dict(np.load(FILE)) if FILE.exists() else {}
        with ProcessPoolExecutor(len(cases)) as pool:
            running = {pool.submit(job, c): c for c in cases}
            for f in as_completed(running):
                (t, E, s), k = f.result(), key(running[f])
                out[k + "|t"], out[k + "|E"] = t, E
                e = np.abs(E.sum(0) - E[:, 0].sum())
                until = "  ".join(f"{a:g} s: {e[t <= a + 1e-9].max():.1e}" for a in (0.1, 0.5, 1.0, 1.5) if a <= t[-1] + 1e-9)
                print(f"{k:32s} kinetic up to {1e3 * E[0].max():.1f} mJ, elastic {1e3 * E[1].max():.1f} mJ;  |E - E(0)| [J] until {until}  ({s:.0f} s)", flush=True)
        np.savez_compressed(FILE, **out)
    if all(key(c) + "|t" in np.load(FILE) for c in LONG):
        figure()
