"""Figure of the quick start guide: motion of the flag, rigid against flexible legs, agreement of the two models.

    python flag_figure.py            # results/flag.png, about 1 min
"""
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from flag_from_scratch import Flag  # noqa: E402
from flag_moyra import HERE, FlexibleFlag  # noqa: E402

T_CHECK = np.linspace(0, 0.15, 16)
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "0.45"


def beams(n):
    flag = FlexibleFlag(n)
    return flag.points(flag.simulate(T_CHECK), 4)[:, ::4]


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        exact = dict(zip((2, 3, 4), pool.map(beams, (2, 3, 4))))
    t = np.linspace(0, 1.5, 301)
    soft, rigid = Flag(8), Flag(1)
    r, v = soft.simulate(t)
    r1, _ = rigid.simulate(t)
    fig = plt.figure(figsize=(12, 3.9))
    ax = fig.add_subplot(131)
    shots = (0, 40, 70, 120)
    for k, c in zip(shots, ("0.6", "#9ec5f4", "#5598e7", "#184f95")):
        q = np.vstack([r[k], r[k, :1]])
        ax.plot(q[:, 0], q[:, 2], color=c, lw=2.2, label=f"{t[k]:.2f} s")
        ax.plot(q[::8, 0], q[::8, 2], "o", color=c, ms=4)
    for name, p, d in zip("ABCD", r[0, ::8], ((-0.05, 0.03), (0.02, 0.03), (0.02, -0.05), (-0.06, -0.02))):
        ax.text(p[0] + d[0], p[2] + d[1], name, fontsize=11, weight="bold")
    ax.plot([0], [0], "^", color="k", ms=9, zorder=5)
    ax.set(xlabel="x [m]", ylabel="z [m]", title="Flexible legs, front view", aspect="equal", xlim=(-0.75, 0.75), ylim=(-1.0, 0.12))
    ax.legend(frameon=False, fontsize=8, loc="lower right"), ax.grid(alpha=0.3)
    ax = fig.add_subplot(132)
    for x, c, name in ((r[:, 16], BLUE, "flexible"), (r1[:, 2], ORANGE, "rigid")):
        ax.plot(t, x[:, 2], color=c, lw=1.8, label=f"{name} legs")
    ax.set(xlabel="time [s]", ylabel="height of corner C [m]", title="Corner C opposite the pivot")
    ax.legend(frameon=False), ax.grid(alpha=0.3)
    ax = fig.add_subplot(133)
    ref = Flag(16).simulate(T_CHECK)[0][:, ::16]
    for (n, x), c in zip(exact.items(), (GREY, ORANGE, BLUE)):
        d = 1e3 * np.linalg.norm(x - ref, axis=2).max(1)
        ax.semilogy(T_CHECK[1:], d[1:], color=c, lw=1.8)
        ax.text(T_CHECK[-1] * 1.01, d[-1], f"n = {n}", fontsize=9, va="center")
        print(f"n = {n}: largest distance {d.max():.3f} mm")
    print(f"chain, 8 against 16 segments: {1e3 * np.linalg.norm(Flag(8).simulate(T_CHECK)[0][:, ::8] - ref, axis=2).max():.4f} mm")
    ax.set(xlabel="time [s]", ylabel="largest distance of the corners [mm]", title="Exact beams (n shapes) against chain", xlim=(0, 0.18), xticks=(0, 0.05, 0.1, 0.15))
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    (HERE / "results").mkdir(exist_ok=True)
    fig.savefig(HERE / "results" / "flag.png", dpi=170)
