"""Figure of the quick start guide: flag at the end of a pendulum arm, corners spherical and fixed, agreement of the two models.

    python flag_figure.py            # results/flag.png, about 3 min
"""
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from flag_from_scratch import Flag  # noqa: E402
from flag_moyra import HERE, FlexibleFlag  # noqa: E402

T_CHECK = np.linspace(0, 0.1, 11)
T_FILM = np.linspace(0, 1.5, 151)
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "0.45"
NAMES = {"spherical": "spherical corners", "fixed": "fixed corners"}


def job(case):
    kind, corners, n = case
    if kind == "beams":
        flag = FlexibleFlag(n, corners)
        return flag.points(flag.simulate(T_CHECK), 4)[:, :16:4]
    t = T_CHECK if kind == "check" else T_FILM
    return Flag(n, corners).simulate(t)[0]


if __name__ == "__main__":
    shapes = (2, 3, 4)
    cases = [("beams", c, n) for c in NAMES for n in shapes] + [("check", c, 16) for c in NAMES] + [("film", c, 8) for c in NAMES] + [("film", "spherical", 1)]
    with ProcessPoolExecutor(len(cases)) as pool:
        res = dict(zip(cases, pool.map(job, cases)))
    fig, axs = plt.subplots(2, 2, figsize=(11, 9.2))
    for ax, c in zip(axs[0], NAMES):
        r = res["film", c, 8]
        for k, col in zip((0, 20, 35, 60), ("0.6", "#9ec5f4", "#5598e7", "#184f95")):
            q = r[k]
            ax.plot(q[[-1, 0], 0], q[[-1, 0], 2], color=col, lw=3.5, solid_capstyle="round")
            ax.plot(*np.vstack([q[:32], q[:1]])[:, [0, 2]].T, color=col, lw=1.8, label=f"{T_FILM[k]:.2f} s")
            ax.plot(q[:32:8, 0], q[:32:8, 2], "o" if c == "spherical" else "s", color=col, ms=4)
        for name, p, d in zip("OABCD", r[0][[-1, 0, 8, 16, 24]], ((-0.03, 0.04), (-0.02, 0.04), (0.02, 0.03), (0.03, -0.03), (-0.08, -0.03))):
            ax.text(p[0] + d[0], p[2] + d[1], name, fontsize=11, weight="bold")
        ax.plot([0], [0], "^", color="k", ms=9, zorder=5)
        ax.set(xlabel="x [m]", ylabel="z [m]", title=f"Flexible legs, {NAMES[c]}, front view", aspect="equal", xlim=(-0.85, 1.3), ylim=(-1.5, 0.2))
        ax.legend(frameon=False, fontsize=8, loc="lower right"), ax.grid(alpha=0.3)
    ax = axs[1, 0]
    for key, n, col, name in ((("film", "spherical", 8), 8, BLUE, "flexible, spherical corners"), (("film", "fixed", 8), 8, ORANGE, "flexible, fixed corners"),
                              (("film", "spherical", 1), 1, GREY, "rigid, spherical corners")):
        ax.plot(T_FILM, res[key][:, 2 * n, 2], color=col, lw=1.8, label=name)
    ax.set(xlabel="time [s]", ylabel="height of corner C [m]", title="Corner C")
    ax.legend(frameon=False), ax.grid(alpha=0.3)
    ax = axs[1, 1]
    for c, style in zip(NAMES, ("-", "--")):
        for n, col in zip(shapes, (GREY, ORANGE, BLUE)):
            d = 1e3 * np.linalg.norm(res["beams", c, n] - res["check", c, 16][:, :64:16], axis=2).max(1)
            ax.semilogy(T_CHECK[1:], d[1:], style, color=col, lw=1.6, label=f"n = {n}, {c}")
            print(f"{c} corners, n = {n}: largest distance {d.max():.3f} mm")
    ax.set(xlabel="time [s]", ylabel="largest distance of the corners [mm]", title="Exact beams (n shapes per angle) against chain")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower right"), ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    (HERE / "results").mkdir(exist_ok=True)
    fig.savefig(HERE / "results" / "flag.png", dpi=160)
    r, q = res["film", "spherical", 8], res["film", "fixed", 8]
    print("lowest height of C", r[:, 16, 2].min().round(3), q[:, 16, 2].min().round(3), "at", T_FILM[[r[:, 16, 2].argmin(), q[:, 16, 2].argmin()]])
