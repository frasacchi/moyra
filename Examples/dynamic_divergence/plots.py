"""Figures of the half wing: root loci, points of divergence found by COCO, motion after a small disturbance.

    python plots.py roots      # Python only
    python plots.py curves     # after coco_divergence('strip') and coco_divergence('line')
    python plots.py motion
    python plots.py film
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import airfoil_reference as ref
from divergence_wing import FT, MASS, SPAN, TABLE, half_wing, instabilities, tip

HERE = pathlib.Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, INK, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#333333", "#9a9a9a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False})


def save(fig, name):
    (HERE / "results").mkdir(exist_ok=True)
    fig.savefig(HERE / "results" / f"{name}.png", dpi=170)
    plt.close(fig)


def scatter(ax, ae, speeds, color, **over):
    lam = np.concatenate([np.linalg.eigvals(ae.jacobian(np.zeros(ae.nX), U_inf=u, **over)) for u in speeds])
    lam = lam[(lam.imag > 0.02) | ((lam.real > 0.02) & (lam.imag > -1e-9))]
    ax.plot(lam.real, lam.imag, ".", ms=2.6, color=color)


def roots():
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.3), layout="constrained", sharey=False)
    speeds = np.arange(20, 380.5, 2.0) * FT
    # ---- airfoil, exact air loads
    U = np.arange(5, 420, 1.0) * FT
    ax = axs[0]
    for start, c in ((-0.5 + 24.7j, ORANGE), (-0.2 + 13.9j, BLUE)):
        s = ref.locus(start, U, 37)
        s = s[: np.argmax(s.real < -22) or None]
        ax.plot(s.real, s.imag, color=c, lw=2)
    Ud, wd = ref.crossing(5.0 + 5.0j, 262 * FT, -0.5 * FT, 37)
    up, down = np.arange(Ud, ref.merging(37) - 0.2 * FT, 0.5 * FT), np.arange(Ud, 8 * FT, -0.5 * FT)
    s = np.concatenate([ref.locus(1j * wd, down, 37)[::-1], ref.locus(1j * wd, up, 37)])
    ax.plot(s.real, s.imag, color=GREEN, lw=2)
    ax.plot(0, wd, "o", ms=7, mfc="w", mec=INK)
    ax.annotate(f"{Ud / FT:.0f} ft/s\ndynamic divergence", (0, wd), (3.0, 9.2), arrowprops=dict(arrowstyle="-", color=GREY), color=INK)
    ax.set_title("airfoil of Edwards and Wieseman, exact")
    # ---- wing
    ae = half_wing(37, induced=False, n_psi=0)
    ax = axs[1]
    scatter(ax, ae, speeds, GREEN)
    U1, w1 = instabilities(ae, np.array([230.0, 262.0]) * FT)[0]
    ax.plot(0, w1, "o", ms=7, mfc="w", mec=INK)
    ax.annotate(f"{U1 / FT:.0f} ft/s", (0, w1), (3.0, 9.2), arrowprops=dict(arrowstyle="-", color=GREY), color=INK)
    ax.set_title("half wing (moyra, strip theory), free fuselage")
    # ---- fuselage mass
    ax = axs[2]
    for k, c in ((1, "#1f5fae"), (4, "#5b9be3"), (16, "#a9cbf2")):
        scatter(ax, ae, np.arange(150, 330, 1.5) * FT, c, m_b=k * MASS * SPAN)
        ax.plot([], [], "o", ms=5, color=c, label=f"$m_b={k}\\,m_{{wing}}$")
    ax.legend(loc="upper right")
    ax.set_title("heavier fuselage: the oval shrinks")
    for ax, y in zip(axs, (28, 28, 9)):
        ax.axvline(0, color=INK, lw=0.8)
        ax.set(xlim=(-12, 12), ylim=(-0.6, y), xlabel="growth rate [1/s]")
    axs[0].set_ylabel("frequency [rad/s]")
    save(fig, "divergence_roots")


def static(ae, k_pitch):
    """Static divergence of the held wing over the pitch stiffness: det J = 0."""
    return np.array([next(u for u, w in instabilities(ae, np.arange(20, 300, 10.0) * FT, k_plunge=1e9, k_pitch=k * ae.torsion) if w < 1e-3) for k in k_pitch]) / FT


def curves():
    from scipy.io import loadmat

    fig, axs = plt.subplots(2, 3, figsize=(12.6, 6.0), layout="constrained", sharex="col", gridspec_kw=dict(height_ratios=(1.35, 1)))
    label = dict(mass="fuselage mass $m_b/m_{wing}$", plunge=r"plunge stiffness $k_{plunge}/(m_{wing}\,\omega_h^2)$", pitch="pitch stiffness $k_{pitch}/(GJ/L)$")
    held = {}
    for air, c, name in (("strip", BLUE, "strip theory"), ("line", ORANGE, "lifting line")):
        d = loadmat(HERE / "results" / f"curves_{air}.mat", simplify_cells=True)
        ae = half_wing(37, induced=air == "line", n_psi=0)
        kp = np.logspace(-0.7, 4, 14)
        held[air] = static(ae, kp)
        for i, what in enumerate(("mass", "plunge", "pitch")):
            x, U, w = 10.0 ** d[what]["value"], d[what]["U"], d[what]["omega"]
            axs[0, i].plot(x, U, color=c, lw=2, label=f"{name}: dynamic")
            axs[1, i].plot(x, w, color=c, lw=2)
            y = held[air] if what == "pitch" else np.full(2, held[air][-1])
            axs[0, i].plot(kp if what == "pitch" else x[[0, -1]], y, "--", color=c, lw=1.5, label=f"{name}: static, fuselage held")
            axs[1, i].set_xlabel(label[what])
            axs[0, i].set_xscale("log")
    axs[0, 0].set_ylabel("airspeed [ft/s]")
    axs[1, 0].set_ylabel("frequency [rad/s]")
    for ax in axs[1]:
        ax.set_ylim(0, None)
    axs[0, 2].legend(loc="lower right", fontsize=8.5)
    for ax, s in zip(axs[0], ("free in plunge", "on a plunge spring", "free in plunge, on a pitch spring")):
        ax.set_title(s)
    save(fig, "divergence_curves")


def motion():
    """Strip theory: the same small disturbance with the fuselage held and free; static shapes and limit cycles beyond the two points of divergence."""
    from scipy.io import loadmat

    fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.9), layout="constrained", gridspec_kw=dict(width_ratios=(1, 1, 1.1)))
    for m in loadmat(HERE / "results" / "motion_strip.mat", simplify_cells=True)["motion"]:
        ax = axs[0 if m["U"] < 250 else 1]
        ax.plot(m["t"], m["twist"], color=BLUE if m["held"] else ORANGE, lw=1.8, label="fuselage held" if m["held"] else "fuselage free")
        ax.set(title=f"{m['U']:.0f} ft/s", xlabel="time [s]", ylim=(-16, 16), xlim=(0, 8))
    axs[0].set_ylabel("twist of the wing tip [deg]")
    axs[0].legend(loc="lower right")
    ax = axs[2]
    d = loadmat(HERE / "results" / "speed_strip.mat", simplify_cells=True)["deflected"]
    c = loadmat(HERE / "results" / "cycles_strip.mat", simplify_cells=True)
    ax.plot(d["U"], np.abs(d["twist"]), ":", color=BLUE, lw=2.2, label="held: static shape")
    ax.plot(c["U"], c["twist"], ":", color=ORANGE, lw=2.2, label="free: amplitude of the cycle")
    for U, col in ((d["U"][np.argmin(np.abs(d["twist"]))], BLUE), (c["U"][np.argmin(c["twist"])], ORANGE)):
        ax.plot([190, U], [0, 0], color=col, lw=3.5 if col == BLUE else 1.6, zorder=3 if col == BLUE else 4)
        ax.plot(U, 0, "o", ms=7, mfc="w", mec=INK, zorder=5, clip_on=False)
        ax.annotate(f"{U:.0f}", (U, 0), (U + 1.5, 0.6), color=INK)
    ax.set(title="beyond divergence (dotted: unstable)", xlabel="airspeed [ft/s]", ylabel="twist of the wing tip [deg]", xlim=(190, 262), ylim=(0, 20))
    ax.legend(loc="upper right")
    save(fig, "divergence_motion")


def film():
    """Both motions at 265 ft/s as ``results/film_held.gif`` and ``film_free.gif``."""
    from scipy.io import loadmat
    from moyra.multibody.visual import animate

    ae = half_wing(37, induced=False)
    for m in loadmat(HERE / "results" / "motion_strip.mat", simplify_cells=True)["motion"]:
        if m["U"] > 250:
            keep = np.r_[True, np.diff(m["t"]) > 0]
            word = "held" if m["held"] else "free"
            t0 = max(0.0, m["t"][-1] - 4.0)  # the last four seconds
            k = keep & (m["t"] >= t0)
            animate(ae, m["t"][k] - t0, m["X"][:, k], HERE / "results" / f"film_{word}.gif", fps=15, title=f"265 ft/s, fuselage {word}", U_inf=m["U"] * FT, k_plunge=1e9 if m["held"] else 0.0)


if __name__ == "__main__":
    for step in sys.argv[1:] or ["roots", "curves", "motion"]:
        globals()[step]()
