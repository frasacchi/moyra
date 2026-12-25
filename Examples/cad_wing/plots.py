"""Map of the CAD wing: python plots.py   (needs the results of coco_cad.m, for the squares also nastran_cad.py)"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

HERE = pathlib.Path(__file__).resolve().parent
BLUE, ORANGE, INK, GREY, RUST, LEAF, VIOLET = "#2a78d6", "#eb6834", "#333333", "#9a9a9a", "#b8481a", "#0d7a53", "#6a3fb5"
STABLE, FLUTTER, REAL = "#e6f5ee", "#fbd9c8", "#e2d8f5"
HALO = [pe.withStroke(linewidth=3, foreground="w")]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False})
RAKE, JOINT = "rake of the wingtip, tipSweep [deg]", (-35, -10)
as_list = lambda v: [v] if isinstance(v, dict) else list(np.atleast_1d(v))
load = lambda name: loadmat(HERE / "results" / f"{name}.mat", simplify_cells=True)


def word(ax, text, xy, colour=INK, **kw):
    ax.text(*xy, text, color=colour, path_effects=HALO, zorder=9, **{**dict(ha="center", va="center"), **kw})


def save(fig, name):
    fig.savefig(HERE / "results" / f"{name}.png", dpi=170)
    plt.close(fig)


def draw(ax, kind, cond, ref=()):
    """Flutter above the curves of Hopf points up to static divergence."""
    m, x = load(f"map_{kind}_{cond}"), np.linspace(-35, 45, 200)
    top = np.full(x.size, 24.5 if cond != "linear" else 40.0)
    if isinstance(m["divergence"], dict):
        o = np.argsort(m["divergence"]["chi"])
        top = np.interp(x, np.asarray(m["divergence"]["chi"])[o], np.asarray(m["divergence"]["U"])[o])
        ax.fill_between(x, top, 40, color=REAL, lw=0, zorder=1)
        ax.plot(x, top, color=VIOLET, lw=2.6, zorder=4)
    for h in as_list(m["hopf"]) if np.size(m["hopf"]) else []:
        chi, U = np.atleast_1d(h["chi"]).astype(float), np.atleast_1d(h["U"]).astype(float)
        o = np.argsort(chi)
        ax.fill_between(x, np.interp(x, chi[o], U[o]), top, color=FLUTTER, lw=0, zorder=2)
        ax.plot(chi, U, color=ORANGE, lw=2.6, zorder=4)
    for r in ref:
        for u, f, s in r["nastran"]:
            if r["locked"] == (kind == "locked") and s > 0:
                ax.plot(r["rake"], u, "s", ms=6.5, mfc="w", mec=VIOLET if f < 1e-3 else RUST, mew=1.7, zorder=6, clip_on=False)


def map_():
    fig, axs = plt.subplots(1, 3, figsize=(16.2, 5.8), layout="constrained", sharey=True)
    file = HERE / "data" / "nastran.json"
    ref = json.loads(file.read_text()) if file.exists() else []
    for ax, (kind, cond, title) in zip(axs, (("locked", "linear", "wingtip locked, no weight, no lift"), ("free", "linear", "wingtip free, no weight, no lift"), ("free", "horizontal", "wingtip free, with weight, 3° root incidence"))):
        ax.set_facecolor(STABLE)
        ax.grid(False)
        draw(ax, kind, cond, ref if cond == "linear" else ())
        ax.axvspan(*JOINT, ymin=0, ymax=0.03, color=INK, lw=0, zorder=5)
        word(ax, "range of the rake joint", (-22.5, 5.8), INK, fontsize=8.5)
        ax.set(xlim=(-35, 45), ylim=(4, 36), xlabel=RAKE, title=title)
    axs[0].set_ylabel("airspeed [m/s]")
    word(axs[0], "static divergence", (5, 28), VIOLET, fontsize=11)
    word(axs[0], "stable", (5, 13), LEAF, fontsize=12)
    word(axs[1], "stable", (5, 8), LEAF, fontsize=12)
    word(axs[1], "flutter, 1.2 to 1.9 Hz\n(folding + bending)", (5, 19), RUST, fontsize=11)
    word(axs[1], "static divergence", (5, 31), VIOLET, fontsize=11)
    axs[2].axhspan(24.5, 36, color="#f4f4f4", lw=0, zorder=3)
    word(axs[2], "not computed", (5, 30), GREY, fontsize=10)
    word(axs[2], "wing horizontal: flutter from here", (5, 19.8), RUST, fontsize=10)
    word(axs[2], "wing hanging, like the last one:\nno folding flutter up to 24 m/s", (5, 13), LEAF, fontsize=11)
    axs[0].plot([], [], "s", mfc="w", mec=INK, mew=1.7, label="Nastran, doublet lattice")
    axs[0].plot([], [], color=VIOLET, lw=2.6, label="moyra + COCO")
    axs[0].legend(loc="lower right", bbox_to_anchor=(1.0, 0.06))
    save(fig, "cad_map")


if __name__ == "__main__":
    map_()
