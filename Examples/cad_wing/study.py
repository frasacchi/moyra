"""What the unknowns of the CAD wing change: material of the spar, real masses, damping.  Without weight, rake -30 deg.

    python study.py
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cad_wing import Wing, events

CASES = {"as assumed (7075-T6, solid PLA)": {}, "spar: aluminium of the note, E 70 GPa": dict(material=(70e9, 26e9, 2700.0)), "spar: steel 431, E 200 GPa": dict(material=(200e9, 200e9 / 2.58, 7700.0)),
         "panels 20 % lighter (infill)": dict(panel_mass=0.8), "panels 10 % heavier (screws, inserts, servo)": dict(panel_mass=1.1),
         "wingtip 10 % lighter": dict(tip_mass=0.9), "wingtip 10 % heavier": dict(tip_mass=1.1), "wingtip half as heavy": dict(tip_mass=0.5), "damping 1.5 %": dict(zeta=0.015)}


def run(job):
    name, locked = job
    w, U = Wing(locked, **CASES[name]).set(rake=-30.0), np.arange(5.0, 60.0, 0.05)
    ev = events(U, w.roots(U))
    if locked:
        return next((u for u, f, s in ev if f < 1e-3 and s > 0), np.nan)
    return next((u for u, f, s in ev if 0.3 < f < 4 and s > 0), np.nan), next((u for u, f, s in ev if 0.3 < f < 4 and s < 0), np.nan), next((u for u, f, s in ev if f < 1e-3 and s > 0), np.nan)


if __name__ == "__main__":
    jobs = [(n, k) for n in CASES for k in (True, False)]
    with ProcessPoolExecutor(12) as pool:
        r = dict(zip(jobs, pool.map(run, jobs)))
    print(f"{'':48s}locked: divergence   free: flutter from - to, divergence [m/s]")
    for n in CASES:
        print(f"{n:48s}{r[n, True]:10.1f}{'':14s}{r[n, False][0]:6.1f} - {r[n, False][1]:4.1f}, {r[n, False][2]:.1f}")
