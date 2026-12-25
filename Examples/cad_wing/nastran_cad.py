"""The CAD wing with another code: MSC Nastran, beam elements and doublet lattice (p-k method, SOL 145), without weight.

    python nastran_cad.py            # three rakes, wingtip free and locked; two decks at a time; writes data/nastran.json

Same stiffness, bodies, hinge and planform as in cad_wing.py.  The boxes are cut along the flow at the hinge and follow the bent wing and the folded wingtip.
"""
import json
import pathlib
import subprocess
import sys

import numpy as np

from cad_wing import FLARE, HERE, HINGE_POINT, L_W, RHO, SWEEP, THICK, E, G, Wing, events, turn, width

sys.path.insert(0, str(HERE.parent / "forward_sweep"))
from nastran_check import NASTRAN, card, crossings  # noqa: E402

SPEEDS = np.arange(6.0, 37.0, 1.0)
RAKES = (-35.0, -22.5, -10.0)


def deck(w, chi, locked, n=30):
    T = turn(SWEEP)
    ex, ey = T[:, 0], T[:, 1]
    q = {k: np.array([float(np.ravel(a)[0]) for a in np.atleast_1d(v)]) if np.ndim(v) else float(v) for k, v in w.rake(np, chi).items()}
    tip, S = L_W * ey, turn(q["Sweep_f"])
    fold = np.array([-np.cos(FLARE), np.sin(FLARE), 0.0])
    up = np.array([0, 0, 1.0])
    B = [card("CORD2R", 1, None, 0.0, 0.0, 0.0, *up, *ex), card("CORD2R", 2, None, *tip, *(tip + up), *(tip + fold)), card("CORD2R", 3, None, *tip, *(tip + up), *(tip + S[:, 0])), card("MAT1", 1, E, G, None, 0.0)]
    xi, y_h = np.linspace(0, 1, n + 1), HINGE_POINT[1]
    B += [card("GRID", i + 1, None, *(a * L_W * ey), 2 if i == n else None) for i, a in enumerate(xi)]
    for i in range(n):
        b = width((xi[i] + xi[i + 1]) / 2 * y_h)
        B += [card("PBAR", i + 1, 1, 0.1, b * THICK**3 / 12, THICK * b**3 / 12, b * THICK**3 / 3 * (1 - 0.63 * THICK / b), 0.0), card("CBAR", i + 1, i + 1, i + 1, i + 2, 0.0, 0.0, 1.0)]
    e = 1000

    def lump(grid, m, X, I, cid):  # I: tensor about the centre of mass in the axes of system cid
        nonlocal e
        e += 1
        B.append(card("CONM2", e, grid, cid, float(m), *map(float, X), None, float(I[0, 0]), float(-I[0, 1]), float(I[1, 1]), float(-I[0, 2]), float(-I[1, 2]), float(I[2, 2])))

    for i, a in enumerate(xi):
        part = min(a + 0.5 / n, 1) - max(a - 0.5 / n, 0)
        m = RHO * THICK * width(a * y_h) * part * L_W
        Ip = m * width(a * y_h) ** 2 / 12
        lump(i + 1, m, (0, 0, 0), np.diag([0.02 * Ip, Ip, Ip]), 1)
    p = w.ae.p
    for name, y in w.spots.items():  # shared between the neighbouring grids, offset and inertia as in moyra
        a = min(y / y_h, 1.0)
        j = min(int(a * n), n - 1)
        f = a * n - j
        m, X, I = float(getattr(p, f"m_{name}").value), np.array(getattr(p, f"X_{name}").value, float), np.array(getattr(p, f"I_{name}").value, float)
        for g, part, at in ((j + 1, 1 - f, xi[j]), (j + 2, f, xi[j + 1])):
            if part > 1e-9:
                lump(g, part * m, X, part * np.diag(I), 1)
    inner = n + 1 if locked else 100
    if not locked:
        B += [card("GRID", 100, None, *tip, 2), card("RBE2", 5000, n + 1, "12356", 100), card("CELAS2", 5001, 1e-6, n + 1, 4, 100, 4)]
    I = q["I_f"]
    lump(inner, q["m_f"], q["X_f"], np.array([[I[0], I[3], I[4]], [I[3], I[1], I[5]], [I[4], I[5], I[2]]]), 3)
    ends = [101, 102, 103]
    B += [card("GRID", g, None, *(tip + a * q["L_f"] * S[:, 1])) for g, a in zip(ends, (1 / 3, 2 / 3, 1.0))] + [card("RBE2", 5002, inner, "123456", *ends), card("SPC1", 1, "123456", 1)]
    c = lambda y: 0.177 - 0.0708 * y / 1.158
    end = tip + q["L_f"] * S[:, 1]
    le = lambda P: (P[0] - 0.25 * 0.177, P[1], 0.0)
    B += [card("PAERO1", 1), card("AERO", 0, 20.0, 0.14, 1.225, 1)]
    B += [card("CAERO1", 10001, 1, None, 28, 8, None, None, 1, *le(np.zeros(2)), c(0.0), *le(tip), c(y_h)), card("CAERO1", 20001, 1, None, 8, 8, None, None, 1, *le(tip), c(y_h), *le(end), q["c_tip"])]
    B += [card("SPLINE2", 1, 10001, 10001, 10001 + 28 * 8 - 1, 1, 0.0, 1.0, 1), card("SET1", 1, 1, "THRU", n + 1), card("SPLINE2", 2, 20001, 20001, 20001 + 8 * 8 - 1, 2, 0.0, 1.0, 3), card("SET1", 2, inner, *ends)]
    B += [card("MKAERO1", 0.0, None, None, None, None, None, None, None, *r) for r in ((0.001, 0.01, 0.02, 0.04, 0.07, 0.1, 0.14, 0.2), (0.28, 0.4, 0.6, 0.9, 1.4, 2.0, 3.0))]
    B += [card("FLUTTER", 40, "PK", 1, 2, 4, "L", 8), card("FLFACT", 1, 1.0), card("FLFACT", 2, 0.0), card("FLFACT", 4, *[float(v) for v in SPEEDS])]
    B += [card("EIGR", 10, "MGIV", None, None, None, 14, None, None, "MASS"), card("PARAM", "LMODES", 12), card("PARAM", "KDAMP", 1), card("TABDMP1", 7, "CRIT", None, None, None, None, None, None, 0.0, 0.0045, 1000.0, 0.0045, "ENDT")]
    return "\n".join(["SOL 145", "CEND", "ECHO = NONE", "SPC = 1", "METHOD = 10", "SDAMP = 7", "FMETHOD = 40", "BEGIN BULK"] + B + ["ENDDATA", ""])


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    work = HERE / "data" / "nastran"
    work.mkdir(parents=True, exist_ok=True)
    jobs, table = [(locked, chi) for locked in (True, False) for chi in RAKES], []
    wings = {k: Wing(k) for k in (True, False)}

    def run(job):
        locked, chi = job
        name = f"{'locked' if locked else 'free'}_{-chi:.0f}"
        (work / f"{name}.dat").write_text(deck(wings[locked], chi, locked))
        subprocess.run([NASTRAN, f"{name}.dat", "scr=yes", "old=no", "batch=no", "news=no"], cwd=work, capture_output=True)
        return crossings(work / f"{name}.f06")

    U = np.arange(5.0, 37.0, 0.1)
    say = lambda ev: "; ".join(f"{u:.1f} m/s, {f:.2f} Hz {'unstable' if s > 0 else 'stable again'}" for u, f, s in ev)
    with ThreadPoolExecutor(2) as pool:
        for (locked, chi), nas in zip(jobs, pool.map(run, jobs)):
            w = wings[locked]
            moy = events(U, w.set(rake=chi).roots(U))
            table.append(dict(locked=locked, rake=chi, nastran=nas, moyra=[(float(u), float(f), s) for u, f, s in moy]))
            print(f"{'locked' if locked else 'free':7s}{chi:6.1f} deg  Nastran {say(nas)}\n{'':17s}moyra   {say(moy)}", flush=True)
    (HERE / "data" / "nastran.json").write_text(json.dumps(table))
