"""The forward-swept tunnel wing with another code: MSC Nastran, beam elements and doublet lattice (p-k method, SOL 145).

    python nastran_check.py            # runs the decks one after another (about half a minute each) and moyra, prints the airspeeds at which a root becomes unstable or stable again

Same stiffness, masses, hinge and carriage as in moyra.  Both without weight: the stiffness that a hanging wingtip gets from its weight has no simple counterpart in the linear Nastran model.
The doublet lattice is cut along the flow at the hinge; its boxes follow the bent wing and the folded wingtip.
"""
import pathlib
import re
import subprocess
import sys

import numpy as np

from fsw_wing import HERE, SWEEP, WING, wing
from tunnel_ffwt import BALLAST, EA, FLARE, HINGE, chord, tip_masses, wing_masses

NASTRAN = r"C:\Program Files\MSC.Software\MSC_Nastran\2023.2\bin\nast20232.exe"
CASES = tuple((kind, m) for kind in ("locked", "free") for m in (None, 1.0, 5.0))
SPEEDS = np.arange(6.0, 71.0, 2.0)


def num(x):
    """A number in eight characters."""
    if abs(x) < 1e-12:
        return "0."
    for p in (5, 4, 3, 2, 1):
        s = f"{x:.{p}E}"
        m, e = s.split("E")
        s = f"{m}{int(e):+d}"
        if len(s) <= 8:
            return s
    raise ValueError(x)


def card(name, *fields):
    f = ["" if v is None else (v if isinstance(v, str) else (str(int(v)) if isinstance(v, (int, np.integer)) else num(float(v)))) for v in fields]
    rows = [f[i : i + 8] for i in range(0, len(f), 8)]
    return "\n".join((f"{name:<8s}" if i == 0 else " " * 8) + "".join(f"{v:<8s}" for v in r).rstrip() for i, r in enumerate(rows))


def deck(kind, mass, n=28):
    """``mass``: carriage / wing, ``None``: root fixed."""
    s, t, L, L_t = -SWEEP, 4e-3, 0.926 / np.cos(SWEEP), 0.2316 / np.cos(SWEEP)
    E, G = 72e9, 72e9 / 2.66
    width = lambda x: 0.050 - 0.016 * x
    spar = lambda x: 2810.0 * width(x) * t
    fits = wing_masses(L, 1.0)
    x8, w8 = np.polynomial.legendre.leggauss(8)
    k = (1.728 - 0.300 - HINGE - L * 2810.0 * 0.042 * t) / (L * fits[0]((x8 + 1) / 2) @ w8 / 2)
    m, S, J = (lambda x, f=f: k * f(x) for f in fits)
    ex, ey = np.array([np.cos(s), -np.sin(s), 0.0]), np.array([np.sin(s), np.cos(s), 0.0])  # chordwise (aft) and spanwise axis of the swept wing
    hinge = np.array([-np.cos(FLARE), np.sin(FLARE), 0.0])  # upstream end of the hinge line lies outboard
    point = lambda y: tuple(y * ey)
    B = [card("CORD2R", 1, None, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, *(ex + [0, 0, 1.0]))]
    tip = L * ey
    B.append(card("CORD2R", 2, None, *tip, *(tip + [0, 0, 1.0]), *(tip + hinge)))
    B += [card("MAT1", 1, E, G, None, 0.0)]
    xi = np.linspace(0, 1, n + 1)
    for i, a in enumerate(xi):
        B.append(card("GRID", i + 1, None, *point(a * L), 2 if i == n else None))
    for i in range(n):
        c = (xi[i] + xi[i + 1]) / 2
        b = width(c)
        B.append(card("PBAR", i + 1, 1, 0.1, b * t**3 / 12, t * b**3 / 12, b * t**3 / 3 * (1 - 0.63 * t / b), 0.0))
        B.append(card("CBAR", i + 1, i + 1, i + 1, i + 2, 0.0, 0.0, 1.0))
    e = 1000

    def lump(grid, mass, X=(0, 0, 0), I=(0, 0, 0), Ixy=0.0):  # inertia about the centre of mass, axes of the swept wing; tensor entry Ixy
        nonlocal e
        e += 1
        B.append(card("CONM2", e, grid, 1, float(mass), *map(float, X), None, float(I[0]), float(-Ixy), float(I[1]), 0.0, 0.0, float(I[2])))

    for i, a in enumerate(xi):  # distributed mass, half an element on each side
        lo, hi = max(a - 0.5 / n, 0), min(a + 0.5 / n, 1)
        q = lo + (hi - lo) * (x8 + 1) / 2
        W = w8 * (hi - lo) / 2 * L
        rho = spar(q) + m(q)
        M, S1, J0 = W @ rho, W @ S(q), W @ (spar(q) * width(q) ** 2 / 12 + J(q))
        r = S1 / M
        Ip = J0 - M * r**2
        lump(i + 1, M, (np.cos(SWEEP) * r, 0, 0), (0.02 * Ip, Ip, Ip))
    for a, d in BALLAST.values():  # shared between the neighbouring grids
        j = min(int(a * n), n - 1)
        f = a * n - j
        for g, part in ((j + 1, 1 - f), (j + 2, f)):
            lump(g, 0.060 * part, I=(0, 0.060 * part * d**2, 0.060 * part * d**2))
    lump(n + 1, HINGE, (0.015, 0, 0))
    root_of_tip = n + 1 if kind == "locked" else 100
    if kind == "free":  # hinge: all but the rotation about the x axis of system 2
        B += [card("GRID", 100, None, *tip, 2), card("RBE2", 5000, n + 1, "12356", 100), card("CELAS2", 5001, 1e-6, n + 1, 4, 100, 4)]
    m_f, X_f, I_f = tip_masses(1.0, -SWEEP)
    lump(root_of_tip, m_f, X_f, I_f[:3], I_f[3])
    ends = [101, 102, 103]
    B += [card("GRID", g, None, *point(L + L_t * a)) for g, a in zip(ends, (1 / 3, 2 / 3, 1.0))]
    B += [card("RBE2", 5002, root_of_tip, "123456", *ends)]
    if mass is None:
        B.append(card("SPC1", 1, "123456", 1))
    else:
        B.append(card("SPC1", 1, "12456", 1))
        lump(1, mass * WING)
    # doublet lattice, wall at y = 0
    le = lambda y: (np.tan(s) * y - EA, y, 0.0)
    B += [card("PAERO1", 1), card("AERO", 0, 30.0, 0.14, 1.225, 1)]
    B.append(card("CAERO1", 10001, 1, None, 24, 8, None, None, 1, *le(0.0), chord(0.0), *le(0.926), chord(1.0)))
    B.append(card("CAERO1", 20001, 1, None, 8, 8, None, None, 1, *le(0.926), chord(1.0), *le(1.1576), 0.106))
    B += [card("SPLINE2", 1, 10001, 10001, 10001 + 24 * 8 - 1, 1, 0.0, 1.0, 1), card("SET1", 1, 1, "THRU", n + 1)]
    B += [card("SPLINE2", 2, 20001, 20001, 20001 + 8 * 8 - 1, 2, 0.0, 1.0, 1), card("SET1", 2, root_of_tip, *ends)]
    B += [card("MKAERO1", 0.0, None, None, None, None, None, None, None, *r) for r in ((0.001, 0.01, 0.02, 0.04, 0.07, 0.1, 0.14, 0.2), (0.28, 0.4, 0.6, 0.9, 1.4, 2.0, 3.0))]
    B += [card("FLUTTER", 40, "PK", 1, 2, 4, "L", 8), card("FLFACT", 1, 1.0), card("FLFACT", 2, 0.0), card("FLFACT", 4, *[float(v) for v in SPEEDS])]
    B += [card("EIGR", 10, "MGIV", None, None, None, 14, None, None, "MASS"), card("PARAM", "LMODES", 12), card("PARAM", "KDAMP", 1), card("TABDMP1", 7, "CRIT", None, None, None, None, None, None, 0.0, 0.0045, 1000.0, 0.0045, "ENDT")]
    head = ["SOL 145", "CEND", "ECHO = NONE", "SPC = 1", "METHOD = 10", "SDAMP = 7", "FMETHOD = 40", "BEGIN BULK"]
    return "\n".join(head + B + ["ENDDATA", ""])


def crossings(path):
    """Changes of sign of the damping in the flutter summary: ``[(airspeed, frequency [Hz], +1 to unstable / -1 to stable)]``."""
    points, text = {}, pathlib.Path(path).read_text(errors="replace")
    for block in re.split(r"FLUTTER  SUMMARY", text)[1:]:
        p = int(re.search(r"POINT =\s*(\d+)", block)[1])
        for line in block.splitlines():
            w = line.split()
            if len(w) >= 7:
                try:
                    points.setdefault(p, []).append([float(v) for v in w[:7]])
                except ValueError:
                    pass
    out = []
    for a in points.values():
        a = np.array(a)
        a = a[np.argsort(a[:, 2], kind="stable")]
        V, g, f = a[:, 2], a[:, 3], a[:, 4]
        for i in np.flatnonzero((g[:-1] < 0) != (g[1:] < 0)):
            if V[i + 1] > V[i] and max(abs(g[i]), abs(g[i + 1])) > 1e-6:
                q = -g[i] / (g[i + 1] - g[i])
                out.append((round(V[i] + q * (V[i + 1] - V[i]), 1), round(f[i] + q * (f[i + 1] - f[i]), 2), 1 if g[i] < 0 else -1))
    return sorted(out)


def moyra_crossings(kind):
    """The same from the eigenvalues of moyra, without weight."""
    ae, X = wing(kind == "locked")
    X, keep, out = np.zeros(ae.nX), np.delete(np.arange(ae.nX), ae.system.index("plunge")), {}
    for m in (None, 1.0, 5.0):
        U, rows = np.arange(6.0, 71.0, 0.5), []
        r = [np.linalg.eigvals(ae.jacobian(X, g=0.0, U_inf=u, m_b=(m or 1e9) * WING)[np.ix_(keep, keep)]) for u in U]
        low = lambda l: l[(l.real > 1e-6) & (l.imag >= 0)]
        for i in range(1, U.size):
            a, b = low(r[i - 1]), low(r[i])
            if len(a) != len(b):
                more = b if len(b) > len(a) else a
                q = min(more, key=lambda z: z.real)
                rows.append((U[i] - 0.25, round(abs(q.imag) / (2 * np.pi), 2), 1 if len(b) > len(a) else -1))
        out[m] = rows
    return out


if __name__ == "__main__":
    work = HERE / "data" / "nastran"
    work.mkdir(parents=True, exist_ok=True)
    text = lambda rows: "; ".join(f"{u:.1f} m/s, {f:.2f} Hz {'unstable' if d > 0 else 'stable again'}" for u, f, d in rows)
    for kind, m in CASES if len(sys.argv) < 2 else [c for c in CASES if c[0] in sys.argv]:
        name = f"{kind}_{'fixed' if m is None else f'{m:g}'}"
        (work / f"{name}.dat").write_text(deck(kind, m))
        subprocess.run([NASTRAN, f"{name}.dat", "scr=yes", "old=no", "batch=no", "news=no"], cwd=work, capture_output=True)
        print(f"Nastran {kind:7s} {'root fixed' if m is None else f'carriage {m:g} x wing':18s}", text(crossings(work / f"{name}.f06")), flush=True)
    from multiprocessing import Pool

    with Pool(2) as p:
        for kind, out in zip(("locked", "free"), p.map(moyra_crossings, ("locked", "free"))):
            for m, rows in out.items():
                print(f"moyra   {kind:7s} {'root fixed' if m is None else f'carriage {m:g} x wing':18s}", text(rows))
