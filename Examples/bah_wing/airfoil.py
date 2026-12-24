"""Airfoil on a fuselage that is free to move up and down: Edwards and Wieseman, "Flutter and divergence analysis using the generalized aeroelastic analysis method", 2003, eqs. (6)-(8) and Table I.

    python airfoil.py          # compares with Table I

Exact air loads of Theodorsen for any complex ``s``, with the apparent mass.  Parameters: airspeed [ft/s] and r = sqrt(m/m_f) (1: fuselage as heavy as the airfoil, 0: infinitely heavy, i.e. held).
``coco_bah.m`` (step 'airfoil') contains the same determinant.
"""
import numpy as np
from scipy.optimize import fsolve
from scipy.special import kv

B, A_H, MU, RA2, WH, WA, ZETA = 3.0, -0.2, 20.0, 0.25, 10.0, 25.0, 0.015  # half chord [ft], elastic axis at 40 % chord, mass ratio, radius of gyration^2, frequencies [rad/s], damping
CG = {37: -0.06, 45: 0.10}  # centre of mass [% chord]: x_alpha
# Table I: flutter [ft/s, rad/s], divergence [ft/s, rad/s]; fuselage held (2 DOF) and as heavy as the airfoil (3 DOF)
TABLE = {(37, "held"): (257.1, 15.64, 217.0, 0.0), (45, "held"): (169.1, 16.07, 216.6, 0.0), (37, "free"): (284.1, 16.84, 232.9, 7.29), (45, "free"): (159.5, 17.37, 215.2, 7.30)}
STATIC = np.sqrt(RA2 * WA**2 * MU / (1 + 2 * A_H)) * B  # static divergence of the held airfoil [ft/s]


def determinant(U, s, r, x):
    """Stability determinant.  The fuselage is eliminated: its mass and the bending spring in series, which removes the root zero of the free height."""
    u = U / B
    k = s / u
    C = kv(1, k) / (kv(0, k) + kv(1, k))
    M = np.array([[1 + 1 / MU, x - A_H / MU], [x - A_H / MU, RA2 + (1 / 8 + A_H**2) / MU]]) * s**2  # with apparent mass
    M = M + np.diag([2 * ZETA * WH * s + WH**2 * s**2 / (s**2 + (r * WH) ** 2), RA2 * (WA**2 + 2 * ZETA * WA * s)])
    M = M + np.array([[0, u * s], [0, u * (0.5 - A_H) * s]]) / MU + 2 / MU * u * C * np.outer([1, -(0.5 + A_H)], [s, u + (0.5 - A_H) * s])
    return M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]


def onset(guess, r, x):
    """Airspeed and frequency at which an oscillation neither grows nor decays."""
    f = lambda z: (lambda d: [d.real, d.imag])(determinant(z[0], 1j * z[1], r, x))
    return fsolve(f, guess, xtol=1e-12)


def follow(s, speeds, r, x):
    """Root of the determinant followed over the airspeeds, secant steps from an extrapolated guess."""
    out = []
    for U in speeds:
        g = s if len(out) < 2 else 2 * out[-1] - out[-2]
        a, b = g, g * (1 + 1e-4)
        fa, fb = determinant(U, a, r, x), determinant(U, b, r, x)
        for _ in range(30):
            if abs(b - a) < 1e-10 * abs(b) or fb == fa:
                break
            a, b, fa = b, b - fb * (b - a) / (fb - fa), fb
            fb = determinant(U, b, r, x)
        out.append(b)
    return np.array(out)


def follow_pk(s, speeds, r, x):
    """The same with the p-k method of Nastran: loads of the undamped oscillation, ``p^2 M + p (C + Im A/w) + K + Re A = 0`` with ``A(i w)`` and ``w = Im p``.  Exact on the imaginary axis only."""
    M = np.array([[1, x, 0], [x, RA2, 0], [0, 0, 1 / r**2]])
    K = np.array([[WH**2, 0, -(WH**2)], [0, RA2 * WA**2, 0], [-(WH**2), 0, WH**2]])
    out = []
    for U in speeds:
        p, u = s if len(out) < 2 else 2 * out[-1] - out[-2], U / B
        for _ in range(300):
            w = max(p.imag, 1e-3)
            k = 1j * w / u
            C = kv(1, k) / (kv(0, k) + kv(1, k))
            A = np.zeros((3, 3), complex)
            A[:2, :2] = -(w**2) / MU * np.array([[1, -A_H], [-A_H, 1 / 8 + A_H**2]]) + 1j * w * u / MU * np.array([[0, 1], [0, 0.5 - A_H]])
            A[:2, :2] += 2 / MU * u * C * np.outer([1, -(0.5 + A_H)], [1j * w, u + (0.5 - A_H) * 1j * w])
            D = np.diag([2 * ZETA * WH, 2 * ZETA * RA2 * WA, 0]) + A.imag / w
            l = np.linalg.eigvals(np.block([[np.zeros((3, 3)), np.eye(3)], [-np.linalg.solve(M, K + A.real), -np.linalg.solve(M, D)]]))
            l = l[l.imag > -1e-9]
            q = l[np.argmin(abs(l - p))]
            if abs(q - p) < 1e-9:
                break
            p = (p + q) / 2
        out.append(p)
    return np.array(out)


if __name__ == "__main__":
    print(f"static divergence {STATIC:.1f} ft/s")
    for (cg, state), (uf, wf, ud, wd) in TABLE.items():
        res = [onset(z, float(state == "free"), CG[cg]) for z in ((uf, wf), (ud, wd)) if z[1] > 0]
        print(f"c.g. {cg} %, {state}: paper {uf} ({wf}), {ud} ({wd});  here {', '.join('%.1f (%.2f)' % tuple(e) for e in res)}")
