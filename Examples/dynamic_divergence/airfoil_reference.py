"""The airfoil of Edwards and Wieseman, with exact unsteady air loads: a check of the numbers that the wing is compared with.  No moyra code.

    python airfoil_reference.py

J. W. Edwards, C. D. Wieseman, "Flutter and Divergence Analysis Using the Generalized Aeroelastic Analysis Method", NASA Langley (IFASD 2003), Eqs. 6-10, Table I.
An airfoil on a bending and a torsion spring.  "Restrained": the springs are attached to a wall.  "Unrestrained": they are attached to a fuselage mass that is free to move up and down.
Air loads after Theodorsen with the generalised function C(s b/U), valid for growing and decaying motion.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import kve

FT = 0.3048
B, A, MU, R2, WH, WA, ZETA = 3 * FT, 2 * 0.40 - 1, 20.0, 0.25, 10.0, 25.0, 0.015  # half chord, elastic axis at 40 %, mass ratio, radius of gyration^2, frequencies, damping
TABLE = {("restrained", 37): (257.1, 15.64, 217.0, 0.0), ("restrained", 45): (169.1, 16.07, 216.6, 0.0), ("unrestrained", 37): (284.1, 16.84, 232.9, 7.29), ("unrestrained", 45): (159.5, 17.37, 215.2, 7.30)}
FIGURE = {("unrestrained", 45): (159.3, 213.5)}  # Fig. 6 of the paper prints other speeds than its Table I


def theodorsen(sb):
    return kve(1, sb) / (kve(0, sb) + kve(1, sb))


def jones(sb):
    """The approximation with two lags that moyra uses."""
    return 1 - 0.165 * sb / (sb + 0.0455) - 0.335 * sb / (sb + 0.3)


def matrix(s, U, cg, fuselage=1.0, C=theodorsen, virtual_mass=True):
    """Equations of h/b (down), alpha and h_f/b divided by m b; ``fuselage``: its mass over that of the wing, ``None``: springs attached to a wall."""
    x, a = 2 * (cg / 100 - 0.40), A
    M = np.array([[1, x], [x, R2]], dtype=complex)
    D, K = np.diag([2 * ZETA * WH, 2 * ZETA * R2 * WA]), np.diag([WH**2, R2 * WA**2])
    u, c = U / B, C(s * B / U)
    q = np.array([1.0, 0.5 - a])  # downwash at the three-quarter chord: h' + U alpha + b (1/2 - a) alpha'
    circ = lambda f: 2 * u * c * f * (s * q + np.array([0.0, u]))
    air = np.array([-circ(1.0), circ(a + 0.5)]) / MU
    nc = s * np.array([[0, -u], [0, -u * (0.5 - a)]])
    if virtual_mass:
        nc = nc + s**2 * np.array([[-1, a], [a, -(0.125 + a**2)]])
    F = M * s**2 + D * s + K - air - nc / MU
    if fuselage is None:
        return F
    G = np.zeros((3, 3), dtype=complex)
    G[:2, :2], G[0, 2], G[2, 0], G[2, 2] = F, -(WH**2), -(WH**2), fuselage * s**2 + WH**2
    return G


def root(s, U, cg, **kw):
    """Root next to ``s`` (Muller's method on the determinant)."""
    f = lambda z: np.linalg.det(matrix(z, U, cg, **kw))
    x = [s * 1.01 + 0.01, s * 0.99 - 0.01j, s]
    for _ in range(60):
        f0, f1, f2 = map(f, x)
        h0, h1 = x[1] - x[0], x[2] - x[1]
        d0, d1 = (f1 - f0) / h0, (f2 - f1) / h1
        a = (d1 - d0) / (h1 + h0)
        b = a * h1 + d1
        r = np.sqrt(b * b - 4 * f2 * a)
        dz = -2 * f2 / (b + r if abs(b + r) > abs(b - r) else b - r)
        x = [x[1], x[2], x[2] + dz]
        if abs(dz) < 1e-11 * max(1, abs(x[2])):
            return x[2]
    raise RuntimeError("no root")


def crossing(s, U, step, cg, **kw):
    """Follow a root from the airspeed ``U`` until its growth rate changes sign: airspeed and frequency."""
    track = [(U, root(s, U, cg, **kw))]
    while len(track) < 4000:
        U += step
        guess = track[-1][1] if len(track) < 2 else 2 * track[-1][1] - track[-2][1]
        track.append((U, root(guess, U, cg, **kw)))
        if track[-1][1].real * track[-2][1].real < 0:
            (u0, s0), (u1, s1) = track[-2:]
            z = brentq(lambda u: root(s0 + (s1 - s0) * (u - u0) / (u1 - u0), u, cg, **kw).real, u0, u1, xtol=1e-9)
            return z, abs(root(s0 + (s1 - s0) * (z - u0) / (u1 - u0), z, cg, **kw).imag)
    raise RuntimeError("no crossing")


def wing_matrix(s, U, cg, span, fuselage=1.0, C=jones, virtual_mass=False, damping=0.0, bending=4, torsion=4):
    """The airfoil as section of a clamped, unswept wing (linear, strip theory): Galerkin's method with the bending modes of a cantilever, ``sin((2k-1) pi y/2)``, and
    the plunge of the fuselage; ``fuselage``: its mass over that of the wing, ``None``: held.  Stiffnesses as in ``divergence_wing.py``.  Divided by m b span."""
    y, w = np.polynomial.legendre.leggauss(60)
    y, w = 0.5 * (y + 1), 0.5 * w
    be = np.array([1.87510407, 4.69409113, 7.85475744, 10.99554073, 14.13716839][:bending])
    sg = (np.cosh(be) + np.cos(be)) / (np.sinh(be) + np.sin(be))
    by = be[:, None] * y
    f = np.cosh(by) - np.cos(by) - sg[:, None] * (np.sinh(by) - np.sin(by))
    k = (2 * np.arange(1, torsion + 1) - 1) * np.pi / 2
    g = np.sin(k[:, None] * y)
    if fuselage is not None:
        f = np.vstack([np.ones_like(y), f])
    x, a, n = 2 * (cg / 100 - 0.40), A, len(f)
    ff, fg, gg = (f * w) @ f.T, (f * w) @ g.T, (g * w) @ g.T
    blocks = lambda hh, ha, ah, aa: np.block([[hh * ff, ha * fg], [ah * fg.T, aa * gg]]).astype(complex)
    M = blocks(1, x, x, R2)
    wb = WH * (be / be[0]) ** 2
    Kb = np.diag(np.concatenate([[0.0] * (n - bending), wb**2 * np.diag(ff)[n - bending :]]))
    Kt = np.diag(R2 * (WA * k / k[0]) ** 2 * np.diag(gg))
    if fuselage is not None:
        M[0, 0] += fuselage
    u, c = U / B, C(s * B / U)
    q = [2 * u * c * s, 2 * u * c * (u + s * (0.5 - a))]  # circulatory lift per unit h/b and alpha
    F = M * s**2 + np.block([[Kb, np.zeros((n, torsion))], [np.zeros((torsion, n)), Kt]])
    F = F + (blocks(q[0], q[1], -(a + 0.5) * q[0], -(a + 0.5) * q[1]) + s * u * blocks(0, 1, 0, 0.5 - a)) / MU
    if virtual_mass:
        F = F + s**2 * blocks(1, -a, -a, 0.125 + a**2) / MU
    return F


def boundary(F, U, w):
    """Airspeed and frequency next to ``(U, w)`` with a purely oscillatory solution, ``det F(i w, U) = 0``: Newton's method."""
    scale = abs(np.linalg.det(F(1j * w * 1.3, U)))
    r = lambda z: (lambda d: np.array([d.real, d.imag]))(np.linalg.det(F(1j * z[1], z[0])) / scale)
    z = np.array([U, w], dtype=float)
    for _ in range(80):
        J = np.stack([(r(z + e) - r(z - e)) / (2 * e.max()) for e in np.diag(1e-6 * z)], 1)
        dz = np.linalg.solve(J, -r(z))
        z = z + dz * min(1.0, 0.1 / np.abs(dz / z).max())
        if np.abs(dz / z).max() < 1e-10:
            return tuple(z)
    raise RuntimeError("no convergence")


def static_divergence():
    """Torsion spring against the lift at the quarter chord: mu r^2 w_alpha^2 b^2 = 2 (a + 1/2) U^2."""
    return np.sqrt(MU * R2 * WA**2 * B**2 / (2 * (A + 0.5)))


def characteristics(kind, cg, **kw):
    """Flutter speed [m/s] and frequency [rad/s], divergence speed and frequency."""
    kw = dict(kw, fuselage=kw.get("fuselage", 1.0) if kind == "unrestrained" else None)
    torsion = crossing(-0.5 + 24.5j, 5 * FT, 1 * FT, cg, **kw)
    if kind == "restrained":
        return (*torsion, static_divergence(), 0.0)
    return (*torsion, *crossing(5.0 + 5.0j, 262 * FT, -0.5 * FT, cg, **kw))


def locus(s, speeds, cg, **kw):
    """A root over the airspeed, started from ``s`` at the first speed."""
    out = [root(s, speeds[0], cg, **kw)]
    for U in speeds[1:]:
        out.append(root(out[-1] if len(out) < 2 else 2 * out[-1] - out[-2], U, cg, **kw))
    return np.array(out)


def merging(cg, step=0.5 * FT, **kw):
    """Airspeed at which the pair of dynamic divergence meets on the positive real axis: there Im(s)^2 goes through zero linearly."""
    U, w = crossing(5.0 + 5.0j, 262 * FT, -0.5 * FT, cg, **kw)
    s = [root(1j * w, U, cg, **kw)]
    s.append(root(s[0], U + step, cg, **kw))
    U += step
    while abs(s[-1].imag) > 1.0:
        U += step
        s.append(root(2 * s[-1] - s[-2], U, cg, **kw))
    a, b = s[-2].imag ** 2, s[-1].imag ** 2
    return U + step * b / (a - b)


if __name__ == "__main__":
    print(f"static divergence by hand: {static_divergence() / FT:.1f} ft/s")
    print("                      flutter [ft/s] [rad/s]   divergence [ft/s] [rad/s]")
    for (kind, cg), paper in TABLE.items():
        print(f"{kind:13s} cg {cg} %   paper        {paper[0]:7.1f} {paper[1]:7.2f}   {paper[2]:7.1f} {paper[3]:7.2f}" + ("   (Fig. 6: %.1f, %.1f)" % FIGURE[kind, cg] if (kind, cg) in FIGURE else ""))
        for name, kw in (("exact", {}), ("two lags", dict(C=jones)), ("two lags, no virtual mass", dict(C=jones, virtual_mass=False))):
            try:
                r = characteristics(kind, cg, **kw)
                print(f"{'':20s} {name:26s} {r[0] / FT:7.1f} {r[1]:7.2f}   {r[2] / FT:7.1f} {r[3]:7.2f}")
            except RuntimeError as e:
                print(f"{'':20s} {name:26s} {e}")
    print("the pair of the unrestrained airfoil becomes real at " + ", ".join(f"{merging(cg) / FT:.1f} ft/s (cg {cg} %, paper {p})" for cg, p in ((37, 380), (45, 308.15))))
