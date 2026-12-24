"""BAH jet transport wing (Bisplinghoff, Ashley, Halfman, "Aeroelasticity"), half wing: flexibility and masses of the Nastran example HA145B, stiffnesses of a beam. SI units.

The published structure is a 10 x 10 matrix of flexibility influence coefficients between the quarter- and three-quarter-chord points of five stations, with lumped masses at the same points.
About the straight elastic axis (35 % of the chord) it separates into bending and torsion within 0.1 %.  The bending part contains shear flexibility, which the beam of moyra does not have; ``EI``
is therefore fitted to the frequencies of modes 1, 2, 3 and 5 and to the deflections, ``GJ`` to the twist (within 3 %).
"""
import numpy as np
import scipy.linalg as la

IN, FT, LBF = 0.0254, 0.3048, 4.4482216152605
SLINCH = LBF / IN
LB = 0.0025907 * SLINCH  # kg per lb, conversion of the deck
SPAN, C_ROOT, C_TIP, AXIS = 500 * IN, 225 * IN, 100 * IN, 0.35  # half span, chords, elastic axis
RHO = 1.1468e-7 * SLINCH / IN**3  # air density at sea level
Y = np.array([90.0, 186.0, 268.0, 368.0, 458.0]) * IN
FORWARD = np.array([20.25, 17.85, 15.8, 13.3, 11.05]) * IN  # quarter chord ahead of the axis
AFT = np.array([81.0, 71.4, 63.2, 53.2, 44.2]) * IN  # three-quarter chord behind it

_Z = """8.7172-6 1.3361-6 1.2778-5 6.2720-6 1.6251-5 1.0492-5 2.0478-5 1.5630-5 2.4285-5 2.0403-5
3.0861-5 6.2720-6 3.2297-5 1.0492-5 3.3529-5 1.5630-5 3.5021-5 2.0257-5
3.5785-5 2.7732-5 1.5726-5 4.8255-5 3.7628-5 7.3284-5 6.4338-5 9.5810-5 8.8378-5 6.3749-5 3.7628-5 8.0136-5 6.4338-5
1.0012-4 8.8378-5 1.1811-4 1.2758-4 1.1344-4 1.9350-4 1.8160-4 2.5283-4 2.4294-4 1.6999-4 1.8160-4 2.2920-4 2.4294-4 2.8249-4
3.6862-4 3.5052-4 5.2675-4 5.1171-4 4.2292-4 5.1171-4 5.7187-4 8.4840-4 8.2340-4 9.2340-4"""
# mass at the forward point, mass at the aft point, mass "between" both (adds to both, minus the product term) [lb]
_M = np.array([[5248.7, 790.3, 134.9], [9727.0, 473.0, 11005.0], [3253.6, 946.3, -139.7], [2617.8, 782.3, 21.0], [494.8, 185.2, -7.3]])
FUSELAGE, FUSELAGE_PITCH = 17400 * LB, 4.35e9 * LB * IN**2  # half of the fuselage


def flexibility():
    """10 x 10, points 1 ... 10 of the deck: forward and aft point of every station [m/N]."""
    v = [float(a[:-2] + "e" + a[-2:]) for a in _Z.split()]
    Z = np.zeros((10, 10))
    i = iter(v)
    for c in range(10):
        for r in range(c, 10):
            Z[r, c] = Z[c, r] = next(i)
    return Z * IN / LBF


_P = np.zeros((10, 10))  # deflection of the points = _P (h, theta), theta nose up
for _i in range(5):
    _P[2 * _i, [_i, 5 + _i]] = 1, FORWARD[_i]
    _P[2 * _i + 1, [_i, 5 + _i]] = 1, -AFT[_i]
C = np.linalg.solve(_P, np.linalg.solve(_P, flexibility()).T)  # flexibility of (h, theta) at the elastic axis
_mf, _ma, _mc = (_M * LB).T
MASS = _mf + _ma
ARM = (_mf * FORWARD - _ma * AFT) / MASS  # centre of mass ahead of the axis
INERTIA = _mf * FORWARD**2 + _ma * AFT**2 + _mc * (FORWARD + AFT) ** 2 - MASS * ARM**2  # in pitch about it


def modes(C=C):
    """Natural frequencies of the clamped wing [rad/s]."""
    S = MASS * ARM
    M = np.block([[np.diag(MASS), np.diag(S)], [np.diag(S), np.diag(INERTIA + MASS * ARM**2)]])
    return np.sort(1 / np.sqrt(la.eigh(M, np.linalg.inv(C), eigvals_only=True)))


# fitted stiffnesses at the root and at the five stations [N m^2]; log(EI) and 1/GJ are linear in between
NODES = np.r_[0.0, Y]
_EI = np.array([130.74, 413.583, 36.466, 132.963, 24.403, 0.785]) * 1e6
_GJ = np.array([69.214, 75.674, 64.263, 60.053, 21.257, 8.963]) * 1e6
EI = lambda xi: np.exp(np.interp(xi * SPAN, NODES, np.log(_EI)))
GJ = lambda xi: 1 / np.interp(xi * SPAN, NODES, 1 / _GJ)
