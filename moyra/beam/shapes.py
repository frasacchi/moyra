"""Chebyshev shape functions with the cubic root envelope used by the Howcroft NBS toolbox / the paper.

``B_k(s) = E(s) T_{k-1}(1 - 2 s/L)``, ``E(s) = s~^3 - 3 s~^2 + 3 s~`` (``s~ = s/L``), ``k = 1..n``:

* ``B_k(0) = 0`` -- the angles vanish at the root (orientation is carried by the floating/root frame),
* ``B_k(L) = (-1)^(k-1)`` -- paper eq. (14),
* ``B_k'(0) = 3/L`` times ``T_{k-1}(1)`` -- free root curvature.

(``ShapeFunctionObject.m``, case ``d0 = [0 1]``, ``d12_d22 = [1 1]``, ``chebyshev_1st``.)
"""

import numpy as np


def chebyshev_t(n, x):
    """``T_0 .. T_{n-1}`` and their derivatives w.r.t. ``x`` at the points ``x`` (arrays, shape ``(n, len(x))``)."""
    x = np.asarray(x, dtype=float)
    T = np.zeros((n,) + x.shape)
    dT = np.zeros_like(T)
    if n > 0:
        T[0] = 1.0
    if n > 1:
        T[1] = x
        dT[1] = 1.0
    for k in range(2, n):
        T[k] = 2 * x * T[k - 1] - T[k - 2]
        dT[k] = 2 * T[k - 1] + 2 * x * dT[k - 1] - dT[k - 2]
    return T, dT


def shape_set(n, s, L):
    """Values and ``s``-derivatives of the ``n`` shape functions at the points ``s``: arrays ``(n, len(s))``."""
    s = np.asarray(s, dtype=float)
    st = s / L
    E = st**3 - 3 * st**2 + 3 * st
    dE = (3 * st**2 - 6 * st + 3) / L
    x = 1.0 - 2.0 * st
    T, dT = chebyshev_t(n, x)
    dx = -2.0 / L
    B = E * T
    dB = dE * T + E * dT * dx
    return B, dB
