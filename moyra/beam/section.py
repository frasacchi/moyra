"""Per-section tensors of the Euler-angle beam kinematics (sympy-derived, numpy-evaluated).

Angles ``a = (theta, psi, phi)`` (3-1-2 Euler angles of the section triad, paper eqs. 5-6, 13, 17; Howcroft NBS
``get_E_WE.m``, ``get_kappa_group1.m``, ``get_varTheta_group1.m``)::

    e_y = (cos th sin ps,  cos th cos ps,  sin th)                 beam axis
    e_x = (cos ps cos ph + sin th sin ps sin ph, -sin ps cos ph + sin th cos ps sin ph, -cos th sin ph)
    e_z = (cos ps sin ph - sin th sin ps cos ph, -sin ps sin ph - sin th cos ps cos ph,  cos th cos ph)
    kappa = (ps' cos th sin ph + th' cos ph,  ph' - ps' sin th,  -ps' cos th cos ph + th' sin ph)   (x, torsion, z)

The section angular velocity in the reference (root/world) frame is ``omega = N(a) a_dot`` with
``[omega]x = E_dot E^T``.  Everything needed by the beam assembly (first/second derivatives w.r.t. the angles) is
generated once here with sympy and lambdified with common-subexpression elimination.
"""

import numpy as np
import sympy as sp

from moyra.intrinsic.model import lambdify_plain

th, ps, ph = sp.symbols("th ps ph", real=True)
dth, dps, dph = sp.symbols("dth dps dph", real=True)  # d(angle)/ds
Ix, Iy, Iz = sp.symbols("Ix Iy Iz", positive=True)  # section rotary inertia per unit length (intrinsic axes)
A = (th, ps, ph)

_ct, _st, _cs, _ss, _cp, _sp = sp.cos(th), sp.sin(th), sp.cos(ps), sp.sin(ps), sp.cos(ph), sp.sin(ph)
ey = sp.Matrix([_ct * _ss, _ct * _cs, _st])
ex = sp.Matrix([_cs * _cp + _st * _ss * _sp, -_ss * _cp + _st * _cs * _sp, -_ct * _sp])
ez = sp.Matrix([_cs * _sp - _st * _ss * _cp, -_ss * _sp - _st * _cs * _cp, _ct * _cp])
E = sp.Matrix.hstack(ex, ey, ez)
kappa = sp.Matrix([dps * _ct * _sp + dth * _cp, dph - dps * _st, -dps * _ct * _cp + dth * _sp])


def _vee(S):
    return sp.Matrix([S[2, 1], S[0, 2], S[1, 0]])


# omega = N(a) a_dot  with [omega]x = E_dot E^T
N = sp.Matrix.hstack(*[_vee(sp.simplify(E.diff(a) * E.T)) for a in A])
Iloc = sp.diag(Ix, Iy, Iz)
Theta = E * Iloc * E.T  # section rotary inertia (per unit length) in the root/world frame components
K = sp.simplify(N.T * Theta * N)  # rotary kinetic energy 1/2 ad^T K ad

_args = (th, ps, ph)


def _fn(expr, shape, extra=()):
    """Vectorised function ``f(th, ps, ph, *extra) -> array(shape + (npts,))`` from a sympy array expression."""
    if isinstance(expr, sp.MatrixBase):
        flat = list(expr)  # row-major
    elif hasattr(expr, "tolist"):
        flat = sp.flatten(expr.tolist())
    else:
        flat = [expr]
    f = lambdify_plain(_args + tuple(extra), flat, cse=True)

    def g(a_th, a_ps, a_ph, *ex):
        n = np.shape(a_th)
        vals = f(a_th, a_ps, a_ph, *ex)
        out = np.empty((len(vals), *n))
        for i, v in enumerate(vals):
            out[i] = v
        return out.reshape(tuple(shape) + n)

    return g


def _tensor(M, wrt):
    """``d M_ij / d a_k`` stacked as ``(..., k)``."""
    return sp.Array([[[sp.diff(M[i, j], a) for a in wrt] for j in range(M.shape[1])] for i in range(M.shape[0])])


# ------------------------------------------------------------------ lambdified tensors
E_fn = _fn(E, (3, 3))
ey_fn = _fn(ey, (3,))
dey_fn = _fn(ey.jacobian(A), (3, 3))  # [d, k] = d ey_d / d a_k
d2ey_fn = _fn(sp.Array([[[sp.diff(ey[d], a, b) for b in A] for a in A] for d in range(3)]), (3, 3, 3))  # [d, k, l]
kappa_fn = _fn(kappa, (3,), extra=(dth, dps, dph))
dkappa_da_fn = _fn(kappa.jacobian(A), (3, 3), extra=(dth, dps, dph))  # [i, k] = d kappa_i / d a_k
dkappa_dda_fn = _fn(kappa.jacobian((dth, dps, dph)), (3, 3))  # [i, k] = d kappa_i / d a'_k
N_fn = _fn(N, (3, 3))
dN_fn = _fn(_tensor(N, A), (3, 3, 3))  # [i, j, k] = d N_ij / d a_k
K_fn = _fn(K, (3, 3), extra=(Ix, Iy, Iz))
dK_fn = _fn(_tensor(K, A), (3, 3, 3), extra=(Ix, Iy, Iz))  # [i, j, k] = d K_ij / d a_k
Theta_fn = _fn(Theta, (3, 3), extra=(Ix, Iy, Iz))
dTheta_fn = _fn(_tensor(Theta, A), (3, 3, 3), extra=(Ix, Iy, Iz))  # [i, j, k] = d Theta_ij / d a_k
