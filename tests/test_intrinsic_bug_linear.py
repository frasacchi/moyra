"""Linear fold-pair check of moyra.intrinsic on the BUG FFWT benchmark (FENIAX example P17).

Wing: BUG clamped condensed FEM (FENIAX ``examples/BUG/FEM``), 50 mass-normalised modes.
Tip : rigid 1.5 m segment (two 1.5 kg lumped masses at 0.75 m / 1.5 m), flared hinge (axis
      h = [cos, sin, 0]) at the last right-wing station, spring K = 465.391 N m/rad.
Reference (FENIAX P16 Nastran SOL103 hinged skeleton, flare +20 deg, K tuned for it):
      1.928 / 2.016 Hz
FENIAX P17 later changed the flare to -20 deg (commit 38d9b41) but kept K and the quoted
1.937/2.062 Hz; with -20 deg the rigid-support fold frequency is 1.68 Hz, not 2.0 Hz (a.e = -0.12
vs +0.55 for e_span = [0.23, 0.97, -0.02]), so the two sets of numbers are not interchangeable.

Independent check: the same system assembled directly on the full FEM matrices with cross products
(no adjoint algebra, no modal truncation) -- ``direct_frequencies``.
Skipped when the FENIAX data are not available (override with env var FENIAX_BUG_FEM).
"""

import os
import pathlib

import numpy as np
import pytest
import scipy.linalg as sla

from moyra.intrinsic import HingedRigidBody, IntrinsicModalBody, QuasiVelocityModel

FEM = pathlib.Path(
    os.environ.get("FENIAX_BUG_FEM", pathlib.Path(__file__).resolve().parents[2] / "FENIAX" / "examples" / "BUG" / "FEM")
)
pytestmark = pytest.mark.skipif(not (FEM / "Ka_ca.npy").exists(), reason="FENIAX BUG FEM data not found")

K_HINGE = 465.391
TIP_LENGTH, TIP_MASS = 1.5, 3.0


def _load():
    Ka, Ma = np.load(FEM / "Ka_ca.npy"), np.load(FEM / "Ma_ca.npy")
    ev, V = np.load(FEM / "eigenvals_cao50.npy"), np.load(FEM / "eigenvecs_cao50.npy")
    g = np.genfromtxt(FEM / "structuralGrid_ca", dtype=None, encoding="utf-8", names=["x", "y", "z", "fe_order", "component"])
    X = np.vstack([g["x"], g["y"], g["z"]]).T
    hinge_row = int(np.argmax(X[:, 1]))
    rows_rw = [r for r in range(len(X)) if 24.0 < X[r, 1] < 26.0]
    r_prev = sorted(rows_rw, key=lambda r: X[r, 1])[-2]
    e_span = (X[hinge_row] - X[r_prev]) / np.linalg.norm(X[hinge_row] - X[r_prev])
    h6 = 6 * int(g["fe_order"][hinge_row])
    return Ka, Ma, ev, V, e_span, h6


def _tip_inertia(e_span):
    """Lumped tip (P17 ``tip_body_fem``): masses, positions from the hinge, small rotary inertia."""
    masses = np.array([1e-3, TIP_MASS / 2, TIP_MASS / 2])
    pos = np.array([0.0, 0.5 * TIP_LENGTH, TIP_LENGTH])[:, None] * e_span[None, :]
    m = masses.sum()
    com = (masses[:, None] * pos).sum(0) / m
    J = np.zeros((3, 3))
    for mi, ri in zip(masses, pos):
        rho = ri - com
        J += 1e-3 * max(mi, 1e-3) * np.eye(3) + mi * (rho @ rho * np.eye(3) - np.outer(rho, rho))
    return m, J, com


def _skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def direct_frequencies(Ka, Ma, h6, axis, m, Jc, com, basis=None, k_hinge=K_HINGE):
    """Fold pair from the FEM matrices (optionally projected on ``basis``), built with cross products."""
    n = Ka.shape[0]
    G = np.zeros((6, n + 1))
    # hinge node: u_dot rows h6..h6+3 = v, h6+3..h6+6 = w (global); tip twist w_t = w_h + a thd
    G[3:, h6 + 3 : h6 + 6] = np.eye(3)
    G[3:, n] = axis
    # tip c.o.m. velocity v_c = v_h + w_t x com = v_h - [com]x w_t
    G[:3, h6 : h6 + 3] = np.eye(3)
    G[:3, :] += -_skew(com) @ G[3:, :]
    Mb = np.block([[m * np.eye(3), np.zeros((3, 3))], [np.zeros((3, 3)), Jc]])
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = Ma
    M += G.T @ Mb @ G
    K = np.zeros((n + 1, n + 1))
    K[:n, :n] = Ka
    K[n, n] = k_hinge
    if basis is not None:
        T = np.zeros((n + 1, basis.shape[1] + 1))
        T[:n, :-1] = basis
        T[n, -1] = 1.0
        M, K = T.T @ M @ T, T.T @ K @ T
    # the condensed FEM mass can be singular (massless DOFs): use the general solver, drop infinite roots
    w2 = sla.eig(K, M, right=False)
    w2 = np.sort(w2[np.isfinite(w2) & (np.abs(w2.imag) < 1e-6 * np.abs(w2.real).clip(1e-12)) & (w2.real > 1e-9)].real)
    return np.sqrt(w2) / (2 * np.pi)


def _moyra_frequencies(Nm, flare_deg):
    Ka, Ma, ev, V, e_span, h6 = _load()
    m, Jc, com = _tip_inertia(e_span)
    axis = [np.cos(np.deg2rad(flare_deg)), np.sin(np.deg2rad(flare_deg)), 0.0]
    Phi = V[h6 : h6 + 6, :Nm].T  # (Nm, 6) global frame == node frame at rest
    body = IntrinsicModalBody(omega=np.sqrt(ev[:Nm]), node_modes={"hinge": Phi})
    att = HingedRigidBody("hinge", axis, m, Jc, com=com, stiffness=K_HINGE)
    model = QuasiVelocityModel(body, [att])
    return model.frequencies(), (Ka, Ma, V, h6, axis, m, Jc, com)


@pytest.mark.parametrize("flare_deg", [20.0, -20.0])
@pytest.mark.parametrize("Nm", [10, 50])
def test_matches_direct_eigenproblem_on_same_modal_basis(Nm, flare_deg):
    """Adjoint-based assembly == cross-product assembly on the same truncated basis (rtol 1e-6)."""
    f, (Ka, Ma, V, h6, axis, m, Jc, com) = _moyra_frequencies(Nm, flare_deg)
    f_direct = direct_frequencies(Ka, Ma, h6, np.array(axis), m, Jc, com, basis=V[:, :Nm])
    k = min(len(f), 10)
    assert np.allclose(f[:k], f_direct[:k], rtol=1e-6), (f[:k], f_direct[:k])


def test_fold_pair_against_nastran_p16():
    """Flare +20 deg (P16): fold pair within 0.5 % of Nastran, and within 0.2 % of the full-FEM eigenproblem."""
    f, (Ka, Ma, V, h6, axis, m, Jc, com) = _moyra_frequencies(50, 20.0)
    f_full = direct_frequencies(Ka, Ma, h6, np.array(axis), m, Jc, com)
    pair = f[(f > 1.5) & (f < 2.05)][:2]
    pair_full = f_full[(f_full > 1.5) & (f_full < 2.05)][:2]
    print("moyra intrinsic fold pair:", np.round(pair, 4), "| full FEM:", np.round(pair_full, 4), "| Nastran: [1.928 2.016]")
    assert len(pair) == 2
    assert np.allclose(pair, [1.928, 2.016], rtol=5e-3)
    assert np.allclose(pair, pair_full, rtol=2e-3)
