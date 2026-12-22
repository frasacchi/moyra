"""Part 2 benchmark: exact Euler-angle beam wing + rigid tip on the flared sprung hinge (paper's U-K velocity constraints)
against the MBDyn reference of the FENIAX soft-wing FFWT case, and linearisation helpers."""
import pathlib
import sys

import numpy as np
import pytest
from scipy.integrate import solve_ivp

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import ffwt_beam_case as F  # noqa: E402
from moyra.multibody import analysis  # noqa: E402

MBDYN = pathlib.Path(__file__).resolve().parents[2] / "FENIAX" / "examples" / "MBDyn" / "reference" / "ffwt.npz"


@pytest.mark.skipif(not MBDYN.exists(), reason="MBDyn reference not found in the FENIAX checkout")
def test_ffwt_with_exact_beam_matches_mbdyn():
    mb = np.load(MBDYN)
    sysm, y0, beam, wing, tip, d = F.build(4, 2, 2)           # only 8 beam coordinates
    t = mb["t"]
    sol = solve_ivp(sysm.rhs, (0, t[-1]), y0, method="DOP853", rtol=1e-9, atol=1e-11, t_eval=t)
    assert sol.status == 0
    th, wt, te = F.outputs(sysm, wing, tip, sol.y)
    # FENIAX with 60 FEM modes: theta 0.21 deg, wing tip 1.07 mm, tip end 2.19 mm
    assert np.degrees(np.abs(th - mb["theta"]).max()) < 0.3
    assert np.abs(wt - mb["x_wing_tip"]).max() < 1.5e-3
    assert np.abs(te - mb["x_tip_tip"]).max() < 2.5e-3
    res = np.array([sysm.velocity_residual(y) for y in sol.y.T])
    assert np.abs(res).max() < 1e-8                            # the joint is satisfied at the velocity level
    assert np.degrees(np.ptp(th)) > 40.0                       # genuinely large motion


def test_equilibrium_and_linearisation():
    sysm, y0, beam, wing, tip, d = F.build(4, 2, 2, C=0.5)       # more hinge damping: well-damped fold
    y_eq = analysis.equilibrium(sysm, y0)
    r = sysm.rhs(0.0, y_eq)
    assert np.abs(r).max() < 1e-8                                # static equilibrium under gravity
    th_eq = y_eq[sysm.NX]
    assert abs(th_eq) > 1e-3 and np.abs(y_eq[: beam.nq]).max() > 1e-2   # wing deflected, hinge loaded
    lam, nzero = analysis.eigs(sysm, y_eq, zero_tol=5e-3)
    assert nzero >= 1                                            # redundant states (quaternion norm, tip orientation, ...)
    active = lam[np.abs(lam) >= 5e-3]
    assert active.real.max() < 1e-3                              # no unstable mode (undamped wing modes sit at Re ~ 0 within FD noise)
    assert (active.real < -1e-2).sum() >= 4                      # the hinge-damped modes are clearly damped
    f_osc = np.sort(np.abs(active.imag[active.imag > 1e-6])) / (2 * np.pi)
    assert 0.5 < f_osc[0] < 3.0                                  # first wing/fold mode of the soft wing (cantilever alone: 1.77 Hz)
