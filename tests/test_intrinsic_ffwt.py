"""M3: geometrically nonlinear soft-wing FFWT (FENIAX/MBDyn benchmark) in moyra.intrinsic.

Data: ``tests/data/ffwt_nm20.npz`` exported from FENIAX by ``tests/data/export_feniax_ffwt.py``
(20 clamped wing modes; FENIAX reference trajectory included).  The MBDyn reference is read from the
FENIAX checkout when present.  A 60-mode comparison runs if ``MOYRA_FFWT60`` points to an exported file.
"""
import json
import os
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import ffwt_compare  # noqa: E402
from moyra.intrinsic import StrainChain  # noqa: E402

DATA = pathlib.Path(__file__).parent / "data" / "ffwt_nm20.npz"
HAVE_MBDYN = ffwt_compare.MBDYN.exists()


def test_chain_reproduces_feniax_frames_and_positions():
    d = np.load(DATA)
    comp = json.loads(str(d["b0_comp"]))
    ch = StrainChain(d["b0_psi2l"], d["b0_X_xdelta"], d["b0_C0ab"], comp["nodes"], comp["father"])
    q = d["ref_q_b0"]
    Nm = d["b0_omega"].shape[0]
    for k in range(0, q.shape[0], 20):
        Cab, ra = ch.rotations_positions(q[k, Nm : 2 * Nm])
        assert np.abs(Cab - d["ref_Cab_b0"][k]).max() < 1e-12
        assert np.abs(ra - d["ref_ra_b0"][k]).max() < 1e-12
        assert np.abs(Cab[:, :, -1].T @ Cab[:, :, -1] - np.eye(3)).max() < 1e-12


@pytest.fixture(scope="module")
def run20():
    return ffwt_compare.run(str(DATA))


def test_nonlinear_ffwt_matches_feniax_same_modes(run20):
    d, r = run20["d"], run20
    Nm = d["b0_omega"].shape[0]
    deg = np.degrees
    assert deg(np.abs(r["theta"] - d["ref_theta"]).max()) < 0.01
    assert np.abs(r["wing_tip"] - d["ref_wing_tip"]).max() < 1e-4
    y, n = r["y"], run20["model"].n
    ref = d["ref_q_b0"]
    assert np.abs(y[:Nm].T - ref[:, :Nm]).max() < 2e-4 * np.abs(ref[:, :Nm]).max()
    assert np.abs(y[n : n + Nm].T - ref[:, Nm : 2 * Nm]).max() < 2e-4 * np.abs(ref[:, Nm : 2 * Nm]).max()


@pytest.mark.skipif(not HAVE_MBDYN, reason="MBDyn reference not found in the FENIAX checkout")
def test_same_truncation_error_vs_mbdyn_as_feniax(run20):
    """With identical 20 modes both codes sit the same distance from MBDyn (modal truncation, ~2.4 deg)."""
    mb = np.load(ffwt_compare.MBDYN)
    d = run20["d"]
    err_moyra = np.degrees(np.abs(run20["theta"] - mb["theta"]).max())
    err_feniax = np.degrees(np.abs(d["ref_theta"] - mb["theta"]).max())
    assert abs(err_moyra - err_feniax) < 0.02, (err_moyra, err_feniax)
    assert 2.0 < err_moyra < 3.0
    # moyra's joint is closed by construction: tip end is wing tip + R_f L_tip (no joint gap)
    assert np.abs(run20["tip_tip"] - mb["x_tip_tip"]).max() < np.abs(d["ref_tip_tip"] - mb["x_tip_tip"]).max()


@pytest.mark.skipif("MOYRA_FFWT60" not in os.environ or not HAVE_MBDYN, reason="set MOYRA_FFWT60 to an exported 60-mode file")
def test_60_modes_converge_to_mbdyn():
    res = ffwt_compare.run(os.environ["MOYRA_FFWT60"])
    mb = np.load(ffwt_compare.MBDYN)
    assert np.degrees(np.abs(res["theta"] - mb["theta"]).max()) < 0.5          # FENIAX's own test tolerance
    assert np.abs(res["wing_tip"] - mb["x_wing_tip"]).max() < 3e-3
    assert np.abs(res["tip_tip"] - mb["x_tip_tip"]).max() < 5e-3
