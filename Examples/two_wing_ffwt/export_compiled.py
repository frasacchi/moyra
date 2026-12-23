"""The aircraft of ``../two_wings_FFWT.ipynb`` as a compiled MATLAB class for ``coco_two_wings.m``.

    python export_compiled.py            # compiled/TWO_WINGS_C, about two minutes (needs JAX and MATLAB with a C compiler)
    python export_compiled.py --locked   # compiled/TWO_WINGS_LOCKED_C, both wingtips locked

The start state is the steady flight at 10 m/s.
"""
import argparse
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from moyra.compiled.matlab import export  # noqa: E402
from moyra.compiled.wing import CompiledWing  # noqa: E402
from moyra.multibody import ffwt_aeroelastic, graded_strips  # noqa: E402

VALUES = dict(L_w=1.0, rho_w=0.5, EIx_w=30.0, GJ_w=15.0, EIz_w=600.0, Irot_w=(5e-5, 1.2e-3, 1.2e-3), Xcg_w=(0.01, 0, 0), m_f=0.10, X_f=(0.01, 0.15, 0), I_f=(8e-4, 3e-4, 1.1e-3, 0, 0, 0),
              m_b=1.0, X_b=(-0.15, 0, -0.10), I_b=(5e-3, 5e-2, 5e-2, 0, 0, 0), Lambda=np.radians(-20), c_root=0.2, c_hinge=0.2, c_tip=0.2, L_f=0.3, x_ea=0.4)


def aircraft(locked=False, U=10.0):
    ae = ffwt_aeroelastic(*graded_strips(8, 4, ratio=0.3), n_theta=4, n_psi=1, n_phi=2, n_s=8, sides=("R", "L"), support=("plunge", "pitch"), locked=locked, cg=True)
    ae.set_values(**{k: v for k, v in VALUES.items() if hasattr(ae.p, k)}, U_inf=U)
    ae.set_modal_damping(0.01, weightless=True)
    X, load = ae.trim()
    ae.set_values(**load)
    return ae, X


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--locked", action="store_true")
    locked = ap.parse_args().locked
    ae, X = aircraft(locked)
    name = "TWO_WINGS_LOCKED_C" if locked else "TWO_WINGS_C"
    folder = HERE / "compiled" / name
    folder.mkdir(parents=True, exist_ok=True)
    cls = ae.export_matlab(str(folder), name)
    states = X[:, None] + 1e-2 * np.random.default_rng(0).standard_normal((ae.nX, 3)) * [0.0, 1.0, 5.0]
    s = ae.system
    extra = dict(plunge=s.index("plunge") + 1, pitch=s.index("pitch") + 1, fold=[] if locked else [s.index("R") + 1, s.index("L") + 1])
    print("written", export(CompiledWing(ae), folder, name, X, free=("U_inf", "Q_pitch", "Lambda" if not locked else "Aoa"), T=ae.scaling(), class_folder=cls, states=states, extra=extra))
