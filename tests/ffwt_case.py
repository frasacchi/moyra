"""Shared builder of the FENIAX/MBDyn soft-wing FFWT benchmark in moyra.intrinsic (used by tests/notebook)."""
import json
import numpy as np
from moyra.intrinsic import HingedRigidBody, IntrinsicModalBody, QuasiVelocityModel


def build(path, zeta=0.0):
    d = np.load(path)
    Nn = d["b0_phi1l"].shape[2]
    wing = IntrinsicModalBody.from_feniax_npz(path, "b0", nodes=[Nn - 1], zeta=zeta)
    Phi0 = d["b1_phi1l"][:, :, 0]  # (6 rigid modes, 6)
    M6 = np.linalg.inv(Phi0.T @ Phi0)  # physical mass matrix about the tip root node (mass-orthonormal rigid modes)
    R0 = d["b0_C0ab"][:, :, -1].T @ d["b1_C0ab"][:, :, 0]
    g = float(d["gravity"])
    att = HingedRigidBody(
        Nn - 1, d["axis"], None, None, mass_matrix=M6, R0=R0, stiffness=float(d["K"]), damping=float(d["C"]),
        gravity=[0.0, 0.0, -g], sign=+1,
    )
    return wing, att, QuasiVelocityModel(wing, [att]), d, M6
