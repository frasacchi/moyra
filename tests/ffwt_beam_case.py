"""FENIAX/MBDyn soft-wing FFWT benchmark with the exact Euler-angle beam + paper's U-K hinge (Part 2)."""
import pathlib
import numpy as np
from moyra.beam.euler_beam import EulerChebyshevBeam
from moyra.multibody import BeamBody, RigidBody, Joint, MultibodySystem

DATA = pathlib.Path(__file__).parent / "data" / "ffwt_nm20.npz"
# FENIAX axes (x along the wing, y, z up)  ->  beam axes (y along the wing, x chord, z up):  x_f = y_m, y_f = -x_m
P = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
T6 = np.block([[P, np.zeros((3, 3))], [np.zeros((3, 3)), P]])


def to_feniax(r_m):
    r_m = np.atleast_2d(r_m)
    return np.stack([r_m[:, 1], -r_m[:, 0], r_m[:, 2]], axis=1)


def build(n_theta=4, n_psi=2, n_phi=2, n_s=14, n_g=10, alpha=0.0, K=1.0, C=0.01, flare_deg=20.0, g=9.81):
    d = np.load(DATA)
    Phi0 = d["b1_phi1l"][:, :, 0]
    M6_f = np.linalg.inv(Phi0.T @ Phi0)                # rigid tip, 6x6 mass matrix about the hinge node (FENIAX axes)
    M6 = T6 @ M6_f @ T6.T
    beam = EulerChebyshevBeam(L=1.0, rho_A=1.0, I_rot=(5e-4, 1e-3, 5e-4), EIx=10.0, GJ=20.0, EIz=10.0,
                              n_theta=n_theta, n_psi=n_psi, n_phi=n_phi, n_s=n_s, n_g=n_g)
    grav = np.array([0.0, 0.0, -g])
    wing = BeamBody(beam, gravity=grav, name="wing")
    tip = RigidBody(M6, gravity=grav, name="tip")
    b = np.deg2rad(flare_deg)
    axis = np.array([-np.cos(b), np.sin(b), 0.0])       # hinge axis in the tip section triad (rest: identity)
    hinge = Joint("revolute", wing, tip, anchorA={"r": np.zeros(3)}, anchorB={"r": np.zeros(3)}, axis=axis, stiffness=K, damping=C)
    sysm = MultibodySystem([wing, tip], [hinge], alpha=alpha)
    y0 = sysm.pack([np.zeros(beam.nq), RigidBody.initial_state()], [0.0], [np.zeros(beam.nq), np.zeros(6)])
    return sysm, y0, beam, wing, tip, d


def outputs(sysm, wing, tip, Y):
    """theta, wing-tip and tip-end positions (FENIAX axes) along a solution Y (n_state, nt)."""
    from moyra.intrinsic.chain import quaternion_rotation
    th = Y[sysm.NX]
    wt, te = [], []
    L_tip = np.array([0.0, 0.3, 0.0])                    # tip direction in the tip body axes (beam axes)
    for k in range(Y.shape[1]):
        xs, _, _ = sysm.split(Y[:, k])
        pL = wing.tip_position(xs[0])
        wt.append(pL)
        te.append(pL + quaternion_rotation(xs[1]) @ L_tip)
    return th, to_feniax(np.array(wt)), to_feniax(np.array(te))
