import numpy as np
from moyra.beam.euler_beam import EulerChebyshevBeam
from moyra.multibody import BeamBody, Joint, MultibodySystem, RigidBody, ffwt_system

g = (0, 0, -9.81)
beam = EulerChebyshevBeam(L=1.0, rho_A=0.5, I_rot=(5e-5, 1.2e-3, 1.2e-3), EIx=30.0, GJ=15.0, EIz=600.0,
                          n_theta=3, n_psi=1, n_phi=1, n_s=14, n_g=10)
m, c, J = 0.1, np.array([0, 0.15, 0]), np.diag([8e-4, 3e-4, 1.1e-3])
cx = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
wing = BeamBody(beam, g)
tip = RigidBody(np.block([[m * np.eye(3), -m * cx], [m * cx, J - m * cx @ cx]]), g)   # about the hinge point
hinge = Joint("revolute", wing, tip, axis=[np.cos(-0.349), np.sin(-0.349), 0])
numeric = MultibodySystem([wing, tip], [hinge])

S = ffwt_system(3, 1, 1, n_s=14, minimal=True, spring=False)
S.set_values(L_w=1, rho_w=0.5, EIx_w=30, GJ_w=15, EIz_w=600, Irot_w=(5e-5, 1.2e-3, 1.2e-3),
             m_f=0.1, X_f=(0, 0.15, 0), I_f=(8e-4, 3e-4, 1.1e-3, 0, 0, 0), Lambda=-0.349)

q = np.array([0.10, 0.03, -0.01, 0.004, 0.02])
y = numeric.pack([q, RigidBody.initial_state(beam.tip(q)[1])], [0.0], [np.zeros(5), np.zeros(6)])
a = numeric.rhs(0, y)[numeric.NX + numeric.NT:][:5]
b = S.rhs(0, np.concatenate([q, np.zeros(7)]))[S.n:][:5]
print("numeric classes :", a.round(4))
print("symbolic classes:", b.round(4))
