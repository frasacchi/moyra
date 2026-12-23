import numpy as np, sympy as sym
from moyra.multibody import SymbolicJoint, SymbolicMultibodySystem, SymbolicRigidBody
from moyra.multibody.system import udwadia_kalaba

tip = SymbolicRigidBody("tip", params="f")
hinge = SymbolicJoint("fold", "revolute", None, tip, flare=sym.Float(-0.349), spring=True)
S = SymbolicMultibodySystem([tip], [hinge], minimal=True)      # one coordinate: the fold angle
S.set_values(m_f=0.1, X_f=(0, 0.15, 0), I_f=(8e-4, 3e-4, 8e-4, 0, 0, 0), k_h=0.5)

U = np.array([0.3, 0.0])                                       # angle and rate
M, f, Q, A, b, rate = S.evaluate(U)
print("M", M.shape, " A", A.shape, " rank of A:", np.linalg.matrix_rank(A))
v_dot, force = udwadia_kalaba(M, Q - f, A, b)
print("fold acceleration at 0.3 rad:", S.accelerations(U, v_dot)[0], "rad/s^2")
print("the hinge carries the force", force[:3].round(4), "N and the moment", force[3:].round(4), "N m")
