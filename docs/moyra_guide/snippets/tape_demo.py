import numpy as np
from moyra.multibody import SymbolicBeam, SymbolicMultibodySystem

S = SymbolicMultibodySystem([SymbolicBeam("w", n_theta=2, n_s=3)])
print("M[0,0] is stored as", S.M[0, 0])
print("last of the", len(S.tape.required([S.M[0, 0]])), "intermediates it needs:")
for name, expr in S.tape.required([S.M[0, 0]])[-3:]:
    print("  ", name, "=", expr)
mass = S.compile([S.M])
U = np.array([0.3, 0.1, 0.0, 0.0])                # q, then q_dot
print(mass(U, S.parameter_vector())[0].round(6))
S.set_values(L_w=2.0)                             # no new derivation
print(mass(U, S.parameter_vector())[0].round(6))
