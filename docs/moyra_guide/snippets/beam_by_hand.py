import sympy as sym
from moyra.multibody import SymbolicBeam, SymbolicMultibodySystem

S = SymbolicMultibodySystem([SymbolicBeam("w", n_theta=1, n_s=1)])
p, q = S.p, S.p.q[0]
L, rho, EI, I = p.L_w, p.rho_w, p.EIx_w, p.Irot_w[0]

B, dB, W = sym.Rational(7, 8), sym.Rational(3, 4), sym.Rational(1, 2)
by_hand = {"M": rho * L * (L * W * B) ** 2 + L * I * B**2,
           "f": EI * dB**2 * q / L,
           "Q": -rho * L * p.g * (L * W * B) * sym.cos(B * q)}
for name, hand in by_hand.items():
    code = S.closed_form(name)[0].subs({p.g_v[0]: 0, p.g_v[1]: 0, p.g_v[2]: -1})
    print(f"{name}: {sym.nsimplify(sym.simplify(code), rational=True)}   difference to the hand calculation:",
          sym.simplify(sym.nsimplify(code - hand, rational=True)))
