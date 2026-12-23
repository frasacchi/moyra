import sympy as sym, moyra as ma
from moyra.elements import RigidElement, MassMatrix, Spring

p = ma.DynamicModelParameters(1)
p.L = ma.ModelSymbol(value=0.15, string="L", comment="hinge to centre of mass [m]")
p.m = ma.ModelSymbol(value=0.1, string="m")
p.I = ma.ModelSymbol(value=8e-4, string="I", comment="inertia about the chord and the normal")
p.J = ma.ModelSymbol(value=3e-4, string="J", comment="inertia about the span")
p.k = ma.ModelSymbol(value=0.5, string="k", comment="hinge stiffness [N m]")
p.Lam = ma.ModelSymbol(value=-0.349, string="Lam", comment="flare angle [rad]")
p.g = ma.ModelSymbol(value=9.81, string="g")
theta = p.q[0]

frame = ma.frames.HomogenousFrame().R_z(p.Lam).R_x(theta).R_z(-p.Lam)
tip = RigidElement(p.q, frame, MassMatrix(p.m, p.I, p.J, p.I), com_pos=[0, p.L, 0],
                   grav_vec=sym.Matrix([0, 0, -p.g]))
model = ma.SymbolicModel.FromElementsAndForces(p.q, [tip, Spring(p.q, theta, p.k)])

print("M =", sym.simplify(model.M[0]))
print("f =", sym.simplify(model.f[0].subs(theta.diff(), 0)), " at rest")
numeric = ma.NumericModel.from_SymbolicModel(p, model)
state = [0.3, 0.0]
print("fold acceleration at 0.3 rad:", numeric.deriv(state, p.GetNumericTuple(state, 0), 0)[1], "rad/s^2")
