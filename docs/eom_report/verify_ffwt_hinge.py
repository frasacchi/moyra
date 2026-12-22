"""Reproducible checks quoted in moyra_eom_report.tex (Sections 3-4, Appendix B).

Run from anywhere with moyra importable, e.g.

    PYTHONPATH=<path to gitDev/moyra> python verify_ffwt_hinge.py

Conventions follow the wind-tunnel ROM notebook as run against ROM_Strip.m:
z points DOWN (g_v = [0, 0, 1]), y points to starboard, x forward, and the fold
angle q > 0 lifts the tip.  All checks are symbolic (exact) unless stated.
"""

import sympy as sym

import moyra as ma


def check_flared_hinge_rigid_fwt():
    """Fold-axis inertia, gravity potential and mass-matrix route agree with analytic mechanics."""
    p = ma.DynamicModelParameters(1)
    q = p.q
    m, Ixx, Iyy, Izz, Lam, g = sym.symbols("m Ixx Iyy Izz Lam g", positive=True)
    dx, dy, dz, thv = sym.symbols("dx dy dz thv")

    body = ma.frames.HomogenousFrame().simplify()
    hinge = body.Translate(0, 1, 0).R_z(Lam).R_x(-q[0])  # notebook: R_z(Lambda).R_x(-q_fold)
    fwt = hinge.R_z(-Lam)
    Me = ma.elements.MassMatrix(m, Ixx, Iyy, Izz)
    gv = sym.Matrix([0, 0, 1]) * g  # gravity along +z (z down), as in ROM_Strip.m

    models = {}
    for alt in (True, False):
        e = ma.elements.RigidElement(
            q, fwt, Me, grav_vec=gv, com_pos=[dx, dy, dz], simplify=True, alt_method=alt, name="fwt"
        )
        models[alt] = e.to_symbolic_model()

    M_alt = sym.simplify(models[True].M[0, 0])
    M_jac = sym.simplify(models[False].M[0, 0])
    print("[1] Hessian-of-T route == Jacobian route (M_thth):", sym.simplify(M_alt - M_jac) == 0)

    a = sym.Matrix([sym.cos(Lam), sym.sin(Lam), 0])  # hinge axis = Rz(Lam) e1
    d = sym.Matrix([dx, dy, dz])
    Jh = sym.diag(Ixx, Iyy, Izz) + m * (d.dot(d) * sym.eye(3) - d * d.T)  # inertia about hinge point
    print("[2] M_thth - a^T J_h a =", sym.simplify(M_alt - (a.T * Jh * a)[0]))

    Az = lambda ang: sym.rot_axis3(-ang)  # moyra R_z(ang): active right-handed rotation
    Ax = lambda ang: sym.rot_axis1(-ang)  # moyra R_x(ang)
    A = Az(Lam) * Ax(-thv) * Az(-Lam)  # Rot(a, -th)
    U_an = -m * g * (A * d)[2]
    U = sym.simplify(models[True].U.subs(q[0], thv))
    print("[3] U - (-m g z_com) =", sym.simplify(U - U_an))

    tip = (A * sym.Matrix([0, 1, 0])).subs({Lam: 0.3, thv: 0.4}).evalf()
    print(
        "[4] outboard unit vector after fold q=0.4 (z down): z =",
        round(float(tip[2]), 4),
        "-> tip UP" if tip[2] < 0 else "-> tip DOWN",
    )


def check_mirror_symmetry():
    """LHS (R_x(+phi) about a_L = Rz(-Lam) e1, mirrored COM) is the exact y-mirror of the RHS."""
    p = ma.DynamicModelParameters(2)
    qR, qL = p.q[0], p.q[1]
    Lam = sym.Symbol("Lam", positive=True)
    dx, dy, dz = sym.symbols("dx dy dz")
    body = ma.frames.HomogenousFrame().simplify()
    fR = body.Translate(0, 1, 0).R_z(Lam).R_x(-qR).R_z(-Lam)
    fL = body.Translate(0, -1, 0).R_z(-Lam).R_x(qL).R_z(Lam)
    pR = sym.Matrix(fR.transform_point([dx, dy, dz]))
    pL = sym.Matrix(fL.transform_point([dx, -dy, dz]))
    mirrored = sym.diag(1, -1, 1) * pR
    resid = sym.simplify((pL - mirrored).subs(qL, qR))
    print("[5] LHS point == y-mirror of RHS point (qL = qR):", resid == sym.zeros(3, 1))


def check_linearised_rotation_defect():
    """A = I + [phi]x is not orthonormal: A^T A = I + |phi|^2 I - phi phi^T,  det A = 1 + |phi|^2."""
    phi = sym.Matrix(sym.symbols("p1 p2 p3"))
    A = sym.eye(3) + ma.Wedge(phi)
    lhs = (A.T * A).applyfunc(sym.expand)
    rhs = (sym.eye(3) * (1 + phi.dot(phi)) - phi * phi.T).applyfunc(sym.expand)
    print("[6] A^T A == (1+|phi|^2) I - phi phi^T:", (lhs - rhs) == sym.zeros(3))
    print("[6] det A - (1 + |phi|^2) =", sym.simplify(A.det() - (1 + phi.dot(phi))))
    g = phi / 2
    Rc = sym.eye(3) + 2 / (1 + g.dot(g)) * (ma.Wedge(g) + ma.Wedge(g) * ma.Wedge(g))  # Cayley / Gibbs
    print("[7] Cayley map orthonormal, R^T R - I =", sym.simplify(Rc.T * Rc - sym.eye(3)) == sym.zeros(3))


def check_modal_element_indexing():
    """moyra ModalElement.M places M_trace[k] on q_k (position in q_f), not on q_f[k]'s own coordinate."""
    Modes, DoFs = 12, 14
    p = ma.DynamicModelParameters(DoFs)
    Msym = ma.ModelVector(value=[0] * Modes, length=Modes, string="M", real=True)
    Ksym = ma.ModelVector(value=[0] * Modes, length=Modes, string="K", real=True)
    body = ma.frames.HomogenousFrame().simplify()
    qR = [p.q[i] for i in range(Modes) if i % 2 == 0]
    MR = [Msym[i] for i in range(Modes) if i % 2 == 0]
    KR = [Ksym[i] for i in range(Modes) if i % 2 == 0]
    eR = ma.elements.ModalElement(p.q, body, qR, MR, KR, name="R", simplify=False)
    diag = [eR.M[i, i] for i in range(DoFs)]
    print("[8] ModalElement(RHS).M diagonal:", diag[:7], "...")
    print("[8] expected: M_0 at [0,0], M_2 at [2,2], M_4 at [4,4], ...  -> BUG if M_2 sits at [1,1]")
    print("[8] kinetic energy:", eR.ke)


if __name__ == "__main__":
    check_flared_hinge_rigid_fwt()
    check_mirror_symmetry()
    check_linearised_rotation_defect()
    check_modal_element_indexing()
