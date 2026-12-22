"""Builds ``RC_ROM2-2wings-PopularReleaseVarCorrected_fixed.ipynb`` (next to the original notebook) from the original.

Every cell of the original is kept in the same order and with the same meaning; the changes are exactly the defects
listed in ``docs/eom_report/moyra_eom_report.tex`` Appendix B (D1 is fixed in the library, ``ModalElement.M``):

    D2  stale ``{q[0]:0, qd[0]:0}`` substitution in ``get_fwt_Q_*``                      -> removed
    D3  dead ``rot_rep`` / ``Rx_R``, ``Ry_R`` ... (never occur in any frame)             -> removed
    D4  ``get_surf_x/z_*`` evaluate to constants (no ``Xb`` dependence)                  -> removed
    D5  ``np.diag([1,-1,1]) * ModelVector`` fails on recent sympy                         -> ``sym.diag`` on plain matrices
    D6  ``R_RHS``/``v_RHS`` reused for matrix and vector                                  -> distinct names
    D7  ``R_z(Sweep).R_z(Lambda-Sweep)`` == ``R_z(Lambda)``, mixed degrees/radians        -> simplified, documented
    D8  hinge spring/damper commented out and the RHS spring pointed at the LHS coordinate -> ``HINGE_SPRING_DAMPER`` switch
    D9  ``g_v = [0, 0, -1]`` but the model is z-down (MATLAB uses ``[0, 0, 1]``)          -> ``[0, 0, 1]``
    D10 no weight of the inner wing                                                       -> ``S_g`` (default 0)
    D11 products of inertia of the FWT                                                    -> optional ``I_fp`` (default 0)

    python build_fixed_2wings_notebook.py [--src ORIGINAL.ipynb] [--dst OUT.ipynb]
"""
import argparse
import pathlib

import nbformat as nbf

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_SRC = pathlib.Path(r"C:/Users/vm19436/Documents/MATLAB/AIAA J - FWD Sweep Journals/src_python")
ORIG = "RC_ROM2-2wings-PopularReleaseVarCorrected.ipynb"
FIXED = "RC_ROM2-2wings-PopularReleaseVarCorrected_fixed.ipynb"

MD_HEAD = """# RC_ROM2 two-wing FWT model -- corrected

Same model and the same exported MATLAB class as `RC_ROM2-2wings-PopularReleaseVarCorrected.ipynb` (flexible inner
wings from Nastran modes + a rigid folding wing tip on a flared hinge), with the defects found in the review removed.

| id | what was wrong | now |
|---|---|---|
| D1 | `ModalElement.M` put `M_trace[k]` on `[k,k]` instead of the position of `q_f[k]` in `q` (library, `moyra/elements/modal_element.py`) | fixed in the library |
| D2 | `get_fwt_Q_*` set `q[0]=0` (left over from the roll notebook; `q[0]` is now right-wing mode 1) | substitution removed |
| D3 | `Rx_R, Ry_R, ... rot_rep` never appear in a frame, `sm.msubs(rot_rep)` was a no-op | removed |
| D4 | `get_surf_x_*`, `get_surf_z_*` were constants (the inner-wing frame has no `Xb` dependence) | removed |
| D5 | `np.diag([1,-1,1])*ModelVector` raises on recent sympy | `sym.diag` on plain matrices |
| D6 | `R_RHS`, `v_RHS` reused for matrices and vectors, so re-running a cell broke the notebook | distinct names |
| D7 | `R_z(Sweep).R_z(Lambda-Sweep)` is `R_z(Lambda)`; `Sweep` is in degrees, `Lambda` in radians | simplified and documented |
| D8 | hinge spring/damper commented out; the right-hand spring was attached to the *left* fold coordinate | `HINGE_SPRING_DAMPER` switch, correct coordinates |
| D9 | `g_v = [0,0,-1]` although the model is z-down (MATLAB uses `[0,0,1]`) | `[0,0,1]` |
| D10 | the inner wing had no weight | generalised weight `S_g.T * g_v * g` in `get_f`, potential in `get_PE`; **`S_g` defaults to 0 and must be filled from the FE model** (below) |
| D11 | FWT inertia diagonal only | optional products of inertia `I_fp` (default 0 = unchanged) |

`S_g` (3 x Modes) is the mass-weighted displacement of every mode of the inner wing, without the FWT:
`S_g(:,k) = sum_n m_n*(phi_t(n,:,k) + cross(phi_r(n,:,k), offset_n))` over the lumped masses, in the axes and mode normalisation of
`S_R`, or `T'*Mgg*Phi` with the three rigid-body translations `T`. In Python: `ModalElement.mass_weighted_modes(masses, phi_t, phi_r, offsets)`.
Set `S_g = 0` again if the modes were computed about, and the model is meant to describe motion from, the 1 g shape.

Not included: modal damping.
Set `MOYRA_EXPORT_DIR` to export somewhere else than the MATLAB source folder."""

C_IMPORTS = """import os
import sympy as sym
import sympy.physics.mechanics as me
from sympy.abc import t
import moyra as ma
import numpy as np
me.mechanics_printing()"""

C_CONFIG = """Modes = 12          # inner-wing modes: right wing = even indices, left wing = odd indices
FWT_DoFs = 2        # fold angles: q[-2] right wing tip, q[-1] left wing tip
Roll = 0

HINGE_SPRING_DAMPER = False   # True: add hinge spring k_h and damper d_h (they were inert in the previous export)

InnerModes = Modes + Roll
DoFs = (InnerModes + FWT_DoFs)"""

C_PARAMS = """p = ma.DynamicModelParameters(DoFs)
p.DoFs  = ma.ModelSymbol(value = DoFs,string = 'DoFs')                                    # number of degrees of freedom

#gravity vector (z down, as in the MATLAB model)
p.g  = ma.ModelSymbol(value = 9.81,string = 'g')                                          # gravity
p.g_v = ma.ModelVector(value =[0,0,1],length=3,string='g_v')                             # gravity direction
p.Sweep = ma.ModelSymbol(value = 0,string = 'Sweep')                                      # Wing Sweep [deg]

# Reduced order matrices
p.M = ma.ModelVector(value =[0]*(InnerModes),length=InnerModes,string='M', real=True)       # Generalised Mass Matrix of Inner Wing
p.K = ma.ModelVector(value =[0]*(InnerModes),length=InnerModes,string='K', real=True)       # Generalised Stiffness Matrix of Inner Wing
p.S_R = ma.ModelMatrix(size=(3,Modes),string = 'S_R', real=True)
p.R_R = ma.ModelMatrix(size=(3,Modes),string = 'R_R', real=True)
p.S_g = ma.ModelMatrix(size=(3,Modes),string = 'S_g', real=True)                            # mass-weighted mode shapes of the inner wing (weight)
p.S_L = ma.ModelMatrix(size=(3,Modes),string = 'S_L', real=True)
p.R_L = ma.ModelMatrix(size=(3,Modes),string = 'R_L', real=True)

#hinge properties
p.X_h = ma.ModelVector(value =[0,1,0],length=3,string='X_h')                              # Location of hinge in wing frame
p.k_h = ma.ModelSymbol(value = 0,string = 'k_h')                                          # Hinge Stiffness
p.d_h = ma.ModelSymbol(value = 0,string = 'd_h')                                          # Hinge Damping

# FWT properties
p.Lambda = ma.ModelSymbol(value = 0.3,string = 'Lambda')                                  # Flare Angle [rad]
p.m_f = ma.ModelSymbol(value = 0,string = 'm_f')                                          # FWT mass
p.I_f = ma.ModelVector(value =[0,0,0],length=3,string='I_f')                              # FWT moments of inertia (Ixx, Iyy, Izz)
p.I_fp = ma.ModelVector(value =[0,0,0],length=3,string='I_fp')                            # FWT inertia-matrix off-diagonals (Ixy, Ixz, Iyz), right-wing axes
p.X_f = ma.ModelVector(value =[1,1,0],length=3,string='X_f')                              # location of FWT CoM relative to hinge semi-chord"""

C_FRAMES = """# generate frames of reference
body_frame = ma.frames.HomogenousFrame().simplify()

q = p.q[:Modes]
qd = p.qd[:Modes]

# right wing carries the even modes, left wing the odd modes
qbody_RHS = [p.q[i] for i in range(0, Modes) if i % 2 == 0]
qbody_LHS = [p.q[i] for i in range(0, Modes) if i % 2 != 0]

M_RHS = [p.M[i] for i in range(0, Modes) if i % 2 == 0]
M_LHS = [p.M[i] for i in range(0, Modes) if i % 2 != 0]
K_RHS = [p.K[i] for i in range(0, Modes) if i % 2 == 0]
K_LHS = [p.K[i] for i in range(0, Modes) if i % 2 != 0]

# plain sympy matrices for the algebra (same symbols as the registered model parameters;
# ModelVector/ModelMatrix arithmetic fails on recent sympy)
mirror = sym.diag(1, -1, 1)                       # y -> -y, left wing from right wing
X_h = sym.Matrix(p.X_h.tolist())
X_f = sym.Matrix(p.X_f.tolist())
S_R, R_R = sym.Matrix(p.S_R.tolist()), sym.Matrix(p.R_R.tolist())
S_L, R_L = sym.Matrix(p.S_L.tolist()), sym.Matrix(p.R_L.tolist())

# hinge point carried by the modal deformation of the inner wing: X_h + S q
hinge_pos_RHS = X_h + S_R*sym.Matrix(q)
hinge_pos_LHS = mirror*X_h + S_L*sym.Matrix(q)
# rotation of the hinge section by the modal rotation vector R q: I + [R q]x (first order in q)
rotvec_RHS = R_R*sym.Matrix(q)
rotvec_LHS = R_L*sym.Matrix(q)
Rrot_RHS = sym.eye(3) + ma.Wedge(rotvec_RHS)
Rrot_LHS = sym.eye(3) + ma.Wedge(rotvec_LHS)

inner_wing_frame_RHS = body_frame.Translate(*hinge_pos_RHS)
inner_wing_frame_LHS = body_frame.Translate(*hinge_pos_LHS)"""

C_HINGE = """# Hinge frame: hinge axis = x axis rotated by the flare angle Lambda [rad] about z; fold q[-2] (right) / q[-1] (left).
# The FWT frame is the hinge frame rotated back by (Sweep [deg] - Lambda), i.e. it equals the wing chord frame
# R_z(Sweep) at zero fold.  (Previously R_z(rad(Sweep)).R_z(Lambda-rad(Sweep)), which is R_z(Lambda).)
hinge_frame_RHS = inner_wing_frame_RHS.Rotate(Rrot_RHS).R_z(p.Lambda).R_x(-p.q[-2])
fwt_frame_RHS = hinge_frame_RHS.R_z(sym.rad(p.Sweep)-p.Lambda)

hinge_frame_LHS = inner_wing_frame_LHS.Rotate(Rrot_LHS).R_z(-p.Lambda).R_x(p.q[-1])
fwt_frame_LHS = hinge_frame_LHS.R_z(p.Lambda-sym.rad(p.Sweep))"""

C_ELEMENTS = """#Create Elements
# FWT inertia: the right-wing inertia matrix; mirrored for the left wing (products of inertia with y change sign)
M_fwt_RHS = ma.elements.MassMatrix(p.m_f,p.I_f[0],p.I_f[1],p.I_f[2],p.I_fp[0],p.I_fp[1],p.I_fp[2])
M_fwt_LHS = ma.elements.MassMatrix(p.m_f,p.I_f[0],p.I_f[1],p.I_f[2],-p.I_fp[0],p.I_fp[1],-p.I_fp[2])

## Inner Wing Modal Element
gv = sym.Matrix(p.g_v.tolist())*p.g
S_g = sym.Matrix(p.S_g.tolist())
inner_elements = []
wing_ele_RHS = ma.elements.ModalElement(p.q, body_frame, qbody_RHS, M_RHS, K_RHS, name='wing RHS',simplify = False, S_g=S_g[:,0::2], grav_vec=gv)
wing_ele_LHS = ma.elements.ModalElement(p.q, body_frame, qbody_LHS, M_LHS, K_LHS, name='wing LHS',simplify = False, S_g=S_g[:,1::2], grav_vec=gv)

inner_elements.append(wing_ele_RHS)
inner_elements.append(wing_ele_LHS)

## FWT mass element
fwt_elements = []

#Check value of com_pos
fwt_elements.append(ma.elements.RigidElement(p.q, fwt_frame_RHS, M_fwt_RHS, grav_vec=gv, com_pos=X_f, name='fwt RHS',simplify = False,alt_method=True))
fwt_elements.append(ma.elements.RigidElement(p.q, fwt_frame_LHS, M_fwt_LHS, grav_vec=gv, com_pos=mirror*X_f, name='fwt LHS',simplify = False,alt_method=True))

# hinge spring / damper on the fold coordinates (q[-2] right, q[-1] left)
if HINGE_SPRING_DAMPER:
    fwt_elements.append(ma.elements.Spring(p.q,p.q[-2],p.k_h,name="Hinge Spring RHS"))
    fwt_elements.append(ma.elements.Damper(p.q,p.qd[-2],p.d_h,name="Hinge Damper RHS"))
    fwt_elements.append(ma.elements.Spring(p.q,p.q[-1],p.k_h,name="Hinge Spring LHS"))
    fwt_elements.append(ma.elements.Damper(p.q,p.qd[-1],p.d_h,name="Hinge Damper LHS"))"""

C_EOM = """# generate EoMs
sm = ma.SymbolicModel.FromElementsAndForces(p.q,[*fwt_elements,*inner_elements])
# sm.M"""

C_FUNCS = """funcs = []
Xi = ma.VarVector('Xi',3,1)

#Main wing
funcs.append(('get_body_A',body_frame.A))

#fwt
funcs.append(('get_fwt_V_b_RHS',fwt_frame_RHS.A.T*fwt_frame_RHS.transform_point(Xi).diff(t)))
funcs.append(('get_fwt_V_global_RHS',fwt_frame_RHS.transform_point(Xi).diff(t)))
funcs.append(('get_pos_global2fwt_RHS',fwt_frame_RHS.transform_global_point(Xi)))
funcs.append(('get_pos_fwt2global_RHS',fwt_frame_RHS.transform_point(Xi)))
funcs.append(('get_fwt_A_RHS',fwt_frame_RHS.A))
funcs.append(('get_hda_RHS',rotvec_RHS[0]))

funcs.append(('get_fwt_V_b_LHS',fwt_frame_LHS.A.T*fwt_frame_LHS.transform_point(Xi).diff(t)))
funcs.append(('get_fwt_V_global_LHS',fwt_frame_LHS.transform_point(Xi).diff(t)))
funcs.append(('get_pos_global2fwt_LHS',fwt_frame_LHS.transform_global_point(Xi)))
funcs.append(('get_pos_fwt2global_LHS',fwt_frame_LHS.transform_point(Xi)))
funcs.append(('get_fwt_A_LHS',fwt_frame_LHS.A))
funcs.append(('get_hda_LHS',rotvec_LHS[0]))

#Extra
funcs.append(('get_fold_RHS',p.q[-2]))
funcs.append(('get_fold_dt_RHS',p.qd[-2]))
funcs.append(('get_fold_LHS',p.q[-1]))
funcs.append(('get_fold_dt_LHS',p.qd[-1]))"""

C_NORMAL = """## FWT normals (z down: the upper surface normal is -z)
funcs.append(('get_fwt_normal_RHS',fwt_frame_RHS.transform_vector([0,0,-1])))
funcs.append(('get_fwt_normal_LHS',fwt_frame_LHS.transform_vector([0,0,-1])))"""

C_Q = """# generate generic force symbols
F_x,F_y,F_z,M_x,M_y,M_z = sym.symbols('F_x,F_y,F_z,M_x,M_y,M_z')
W_n = sym.Matrix([F_x,F_y,F_z,M_x,M_y,M_z])
W = ma.VarVector('W',6,1)

# generalised force of an arbitrary wrench W at point Xi of the FWT, Q = J_b^T W (all coordinates, no substitution)
fwt_Q = fwt_frame_RHS.Translate(*Xi).BodyJacobian(p.q).T*W_n
fwt_Q = me.msubs(fwt_Q,{**{W_n[i]:W[i,0] for i in range(6)}})
funcs.append(('get_fwt_Q_RHS',fwt_Q))

fwt_Q = fwt_frame_LHS.Translate(*Xi).BodyJacobian(p.q).T*W_n
fwt_Q = me.msubs(fwt_Q,{**{W_n[i]:W[i,0] for i in range(6)}})
funcs.append(('get_fwt_Q_LHS',fwt_Q))"""

C_EXPORT = """base_dir = os.environ.get("MOYRA_EXPORT_DIR", "C:/Users/vm19436/OneDrive - University of Bristol/Desktop/ROM_CL_FWT - FSW/ROM_CL_FWT-master/src_matlab")
class_name = f'ROM2_M{Modes}_FWT_RC_NEWs'
base_class = "mbd.BaseRC"
sm.to_matlab_class(p,base_dir,class_name,base_class,additional_funcs=funcs)"""


def build(dst):
    nb = nbf.v4.new_notebook()
    nb["cells"] = [nbf.v4.new_markdown_cell(MD_HEAD)] + [
        nbf.v4.new_code_cell(c)
        for c in (C_IMPORTS, C_CONFIG, C_PARAMS, C_FRAMES, C_HINGE, C_ELEMENTS,
                  "wing_ele_RHS.M.diagonal()", "wing_ele_LHS.M.diagonal()", C_EOM, C_FUNCS, C_NORMAL, C_Q, C_EXPORT)]
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbf.write(nb, str(dst))
    return nb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default=str(DEFAULT_SRC / FIXED))
    a = ap.parse_args()
    build(a.dst)
    print("written", a.dst)
