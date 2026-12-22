"""The corrected two-wing notebook (``Examples/build_fixed_2wings_notebook.py``): every fix D1-D11 checked numerically.

The notebook code cells are executed here with two modes (one per wing; fast); the MATLAB export cell is skipped.
"""
import pathlib
import sys

import numpy as np
import pytest
import sympy as sym

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "Examples"))
import build_fixed_2wings_notebook as B  # noqa: E402

CELLS = [B.C_IMPORTS, B.C_CONFIG, B.C_PARAMS, B.C_FRAMES, B.C_HINGE, B.C_ELEMENTS, B.C_EOM, B.C_FUNCS, B.C_NORMAL, B.C_Q]
SWEEP_DEG, LAMBDA, MF, XF = 12.0, 0.35, 0.7, (0.15, 0.35, 0.02)


def run_notebook(modes=2, spring=False):
    ns = {}
    for src in CELLS:
        src = src.replace("Modes = 12 ", f"Modes = {modes} ").replace("HINGE_SPRING_DAMPER = False", f"HINGE_SPRING_DAMPER = {spring}")
        exec(compile(src, "<nb>", "exec"), ns)
    return ns


@pytest.fixture(scope="module")
def nb():
    return run_notebook()


@pytest.fixture(scope="module")
def nb_spring():
    return run_notebook(spring=True)


def values(ns, seed=3, deformation=True, state=True):
    """Numeric values for every symbol of the model."""
    p = ns["p"]
    rng, rng2 = np.random.default_rng(seed), np.random.default_rng(seed + 100)
    sub = {}
    for obj in (p.S_R, p.R_R, p.S_L, p.R_L):
        for s in obj:
            sub[s] = float(rng.normal() * 0.05) if deformation else 0.0
    for s in p.S_g:
        sub[s] = float(rng2.normal())
    for s in (*p.M, *p.K):
        sub[s] = float(rng.uniform(0.5, 2.0))
    sub.update(zip(p.X_h, (0.3, 1.1, 0.0)))
    sub.update(zip(p.X_f, XF))
    sub.update(zip(p.I_f, (0.02, 0.03, 0.04)))
    sub.update(zip(p.I_fp, (0.0, 0.0, 0.0)))
    sub.update({p.m_f: MF, p.Lambda: LAMBDA, p.Sweep: SWEEP_DEG, p.g: 9.81, p.k_h: 3.0, p.d_h: 0.2})
    sub.update(zip(p.g_v, (0, 0, 1)))
    for s in (*p.q, *p.qd):
        sub[s] = float(rng.normal() * 0.3) if state else 0.0
    return sub


def ev(expr, sub):
    return np.array(sym.Matrix(expr).xreplace(sub).evalf().tolist(), dtype=float)


def test_d1_modal_mass_on_own_coordinate(nb):
    """Without FWT mass the mass matrix is ``diag(M0, M1, 0, 0)``; the old ``ModalElement.M`` put the left-wing
    ``M1`` on ``[0, 0]``."""
    p = nb["p"]
    sub = values(nb)
    sub.update({p.m_f: 0.0, **{s: 0.0 for s in p.I_f}})
    M = ev(nb["sm"].M, sub)
    assert np.allclose(M, np.diag([sub[p.M[0]], sub[p.M[1]], 0.0, 0.0]), atol=1e-14)
    assert list(nb["wing_ele_RHS"].M.diagonal()) == [p.M[0], 0, 0, 0]
    assert list(nb["wing_ele_LHS"].M.diagonal()) == [0, p.M[1], 0, 0]


def _body_jacobian_numeric(frame, sub, q, h=1e-6):
    """Body twist Jacobian ``vee(T^-1 dT/dq_i)`` of an SE(3) frame by central differences."""
    qs = list(q)

    def T(vals):
        return ev(frame.E, {**sub, **dict(zip(qs, vals))})

    q0 = np.array([sub[s] for s in qs])
    T0 = T(q0)
    J = np.zeros((6, len(qs)))
    for i in range(len(qs)):
        d = np.zeros(len(qs))
        d[i] = h
        dT = (T(q0 + d) - T(q0 - d)) / (2 * h)
        X = np.linalg.solve(T0, dT)
        J[:3, i] = X[:3, 3]
        J[3:, i] = [X[2, 1], X[0, 2], X[1, 0]]
    return J


@pytest.mark.parametrize("side", ["RHS", "LHS"])
def test_d2_generalised_force_is_not_evaluated_at_q0_equal_zero(nb, side):
    """``get_fwt_Q_*`` equals ``J_b^T W`` at the *actual* state, including the first mode ``q[0]``."""
    p = nb["p"]
    sub = values(nb, seed=7)
    # modal rotations R q make the frame matrix I + [R q]x slightly non-orthonormal (BodyJacobian uses A^T = A^-1);
    # the independent numerical Jacobian below is therefore compared with R = 0 and a nonzero S (translation modes)
    sub_exact = {**sub, **{s: 0.0 for s in (*p.R_R, *p.R_L)}}
    Xi_v, W_v = np.array([0.1, -0.2, 0.05]), np.array([0.3, 0.8, -0.5, 0.02, -0.04, 0.07])
    sub.update({nb["Xi"][i, 0]: Xi_v[i] for i in range(3)})
    sub.update({nb["W"][i, 0]: W_v[i] for i in range(6)})
    sub_exact.update({nb["Xi"][i, 0]: Xi_v[i] for i in range(3)})
    sub_exact.update({nb["W"][i, 0]: W_v[i] for i in range(6)})
    Q = ev(dict(nb["funcs"])[f"get_fwt_Q_{side}"], sub_exact)[:, 0]
    frame = nb[f"fwt_frame_{side}"].Translate(*Xi_v)
    Q_ref = _body_jacobian_numeric(frame, sub_exact, p.q).T @ W_v
    assert np.allclose(Q, Q_ref, atol=1e-6)
    assert abs(Q[0]) > 1e-3 or abs(Q[1]) > 1e-3  # q0 (mode 1 of the right wing) enters through S
    Q_full = ev(dict(nb["funcs"])[f"get_fwt_Q_{side}"], sub)[:, 0]
    # same expression as the notebook's J_b^T W without any substitution
    Q_expr = ev(frame.BodyJacobian(p.q).T * sym.Matrix(W_v), sub)[:, 0]
    assert np.allclose(Q_full, Q_expr, atol=1e-12)
    # and it really depends on q0 (the mode with nonzero R, S data): changing q0 changes Q
    sub2 = {**sub, p.q[0]: sub[p.q[0]] + 0.4}
    assert np.abs(ev(dict(nb["funcs"])[f"get_fwt_Q_{side}"], sub2)[:, 0] - Q_full).max() > 1e-4


def test_d3_d4_dead_code_removed(nb):
    names = [n for n, _ in nb["funcs"]]
    assert not any(n.startswith("get_surf") for n in names)
    assert not any(k in nb for k in ("rot_rep", "Rx_R", "Ry_R", "Rx_L", "Ry_L", "Xb", "dz_dx_RHS", "u_RHS"))
    assert len(names) == len(set(names))
    assert {"get_fwt_normal_RHS", "get_fwt_normal_LHS", "get_fwt_Q_RHS", "get_fwt_Q_LHS"} <= set(names)


def test_d5_d6_distinct_names_and_mirror(nb):
    assert nb["Rrot_RHS"].shape == (3, 3) and nb["rotvec_RHS"].shape == (3, 1) and nb["hinge_pos_RHS"].shape == (3, 1)
    assert nb["mirror"] == sym.diag(1, -1, 1)
    # re-running the frame cell after the later cells must not change anything (no name reuse)
    ns = dict(nb)
    exec(compile(B.C_FRAMES, "<nb>", "exec"), ns)
    exec(compile(B.C_HINGE, "<nb>", "exec"), ns)
    sub = values(nb)
    assert np.allclose(ev(ns["fwt_frame_RHS"].E, sub), ev(nb["fwt_frame_RHS"].E, sub), atol=1e-14)
    assert dict(nb["funcs"])["get_hda_RHS"] == nb["rotvec_RHS"][0]


def test_d7_frames_equal_original_formulation(nb):
    """New hinge/FWT frames == the original ``R_z(Sweep).R_z(Lambda-Sweep)`` construction, numerically."""
    p = nb["p"]
    old_h_R = nb["inner_wing_frame_RHS"].Rotate(nb["Rrot_RHS"]).R_z(sym.rad(p.Sweep)).R_z(p.Lambda - sym.rad(p.Sweep)).R_x(-p.q[-2])
    old_f_R = old_h_R.R_z(sym.rad(p.Sweep) - p.Lambda)
    old_h_L = nb["inner_wing_frame_LHS"].Rotate(nb["Rrot_LHS"]).R_z(-sym.rad(p.Sweep)).R_z(sym.rad(p.Sweep) - p.Lambda).R_x(p.q[-1])
    old_f_L = old_h_L.R_z(p.Lambda - sym.rad(p.Sweep))
    for seed in (1, 2):
        sub = values(nb, seed)
        assert np.allclose(ev(old_f_R.E, sub), ev(nb["fwt_frame_RHS"].E, sub), atol=1e-12)
        assert np.allclose(ev(old_f_L.E, sub), ev(nb["fwt_frame_LHS"].E, sub), atol=1e-12)
    # zero fold, no deformation: the FWT frame is R_z(+-Sweep)
    sub = values(nb, deformation=False, state=False)
    a = np.deg2rad(SWEEP_DEG)
    Rz = lambda x: np.array([[np.cos(x), -np.sin(x), 0], [np.sin(x), np.cos(x), 0], [0, 0, 1]])
    assert np.allclose(ev(nb["fwt_frame_RHS"].A, sub), Rz(a), atol=1e-12)
    assert np.allclose(ev(nb["fwt_frame_LHS"].A, sub), Rz(-a), atol=1e-12)


def test_d9_gravity_is_z_down(nb):
    """Default ``g_v = [0, 0, 1]`` and the weight of the FWT is ``-m g z`` (z down => lower is lower energy)."""
    p = nb["p"]
    assert list(p.g_v.value) == [0, 0, 1]
    sub = values(nb, deformation=False, state=False)
    U = float(sym.sympify(nb["sm"].U).xreplace(sub).evalf())
    z_com = XF[2]  # rotations about z leave z unchanged; hinge at z = 0
    assert U == pytest.approx(-2 * MF * 9.81 * z_com, rel=1e-12)  # two tips
    # the FWT left and right have the same weight potential at rest (mirror image)
    assert nb["fwt_elements"][0].pe.xreplace(sub) == pytest.approx(nb["fwt_elements"][1].pe.xreplace(sub), rel=1e-12)


def test_d8_hinge_spring_and_damper_on_the_right_coordinates(nb, nb_spring):
    """Spring/damper add ``k q + c qd`` to ``f`` on the *own* fold coordinate (the old comment attached the right-hand
    spring to the left-hand coordinate)."""
    p = nb["p"]
    sub = values(nb, 5)
    df = ev(nb_spring["sm"].f, sub)[:, 0] - ev(nb["sm"].f, sub)[:, 0]
    q = np.array([sub[s] for s in p.q])
    qd = np.array([sub[s] for s in p.qd])
    expect = np.zeros(4)
    expect[2] = 3.0 * q[2] + 0.2 * qd[2]
    expect[3] = 3.0 * q[3] + 0.2 * qd[3]
    assert np.allclose(df, expect, atol=1e-10)
    # default: no hinge elements (inert k_h, d_h as before)
    assert len(nb["fwt_elements"]) == 2 and len(nb_spring["fwt_elements"]) == 6


def test_d11_products_of_inertia_are_mirrored(nb):
    """With undeformed wings the fold inertia of the two (mirror image) tips must be equal also with products of
    inertia, and must change when they are switched on."""
    p = nb["p"]
    sub0 = values(nb, deformation=False, state=False)
    M0 = ev(nb["sm"].M, sub0)
    sub1 = {**sub0, **dict(zip(p.I_fp, (0.004, 0.003, 0.002)))}
    M1 = ev(nb["sm"].M, sub1)
    assert M0[2, 2] == pytest.approx(M0[3, 3], rel=1e-12)
    assert M1[2, 2] == pytest.approx(M1[3, 3], rel=1e-12)
    assert abs(M1[2, 2] - M0[2, 2]) > 1e-6


def test_d10_inner_wing_weight(nb):
    """The inner-wing weight adds ``-S_g[:, k] . g_v g`` to the equation of mode ``k`` only, and vanishes with ``S_g = 0``."""
    p, sm = nb["p"], nb["sm"]
    sub = values(nb)
    off = {**sub, **{s: 0.0 for s in p.S_g}}
    S_g = np.array([[sub[p.S_g[i, k]] for k in range(2)] for i in range(3)])
    df = ev(sm.f, sub)[:, 0] - ev(sm.f, off)[:, 0]
    assert np.allclose(df, [*(-9.81 * S_g[2]), 0.0, 0.0], atol=1e-10)
    q = np.array([sub[s] for s in p.q[:2]])
    dU = ev(sym.Matrix([sm.U]), sub)[0, 0] - ev(sym.Matrix([sm.U]), off)[0, 0]
    assert np.isclose(dU, -9.81 * S_g[2] @ q)
