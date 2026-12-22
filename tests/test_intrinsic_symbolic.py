"""The parametric symbolic set (notebook workflow) must equal the numeric engine for any parameter values."""
import numpy as np
import pytest
import sympy as sym

from moyra.intrinsic import HingedRigidBody, IntrinsicModalBody, QuasiVelocityModel
from moyra.intrinsic.symbolic import IntrinsicFFWTSymbolic, cayley

RNG = np.random.default_rng(5)


class CayleyChain:
    """Stub node-frame provider: R_n = Cayley(Th q2) at a single node (matches the symbolic exact_node_rotation)."""

    def __init__(self, Th):
        self.Th = Th

    def rotations(self, q2, Rab0=None):
        g = (self.Th @ q2) / 2.0
        G = np.array([[0.0, -g[2], g[1]], [g[2], 0.0, -g[0]], [-g[1], g[0], 0.0]])
        R = np.eye(3) + 2.0 / (1.0 + g @ g) * (G + G @ G)
        return R[:, :, None]


def _values(Nm):
    v = dict(g=9.81, g_v=[0, 0.1, -0.99], Lambda=0.3, X_h=[0.1, 1.0, 0.05], k_h=0.8, d_h=0.03, m_f=0.4,
             I_f=[0.03, 0.01, 0.04, 0.002, 0.001, 0.0015], X_f=[0.03, 0.09, 0.005])
    for s in "RL":
        v[f"Om_{s}"] = np.linspace(4.0, 20.0, Nm) * (1.0 if s == "R" else 1.07)
        v[f"zeta_{s}"] = np.linspace(0.01, 0.03, Nm)
        v[f"Phi_{s}"] = RNG.normal(size=(6, Nm)) * 0.4
        v[f"Th_{s}"] = RNG.normal(size=(3, Nm)) * 0.15
        v[f"Sx_{s}"] = RNG.normal(size=(3, Nm)) * 0.1
        v[f"G1_{s}"] = RNG.normal(size=(Nm, Nm, Nm)) * 0.3
        v[f"G2_{s}"] = RNG.normal(size=(Nm, Nm, Nm)) * 0.3
        v[f"eta0_{s}"] = RNG.normal(size=Nm) * 0.2
        v[f"Dg_{s}"] = RNG.normal(size=(Nm, Nm)) * 0.1
    return v


def test_symbolic_set_equals_numeric_engine():
    Nm = 3
    S = IntrinsicFFWTSymbolic(Nm=Nm, verbose=False, exact_node_rotation="cayley")
    v = _values(Nm)
    S.set_values(**v)
    rhs_sym = S.numeric_rhs()

    # numeric engines, one per side, built from the same numbers
    models = {}
    lam = v["Lambda"]
    for s in "RL":
        axis = [np.cos(lam), np.sin(lam) if s == "R" else -np.sin(lam), 0.0]
        mir = np.diag([1, 1, 1] if s == "R" else [1, -1, 1])
        If = v["I_f"]
        Imat = np.array([[If[0], If[3], If[4]], [If[3], If[1], If[5]], [If[4], If[5], If[2]]])
        body = IntrinsicModalBody(
            omega=v[f"Om_{s}"], gamma1=v[f"G1_{s}"], gamma2=v[f"G2_{s}"], node_modes={0: v[f"Phi_{s}"].T},
            zeta=v[f"zeta_{s}"], chain=CayleyChain(v[f"Th_{s}"]),
        )
        att = HingedRigidBody(0, axis, v["m_f"], Imat, com=mir @ np.array(v["X_f"]), sign=-1 if s == "R" else +1,
                              stiffness=v["k_h"], damping=v["d_h"], gravity=v["g"] * np.array(v["g_v"]))
        eta0, Dg = v[f"eta0_{s}"], v[f"Dg_{s}"]
        models[s] = QuasiVelocityModel(body, [att], wing_load=lambda t, q1, q2, Rab, e=eta0, D=Dg: e + D @ q2)

    n = S.n
    for trial in range(3):
        U = RNG.normal(size=2 * n) * 0.4
        d_sym = rhs_sym(0.0, U)
        q, qd = U[:n], U[n:]
        for k, s in enumerate("RL"):
            idx = S.idx[s]
            q1, thd = qd[k * Nm : (k + 1) * Nm], qd[2 * Nm + k]
            q2, th = q[k * Nm : (k + 1) * Nm], q[2 * Nm + k]
            x = np.concatenate([q1, [thd], q2, [th]])
            dx = models[s].rhs(0.0, x)
            nu_dot = dx[: Nm + 1]
            q2dot = dx[Nm + 1 : 2 * Nm + 1]
            sym_kin, sym_nudot = d_sym[:n], d_sym[n:]
            assert np.allclose(sym_nudot[idx], nu_dot, atol=1e-9, rtol=1e-9), (s, trial)
            assert np.allclose(sym_kin[idx[:Nm]], q2dot, atol=1e-9, rtol=1e-9), (s, trial)
            assert np.isclose(sym_kin[idx[Nm]], thd)


def test_helper_functions_present_and_wrench_power_consistent():
    Nm = 2
    S = IntrinsicFFWTSymbolic(Nm=Nm, nonlinear=False, wing_weight=False, verbose=False)
    names = [n for n, _ in S.funcs]
    for must in ["get_kin", "get_fwt_V_b_R", "get_fwt_V_global_L", "get_pos_fwt2global_R", "get_pos_global2fwt_L",
                 "get_fwt_A_R", "get_hda_L", "get_fold_R", "get_fold_dt_L", "get_fwt_normal_R", "get_fwt_Q_L"]:
        assert must in names, must
    S.set_values(**{k: v for k, v in _values(Nm).items() if not k.startswith(("G1", "G2", "eta0", "Dg"))})
    f = dict(S.funcs)
    nu = sym.Matrix([S.p.qd[i] for i in range(S.n)])
    W = sym.Matrix(S.W)
    # power of an arbitrary wrench at a point: Q . nu  ==  F . v_point + M . omega
    P1 = (f["get_fwt_Q_R"].T * nu)[0]
    P2 = (W[:3, :].T * f["get_fwt_V_b_R"])[0] + (W[3:, :].T * S.side["R"]["V"][3:, :])[0]
    rng = np.random.default_rng(1)
    num = {**S.substitutions()}
    num.update({S.p.q[i]: float(rng.normal()) for i in range(S.n)})
    num.update({S.p.qd[i]: float(rng.normal()) for i in range(S.n)})
    num.update({S.Xi[i, 0]: float(rng.normal()) for i in range(3)})
    num.update({S.W[i, 0]: float(rng.normal()) for i in range(6)})
    assert abs(float((P1 - P2).subs(num).evalf())) < 1e-9
    # the point velocity equals the rate of the point position in the FWT frame: check origin point == hinge-node velocity
    # (Xi = X_f gives the velocity of the c.o.m. frame origin)
    V = S.side["R"]["V"]
    num2 = {**num, **{S.Xi[i, 0]: S.side["R"]["Xf"][i] for i in range(3)}}
    diff = (f["get_fwt_V_b_R"] - V[:3, :]).subs(num2).evalf()
    assert max(abs(float(x)) for x in diff) < 1e-9


def test_values_from_body_first_order_maps():
    """Th, Sx, eta0, Dg extracted from the exact chain reproduce it to O(q2^2)."""
    import pathlib
    from moyra.intrinsic.symbolic import values_from_body
    path = pathlib.Path(__file__).parent / "data" / "ffwt_nm20.npz"
    Nn = 21
    body = IntrinsicModalBody.from_feniax_npz(path, "b0", nodes=[Nn - 1])
    v, X = values_from_body(body, Nn - 1, "R")
    rng = np.random.default_rng(2)
    for scale in (1e-3, 2e-3):
        q2 = rng.normal(size=body.num_modes) * scale
        R, r = body.chain.rotations_positions(q2)
        g = (v["Th_R"] @ q2) / 2.0
        G = np.array([[0.0, -g[2], g[1]], [g[2], 0.0, -g[0]], [-g[1], g[0], 0.0]])
        R_lin = v["Rn0_R"] @ (np.eye(3) + 2.0 / (1.0 + g @ g) * (G + G @ G))
        assert np.abs(R[:, :, Nn - 1] - R_lin).max() < 50 * scale**2
        assert np.abs(r[:, Nn - 1] - (X + v["Sx_R"] @ q2)).max() < 50 * scale**2
        eta = body.nodal_load_eta(R)
        assert np.abs(eta - (v["eta0_R"] + v["Dg_R"] @ q2)).max() < 50 * scale**2
