"""Run the FFWT benchmark in moyra.intrinsic and compare with FENIAX and the MBDyn reference."""
import sys, time, pathlib
import numpy as np
from scipy.integrate import solve_ivp
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import ffwt_case

MBDYN = pathlib.Path(__file__).resolve().parents[2] / "FENIAX" / "examples" / "MBDyn" / "reference" / "ffwt.npz"


def run(path, rtol=1e-10, atol=1e-12, method="DOP853"):
    wing, att, model, d, M6 = ffwt_case.build(path)
    Nm = wing.num_modes
    t = d["t"]
    x0 = np.zeros(model.n + Nm + 1)
    t0 = time.time()
    sol = solve_ivp(model.rhs, (0, t[-1]), x0, method=method, rtol=rtol, atol=atol, t_eval=t)
    assert sol.status == 0, sol.message
    th = sol.y[-1]
    q2 = sol.y[model.n : model.n + Nm].T
    wing_tip = np.empty((len(t), 3)); tip_tip = np.empty((len(t), 3))
    L_tip = np.array([0.3, 0.0, 0.0])
    for i in range(len(t)):
        Cab, ra = wing.chain.rotations_positions(q2[i])
        R_f = model.hinge_frames(sol.y[:, i])[0]
        wing_tip[i] = ra[:, -1]
        tip_tip[i] = ra[:, -1] + R_f @ L_tip
    return dict(t=t, theta=th, wing_tip=wing_tip, tip_tip=tip_tip, y=sol.y, elapsed=time.time() - t0, d=d, model=model)


def report(res):
    d = res["d"]; mb = np.load(MBDYN)
    deg = np.degrees
    print(f"elapsed {res['elapsed']:.0f}s   theta range [{deg(res['theta'].min()):.3f}, {deg(res['theta'].max()):.3f}] deg")
    print("vs FENIAX (same modes):  theta %.4f deg | wing tip %.2e m | tip end %.2e m" % (
        deg(np.abs(res["theta"] - d["ref_theta"]).max()),
        np.abs(res["wing_tip"] - d["ref_wing_tip"]).max(),
        np.abs(res["tip_tip"] - d["ref_tip_tip"]).max()))
    # MBDyn reference time grid equals FENIAX t (401 samples)
    print("vs MBDyn              :  theta %.4f deg | wing tip %.2e m | tip end %.2e m" % (
        deg(np.abs(res["theta"] - mb["theta"]).max()),
        np.abs(res["wing_tip"] - mb["x_wing_tip"]).max(),
        np.abs(res["tip_tip"] - mb["x_tip_tip"]).max()))
    print("FENIAX vs MBDyn       :  theta %.4f deg | wing tip %.2e m | tip end %.2e m" % (
        deg(np.abs(d["ref_theta"] - mb["theta"]).max()),
        np.abs(d["ref_wing_tip"] - mb["x_wing_tip"]).max(),
        np.abs(d["ref_tip_tip"] - mb["x_tip_tip"]).max()))


if __name__ == "__main__":
    report(run(sys.argv[1]))
